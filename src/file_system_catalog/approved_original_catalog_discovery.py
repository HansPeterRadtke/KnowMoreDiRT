"""Read-only document navigation for approved originals with no usable text.

This is NOT a source-content search, AI summarizer, citation generator,
legal/medical interpretation, OCR, or another persistent SQLite index.
Only original files that are already acquired and source-attested can be
returned. A visually unreadable original is still an available local file.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from .hybrid_search import query_terms
from .publisher_firstunit_discovery import validate_literal_source_directory_prefix
from .source_review_audit import safe_file, sha_file

_SHA = re.compile(r'[0-9a-f]{64}\Z')
_MAX_ORIGINALS = 25000
_MAX_JSON_BYTES = 64 * 1024 * 1024
_MAX_SEARCH_TERMS = 20
_MAX_QUERY_CHARS = 600


@dataclass(frozen=True)
class AcquiredOriginal:
    path: str
    title: str
    catalog: dict
    sha256: str
    size: int


def _load_json_regular(path: Path) -> dict:
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 1 <= path.stat().st_size <= _MAX_JSON_BYTES:
        raise ValueError('original acquisition catalog or ledger missing or unbounded')
    obj = json.loads(path.read_bytes())
    if not isinstance(obj, dict):
        raise ValueError('original acquisition metadata must be an object')
    return obj


def _safe_path(path: str) -> str:
    if (not isinstance(path, str) or not 1 <= len(path) <= 1600
            or path.startswith('/') or '\\' in path or '\x00' in path
            or any(ord(c) < 32 or ord(c) == 127 for c in path)
            or any(z in ('', '.', '..') for z in path.split('/'))):
        raise ValueError('unsafe original relative source path')
    return path


def _load_acquired(catalog: Path, ledger: Path, prefix: str | None) -> tuple[list[AcquiredOriginal], dict]:
    prefix = validate_literal_source_directory_prefix(prefix)
    c = _load_json_regular(catalog)
    l = _load_json_regular(ledger)
    source = c.get('sources')
    rows = l.get('items')
    if (not isinstance(source, list) or not isinstance(rows, list)
            or not 1 <= len(source) <= _MAX_ORIGINALS
            or not 1 <= len(rows) <= _MAX_ORIGINALS):
        raise ValueError('incomplete or oversized curated original metadata')
    titles = {}
    for item in source:
        if not isinstance(item, dict):
            raise ValueError('untrusted source catalogue entry')
        path = _safe_path(item.get('path'))
        title = item.get('title')
        if not isinstance(title, str) or not 3 <= len(title) <= 1000:
            raise ValueError('invalid original source catalog title')
        if path in titles:
            raise ValueError('duplicate original source catalog identity')
        titles[path] = item
    acquired = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('untrusted acquired original receipt')
        path = _safe_path(row.get('path'))
        if path in acquired:
            raise ValueError('ambiguous duplicate acquisition receipt')
        status = row.get('status')
        digest = row.get('sha256')
        size = row.get('bytes_received')
        if status == 'complete':
            if (not isinstance(digest, str) or _SHA.fullmatch(digest) is None
                    or type(size) is not int or not 1 <= size <= 1024*1024*1024):
                raise ValueError('invalid complete original SHA or byte count')
        acquired[path] = row
    if set(titles) != set(acquired):
        raise ValueError('approved original catalog differs from acquisition ledger identities')
    result = []
    for path in sorted(titles):
        row = acquired[path]
        if row.get('status') != 'complete' or (prefix is not None and not path.startswith(prefix)):
            continue
        result.append(AcquiredOriginal(path, titles[path]['title'], titles[path],
                                       row['sha256'], row['bytes_received']))
    return result, {'approved_catalog_records': len(titles),
                    'acquired_receipt_records': len(acquired),
                    'complete_acquired_in_requested_scope': len(result),
                    'optional_literal_original_directory': prefix}


class OriginalCatalogRAMIndex:
    """Only title, filename and folder name tokens. No original prose entered."""
    def __init__(self):
        self.db = sqlite3.connect(':memory:')
        self.db.execute(
            "CREATE VIRTUAL TABLE metadata USING fts5(title,basename,path_terms,"
            " tokenize='porter unicode61 remove_diacritics 2 tokenchars _')"
        )
        self.items: dict[int, AcquiredOriginal] = {}
        self.paths: set[str] = set()
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def close(self):
        if not self.closed:
            self.db.close()
            self.closed = True

    def add(self, item: AcquiredOriginal):
        if self.closed or len(self.items) >= _MAX_ORIGINALS or not isinstance(item, AcquiredOriginal):
            raise ValueError('unbounded or invalid current original catalog')
        _safe_path(item.path)
        if not isinstance(item.title, str) or not 3 <= len(item.title) <= 1000:
            raise ValueError('invalid original title metadata')
        if item.path in self.paths:
            raise ValueError('duplicate original source identity in ephemeral index')
        rowid = len(self.items) + 1
        basename = re.sub(r'[-_.]+', ' ', Path(item.path).stem)
        folders = re.sub(r'[-_/.]+', ' ', item.path)
        self.db.execute('INSERT INTO metadata(rowid,title,basename,path_terms) VALUES (?,?,?,?)',
                        (rowid, item.title, basename, folders))
        self.items[rowid] = item
        self.paths.add(item.path)

    def commit(self):
        if self.closed:
            raise ValueError('closed original metadata catalog index')
        self.db.commit()

    def rank(self, query: str, *, limit: int = 60) -> list[tuple[AcquiredOriginal, int, float]]:
        if (self.closed or not isinstance(query, str)
                or not 3 <= len(query) <= _MAX_QUERY_CHARS
                or type(limit) is not int or not 1 <= limit <= 100):
            raise ValueError('invalid bounded document navigation request')
        terms = query_terms(query, max_terms=_MAX_SEARCH_TERMS)
        if not terms:
            raise ValueError('document navigation query contains no searchable terms')
        clause = ' OR '.join('"' + term.replace('"', '""') + '"' for term in terms)
        scored = self.db.execute(
            'SELECT rowid,bm25(metadata,4.0,3.0,0.1) FROM metadata '
            'WHERE metadata MATCH ? ORDER BY 2,rowid LIMIT ?',
            (clause, limit)
        ).fetchall()
        return [(self.items[rowid], rowid, float(rank)) for rowid, rank in scored]


def _read_only(db_path: Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    if not db_path.is_absolute() or db_path.is_symlink() or not db_path.is_file():
        raise ValueError('missing or untrusted current original source database')
    conn = sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True, timeout=60)
    try:
        conn.execute('PRAGMA query_only=ON')
    except BaseException:
        conn.close()
        raise
    return conn


def verify_original_identity(item: AcquiredOriginal, *, original_root: Path,
                             derived_root: Path, source_map: sqlite3.Connection,
                             native: sqlite3.Connection) -> dict:
    """Physically rehash original. Do NOT invent source text when extract failed."""
    if (source_map.execute('PRAGMA query_only').fetchone() != (1,)
            or native.execute('PRAGMA query_only').fetchone() != (1,)):
        raise ValueError('original lookup requires query-only source indexes')
    path = _safe_path(item.path)
    source = safe_file(original_root, path)
    if source.stat().st_size != item.size or sha_file(source) != item.sha256:
        raise ValueError('actual approved publisher original changed from acquisition SHA')
    rows = source_map.execute(
        'SELECT source_sha256,original_bytes,original_kind,status,'
        'derived_path,derived_sha256,error FROM originals WHERE source_path=?',
        (path,)
    ).fetchall()
    if len(rows) != 1:
        raise ValueError('original has no unique current source-map identity')
    source_sha, size, kind, status, derived_path, derived_sha, error = rows[0]
    if (source_sha != item.sha256 or size != item.size or kind != item.catalog.get('kind')
            or status not in ('complete', 'error')):
        raise ValueError('source-map original SHA, kind or extraction status changed')
    derived_status = 'publisher_extraction_unavailable'
    if status == 'complete':
        # The existing authorized ICCV 2025 OCR promotion stores verified
        # machine text in a source-hash-bound sidecar, NOT path + ".txt".
        # Accept ONLY its deterministic original path/source SHA binding:
        # neither arbitrary extracted files nor stale OCR can masquerade
        # as the current original. Machine OCR remains non-authoritative.
        standard = path + '.txt'
        ocr_verified = (
            'ocr-verified/'
            + hashlib.sha256(path.encode('utf8')).hexdigest()[:20]
            + '-' + item.sha256[:16] + '.txt'
        )
        if not isinstance(derived_sha, str) or _SHA.fullmatch(derived_sha) is None:
            raise ValueError('complete original has no valid derivative SHA')
        if derived_path == standard:
            derived_status = 'current_extracted_derivative_full_SHA_verified'
        elif kind == 'pdf' and derived_path == ocr_verified:
            derived_status = 'current_machine_OCR_sidecar_full_SHA_verified_not_publisher_prose'
        else:
            raise ValueError('complete original derivative does not match approved source-bound path')
        derived = safe_file(derived_root, derived_path)
        if sha_file(derived) != derived_sha:
            raise ValueError('current complete original derivative differs from source map')
    else:
        if derived_path is not None or derived_sha is not None:
            raise ValueError('failed extraction unexpectedly claims verified text')
    ids = native.execute(
        "SELECT id,entry_type,size_bytes,content_sha256,hash_status "
        "FROM filesystem_entries WHERE relative_path_display=?", (path,)
    ).fetchall()
    if len(ids) != 1:
        raise ValueError('original has no unique canonical native FileDB entry')
    ident, entry_type, native_bytes, native_sha, hash_status = ids[0]
    if (type(ident) is not int or ident <= 0 or entry_type != 'file'
            or native_bytes != item.size
            or not ((hash_status == 'complete' and native_sha == item.sha256)
                    or (hash_status == 'skipped_large' and native_sha is None))):
        raise ValueError('native original file identity or hash policy disagrees with actual bytes')
    return {
        'original_path': path,
        'approved_catalog_title_navigation_only': item.title,
        'approved_catalog_source_url_unvisited': (
            item.catalog.get('source_url') or item.catalog.get('url')
        ),
        'rights_note_from_existing_approved_catalog': item.catalog.get('rights_note'),
        'publication_year_catalog_metadata_only': item.catalog.get('publication_year'),
        'original_kind': kind,
        'original_sha256': item.sha256,
        'original_size_bytes': item.size,
        'native_original_file_id': ident,
        'native_hash_policy': hash_status,
        'source_map_extraction_status': status,
        'source_map_error_not_a_missing_original': (str(error)[:160] if status == 'error' else None),
        'extracted_text_status': derived_status,
        'current_derivative_sha256': derived_sha if status == 'complete' else None,
        'original_publisher_bytes_rehashed_and_completed_acquisition_receipt_matched': True,
        'source_map_original_revision_and_native_file_id_verified': True,
        'no_original_document_excerpt_extracted_or_quoted': True,
        'physical_PDF_page_verified': False,
        'factual_answer_verified': False,
        'document_discoverable_by_metadata_not_proof_of_relevance_or_meaning': True,
    }


def search_original_catalog(*, query: str, top: int, source_catalog: Path,
                            acquired_ledger: Path, original_root: Path,
                            derived_root: Path, source_map: Path,
                            native_db: Path, path_prefix: str | None = None) -> dict:
    if type(top) is not int or not 1 <= top <= 10:
        raise ValueError('invalid bounded approved document result count')
    if (not isinstance(query, str) or not 3 <= len(query) <= _MAX_QUERY_CHARS
            or not query_terms(query, max_terms=_MAX_SEARCH_TERMS)):
        raise ValueError('invalid bounded original document navigation query')
    # A user-selected private catalog path must not be a symlink when the
    # initial full-byte fingerprint is taken, even before JSON is parsed.
    for metadata in (source_catalog, acquired_ledger):
        metadata = Path(metadata)
        if (metadata.is_symlink() or not metadata.is_file()
                or not 1 <= metadata.stat().st_size <= _MAX_JSON_BYTES):
            raise ValueError('approved original metadata missing, symlinked or unbounded')
    starting_catalog_sha = sha_file(source_catalog)
    starting_ledger_sha = sha_file(acquired_ledger)
    rows, population = _load_acquired(source_catalog, acquired_ledger, path_prefix)
    with OriginalCatalogRAMIndex() as index:
        for item in rows:
            index.add(item)
        index.commit()
        ranked = index.rank(query, limit=max(30, top*8))
    candidates = []
    rejected = []
    with closing(_read_only(source_map)) as sm, closing(_read_only(native_db)) as native:
        for item, rowid, rank in ranked:
            if len(candidates) >= top:
                break
            try:
                proof = verify_original_identity(
                    item, original_root=original_root, derived_root=derived_root,
                    source_map=sm, native=native
                )
            except (ValueError, OSError, UnicodeError) as exc:
                rejected.append({'original_path': item.path,
                                 'reason': type(exc).__name__ + ': ' + str(exc)[:160]})
                continue
            candidates.append({
                'metadata_rank': len(candidates) + 1,
                'metadata_BM25_only_not_source_confidence': round(rank, 6),
                **proof
            })
    # Reopen both current databases and rehash the selected original bytes.
    # Still not one atomic cross-DB generation or a persistent source snapshot.
    with closing(_read_only(source_map)) as sm, closing(_read_only(native_db)) as native:
        for entry in candidates:
            path = entry['original_path']
            latest = next((x for x in rows if x.path == path), None)
            if latest is None:
                raise ValueError('approved original disappeared before final proof')
            now = verify_original_identity(
                latest, original_root=original_root, derived_root=derived_root,
                source_map=sm, native=native
            )
            for key, value in now.items():
                if entry.get(key) != value:
                    raise ValueError('source revision changed between catalog selection and final verification')
    if (sha_file(source_catalog) != starting_catalog_sha
            or sha_file(acquired_ledger) != starting_ledger_sha):
        raise ValueError('approved source catalog or completed acquisition ledger changed during query')
    return {
        'schema': 'kmd.optional_approved_original_catalog_metadata_navigation.v1',
        'approved_catalog_sha256_unchanged_during_search': starting_catalog_sha,
        'approved_acquisition_ledger_sha256_unchanged_during_search': starting_ledger_sha,
        'query_sha256': hashlib.sha256(query.encode('utf8')).hexdigest(),
        'query': query,
        'source_population': population,
        'top_requested': top,
        'source_originals': candidates,
        'verified_results': len(candidates),
        'skipped_unverified_candidates': rejected,
        'original_acquisition_metadata_not_publisher_prose': True,
        'all_selected_originals_rehashed_and_native_ID_rechecked_after_search': True,
        'unextracted_visual_originals_discoverable_but_not_text_searchable': True,
        'not_a_factual_answer_or_original_PDF_page_citation': True,
        'source_map_and_native_DB_read_only_no_new_persistent_index_or_model': True,
        'no_authorized_original_download_or_OCR_inferred': True,
        'cross_store_immutable_atomic_generation_pinned': False,
    }
