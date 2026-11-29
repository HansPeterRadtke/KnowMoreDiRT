"""Opt-in full-body lexical discovery of already acquired original PDFs.

This is an original *navigation* aid, not a semantic similarity score or an
answer engine. The existing, fully source-attested per-original reader performs
all publisher PDF and physical-page verification for the chosen results. We do
not mutate existing FileDB/source-map databases, model processes, or originals.
No global immutable snapshot is claimed across independent SQLite databases.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Callable

from .approved_original_catalog_discovery import _load_acquired, _read_only
from .hybrid_search import query_terms
from .large_original_source_lookup import (
    MAX_DERIVATIVE_BYTES, MAX_EXTENDED_ORIGINAL_MIB, MAX_ORIGINAL_BYTES,
    search_large_original_source,
)
from .pdf_source_navigation import role_annotated_publisher_result
from .selected_original_source_comparison import (
    MAX_COMBINED_ORIGINAL_BYTES, compare_selected_original_sources,
)
from .publisher_firstunit_discovery import validate_literal_source_directory_prefix
from .source_review_audit import safe_file, sha_file

MAX_MATCHED_PATHS = 6000
MAX_ANCHOR_OCCURRENCES = 4096
MAX_QUERY_TERMS = 8
MAX_SELECTED_DOCUMENTS = 3
WINDOW_BEFORE = 350
WINDOW_AFTER = 1050
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_UNIT = re.compile(r"\[\[SOURCE UNIT:[^\]]{1,160}\]\]")


@dataclass(frozen=True)
class ScoredPDF:
    path: str
    covered_terms: int
    phrase_present: bool
    minimum_span: int
    original_bytes: int
    derived_bytes: int
    source_sha256: str
    derived_sha256: str


def _search_terms(query: str) -> tuple[str, ...]:
    if (not isinstance(query, str) or not 3 <= len(query) <= 600
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in query)):
        raise ValueError("bounded text question required")
    terms = query_terms(query, max_terms=MAX_QUERY_TERMS)
    if not terms or not any(len(t) >= 4 for t in terms):
        raise ValueError("include a distinctive source term at least four characters long")
    return terms


def _score_original_body(
    blob: bytes, terms: tuple[str, ...], *,
    require_all_terms: bool = False, anchor_term: str | None = None,
):
    """Only publisher-derived SOURCE UNIT body terms, not our metadata header."""
    text = blob.decode("utf8", "strict")
    start = text.find("[[SOURCE UNIT:")
    if start == -1 or start > 32768:
        return None
    # Strict matches must not combine independent PDF source units/pages.
    # The historical default deliberately retains its previous normalized
    # single-space boundaries and is left unchanged.
    body = _UNIT.sub("\x00" if require_all_terms else " ", text[start:]).casefold()
    if (type(require_all_terms) is not bool
            or anchor_term is not None and (
                not require_all_terms or not isinstance(anchor_term, str)
                or anchor_term not in terms or len(anchor_term) < 4)):
        raise ValueError("explicit lexical anchor must be a query term in all-terms mode")
    anchor = anchor_term or max(
        (t for t in terms if len(t) >= 4), key=lambda t: (len(t), t)
    )
    boundary = lambda t: re.compile(r"(?<!\w)" + re.escape(t) + r"(?!\w)")
    anchors = boundary(anchor)
    patterns = [(t, boundary(t)) for t in terms]
    best = None
    positions_checked = 0
    for occurrence in anchors.finditer(body):
        positions_checked += 1
        if positions_checked > MAX_ANCHOR_OCCURRENCES:
            raise ValueError("document has too many lexical anchors; narrow the question")
        if require_all_terms:
            left = body.rfind("\x00", 0, occurrence.start()) + 1
            right = body.find("\x00", occurrence.end())
            right = len(body) if right == -1 else right
        else:
            left, right = 0, len(body)
        a = max(left, occurrence.start() - WINDOW_BEFORE)
        b = min(right, occurrence.end() + WINDOW_AFTER)
        window = body[a:b]
        found = [(t, match.start()) for t, rx in patterns if (match := rx.search(window))]
        # A generic one-term match is useful only if it is that exact term.
        minimum = len(terms) if require_all_terms else (1 if len(terms) == 1 else 2)
        if len(found) < minimum:
            continue
        span = max(pos for _, pos in found) - min(pos for _, pos in found)
        # Phrase bonus is a tie breaker, not source truth or confidence.
        phrase = " ".join(terms) in " ".join(window.split())
        score = (len(found), bool(phrase), -span)
        if best is None or score > best:
            best = score
    if best is None:
        return None
    return best[0], best[1], -best[2]


def _grep_derived_candidates(
    *, root: Path, term: str, literal_directory: str | None,
    grep_executable: str = "/usr/bin/grep",
) -> list[str]:
    """GNU grep reads immutable-by-contract derivatives; filename output NUL-delimited."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir() or not root.is_absolute():
        raise ValueError("derived root must be an existing non-symlink directory")
    prefix = validate_literal_source_directory_prefix(literal_directory)
    search_root = root if prefix is None else root / prefix
    if not search_root.is_dir() or search_root.is_symlink():
        raise ValueError("requested literal source directory is absent or symlinked")
    if not search_root.resolve().is_relative_to(root.resolve()):
        raise ValueError("requested source directory escapes derived root")
    if grep_executable != "/usr/bin/grep" or not Path(grep_executable).is_file():
        raise ValueError("unverified GNU grep executable")
    argv = [
        grep_executable, "-rIilZF", "--include=*.pdf.txt",
        "--", term, str(search_root),
    ]
    env = {**os.environ, "LC_ALL": "C.UTF-8"}
    result = subprocess.run(argv, capture_output=True, check=False,
                            timeout=180, env=env)
    if result.returncode not in (0, 1) or result.stderr:
        raise ValueError("original derivative lexical scan failed; no partial results accepted")
    if len(result.stdout) > 8 * 1024 * 1024:
        raise ValueError("unbounded derivative filename results")
    if result.returncode == 1:
        if result.stdout:
            raise ValueError("no-match scanner returned unexpected filenames")
        return []
    paths = result.stdout.split(b"\0")
    if paths[-1] != b"":
        raise ValueError("source scanner returned unterminated file path")
    paths.pop()
    if len(paths) > MAX_MATCHED_PATHS:
        raise ValueError("too many matched documents; narrow the query or folder")
    out = []
    for raw in paths:
        path = Path(os.fsdecode(raw))
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError("source scan escaped derivative root") from exc
        if (not relative.endswith(".pdf.txt") or relative.startswith("/")
                or any(seg in ("", ".", "..") for seg in relative.split("/"))):
            raise ValueError("malformed scanned source derivative")
        out.append(relative)
    if len(set(out)) != len(out):
        raise ValueError("duplicate source derivative in scanner")
    return out



def _grep_filter_secondary_terms(
    *, root: Path, candidate_paths: list[str], other_terms: tuple[str, ...],
    grep_executable: str = "/usr/bin/grep",
    require_every_term: bool = False,
) -> list[str]:
    """Keep files containing a second term, or all terms when explicitly required.

    This is a lossless prerequisite for our two-distinct-term source-window
    rule; reading thousands of anchor-only complete PDFs in Python is
    unnecessary. GNU grep scans verified bounded input filename batches.
    This is an optimization of provisional candidate selection, not an
    approximate top-k or altered source result score.
    """
    if type(require_every_term) is not bool:
        raise ValueError("invalid optional exact term intersection policy")
    if not other_terms:
        return list(candidate_paths)
    if (grep_executable != "/usr/bin/grep" or not Path(grep_executable).is_file()
            or type(candidate_paths) is not list or len(candidate_paths)>MAX_MATCHED_PATHS
            or len(set(candidate_paths))!=len(candidate_paths)
            or type(other_terms) is not tuple or not 1<=len(other_terms)<=MAX_QUERY_TERMS):
        raise ValueError("unsafe or unbounded secondary source scan")
    checked=[]
    root=Path(root)
    for rel in candidate_paths:
        if (not isinstance(rel,str) or not rel.endswith(".pdf.txt")
                or rel.startswith("/") or "\\" in rel
                or any(z in ("",".","..") for z in rel.split("/"))):
            raise ValueError("unsafe previously found publisher derivative")
        checked.append((rel,str(safe_file(root,rel))))
    matched=set()
    env={**os.environ,"LC_ALL":"C.UTF-8"}
    for start in range(0,len(checked),128):
        batch=checked[start:start+128]
        expected={absname for _,absname in batch}
        # OR is the historical default. In explicit strict mode, intersect
        # separate fixed-term grep results: each requested word is required
        # somewhere in the same *file*. The final Python window still checks
        # exact full terms together within one bounded original-source span.
        termgroups=((term,) for term in other_terms) if require_every_term else (other_terms,)
        cumulative=None
        for termgroup in termgroups:
            argv=[grep_executable,"-IilZF"]
            for term in termgroup:
                argv.extend(["-e",term])
            argv.extend(["--",*sorted(expected)])
            result=subprocess.run(argv,capture_output=True,check=False,timeout=120,env=env)
            if result.returncode not in (0,1) or result.stderr:
                raise ValueError("source secondary fixed-term scanner failed; refusing partial results")
            if result.returncode==1:
                if result.stdout:raise ValueError("unexpected no-match secondary output")
                local=set()
            else:
                output=result.stdout.split(b"\0")
                if output[-1]!=b"":raise ValueError("unterminated secondary source file name")
                output.pop()
                local=set()
                for raw in output:
                    returned=os.fsdecode(raw)
                    if returned not in expected:
                        raise ValueError("unapproved secondary derivative filename")
                    local.add(returned)
            cumulative=local if cumulative is None else cumulative & local
            if not cumulative:
                break
        matched.update(cumulative or ())
    return [rel for rel,absname in checked if absname in matched]

def shortlist_existing_originals(
    *, query: str, original_root: Path, derived_root: Path,
    catalog: Path, acquired_ledger: Path, source_map_db: Path,
    literal_directory: str | None = None, max_original_mib: int = 64,
    matched_paths: list[str] | None = None,
    require_all_terms: bool = False, anchor_term: str | None = None,
) -> tuple[list[ScoredPDF], dict]:
    """Return provisional full-body lexical candidates (NOT attested citations).

    Only selected originals are later fully rehashed against the native FileDB.
    Here each *used* derivative is already checked against its source-map SHA;
    approved/acquired source metadata is checked before source-body scoring.
    """
    terms = _search_terms(query)
    if (require_all_terms is True and
            len(query_terms(query, max_terms=MAX_QUERY_TERMS+1)) > MAX_QUERY_TERMS):
        raise ValueError("strict all-query-terms discovery requires at most eight unique content terms")
    if (type(require_all_terms) is not bool
            or anchor_term is not None and (
                not require_all_terms or not isinstance(anchor_term,str)
                or anchor_term not in terms or len(anchor_term)<4)):
        raise ValueError("custom exact lexical anchor requires strict all-terms mode")
    if (type(max_original_mib) is not int
            or not 1 <= max_original_mib <= MAX_EXTENDED_ORIGINAL_MIB):
        raise ValueError("invalid bounded publisher PDF size limit")
    prefix = validate_literal_source_directory_prefix(literal_directory)
    original_root, derived_root = Path(original_root), Path(derived_root)
    for root in (original_root, derived_root):
        if not root.is_absolute() or not root.is_dir() or root.is_symlink():
            raise ValueError("original and derived roots must be existing real directories")
    approved, counts = _load_acquired(catalog, acquired_ledger, prefix)
    eligible = {
        item.path: item for item in approved
        if item.catalog.get("kind") == "pdf"
        and isinstance(item.catalog.get("rights_note"), str)
        and bool(item.catalog["rights_note"].strip())
    }
    with closing(_read_only(source_map_db)) as source_map:
        revisions = {}
        for row in source_map.execute(
            "SELECT source_path,source_sha256,derived_sha256,derived_path,"
            "original_bytes,text_characters,status,original_kind FROM originals "
            "WHERE status='complete' AND original_kind='pdf'"
        ):
            path, source_sha, derived_sha, relative, size, chars, _, kind = row
            if path in eligible:
                if (not isinstance(source_sha, str) or not _SHA.fullmatch(source_sha)
                        or not isinstance(derived_sha, str) or not _SHA.fullmatch(derived_sha)
                        or relative != path + ".txt" or type(chars) is not int
                        or chars < 1 or kind != "pdf"):
                    # OCR/revision-specific sidecars are deliberately outside this
                    # exact publisher-text lookup, not silently treated as prose.
                    continue
                revisions[path] = (source_sha, derived_sha, int(size), chars)
    anchor = anchor_term or max((t for t in terms if len(t) >= 4), key=lambda t: (len(t), t))
    anchor_candidates=None
    if matched_paths is None:
        matched_paths = _grep_derived_candidates(
            root=derived_root, term=anchor, literal_directory=prefix,
        )
        anchor_candidates=len(matched_paths)
        if len(terms)>1 and matched_paths:
            matched_paths=_grep_filter_secondary_terms(
                root=derived_root,candidate_paths=matched_paths,
                other_terms=tuple(t for t in terms if t!=anchor),
                require_every_term=require_all_terms,
            )
    if anchor_candidates is None:
        anchor_candidates=len(matched_paths) if isinstance(matched_paths,list) else None
    if (not isinstance(matched_paths, list) or len(matched_paths) > MAX_MATCHED_PATHS
            or len(set(matched_paths)) != len(matched_paths)):
        raise ValueError("unbounded or duplicated source candidates")
    matches = []
    errors = {"unapproved_or_unmapped": 0, "oversize_pdf": 0,
              "oversize_derivative": 0, "no_body_or_local_match": 0}
    for relative in matched_paths:
        if (not isinstance(relative, str) or not relative.endswith(".pdf.txt")
                or relative.startswith("/") or "\\" in relative
                or any(seg in ("", ".", "..") for seg in relative.split("/"))):
            raise ValueError("malformed source derivative path")
        source_path = relative[:-4]
        item = eligible.get(source_path)
        revision = revisions.get(source_path)
        if item is None or revision is None:
            errors["unapproved_or_unmapped"] += 1
            continue
        source_sha, derived_sha, size, chars = revision
        if source_sha != item.sha256 or size != item.size:
            raise ValueError("approved source-map publisher revision conflicts with acquisition record")
        if item.size > max_original_mib * 1024 * 1024:
            errors["oversize_pdf"] += 1
            continue
        derivative = safe_file(derived_root, relative)
        derivative_bytes = derivative.stat().st_size
        if derivative_bytes > MAX_DERIVATIVE_BYTES:
            errors["oversize_derivative"] += 1
            continue
        blob = derivative.read_bytes()
        if len(blob) != derivative_bytes or hashlib.sha256(blob).hexdigest() != derived_sha:
            raise ValueError("candidate original derivative changed or fails current source-map SHA")
        score = _score_original_body(
            blob, terms, require_all_terms=require_all_terms, anchor_term=anchor_term
        )
        if score is None:
            errors["no_body_or_local_match"] += 1
            continue
        matches.append(ScoredPDF(
            path=source_path, covered_terms=score[0],
            phrase_present=score[1], minimum_span=score[2],
            original_bytes=item.size, derived_bytes=len(blob),
            source_sha256=source_sha, derived_sha256=derived_sha,
        ))
    matches.sort(key=lambda c: (-c.covered_terms, -c.phrase_present,
                                c.minimum_span, c.path))
    return matches, {
        "approved_corpus": counts,
        "candidate_scan_method": "GNU grep fixed-casefold-compatible token across already extracted PDF bodies",
        "anchor_paths_seen_before_lossless_secondary_filter": anchor_candidates,
        "candidate_paths_seen": len(matched_paths),
        "source_body_lexical_matches": len(matches),
        "skipped": errors,
        "query_terms": terms,
        "all_terms_required_in_one_local_original_window": require_all_terms,
        "strict_terms_restricted_to_one_original_source_unit": require_all_terms,
        "chosen_literal_anchor_term": anchor,
        "all_terms_requirement_is_not_semantic_completeness": True,
        "match_window_characters_at_most": WINDOW_BEFORE + WINDOW_AFTER + len(anchor),
        "candidate_rank_not_a_semantic_score_or_original_page_citation": True,
        "source_map_and_native_FileDB_not_a_shared_atomic_generation": True,
    }


def discover_broad_original_pdf_sources(
    *, query: str, original_root: Path, derived_root: Path,
    catalog: Path, acquired_ledger: Path, source_map_db: Path,
    native_db: Path, literal_directory: str | None = None,
    top_originals: int = 3, top_passages: int = 2,
    max_original_mib: int = 64,
    page_verifier: Callable | None = None,
    separate_probable_toc: bool = False,
    separate_probable_references: bool = False,
    require_all_terms: bool = False, anchor_term: str | None = None,
) -> dict:
    """Complete verified output only after existing per-PDF physical proof."""
    if (type(top_originals) is not int or not 1 <= top_originals <= MAX_SELECTED_DOCUMENTS
            or type(top_passages) is not int or not 1 <= top_passages <= 3
            or type(separate_probable_toc) is not bool
            or type(separate_probable_references) is not bool
            or type(require_all_terms) is not bool):
        raise ValueError("one to three original PDF results and valid TOC mode required")
    scanned_top = min(3, top_passages + int(separate_probable_toc)
                      + int(separate_probable_references))
    start = time.monotonic()
    catalog_sha, receipt_sha = sha_file(catalog), sha_file(acquired_ledger)
    provisional, scope = shortlist_existing_originals(
        query=query, original_root=original_root, derived_root=derived_root,
        catalog=catalog, acquired_ledger=acquired_ledger,
        source_map_db=source_map_db, literal_directory=literal_directory,
        max_original_mib=max_original_mib,
        require_all_terms=require_all_terms, anchor_term=anchor_term,
    )
    selected = []
    cumulative = 0
    for row in provisional:
        if len(selected) == top_originals:
            break
        if cumulative + row.original_bytes > MAX_COMBINED_ORIGINAL_BYTES:
            continue
        selected.append(row)
        cumulative += row.original_bytes
    results = []
    if len(selected) == 1:
        results = [search_large_original_source(
            original_path=selected[0].path, query=query,
            original_root=original_root, derived_root=derived_root,
            catalog=catalog, acquired_ledger=acquired_ledger,
            source_map_db=source_map_db, native_db=native_db,
            top=scanned_top, page_verifier=page_verifier,
            max_original_mib=max_original_mib,
        )]
    elif len(selected) >= 2:
        evidence = compare_selected_original_sources(
            original_paths=[x.path for x in selected], query=query,
            original_root=original_root, derived_root=derived_root,
            catalog=catalog, acquired_ledger=acquired_ledger,
            source_map_db=source_map_db, native_db=native_db,
            top_per_original=scanned_top, max_original_mib=max_original_mib,
            page_verifier=page_verifier,
        )
        results = evidence["independently_source_ranked_results_in_selected_order"]
    if sha_file(catalog) != catalog_sha or sha_file(acquired_ledger) != receipt_sha:
        raise ValueError("approved original catalog/ledger changed across corpus discovery")
    for row, result in zip(selected, results):
        if (result.get("original_path") != row.path
                or result.get("original_sha256") != row.source_sha256
                or result.get("derived_sha256") != row.derived_sha256
                or result.get("complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query") is not True):
            raise ValueError("result is not the selected current original revision")
    results = [
        role_annotated_publisher_result(
            result, separate_probable_toc=separate_probable_toc,
            separate_probable_references=separate_probable_references,
            requested_passages=top_passages
        ) for result in results
    ]
    return {
        "schema": "kmd.optin_broad_original_body_pdf_source_discovery.v1",
        "query_sha256": hashlib.sha256(query.encode("utf8")).hexdigest(),
        "literal_source_directory": literal_directory,
        "exact_approved_source_documents_available": scope["approved_corpus"]["complete_acquired_in_requested_scope"],
        "matched_derivative_names_before_body_filter": scope["candidate_paths_seen"],
        "anchor_matching_names_before_secondary_filter": scope["anchor_paths_seen_before_lossless_secondary_filter"],
        "matching_source_body_candidates_before_publisher_verification": scope["source_body_lexical_matches"],
        "scanned_derivative_errors_or_omissions": scope["skipped"],
        "unverified_candidate_ranking_is_lexical_window_navigation_only": True,
        "independent_verified_current_originals": [
            {"lexical_rank": index,
             "covered_query_terms_in_local_window": row.covered_terms,
             "minimum_source_body_term_span": row.minimum_span,
             "publisher_and_native_source_result": result}
            for index, (row, result) in enumerate(zip(selected, results), 1)
        ],
        "verified_originals_count": len(results),
        "physically_verified_pdf_page_occurrences": sum(
            r["independently_physically_verified_publisher_PDF_pages"] for r in results
        ),
        "separate_probable_toc_requested": separate_probable_toc,
        "probable_toc_physical_page_occurrences_separately_retained": sum(
            r["probable_toc_navigation_page_occurrences_in_separate_group"] for r in results
        ),
        "separate_probable_references_requested": separate_probable_references,
        "probable_bibliography_physical_pages_separately_retained": sum(
            r["probable_bibliography_navigation_page_occurrences_in_separate_group"]
            for r in results
        ),
        "non_toc_detection_is_not_factual_answer_proof": True,
        "all_query_terms_required_in_one_original_source_window": require_all_terms,
        "literal_source_anchor_term": scope["chosen_literal_anchor_term"],
        "strict_exact_word_matching_does_not_establish_semantic_recall": True,
        "complete_original_SHA_and_native_identity_before_after": bool(results),
        "candidate_source_derivatives_SHA_checked": True,
        "separate_SQlite_databases_not_atomic_cross_store": True,
        "not_a_factual_answer_or_complete_global_recall_benchmark": True,
        "read_only_no_new_download_OCR_embedding_model_or_index": True,
        "elapsed_seconds": round(time.monotonic() - start, 3),
    }
