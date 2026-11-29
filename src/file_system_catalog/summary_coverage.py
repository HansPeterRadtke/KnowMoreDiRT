"""Revision-aware completeness for KnowMoreDiRT's native source summary index.

A document is complete only when a full-source root summary points to the
current original SHA and current extracted-text SHA. An arbitrary leaf node,
a stale root, or a summary over only part of a source is NOT sufficient to
remove a document from the active processing backlog.

The extracted-text manifest's text_characters field deliberately excludes the
KMD provenance header. It must not be compared to source end_char directly;
compare the source-tree SHA to the derivative SHA instead.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Mapping, Sequence

PROMPT_VERSION = "kmd-hierarchical-source-summary-v1"


def revision_identity(path: str, original_sha: str, derived_sha: str) -> str:
    return hashlib.sha256("\0".join((path, original_sha, derived_sha)).encode("utf-8")).hexdigest()


def pending_failures(failed, available, processed):
    """Filter worker receipts against eligible revisions and current complete roots."""
    pending = {}
    for path, original, derived, _ in available:
        entry = failed.get(path)
        if path in processed or not isinstance(entry, dict):
            continue
        # Earlier receipts have no revision identity; retain their path-based behavior.
        if "identity" not in entry or entry["identity"] == revision_identity(path, original, derived):
            pending[path] = entry
    return pending


def current_completed_originals(
    db: sqlite3.Connection,
    sources: Mapping[str, tuple[str, str, int]],
    *,
    diagnostics: dict | None = None,
) -> set[str]:
    """Read canonical KMD roots; return originals complete at current revisions.

    The original KMD FileDB and caller's source_map are not mutated.
    Keys are exact relative paths, never filenames or aliases.
    """
    counts = {}
    rejected_below_source_body = 0
    omitted_bad_rows = 0
    query = """
        SELECT f.relative_path_display, c.content_sha256,
               c.start_char, c.end_char, r.generation_json,
               r.representation_text, r.representation_text_sha256
        FROM content_representations AS r
        JOIN content_chunks AS c ON c.chunk_id=r.chunk_id
        JOIN filesystem_entries AS f ON f.id=c.filesystem_entry_id
        WHERE c.collection_id LIKE '%:summary'
          AND r.prompt_version=?
          AND r.representation_kind='summary_long'
          AND r.analysis_status='complete'
          AND f.entry_type='file'
    """
    for path, original_sha, start, end, raw, summary, summary_sha in db.execute(
        query, (PROMPT_VERSION,)
    ):
        version = sources.get(path)
        if version is None or not isinstance(version, (tuple, list)) or len(version) != 3:
            omitted_bad_rows += 1
            continue
        current_original, current_derivative, text_characters = version
        if (
            original_sha != current_original
            or type(start) is not int or start != 0
            or type(end) is not int or end <= 0
            or not isinstance(raw, str)
            or not isinstance(summary, str)
            or not summary.strip()
            or not isinstance(summary_sha, str)
            or hashlib.sha256(summary.encode("utf-8")).hexdigest() != summary_sha
        ):
            omitted_bad_rows += 1
            continue
        if type(text_characters) is not int or text_characters <= 0:
            omitted_bad_rows += 1
            continue
        if end < text_characters:
            rejected_below_source_body += 1
            continue
        try:
            metadata = json.loads(raw)
        except (ValueError, TypeError):
            omitted_bad_rows += 1
            continue
        if not isinstance(metadata, dict):
            omitted_bad_rows += 1
            continue
        if (
            metadata.get("original_sha256") == current_original
            and metadata.get("derived_sha256") == current_derivative
            and metadata.get("source_tree_sha256") == current_derivative
            and metadata.get("source_start_char") == 0
            and metadata.get("source_end_char") == end
            and isinstance(metadata.get("node_id"), str)
            and bool(metadata["node_id"])
            and type(text_characters) is int
            and text_characters > 0
        ):
            counts[path] = counts.get(path, 0) + 1
        else:
            omitted_bad_rows += 1
    # Duplicate same-revision roots are ambiguous. A root source span
    # smaller than the extracted body cannot be the complete derivative.
    complete = {path for path, n in counts.items() if n == 1}
    ambiguous = sum(n > 1 for n in counts.values())
    if diagnostics is not None:
        if not isinstance(diagnostics, dict):
            raise ValueError('native root diagnostics must be a dictionary')
        diagnostics.update({
            'unique_current_source_root_documents': len(complete),
            'ambiguous_duplicate_current_source_root_documents_excluded': ambiguous,
            'current_root_candidates_with_impossibly_short_source_span_excluded': rejected_below_source_body,
            'other_native_root_rows_rejected_or_unmatched': omitted_bad_rows,
            'source_map_body_characters_are_lower_bound_not_exact_full_derivative_length': True,
            'every_complete_root_graph_and_publisher_original_full_SHA_checked': False,
        })
    return complete


def summary_progress_metrics(
    sources: Mapping[str, tuple[str, str, int]],
    processed: set[str],
) -> dict:
    """Both document and content-volume progress, never conflating the two."""
    total = len(sources)
    done_paths = processed & sources.keys()
    done = len(done_paths)
    total_chars = sum(max(0, int(row[2])) for row in sources.values())
    done_chars = sum(max(0, int(sources[p][2])) for p in done_paths)
    return {
        "complete_originals": done,
        "total_eligible_originals": total,
        "remaining_originals": max(0, total-done),
        "percentage": round(100.0*done/max(1,total), 6),
        "eligible_text_characters": total_chars,
        "indexed_text_characters": done_chars,
        "text_percentage": round(100.0*done_chars/max(1,total_chars), 6),
        "content_progress_basis": "source_map.extracted_text_characters_excluding_provenance_header",
    }



def current_source_backlog_by_folder(
    sources: Mapping[str, tuple[str, str, int]],
    completed: set[str],
    *,
    max_folders: int = 12,
    max_pending_paths: int = 10,
) -> dict:
    """Current original text/body backlog by original top-level folder.

    This is SHA-REVISION metadata coverage, not an original-source full
    graph audit, a plan to change priorities, or a claim of answer accuracy.
    Unindexed originals remain accessible by ordinary file and grep search.
    """
    if (type(max_folders) is not int or not 1 <= max_folders <= 30
            or type(max_pending_paths) is not int
            or not 1 <= max_pending_paths <= 25
            or not isinstance(sources, Mapping) or len(sources)>25000
            or not isinstance(completed,set)):
        raise ValueError('invalid bounded original source backlog request')
    groups = {}
    missing = []
    for path, version in sources.items():
        if (not isinstance(path,str) or not 1<=len(path)<=1600
                or path.startswith('/') or chr(92) in path
                or any(z in ('','.','..') for z in path.split('/'))
                or not isinstance(version,(tuple,list)) or len(version)!=3
                or type(version[2]) is not int or version[2]<=0):
            raise ValueError('invalid source path or original character count')
        folder=path.split('/',1)[0]
        group=groups.setdefault(folder,{
            'folder':folder,'eligible_originals':0,'complete_originals':0,
            'eligible_extracted_body_characters':0,
            'complete_extracted_body_characters':0,
        })
        group['eligible_originals']+=1
        group['eligible_extracted_body_characters']+=version[2]
        if path in completed:
            group['complete_originals']+=1
            group['complete_extracted_body_characters']+=version[2]
        else:
            missing.append((version[2],path))
    ordered=[]
    for group in groups.values():
        group['pending_originals']=group['eligible_originals']-group['complete_originals']
        group['pending_extracted_body_characters']=(
            group['eligible_extracted_body_characters']
            -group['complete_extracted_body_characters'])
        group['complete_originals_percentage']=round(
            100*group['complete_originals']/max(1,group['eligible_originals']),4)
        group['complete_extracted_body_percentage']=round(
            100*group['complete_extracted_body_characters']
            /max(1,group['eligible_extracted_body_characters']),4)
        ordered.append(group)
    ordered.sort(key=lambda row:(-row['pending_extracted_body_characters'],row['folder']))
    missing.sort(key=lambda row:(-row[0],row[1]))
    return {
        'eligible_folders':len(groups),
        'folders_by_pending_extracted_body_characters':ordered[:max_folders],
        'folders_truncated':len(groups)>max_folders,
        'largest_pending_originals_by_extracted_body_characters':[
            {'original_path':path,'source_body_characters':characters}
            for characters,path in missing[:max_pending_paths]],
        'pending_originals_total':len(missing),
        'not_a_publisher_original_full_byte_or_native_recursive_tree_SHA_audit':True,
        'not_a_worker_schedule_or_source_priority_change':True,
        'source_character_basis':'source-map extracted body only, provenance header excluded',
    }
