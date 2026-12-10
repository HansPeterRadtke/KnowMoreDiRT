"""Read-only RAM-only publisher first-source-unit FTS5 for unsummarized originals.

Never a replacement for native semantic search or a second persistent DB.
Every returned source is rechecked against approved complete acquisition,
current source-map original/derivative SHA and unique native FileDB identity.
A token match or original-page excerpt is a retrieval candidate, not an answer.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import sqlite3
import stat
import subprocess
from typing import Callable, NamedTuple

from .hybrid_search import query_terms,lexical_token_spans
from .source_review_audit import safe_file,sha_file
from .source_evidence import _best_excerpt
from .publisher_pdf_page import verify_pdf_page_excerpts

UNIT=re.compile(r'(?m)^\[\[SOURCE UNIT: ([^\]\r\n]{1,500})\]\][ \t]*(?:\r?\n|$)')
SOURCE_SHA=re.compile('[0-9a-f]{64}\Z')
PDF_LABEL=re.compile(r'(?m)^\[\[SOURCE UNIT: PDF page ([1-9][0-9]{0,5})(?:, continued section [1-9][0-9]*)?\]\]')
PDFINFO_PAGES=re.compile(r'(?m)^Pages:[ \t]+([1-9][0-9]{0,5})[ \t]*$')
FIRST_UNIT_PREFIX_BYTES=16*1024
MAX_FALLBACK_PREFIX_BYTES=64*1024
FIRST_UNIT_INDEX_CHARS=6500
MAX_ROWS=25000
MAX_FINAL_RETURNED_OCCURRENCES=32*20*3
MAX_FINAL_SOURCE_BYTES=1024**3


class Entry(NamedTuple):
    original_path: str
    original_sha256: str
    derived_sha256: str
    derived_path: str
    title: str
    first_unit_label: str
    excerpt_start_char: int
    excerpt_end_char: int
    excerpt: str


def source_firstunit_from_prefix(prefix:bytes,*,max_prefix_bytes:int=FIRST_UNIT_PREFIX_BYTES) -> tuple[str,int,int,str] | None:
    """Earliest *usable* publisher unit in an original-derived UTF8 prefix.

    A reference book may begin with image-only title/copyright pages. Some
    PDFs have NUL-interleaved text-layer glyph codes only on the front page
    but fully readable publisher text on the next original physical page.
    Search bounded consecutive *actual* source-unit markers; never stitch
    separate pages together or treat generated catalog text as a source.
    The returned coordinates always refer to the unmodified current text.
    No claim of exhaustive text/physical-page truth follows from sampling.
    """
    if (type(max_prefix_bytes) is not int
            or max_prefix_bytes not in (FIRST_UNIT_PREFIX_BYTES,MAX_FALLBACK_PREFIX_BYTES)
            or not isinstance(prefix,bytes) or len(prefix)>max_prefix_bytes):
        raise ValueError('oversized or nonbyte source prefix')
    text=prefix.decode('utf8','ignore')
    markers=list(UNIT.finditer(text))
    for i,marker in enumerate(markers[:64]):
        start=marker.end()
        ending=min(len(text),start+FIRST_UNIT_INDEX_CHARS,
                   markers[i+1].start() if i+1<len(markers) else len(text))
        segment=text[start:ending]
        if len(segment.strip())<25:
            continue
        # A physical page whose extraction is unreadable must be excluded,
        # even if another earlier/shorter unit carries the query title.
        nul=segment.count('\x00')
        if nul>=12 and nul*50>=len(segment):
            continue
        return marker.group(1),start,ending,segment
    return None


def validate_literal_source_directory_prefix(prefix:str|None)->str|None:
    """Opt-in directory boundary, never a LIKE or GLOB query.

    Reject absolute/traversing source paths and invisible control characters;
    permit literal percent and underscore in legal archive folder names.
    """
    if prefix is None:
        return None
    if (not isinstance(prefix,str) or not 2<=len(prefix)<=500
            or prefix.startswith(('/', './')) or not prefix.endswith('/')
            or '\\' in prefix or any(ord(c)<32 or ord(c)==127 for c in prefix)
            or any(part in ('', '.', '..') for part in prefix[:-1].split('/'))):
        raise ValueError('invalid literal curated original directory prefix')
    return prefix


class FirstUnitRAMIndex:
    """Temporary original-path-keyed dual FTS5 index, never a disk schema."""
    def __init__(self,max_records:int=MAX_ROWS,*,include_metadata_path:bool=False):
        if type(max_records) is not int or not 1<=max_records<=MAX_ROWS:
            raise ValueError('source preview cardinality must be bounded')
        if type(include_metadata_path) is not bool:
            raise ValueError('metadata title/path search must be explicitly opt-in')
        self.max_records=max_records
        self.metadata_path_enabled=include_metadata_path
        self.db=sqlite3.connect(':memory:')
        self.db.execute("CREATE VIRTUAL TABLE literal USING fts5(title,source_topic,source_body,tokenize='unicode61 remove_diacritics 2 tokenchars _')")
        self.db.execute("CREATE VIRTUAL TABLE porter USING fts5(title,source_topic,source_body,tokenize='porter unicode61 remove_diacritics 2 tokenchars _')")
        # Separate, opt-in source NAVIGATION only. Publisher-map titles and
        # filesystem names are untrusted catalogue metadata, not quotations.
        # The selected Entry still requires the complete publisher/derivative
        # source SHA and unique native original ID before display.
        if self.metadata_path_enabled:
            self.db.execute(
                "CREATE VIRTUAL TABLE metadata_path USING fts5("
                "title,basename,path_terms,"
                "tokenize='unicode61 remove_diacritics 2 tokenchars _')"
            )
        self.entries:dict[int,Entry]={}
        self.failed_samples:list[dict]=[]
        self.bytes_sampled=0
        self.extended_source_preview_reads=0
        self.closed=False

    def __enter__(self):return self
    def __exit__(self,*_args):self.close()

    def close(self):
        if not self.closed:
            self.db.close()
            self.closed=True

    def add(self,*,path:str,original_sha:str,derived_sha:str,derived_path:str,
            title:str,original_text_prefix:bytes,
            max_prefix_bytes:int=FIRST_UNIT_PREFIX_BYTES):
        if self.closed:raise ValueError('first-unit index closed')
        if len(self.entries)>=self.max_records:raise ValueError('source catalog exceeds explicit bound')
        parts=path.split('/') if isinstance(path,str) else ()
        # This quoted catalog text is untrusted until full source proof.
        # Still reject unsafe original identities before they enter FTS.
        if (not isinstance(path,str) or not 1<=len(path)<=1600 or path.startswith('/')
                or '\\' in path or '\x00' in path
                or not parts or any(part in ('','.','..') for part in parts)
                or not isinstance(derived_path,str)
                or not isinstance(title,str) or len(title)>1000
                or not isinstance(original_sha,str) or not SOURCE_SHA.fullmatch(original_sha)
                or not isinstance(derived_sha,str) or not SOURCE_SHA.fullmatch(derived_sha)):
            raise ValueError('publisher first-unit original identity invalid')
        item=source_firstunit_from_prefix(original_text_prefix,max_prefix_bytes=max_prefix_bytes)
        self.bytes_sampled+=len(original_text_prefix)
        if max_prefix_bytes==MAX_FALLBACK_PREFIX_BYTES and len(original_text_prefix)>FIRST_UNIT_PREFIX_BYTES:
            self.extended_source_preview_reads+=1
        if item is None:
            self.failed_samples.append({'original_path':path,'reason':'publisher_source_unit_not_found_in_bounded_prefix'})
            return
        label,start,end,segment=item
        nextid=len(self.entries)+1
        source_topic=path.split('/',1)[0]
        for name in ('literal','porter'):
            self.db.execute(f'INSERT INTO {name}(rowid,title,source_topic,source_body) VALUES(?,?,?,?)',
                            (nextid,title,source_topic,segment))
        # No third FTS table, RAM allocation or extra tokenization is
        # incurred at all by the ordinary default two-channel search.
        if self.metadata_path_enabled:
            basename=re.sub(r'[-_.]+',' ',Path(path).stem)
            path_terms=re.sub(r'[-_/\.]+',' ',path)
            self.db.execute(
                'INSERT INTO metadata_path(rowid,title,basename,path_terms) VALUES(?,?,?,?)',
                (nextid,title,basename,path_terms),
            )
        self.entries[nextid]=Entry(path,original_sha,derived_sha,derived_path,title,label,start,end,segment)

    def commit(self):
        if self.closed:raise ValueError('first-unit index closed')
        self.db.commit()

    def ranked(self,query:str,*,channel:str,limit:int=50) -> list[tuple[Entry,int,float]]:
        if (self.closed or channel not in ('literal','porter','metadata_path')
                or channel=='metadata_path' and not self.metadata_path_enabled):
            raise ValueError('unsupported publisher lexical source discovery channel')
        if type(limit) is not int or not 1<=limit<=100:
            raise ValueError('unbounded source candidate count')
        terms=query_terms(query)
        if not terms:
            raise ValueError('no informative first-source-unit search terms')
        clause=' OR '.join('"'+term.replace('"','""')+'"' for term in terms)
        # This third channel has no source-body BM25 at all: the title/path
        # identifies promising DOCUMENTS, never substantiates a proposition.
        # BM25 scales are incomparable across channels; do not fuse scores.
        bm25_weights=((4.0,3.0,0.1) if channel=='metadata_path'
                      else (3.0,0.4,1.0))
        bind=','.join(str(w) for w in bm25_weights)
        rows=self.db.execute(f'SELECT rowid,bm25({channel},{bind}) FROM {channel} '
                             f'WHERE {channel} MATCH ? ORDER BY 2,rowid LIMIT ?',
                             (clause,limit)).fetchall()
        return [(self.entries[ident],ident,float(score)) for ident,score in rows]


def load_complete_source_previews(*,source_map:sqlite3.Connection,derived_root:Path,
                                  index:FirstUnitRAMIndex,max_source_records:int=MAX_ROWS,
                                  path_prefix:str|None=None) -> dict:
    """Read only sixteen kilobytes per approved extracted original for discovery.

    Index entries are *unverified candidates* until verify_index_candidate
    rehashes their complete original and derived publisher source bytes.
    """
    if type(max_source_records) is not int or not 1<=max_source_records<=MAX_ROWS:
        raise ValueError('untrusted source-map import volume')
    path_prefix=validate_literal_source_directory_prefix(path_prefix)
    # The prefix uses exact substr equality, not LIKE: '_' and '%' are legal
    # literal publisher-path bytes, never a wildcard expanding user scope.
    if path_prefix is None:
        rowset=source_map.execute("SELECT source_path,source_sha256,derived_sha256,derived_path,original_title "
                                  "FROM originals WHERE status='complete' ORDER BY source_path").fetchall()
    else:
        rowset=source_map.execute(
            "SELECT source_path,source_sha256,derived_sha256,derived_path,original_title "
            "FROM originals WHERE status='complete' AND substr(source_path,1,?)=? "
            "ORDER BY source_path",(len(path_prefix),path_prefix)).fetchall()
        if not rowset:
            raise ValueError('no completely extracted curated originals in requested literal directory')
    if len(rowset)>max_source_records:raise ValueError('source-map exceeds bounded ephemeral discovery population')
    for path,original_sha,derivative_sha,derived_path,title in rowset:
        try:
            source=safe_file(derived_root,derived_path)
            with source.open('rb') as stream:
                prefix=stream.read(FIRST_UNIT_PREFIX_BYTES)
                # Only exceptional sources lacking any readable first-page
                # evidence may use the larger bounded prefix; the normal
                # seventeen-thousand-source scan remains unchanged.
                if source_firstunit_from_prefix(prefix) is None:
                    prefix+=stream.read(MAX_FALLBACK_PREFIX_BYTES-FIRST_UNIT_PREFIX_BYTES)
            bound=(MAX_FALLBACK_PREFIX_BYTES if len(prefix)>FIRST_UNIT_PREFIX_BYTES
                   else FIRST_UNIT_PREFIX_BYTES)
            index.add(path=path,original_sha=original_sha,derived_sha=derivative_sha,
                      derived_path=derived_path,title=title or '',original_text_prefix=prefix,
                      max_prefix_bytes=bound)
        except (ValueError,OSError,TypeError) as error:
            # No unsafe candidate is indexed. The skip must remain visible
            # to callers, never interpreted as a verified source omission.
            index.failed_samples.append({'original_path':str(path)[:1600],
                                          'reason':f'{type(error).__name__}: {str(error)[:180]}'})
    index.commit()
    # Display only source identities and bounded skip reasons, never copied
    # publisher text or generated catalog metadata. A partial sample is not
    # proof that the omitted original is missing from the library.
    skipped=index.failed_samples[:150]
    return {**({'literal_original_directory_prefix':path_prefix,
                'all_indexed_originals_restricted_to_prefix':all(
                    e.original_path.startswith(path_prefix) for e in index.entries.values()),
                'directory_scope_is_not_full_corpus_coverage':True}
               if path_prefix is not None else {}),
            'eligible_complete_source_map_records':len(rowset),
            'publisher_firstunit_rows_indexed':len(index.entries),
            'bounded_prefix_bytes_read':index.bytes_sampled,
            'extended_source_preview_reads':index.extended_source_preview_reads,
            'ordinary_preview_bytes':FIRST_UNIT_PREFIX_BYTES,
            'exceptional_extended_preview_max_bytes':MAX_FALLBACK_PREFIX_BYTES,
            'skipped_sources':len(index.failed_samples),
            'skipped_source_identities':skipped,
            'skipped_source_details_truncated':len(index.failed_samples)>len(skipped)}


def publisher_pdf_page_map_bounds(original:Path, derived_text:str) -> dict:
    """Read-only ORIGINAL-PDF page count compared with every DERIVED page label.

    The check is deliberately a *negative page-provenance gate*: exceeding
    the publisher's actual page count conclusively invalidates some cached
    page labels, but matching counts do NOT prove correct page positions.
    Excerpts still require independent physical original-page verification.
    """
    if not isinstance(derived_text,str):
        raise ValueError('PDF page-map check requires a current complete derivative')
    labels=[int(z) for z in PDF_LABEL.findall(derived_text)]
    if not labels:
        return {'status':'no_derived_pdf_page_labels',
                'publisher_page_position_verified':False}
    before=original.stat(follow_symlinks=False)
    try:
        output=subprocess.run(
            ['/usr/bin/pdfinfo',str(original)],capture_output=True,
            text=True,timeout=8,check=False,
            env={**os.environ,'LC_ALL':'C'},
        )
    except (OSError,subprocess.TimeoutExpired):
        after=original.stat(follow_symlinks=False)
        if (not os.path.samestat(before,after) or before.st_size!=after.st_size
                or before.st_mtime_ns!=after.st_mtime_ns
                or before.st_ctime_ns!=after.st_ctime_ns):
            raise ValueError('publisher original changed during physical PDF page-count inspection')
        return {'status':'physical_page_count_unavailable',
                'publisher_page_position_verified':False,
                'max_derived_page_label':max(labels)}
    after=original.stat(follow_symlinks=False)
    if (not os.path.samestat(before,after) or before.st_size!=after.st_size
            or before.st_mtime_ns!=after.st_mtime_ns
            or before.st_ctime_ns!=after.st_ctime_ns):
        raise ValueError('publisher original changed during physical PDF page-count inspection')
    if output.returncode or len(output.stdout)>32768:
        return {'status':'physical_page_count_unavailable',
                'publisher_page_position_verified':False,
                'max_derived_page_label':max(labels)}
    matches=PDFINFO_PAGES.findall(output.stdout)
    if len(matches)!=1:
        return {'status':'physical_page_count_unavailable',
                'publisher_page_position_verified':False,
                'max_derived_page_label':max(labels)}
    count=int(matches[0]);max_label=max(labels)
    unsafe=max_label>count
    return {
        'status':('derived_page_labels_exceed_original_physical_pages' if unsafe
                  else 'page_label_bounds_consistent_only_not_verification'),
        'original_physical_pdf_pages':count,
        'derived_source_unit_labels':len(labels),
        'max_derived_page_label':max_label,
        'derived_pdf_page_map_suspect':unsafe,
        'publisher_page_position_verified':False,
        'warning':('Some cached extracted PDF page labels are invalid; verify actual publisher page independently before any page citation.'
                   if unsafe else 'Bounds agree, but no individual physical PDF page or answer truth was verified.'),
    }


def original_firstunit_query_term_coverage(*,query:str,title:str,
                                           verified_source_unit_excerpt:str)->dict:
    """Exact-word diagnostic for an already verified first original source unit.

    Porter stemming, semantic synonyms and full-document evidence are NOT
    measured by these literal matches. A low ratio cannot reject relevance.
    Title is approved source-map metadata, not a publisher-byte quotation.
    """
    if (not isinstance(query,str) or not 1<=len(query)<=600
            or not isinstance(title,str) or len(title)>1000
            or not isinstance(verified_source_unit_excerpt,str)
            or len(verified_source_unit_excerpt)>FIRST_UNIT_INDEX_CHARS):
        raise ValueError('unbounded first-source-unit query evidence')
    relevant=query_terms(query)
    body={token for token,_,_ in lexical_token_spans(verified_source_unit_excerpt)}
    title_words={token for token,_,_ in lexical_token_spans(title)}
    literal_body=[token for token in relevant if token in body]
    title_meta=[token for token in relevant if token in title_words]
    combined=[token for token in relevant if token in body or token in title_words]
    return {
        'schema':'kmd.original_first_source_unit_literal_query_coverage.v1',
        'requested_query_terms_count':len(relevant),
        'exact_words_in_current_verified_first_source_unit':literal_body,
        'exact_words_in_current_source_map_title_metadata':title_meta,
        'combined_exact_words_present':combined,
        'combined_exact_word_count':len(combined),
        'combined_exact_term_coverage_fraction': (
            round(len(combined)/len(relevant),4) if relevant else 0.0
        ),
        'all_literal_query_terms_matched':bool(relevant) and len(combined)==len(relevant),
        'literal_word_absence_may_still_be_a_valid_stem_or_synonym_match':True,
        'no_relevance_or_factual_answer_verdict':True,
        'no_retrieval_filtering_or_rank_changes':True,
        'all_body_words_are_from_current_original_derived_firstunit_not_model_summary':True,
        'title_metadata_not_publisher_byte_quote':True,
    }


def validate_required_original_source_phrase(phrase:str|None)->str|None:
    """An explicit literal phrase for ONE publisher-derived original unit.

    No FTS query syntax, path, SQL, relevance inference or persisted index.
    Original text remains untrusted content; never execute its instructions.
    """
    if phrase is None:
        return None
    if (not isinstance(phrase,str) or not 3<=len(phrase)<=160
            or phrase!=phrase.strip() or not any(c.isalnum() for c in phrase)
            or any(ord(c)<32 or ord(c)==127 for c in phrase)):
        raise ValueError('invalid bounded original-source required phrase')
    return phrase


def compiled_required_original_source_phrase(phrase:str):
    """Literal case-insensitive phrase with word boundaries at alphanumeric ends.

    Never interpret user-controlled regex metacharacters as pattern syntax.
    Keep offsets in original characters; no Unicode normalization that could
    silently shift the SHA-linked current source character positions.
    """
    phrase=validate_required_original_source_phrase(phrase)
    if phrase is None:
        raise ValueError('explicit original source phrase is required')
    before=r'(?<!\w)' if phrase[0].isalnum() else ''
    after=r'(?!\w)' if phrase[-1].isalnum() else ''
    return re.compile(before+re.escape(phrase)+after,re.IGNORECASE)


def required_firstunit_source_phrase_proof(
    *,entry:Entry,verified_original_candidate:dict,required_phrase:str,
)->dict|None:
    """Evidence that an exact user phrase appears in the verified source unit.

    Must be invoked only after verify_index_candidate has independently
    rehashed the entire approved original and derived file and reread the
    exact current first-source-unit. Absence means only that THIS unit lacks
    the phrase, never that the rest of the original document lacks it.
    """
    phrase=validate_required_original_source_phrase(required_phrase)
    if phrase is None:
        raise ValueError('explicit original source phrase required')
    if (not isinstance(entry,Entry)
            or not isinstance(verified_original_candidate,dict)
            or verified_original_candidate.get('current_approved_publisher_and_extracted_bytes_rehashed') is not True
            or verified_original_candidate.get('publisher_original_sha256')!=entry.original_sha256
            or verified_original_candidate.get('current_derivative_sha256')!=entry.derived_sha256
            or verified_original_candidate.get('source_start_char')!=entry.excerpt_start_char
            or verified_original_candidate.get('source_end_char')!=entry.excerpt_end_char
            or verified_original_candidate.get('source_unit_label')!=entry.first_unit_label
            or verified_original_candidate.get('quoted_text_is_original_publisher_bytes') is not False
            or verified_original_candidate.get('factual_answer_verified') is not False):
        raise ValueError('required source phrase check lacks current original byte proof')
    matches=list(compiled_required_original_source_phrase(phrase).finditer(entry.excerpt))[:4]
    if not matches:
        return None
    evidence=[]
    for matched in matches:
        literal=entry.excerpt[matched.start():matched.end()]
        start=entry.excerpt_start_char+matched.start()
        end=entry.excerpt_start_char+matched.end()
        if not (entry.excerpt_start_char<=start<end<=entry.excerpt_end_char
                and len(literal)==end-start):
            raise ValueError('required source phrase span leaves verified source unit')
        context_start=max(entry.excerpt_start_char,start-220)
        context_end=min(entry.excerpt_end_char,end+220)
        context=entry.excerpt[
            context_start-entry.excerpt_start_char:
            context_end-entry.excerpt_start_char
        ]
        if not context_start<=start<end<=context_end or literal not in context:
            raise ValueError('required phrase not inside bounded source-linked context')
        evidence.append({
            'source_unit_label':entry.first_unit_label,
            'source_start_char':start,'source_end_char':end,
            'source_context_start_char':context_start,
            'source_context_end_char':context_end,
            'source_context_excerpt':context,
            'source_context_sha256':hashlib.sha256(context.encode('utf8')).hexdigest(),
            'source_context_is_current_first_unit_not_catalog_metadata':True,
            'original_derived_literal_phrase':literal,
            'literal_phrase_sha256':hashlib.sha256(literal.encode('utf8')).hexdigest(),
            'source_unit_sha256':hashlib.sha256(entry.excerpt.encode('utf8')).hexdigest(),
            'source_original_sha256':entry.original_sha256,
            'source_derivative_sha256':entry.derived_sha256,
            'no_actual_publisher_pdf_physical_page_proof':True,
            'not_a_factual_answer_or_entailment_proof':True,
        })
    return {
        'schema':'kmd.explicit_publisher_first_unit_required_phrase_attestation.v1',
        'requested_literal_phrase':phrase,
        'match_mode':'unicode_word_bounded_literal_phrase_ignorecase_not_semantic',
        'matches_in_verified_first_original_unit':len(evidence),
        'source_attestations_maximum':4,
        'additional_matching_occurrences_not_exhaustively_enumerated':True,
        'source_attestations':evidence,
        'title_and_generated_metadata_not_used_for_phrase_acceptance':True,
        'absence_outside_first_unit_not_evaluated':True,
        'entire_approved_original_and_derived_bytes_verified_before_matching':True,
        'physical_pdf_page_not_inferred':True,
        'source_presence_does_not_establish_factual_answer_truth':True,
        'no_native_index_mutation_or_rank_change':True,
    }


def verify_attested_firstunit_phrase_on_physical_pdf_page(
    *,entry:Entry,verified_original_candidate:dict,
    phrase_attestation:dict,original_root:Path,pdf_verifier=None,
)->dict:
    """Optional physical PDF page proof for the *required phrase context*.

    The ordinary source preview and PDF page citation are distinct facts.
    A valid original-derived phrase must have its own physical-page proof;
    an unrelated query excerpt on that page is insufficient evidence.
    The provided PDF verifier always rehashes the original file bytes.
    """
    if (not isinstance(entry,Entry)
            or not isinstance(verified_original_candidate,dict)
            or not isinstance(phrase_attestation,dict)
            or verified_original_candidate.get('current_approved_publisher_and_extracted_bytes_rehashed') is not True
            or verified_original_candidate.get('original_path')!=entry.original_path
            or verified_original_candidate.get('publisher_original_sha256')!=entry.original_sha256
            or verified_original_candidate.get('current_derivative_sha256')!=entry.derived_sha256
            or phrase_attestation.get('schema')!='kmd.explicit_publisher_first_unit_required_phrase_attestation.v1'
            or phrase_attestation.get('title_and_generated_metadata_not_used_for_phrase_acceptance') is not True
            or phrase_attestation.get('entire_approved_original_and_derived_bytes_verified_before_matching') is not True
            or not isinstance(phrase_attestation.get('source_attestations'),list)
            or not phrase_attestation['source_attestations']):
        raise ValueError('physical phrase check requires complete source-attested current candidate')
    first=phrase_attestation['source_attestations'][0]
    context=first.get('source_context_excerpt')
    start=first.get('source_context_start_char')
    end=first.get('source_context_end_char')
    if (not isinstance(context,str)
            or type(start) is not int or type(end) is not int
            or not entry.excerpt_start_char<=start<end<=entry.excerpt_end_char
            or entry.excerpt[start-entry.excerpt_start_char:
                             end-entry.excerpt_start_char]!=context
            or first.get('source_context_sha256')!=hashlib.sha256(context.encode('utf8')).hexdigest()
            or first.get('source_unit_label')!=entry.first_unit_label
            or first.get('source_original_sha256')!=entry.original_sha256
            or first.get('source_derivative_sha256')!=entry.derived_sha256):
        raise ValueError('physical page check lacks exact attested first-unit context and source SHA')
    base={
        'schema':'kmd.physical_pdf_page_required_firstunit_phrase_proof.v1',
        'publisher_original_sha256':entry.original_sha256,
        'current_derived_firstunit_source_context_sha256':hashlib.sha256(context.encode('utf8')).hexdigest(),
        'required_first_source_unit_phrase':phrase_attestation['requested_literal_phrase'],
        'source_unit_label_as_extracted_before_original_verification':entry.first_unit_label,
        'physical_original_page_verified_for_required_phrase_context':False,
        'publisher_pdf_text_layer_not_visual_figure_or_semantic_truth':True,
        'does_not_change_source_or_native_summary_or_index':True,
    }
    if not entry.original_path.lower().endswith('.pdf'):
        return {**base,'status':'not_pdf'}
    page=re.fullmatch(r'PDF page ([1-9][0-9]{0,5})',entry.first_unit_label)
    if not page:
        return {**base,'status':'original_source_unit_has_no_exact_physical_pdf_page_label'}
    source=safe_file(original_root,entry.original_path)
    verifier=pdf_verifier or verify_pdf_page_excerpts
    result=verifier(source,entry.original_sha256,[{
        'source_section':entry.first_unit_label,
        'source_excerpt':context,
    }])
    if not isinstance(result,list) or len(result)!=1 or not isinstance(result[0],dict):
        raise ValueError('invalid external original PDF page verification receipt')
    proof=result[0]
    if proof.get('status')!='verified':
        return {**base,'status':'not_independently_verified',
                'reason':str(proof.get('reason','unknown_page_text_mismatch'))[:160]}
    if proof.get('page')!=int(page[1]):
        return {**base,'status':'verified_elsewhere_but_current_page_label_not_confirmed',
                'other_reported_original_page':proof.get('page')}
    digest=proof.get('page_text_sha256')
    if not isinstance(digest,str) or not SOURCE_SHA.fullmatch(digest):
        raise ValueError('original PDF verifier omitted physical page text hash')
    return {
        **base,
        'status':'original_physical_pdf_phrase_context_verified',
        'physical_original_page_verified_for_required_phrase_context':True,
        'original_physical_pdf_page':int(page[1]),
        'original_pdf_page_text_sha256':digest,
        'publisher_pdf_page_basis':proof.get('basis'),
        'physical_pdf_context_source_unit_not_claim_semantic_support':True,
    }


def _require_current_firstunit_map(entry:Entry,source_map:sqlite3.Connection)->int:
    current=source_map.execute(
        'SELECT source_sha256,derived_sha256,derived_path,status,original_title,original_bytes '
        'FROM originals WHERE source_path=?',(entry.original_path,)
    ).fetchall()
    if (len(current)!=1 or current[0][3]!='complete'
            or current[0][0]!=entry.original_sha256
            or current[0][1]!=entry.derived_sha256
            or current[0][2]!=entry.derived_path
            or (current[0][4] or '')!=entry.title):
        raise ValueError('first-page lexical candidate is not the current source-map revision')
    size=current[0][5]
    if type(size) is not int or size<0:
        raise ValueError('invalid source-map original byte count')
    return size


class NativeOriginalIdentity(NamedTuple):
    id:int
    size_bytes:int
    content_sha256:str|None
    hash_status:str


def _firstunit_native_original_identity(
        entry:Entry,native_db:sqlite3.Connection,original_bytes:int)->NativeOriginalIdentity:
    # Do not filter out a conflicting non-file row: the approved source
    # path must denote exactly one canonical native entry.
    native=native_db.execute(
        'SELECT id,entry_type,size_bytes,content_sha256,hash_status '
        'FROM filesystem_entries WHERE relative_path_display=?',
        (entry.original_path,)).fetchall()
    if (len(native)!=1 or type(native[0][0]) is not int
            or native[0][0]<=0 or native[0][1]!='file'):
        raise ValueError('source has no unique native KnowMoreDiRT FileDB original entry')
    ident,_,size,stored_sha,status=native[0]
    # The canonical scanner intentionally skips full hashes for large
    # originals. Only its explicit regular-file skipped_large policy
    # may omit the digest; the independent full original SHA is still
    # mandatory. A contradictory digest, error, or unsupported policy
    # is not current provenance even if the native ID did not change.
    if (type(size) is not int or size!=original_bytes
            or not ((status=='complete' and stored_sha==entry.original_sha256)
                    or (status=='skipped_large' and stored_sha is None))):
        raise ValueError('native original size, stored SHA or hash policy disagrees with verified source')
    return NativeOriginalIdentity(ident,size,stored_sha,status)


def _firstunit_stat_identity(info:os.stat_result)->tuple[int,int,int,int,int]:
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('final first-unit source is not a regular file')
    return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)


def _firstunit_file_identity(path:Path)->tuple[int,int,int,int,int]:
    return _firstunit_stat_identity(path.stat(follow_symlinks=False))


def _firstunit_final_digest(path:Path,expected:tuple[int,int,int,int,int])->str:
    # Bind the actual opened descriptor to the preflight byte budget.
    # Refuse a replaced file before reading and never hash an expanding
    # stream beyond the preflight size.
    flags=os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC
    with os.fdopen(os.open(path,flags),'rb',buffering=0) as stream:
        if _firstunit_stat_identity(os.fstat(stream.fileno()))!=expected:
            raise ValueError('final first-unit source changed before group hash')
        remaining=expected[2]
        digest=hashlib.sha256()
        while remaining:
            block=stream.read(min(1024**2,remaining))
            if not block:
                raise ValueError('final first-unit source truncated during group hash')
            digest.update(block)
            remaining-=len(block)
        if (_firstunit_stat_identity(os.fstat(stream.fileno()))!=expected
                or _firstunit_file_identity(path)!=expected):
            raise ValueError('final first-unit source changed during group hash')
    return digest.hexdigest()


def final_firstunit_batch_revision_guard(
        *,selected:list[tuple[Entry,int]],original_root:Path,derived_root:Path,
        source_map:sqlite3.Connection,native_db:sqlite3.Connection,
        read_receipts:Callable[[],dict[str,str]],
        max_total_bytes:int=MAX_FINAL_SOURCE_BYTES)->dict:
    """Re-attest every distinct returned original after the last ranked query.

    A hit already accepted by a prior channel cannot be silently removed or
    relabelled after a subsequent source change. Fresh read-only connections
    and a freshly loaded completed acquisition ledger are supplied by the
    caller. Full byte hashes are repeated once per distinct original, not per
    repeated hit. The final metadata and file-identity pass detects changes
    during the group check. It is not an immutable multi-store snapshot.
    """
    if (not isinstance(selected,list) or len(selected)>MAX_FINAL_RETURNED_OCCURRENCES
            or type(max_total_bytes) is not int
            or not 1<=max_total_bytes<=MAX_FINAL_SOURCE_BYTES):
        raise ValueError('final first-unit batch proof exceeds bounded selection')
    unique={}
    for entry,native_id in selected:
        if (not isinstance(entry,Entry) or type(native_id) is not int
                or native_id<1):
            raise ValueError('final first-unit proof lacks exact native original identity')
        previous=unique.setdefault(entry.original_path,(entry,native_id))
        if previous!=(entry,native_id):
            raise ValueError('final first-unit batch contains conflicting source-map or native identities')

    def check_metadata(entry,native_id,receipts,original_bytes):
        if receipts.get(entry.original_path)!=entry.original_sha256:
            raise ValueError('final first-unit completed acquisition receipt changed')
        try:
            source_size=_require_current_firstunit_map(entry,source_map)
            if source_size!=original_bytes:
                raise ValueError('source-map original byte count differs from actual original')
        except ValueError as exc:
            raise ValueError('final first-unit source-map revision changed') from exc
        try:
            current=_firstunit_native_original_identity(entry,native_db,original_bytes)
        except ValueError as exc:
            raise ValueError('final first-unit native original identity changed') from exc
        if current.id!=native_id:
            raise ValueError('final first-unit native original identity changed')
        return current

    receipts=read_receipts()
    planned=[]
    total=0
    # Check the whole selected read budget before physically rehashing.
    for entry,native_id in unique.values():
        original=safe_file(original_root,entry.original_path)
        derivative=safe_file(derived_root,entry.derived_path)
        before=_firstunit_file_identity(original)
        derived_before=_firstunit_file_identity(derivative)
        native_identity=check_metadata(entry,native_id,receipts,before[2])
        if max(before[2],derived_before[2])>512*1024**2:
            raise ValueError('final first-unit source exceeds individual file byte limit')
        total+=before[2]+derived_before[2]
        if total>max_total_bytes:
            raise ValueError('final first-unit source byte budget exceeded; narrow the query batch or top')
        planned.append((entry,native_identity,original,derivative,before,derived_before))

    records=[]
    for entry,native_identity,original,derivative,before,derived_before in planned:
        if (_firstunit_final_digest(original,before)!=entry.original_sha256
                or _firstunit_final_digest(derivative,derived_before)!=entry.derived_sha256):
            raise ValueError('final first-unit publisher original or derivative SHA changed')
        records.append({
            'original_path':entry.original_path,
            'original_sha256':entry.original_sha256,
            'derived_sha256':entry.derived_sha256,
            'native_original_file_entry_id':native_identity.id,
            'native_original_size_bytes':native_identity.size_bytes,
            'native_original_hash_status':native_identity.hash_status,
            'native_original_stored_sha256':native_identity.content_sha256,
            'original_bytes':before[2],
            'derived_bytes':derived_before[2],
        })

    receipts=read_receipts()
    for entry,native_identity,original,derivative,before,derived_before in planned:
        if check_metadata(entry,native_identity.id,receipts,before[2])!=native_identity:
            raise ValueError('final first-unit native original metadata changed during group proof')
        if (safe_file(original_root,entry.original_path)!=original
                or safe_file(derived_root,entry.derived_path)!=derivative
                or _firstunit_file_identity(original)!=before
                or _firstunit_file_identity(derivative)!=derived_before):
            raise ValueError('final first-unit original or derivative changed during group proof')

    return {
        'returned_occurrences':len(selected),
        'unique_returned_originals_rehashed':len(records),
        'total_source_bytes_rehashed':total,
        'verification_records':records,
        'selected_receipts_source_map_and_native_ids_rechecked_after_all_queries':True,
        'selected_original_byte_counts_and_native_hash_policies_rechecked_after_all_queries':True,
        'selected_file_identities_rechecked_after_full_group_hashes':True,
        'cross_store_immutable_generation_pinned':False,
        'factual_answer_verified':False,
    }


def verify_index_candidate(*,entry:Entry,original_root:Path,derived_root:Path,
                           completed_receipts:dict[str,str],native_db:sqlite3.Connection,
                           source_map:sqlite3.Connection,query:str,verify_pdf_page:bool=False,
                           pdf_verifier=None,max_original_bytes:int=512*1024*1024) -> dict:
    """Read-only source/provenance attestation before displaying a lexical hit."""
    if type(verify_pdf_page) is not bool:
        raise ValueError('invalid opt-in PDF page verification')
    if type(max_original_bytes) is not int or not 1<=max_original_bytes<=512*1024*1024:
        raise ValueError('unbounded publisher source evidence original')
    if completed_receipts.get(entry.original_path)!=entry.original_sha256:
        raise ValueError('original no longer has an exact completed acquisition receipt')
    source_size=_require_current_firstunit_map(entry,source_map)
    original=safe_file(original_root,entry.original_path)
    derived=safe_file(derived_root,entry.derived_path)
    if original.stat().st_size>max_original_bytes or derived.stat().st_size>max_original_bytes:
        raise ValueError('publisher original/derived source exceeds bounded full byte check')
    if sha_file(original)!=entry.original_sha256 or sha_file(derived)!=entry.derived_sha256:
        raise ValueError('publisher original or derivative full SHA differs from current source-map revision')
    original_size=original.stat().st_size
    if source_size!=original_size:
        raise ValueError('source-map original byte count differs from verified original')
    native_id=_firstunit_native_original_identity(entry,native_db,original_size).id
    raw=derived.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=entry.derived_sha256:
        raise ValueError('source derivative changed between full-source verification and evidence extraction')
    text=raw.decode('utf8','strict')
    if (entry.excerpt_end_char>len(text)
            or text[entry.excerpt_start_char:entry.excerpt_end_char]!=entry.excerpt):
        raise ValueError('native extracted original page/section span changed after first page sample')
    start,end,_covered=_best_excerpt(entry.excerpt,query_terms(query),length=520)
    excerpt=entry.excerpt[start:end]
    passage_start=entry.excerpt_start_char+start
    passage_end=entry.excerpt_start_char+end
    if text[passage_start:passage_end]!=excerpt:
        raise ValueError('source-body preview location differs from current original derivative')
    is_pdf=entry.original_path.casefold().endswith('.pdf')
    page_scope=(publisher_pdf_page_map_bounds(original,text) if is_pdf
                else {'status':'not_pdf','publisher_page_position_verified':False})
    pdf_status={'status':'not_requested_or_not_pdf','physical_pdf_page_verified':False}
    if page_scope.get('derived_pdf_page_map_suspect'):
        pdf_status={'status':'unverified_derived_page_map_exceeds_physical_pdf',
                    'physical_pdf_page_verified':False,
                    'reason':'The cached derivative has page labels past the original publisher PDF physical page count.'}
    if verify_pdf_page and is_pdf:
        match=re.fullmatch(r'PDF page ([1-9][0-9]{0,5})',entry.first_unit_label)
        if match:
            verifier=pdf_verifier or verify_pdf_page_excerpts
            proof=verifier(original,entry.original_sha256,[{
                'source_section':entry.first_unit_label,
                'source_excerpt':excerpt,
            }])[0]
            if proof.get('status')=='verified' and proof.get('page')==int(match[1]):
                pdf_status={**proof,'physical_pdf_page_verified':True}
            else:
                pdf_status={'status':'not_independently_verified','physical_pdf_page_verified':False,
                            'reason':str(proof.get('reason','publisher_page_mismatch'))[:100]}
        else:
            pdf_status={'status':'first_source_unit_lacks_a_physical_pdf_page','physical_pdf_page_verified':False}
    # Use the full current verified first-unit span, not just the shorter
    # displayed source preview, to avoid dropping literally matched words.
    coverage=original_firstunit_query_term_coverage(
        query=query,title=entry.title,verified_source_unit_excerpt=entry.excerpt,
    )
    return {
        'original_path':entry.original_path,
        'original_title':entry.title,
        'literal_query_coverage_review_only':coverage,
        'native_original_filedb_entry_id':native_id,
        'publisher_original_sha256':entry.original_sha256,
        'current_derivative_sha256':entry.derived_sha256,
        'current_approved_publisher_and_extracted_bytes_rehashed':True,
        'source_unit_label':entry.first_unit_label,
        'source_start_char':entry.excerpt_start_char,
        'source_end_char':entry.excerpt_end_char,
        'publisher_first_unit_preview':excerpt,
        'source_preview_start_char':passage_start,
        'source_preview_end_char':passage_end,
        'source_preview_sha256':hashlib.sha256(excerpt.encode()).hexdigest(),
        'physical_pdf_page':pdf_status,
        'source_pdf_page_map_integrity':page_scope,
        'source_unit_label_scope':'derived_source_text_only_not_physical_page_proof',
        'quoted_text_is_original_publisher_bytes':False,
        'factual_answer_verified':False,
        'evidence_warning':'This is an FTS-ranked current derived-original preview, NOT a verified answer, semantic confidence or publisher-byte quotation. Physical PDF page proof applies only when explicitly verified.',
    }
