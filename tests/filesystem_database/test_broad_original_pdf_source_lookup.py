"""Opt-in original PDF body retrieval safety, fidelity and mixed-source tests."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from file_system_catalog import broad_original_pdf_source_lookup as mod

def _sha(b):
    return hashlib.sha256(b).hexdigest()

def _text(text, *, header=""):
    return ("KMD source provenance:\n" + header +
            "\n[[SOURCE UNIT: PDF page 1]]\n" + text).encode()

def _fixture(tmp_path, documents):
    originals=tmp_path/"originals"
    derived=tmp_path/"derived"
    originals.mkdir()
    derived.mkdir()
    rows=[]
    catalog=[]
    receipts=[]
    db=tmp_path/"source.sqlite3"
    c=sqlite3.connect(db)
    c.execute("CREATE TABLE originals(source_path TEXT PRIMARY KEY,source_sha256 TEXT,"
              "derived_sha256 TEXT,derived_path TEXT, original_bytes INTEGER,"
              "text_characters INTEGER,status TEXT,original_kind TEXT)")
    for rel, content in documents.items():
        raw=_text(content)
        source=b"%PDF-1.4\nsafe fixture content only\n"
        original=originals/rel
        sidecar=derived/(rel+".txt")
        original.parent.mkdir(parents=True,exist_ok=True)
        sidecar.parent.mkdir(parents=True,exist_ok=True)
        original.write_bytes(source)
        sidecar.write_bytes(raw)
        catalog.append({"path":rel,"title":"Approved original "+str(len(catalog)),
                        "rights_note":"CC BY 4.0 synthetic fixture", "kind":"pdf"})
        receipts.append({"path":rel,"status":"complete",
                         "sha256":_sha(source),"bytes_received":len(source)})
        c.execute("INSERT INTO originals VALUES(?,?,?,?,?,?,?,?)",
                  (rel,_sha(source),_sha(raw),rel+".txt",len(source),len(raw),"complete","pdf"))
    c.commit()
    c.close()
    cat=tmp_path/"catalog.json"
    ledger=tmp_path/"ledger.json"
    cat.write_text(json.dumps({"sources":catalog}))
    ledger.write_text(json.dumps({"items":receipts}))
    return {"original_root":originals,"derived_root":derived,"catalog":cat,
            "acquired_ledger":ledger,"source_map_db":db,"native_db":tmp_path/"native.sqlite3"}

def test_corpus_body_excludes_provenance_header():
    good=_text("Actual agent goal hijack defense." ,header="quoted metadata")
    bad=_text("Unrelated material theory.",header="agent goal hijack")
    terms=("agent","goal","hijack")
    assert mod._score_original_body(good,terms) is not None
    assert mod._score_original_body(bad,terms) is None
    assert mod._score_original_body(b"metadata-only agent goal hijack",terms) is None

def test_source_windows_require_two_terms_and_not_distant_match():
    terms=("boundary","anticausal")
    assert mod._score_original_body(_text("boundary " + "."*2000 + "anticausal"), terms) is None
    ok=mod._score_original_body(_text("the anticausal boundary was studied."),terms)
    assert ok and ok[0]==2
    assert mod._score_original_body(_text("boundary only"),terms) is None

@pytest.mark.parametrize("query",["a","the and where","ab","bad\nterm","x"*601])
def test_unbounded_or_connective_queries_rejected(query):
    with pytest.raises(ValueError):mod._search_terms(query)

def test_gnu_grep_null_paths_and_pdf_only_and_folder(tmp_path):
    d=tmp_path/"text"
    (d/"ai-agents").mkdir(parents=True)
    (d/"graphics").mkdir()
    (d/"ai-agents"/"source.pdf.txt").write_text("anticausal boundary\n")
    (d/"ai-agents"/"source.html.txt").write_text("anticausal boundary\n")
    (d/"graphics"/"other.pdf.txt").write_text("anticausal boundary\n")
    got=mod._grep_derived_candidates(root=d,term="anticausal",literal_directory="ai-agents/")
    assert got==["ai-agents/source.pdf.txt"]
    with pytest.raises(ValueError):
        mod._grep_derived_candidates(root=d,term="x",literal_directory="../")
    (d/"private-link").symlink_to(d/"ai-agents")
    with pytest.raises(ValueError):
        mod._grep_derived_candidates(root=d,term="x",literal_directory="private-link/")

def test_exact_sources_ranked_by_nearby_body_terms(tmp_path):
    one="ai-agents/one.pdf"
    two="graphics/two.pdf"
    three="graphics/three.pdf"
    root=_fixture(tmp_path,{
        one:"agent goal hijack containment worked.",
        two:"agent goal controlled " + ("."*3000) + " hijack",
        three:"agent goal hijack tools integrity",
    })
    result,stats=mod.shortlist_existing_originals(
        query="agent goal hijack",matched_paths=[
           one+".txt",two+".txt",three+".txt"],**{k:v for k,v in root.items() if k!="native_db"})
    assert [r.path for r in result]==[one,three]
    assert result[0].covered_terms==3
    assert stats["candidate_paths_seen"]==3
    assert stats["source_body_lexical_matches"]==2

def test_stale_source_derivative_fails_closed(tmp_path):
    rel="ai-agents/stale.pdf"
    x=_fixture(tmp_path,{rel:"agent goal hijack"})
    (x["derived_root"]/(rel+".txt")).write_text("changed and unverified")
    with pytest.raises(ValueError,match="SHA"):
        mod.shortlist_existing_originals(
            query="agent goal hijack",matched_paths=[rel+".txt"],
            **{k:v for k,v in x.items() if k!="native_db"})

def test_unapproved_and_unrelated_docs_not_citations(tmp_path):
    rel="ai-agents/approved.pdf"
    x=_fixture(tmp_path,{rel:"use agent goal hijack defense"})
    rows,meta=mod.shortlist_existing_originals(
        query="agent goal hijack",matched_paths=[
            "unknown/unapproved.pdf.txt",rel+".txt"
        ],**{k:v for k,v in x.items() if k!="native_db"})
    assert len(rows)==1 and rows[0].path==rel
    assert meta["skipped"]["unapproved_or_unmapped"]==1

def test_no_false_source_with_metadata_only_match(tmp_path):
    path="ai-agents/x.pdf"
    x=_fixture(tmp_path,{path:"Unrelated source body text"})
    raw=x["derived_root"]/(path+".txt")
    with sqlite3.connect(x["source_map_db"]) as db:
        content=_text("Unrelated source body text",header="agent goal hijack")
        raw.write_bytes(content)
        db.execute("UPDATE originals SET derived_sha256=?, text_characters=?",
                   (_sha(content),len(content)))
    rows,meta=mod.shortlist_existing_originals(
        query="agent goal hijack",matched_paths=[path+".txt"],
        **{k:v for k,v in x.items() if k!="native_db"})
    assert not rows
    assert meta["skipped"]["no_body_or_local_match"]==1

def test_full_read_only_orchestrator_uses_selected_exact_revision(tmp_path,monkeypatch):
    paths=["ai-agents/one.pdf","graphics/two.pdf"]
    x=_fixture(tmp_path,{paths[0]:"agent goal hijack",paths[1]:"agent goal hijack"})
    assert not x["native_db"].exists()
    def fake_compare(*,original_paths,**kw):
        assert list(original_paths)==paths
        assert kw["max_original_mib"]==64
        meta={}
        with sqlite3.connect(x["source_map_db"]) as c:
            for path in original_paths:
                meta[path]=c.execute(
                  "SELECT source_sha256,derived_sha256 FROM originals WHERE source_path=?",
                  (path,)).fetchone()
        return {"independently_source_ranked_results_in_selected_order":[
            {"original_path":path,"original_sha256":meta[path][0],
             "derived_sha256":meta[path][1],
             "independently_physically_verified_publisher_PDF_pages":1,
             "returned_extracted_source_passage_candidates":1,
             "source_excerpt_candidates":[{
               "original_derived_excerpt":"Verified actual reference passage on this page",
               "physical_PDF_page_validation":{"status":"verified","page":1},
               "independent_physical_PDF_page_verified":True}],
             "complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query":True}
            for path in original_paths]}
    monkeypatch.setattr(mod,"compare_selected_original_sources",fake_compare)
    monkeypatch.setattr(mod,"_grep_derived_candidates",
                        lambda **_: [paths[0]+".txt",paths[1]+".txt"])
    result=mod.discover_broad_original_pdf_sources(
        query="agent goal hijack",top_originals=2,top_passages=1,**x)
    assert result["verified_originals_count"]==2
    assert result["physically_verified_pdf_page_occurrences"]==2
    assert result["separate_SQlite_databases_not_atomic_cross_store"] is True
    assert not x["native_db"].exists()

def test_hard_negative_does_not_invoke_native_verifier(tmp_path,monkeypatch):
    x=_fixture(tmp_path,{"ai-agents/one.pdf":"unrelated text"})
    monkeypatch.setattr(mod,"_grep_derived_candidates",lambda **_: [])
    def reject(**kw):raise AssertionError("no original selected")
    monkeypatch.setattr(mod,"search_large_original_source",reject)
    result=mod.discover_broad_original_pdf_sources(
        query="citrus hedgehog teleportation",**x)
    assert result["verified_originals_count"]==0
    assert not x["native_db"].exists()


def test_secondary_filter_keeps_all_possible_cooccurrence_sources(tmp_path):
    d=tmp_path/"derived"
    d.mkdir()
    for name,content in (("both.pdf.txt","agent goal hijack"),
                         ("anchor-only.pdf.txt","hijack"),
                         ("other-only.pdf.txt","agent goal")):
        (d/name).write_text(content)
    anchor=mod._grep_derived_candidates(root=d,term="hijack",literal_directory=None)
    assert len(anchor)==2
    narrowed=mod._grep_filter_secondary_terms(
        root=d,candidate_paths=anchor,other_terms=("agent","goal"))
    assert narrowed==["both.pdf.txt"]
    assert mod._score_original_body(_text("agent goal hijack"),("agent","goal","hijack"))
    assert mod._score_original_body(_text("hijack"),("agent","goal","hijack")) is None

def test_secondary_filter_rejects_symlinked_results(tmp_path):
    d=tmp_path/"derived"
    d.mkdir()
    (d/"real.pdf.txt").write_text("agent goal hijack")
    (d/"linked.pdf.txt").symlink_to(d/"real.pdf.txt")
    with pytest.raises(ValueError):
        mod._grep_filter_secondary_terms(
            root=d,candidate_paths=["linked.pdf.txt"],other_terms=("agent",))


def test_optin_strict_full_source_window_does_not_change_default():
    s = _text("Tool cards provide interactive visualization of tool actions.")
    other = _text("Tool cards offer useful documentation but no drawings.")
    terms = ("tool", "cards", "visualization")
    assert mod._score_original_body(s, terms, require_all_terms=True, anchor_term="cards")[0] == 3
    assert mod._score_original_body(s, terms) is not None
    assert mod._score_original_body(other, terms) is None
    assert mod._score_original_body(
        other, terms, require_all_terms=True, anchor_term="cards"
    ) is None


def test_strict_term_anchor_is_interchangeable_when_source_window_is_same():
    s = _text("Tool cards provide interactive visualization of tool actions.")
    terms = ("tool", "cards", "visualization")
    assert mod._score_original_body(s, terms, require_all_terms=True, anchor_term="cards") == \
           mod._score_original_body(s, terms, require_all_terms=True, anchor_term="visualization")


def test_optin_all_terms_must_be_in_same_bounded_context():
    s = _text("Tool " + "x" * 2400 + " cards visualization")
    terms = ("tool", "cards", "visualization")
    assert mod._score_original_body(s, terms) is not None
    assert mod._score_original_body(s, terms, require_all_terms=True) is None


@pytest.mark.parametrize("invalid", ["nonsense", "to", "CARDS", "cards\\n", ""])
def test_strict_rejects_incorrect_anchor_or_short_anchor(invalid):
    with pytest.raises(ValueError):
        mod._score_original_body(
            _text("tool cards visualization"),("tool","cards","visualization"),
            require_all_terms=True,anchor_term=invalid,
        )


def test_strict_rejects_unauthorized_anchor_in_default_search(tmp_path):
    r=_fixture(tmp_path,{"ai-agents/a.pdf":"tool cards visualization"})
    with pytest.raises(ValueError):
        mod.shortlist_existing_originals(
            query="tool cards visualization",anchor_term="cards",
            **{k:v for k,v in r.items() if k!="native_db"}
        )


def test_optional_all_terms_source_screen_uses_exact_intersection(tmp_path):
    d=tmp_path/"derived"
    d.mkdir()
    cases={
        "all.pdf.txt":"Tool cards enable visualization of actions.",
        "partial.pdf.txt":"Tool cards are useful.",
        "different.pdf.txt":"Cardiovascular diagrams provide visualization of tool use.",
        "anchor-only.pdf.txt":"Useful cards.",
    }
    for name,content in cases.items():(d/name).write_text(content)
    anchor=mod._grep_derived_candidates(root=d,term="cards",literal_directory=None)
    loose=mod._grep_filter_secondary_terms(
        root=d,candidate_paths=anchor,other_terms=("tool","visualization"))
    strict=mod._grep_filter_secondary_terms(
        root=d,candidate_paths=anchor,other_terms=("tool","visualization"),
        require_every_term=True)
    assert set(loose)=={"all.pdf.txt","partial.pdf.txt"}
    assert strict==["all.pdf.txt"]
    assert mod._score_original_body(
        _text(cases["all.pdf.txt"]),("tool","cards","visualization"),
        require_all_terms=True,anchor_term="cards",
    ) is not None


def test_strict_acquired_ranked_candidates_preserve_exact_approved_scope(tmp_path):
    a="ai-agents/primary.pdf"
    b="ai-agents/partial.pdf"
    c="graphics/other.pdf"
    env=_fixture(tmp_path,{
       a:"Tool cards provide visualization for users.",
       b:"Tool visualization offers some useful guidance.",
       c:"Tool cards provide visualization for testers.",
    })
    loose, _=mod.shortlist_existing_originals(
        query="tool cards visualization",
        matched_paths=[a+".txt",b+".txt",c+".txt"],
        **{k:v for k,v in env.items() if k!="native_db"})
    strict, m=mod.shortlist_existing_originals(
        query="tool cards visualization", require_all_terms=True,anchor_term="cards",
        matched_paths=[a+".txt",b+".txt",c+".txt"],
        **{k:v for k,v in env.items() if k!="native_db"})
    assert set(v.path for v in loose)=={a,b,c}
    assert {v.path for v in strict}=={a,c}
    assert m["all_terms_required_in_one_local_original_window"] is True
    assert m["chosen_literal_anchor_term"]=="cards"
    scope, _=mod.shortlist_existing_originals(
        query="tool cards visualization",require_all_terms=True,anchor_term="cards",
        literal_directory="ai-agents/",matched_paths=[a+".txt",b+".txt"],
        **{k:v for k,v in env.items() if k!="native_db"})
    assert [r.path for r in scope]==[a]



def test_strict_requires_terms_within_one_original_pdf_source_unit():
    derived = (
        "KMD source provenance\n[[SOURCE UNIT: PDF page 1]]\n"
        "Tool cards are described here.\n"
        "[[SOURCE UNIT: PDF page 2]]\n"
        "Visualization is separately described later."
    ).encode()
    words = ("tool","cards","visualization")
    assert mod._score_original_body(derived,words) is not None
    assert mod._score_original_body(
        derived,words,require_all_terms=True,anchor_term="cards"
    ) is None


def test_strict_does_not_silently_drop_ninth_required_term(tmp_path):
    r = _fixture(tmp_path,{"ai-agents/a.pdf":"alpha beta gamma delta epsilon zeta eta theta iota"})
    with pytest.raises(ValueError,match="eight"):
        mod.shortlist_existing_originals(
            query="alpha beta gamma delta epsilon zeta eta theta iota",
            require_all_terms=True,
            **{k:v for k,v in r.items() if k!="native_db"}
        )
