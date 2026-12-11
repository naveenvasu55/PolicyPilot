"""
The committed data is what the deployed app serves, so check it like code:
chunks, vectors and golden questions must agree with each other.
"""

import json

import chromadb

POLICY_COUNT = 127          # distinct policy IDs (ITS-013 has two versions)


def test_chunk_ids_are_unique_and_metadata_complete(chunks):
    assert len({c["id"] for c in chunks}) == len(chunks)
    required = {"policy_id", "version", "status", "section_number", "page_start", "page_end", "token_count"}
    assert all(required <= c["metadata"].keys() for c in chunks)


def test_every_policy_is_indexed(chunks):
    assert len({c["metadata"]["policy_id"] for c in chunks if c["metadata"]["policy_id"]}) == POLICY_COUNT


def test_chunks_respect_the_token_limit(chunks, settings):
    assert max(c["metadata"]["token_count"] for c in chunks) <= settings.chunk_max_tokens


def test_planted_table_is_whole_in_one_chunk(chunks):
    table = [c for c in chunks if c["metadata"]["policy_id"] == "TRV-013" and c["metadata"]["has_table"]
             and "Employee grade" in c["text"]]
    assert len(table) == 1
    for row in ("G1 to G3", "G4 to G5", "G6 to G7", "Executive (E1 to E3)"):
        assert row in table[0]["text"]


def test_planted_footnote_stays_with_its_rule(chunks):
    [hit] = [c for c in chunks if c["metadata"]["policy_id"] == "HR-013" and "Netherlands" in c["text"]]
    assert "16 weeks" in hit["text"]          # the rule and its exception are retrieved together


def test_both_versions_of_the_conflicting_policy_are_labelled(chunks):
    statuses = {(c["metadata"]["version"], c["metadata"]["status"])
                for c in chunks if c["metadata"]["policy_id"] == "ITS-013"}
    assert ("2.0", "Superseded") in statuses
    assert ("3.0", "Current") in statuses


def test_golden_questions_point_at_real_policies(golden, chunks):
    known = {c["metadata"]["policy_id"] for c in chunks}
    for qa in golden:
        assert qa["answerable"] == bool(qa["source_policy_ids"]), qa["qa_id"]
        assert set(qa["source_policy_ids"]) <= known, qa["qa_id"]


def test_vector_store_matches_chunks_file(chunks, chroma_copy, settings):
    """The deployed app needs exactly one vector per chunk, same IDs."""
    collection = chromadb.PersistentClient(path=str(chroma_copy)).get_collection(settings.chroma_collection)
    stored = collection.get(include=["metadatas"])
    assert set(stored["ids"]) == {c["id"] for c in chunks}
    by_id = {c["id"]: c["metadata"] for c in chunks}
    sample = list(zip(stored["ids"], stored["metadatas"]))[:50]
    assert all(meta["policy_id"] == by_id[i]["policy_id"] for i, meta in sample)


def test_manifest_matches_chunks(settings, chunks):
    manifest = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
    registered = {(p["policy_id"], p["version"]) for p in manifest["policies"]}
    indexed = {(c["metadata"]["policy_id"], c["metadata"]["version"]) for c in chunks if c["metadata"]["policy_id"]}
    assert indexed == registered
