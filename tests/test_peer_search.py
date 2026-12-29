"""Search uses only public topic evidence. Auditing runs independently of ranking."""
from pathlib import Path

import numpy as np
import pytest

from p_accept import presets
from p_accept.peer_search import PeerIndex, facets, local_scores


def test_facet_boundaries():
    query = ("Graph alignment is expensive. We propose a sparsification method. "
             "It drops low-priority edges. Experiments measure runtime on two datasets.")
    problem, method, evidence = facets(query)
    assert problem == "Graph alignment is expensive."
    assert "drops low-priority" in method
    assert evidence.startswith("Experiments")
    assert facets("A new theorem about graphs.")[1:] == ("", "")


def test_disjoint_vocabulary_and_facet_alignment(tmp_path):
    # Two methods use an alias for the query term. Only the first targets the same problem.
    path = tmp_path / "synthetic.search.npz"
    np.savez_compressed(path, ids=["a", "b"], terms=["shortening", "compression", "training"],
                        dimensions=2, axes=np.array([[0], [0], [1]]), values=np.ones((3, 1)),
                        scale=np.ones(3), problem=[[1], [2]], method=[[2], [1]], evaluation=[[-1], [-1]])
    rows = [(item, "Algorithm", "", "", "") for item in ("a", "b")]
    index = PeerIndex(rows, path)
    assert index.score("", "Shortening.").tolist() == pytest.approx([.4, 0])
    assert index.score("", "We propose shortening.").tolist() == pytest.approx([0, .4])
    assert index.score("", "the on and").tolist() == [0, 0]
    with pytest.raises(ValueError, match="does not match"):
        PeerIndex(rows[::-1], path)


@pytest.mark.parametrize("year,count", [(2026, 5351), (2027, 10876)])
def test_abstract_index_matches_public_catalog(monkeypatch, year, count):
    monkeypatch.delenv("P_ACCEPT_PRESETS_DIR", raising=False)
    preset = presets.resolve_preset("ICLR", ref_year=year)
    path = presets._presets_dir() / f"iclr_{year}.search.npz"
    with np.load(path, allow_pickle=False) as index:
        assert len(index["ids"]) == count
        assert index["ids"].tolist() == [p["id"] for p in presets.load_preset_papers(preset)]
        assert set(index.files) == {"ids", "terms", "axes", "scale", "values", "dimensions",
                                    "problem", "method", "evaluation"}
        assert all(" " not in term for term in index["terms"].tolist())
        for name in ("problem", "method", "evaluation"):
            assert index[name].min() >= -1
            assert index[name].max() < len(index["terms"])
    hits = presets.search_preset_peers(
        "Reducing memory use at inference for long sequences. We propose to compress the KV cache.",
        "ICLR", candidate_title="Efficient long-context generation", ref_year=year, top_k=10,
    )[1]
    assert len({paper["id"] for paper in hits}) == 10
    assert any("cache" in p["title"].lower() for p in hits)
    assert all(0 <= p["similarity"] <= 1 and "abstract" not in p for p in hits)


def test_local_match_prefers_distinctive_terms_and_handles_empty_input():
    peers = [("Training", "Language models learn to reason."),
             ("Cache compression", "Efficient decoding of language models.")]
    scores = local_scores("Efficient decoding", "Language models need cache compression.", peers)
    assert scores[1] > scores[0] > 0
    assert local_scores("", "", peers).tolist() == [0., 0.]
    assert local_scores("", "algorithm", [("", "")]).tolist() == [0.]
    assert not local_scores("", "", []).size


def test_search_indexes_fit_preset_budget():
    root = Path(__file__).resolve().parents[1] / "data/presets"
    assert sum(p.stat().st_size for p in root.iterdir() if p.is_file()) <= 8_000_000


def test_retrieval_text_prefers_explicit_abstract_and_skips_pdf_preamble():
    from p_accept.blind import RawPaper, retrieval_text

    paper = RawPaper("p", "Title", "Names\nAbstract\nA specific problem.\n1 Introduction\nLong body.",
                     source_path="example.pdf")
    assert retrieval_text(paper) == "A specific problem."
    paper.abstract = " Curated abstract. "
    assert retrieval_text(paper) == "Curated abstract."
    missing = RawPaper("s", "", "Page 1\n\nA method for cache compression.", source_path="draft.pdf")
    assert "cache compression" in retrieval_text(missing)
    assert retrieval_text(RawPaper("q", "", "A plain text draft.")) == "A plain text draft."
    assert retrieval_text(RawPaper("r", "", "Names\n1 Introduction\nFirst paragraph.",
                                   source_path="draft.pdf")).startswith("1 Introduction")


@pytest.mark.parametrize("venue", ["ICML", "ACL"])
def test_pdf_preview_and_evaluate_request_identical_shortlist(venue, tmp_path, monkeypatch, capsys):
    import json
    from p_accept import cli
    from p_accept.gui.catalog import CatalogService

    monkeypatch.delenv("P_ACCEPT_PRESETS_DIR", raising=False)
    path = Path(__file__).resolve().parents[1] / "examples" / f"example_report_{venue}2027_Desk_submission.pdf"
    monkeypatch.chdir(tmp_path)
    args = ["--candidate", str(path), "--venue", venue, "--year", "2027"]
    assert cli.main(["search-peers", *args, "--json", "--top", "40"]) == 0
    preview = json.loads(capsys.readouterr().out)
    gui = CatalogService(None).search_peers(path, venue=venue, year=2027, top=40)
    expected = [p["id"] for p in preview["matches"]]
    assert len(expected) == 40
    assert expected == [p["id"] for p in gui["matches"]]

    class BeforeDownload(Exception):
        pass

    def check_shortlist(preset, matches, **kwargs):
        assert (preset["venue"], preset["year"]) == ("ICLR", 2027)
        assert expected == [p["id"] for p in matches]
        raise BeforeDownload()

    monkeypatch.setattr(cli, "download_preset_peers", check_shortlist)
    with pytest.raises(BeforeDownload):
        cli.main(["evaluate", *args, "--model", "codex:gpt-6.3-astra", "--out", str(tmp_path / "test")])


def test_random_pool_is_independent_of_preferred_topic_paths(tmp_path, monkeypatch):
    from p_accept.blind import RawPaper
    from p_accept.fetchers import datasets

    for idx in range(10):
        (tmp_path / f"{idx}.pdf").touch()
    monkeypatch.setattr(datasets, "blind_pdf_file", lambda p, **kw: RawPaper(p.stem, "", "", source_path=str(p)))

    def ordered(paths):
        return [Path(r.source_path) for r in datasets.iter_local_pdfs(
            tmp_path, venue="ACL", initial_limit=5, candidate_text="", strategy="random", seed=42,
            prefer_verified=False, provenance={}, preferred_paths=frozenset(paths))]

    expected = ordered([])
    assert ordered(expected[-2:]) == expected
