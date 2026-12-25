import json

import pytest
from chunking import Doc, chunk_by_section, chunk_fixed, load_corpus, section_spans
from search import (BM25, HERE, LSA, METHODS, Index, load_questions, mrr, ndcg_at_k,
                    recall_at_k, rrf, tokenize)

DOCS = load_corpus(HERE / "corpus")
CHUNKS = [c for d, doc in DOCS.items() for c in chunk_by_section(d, doc)]


def test_tokenize_normalizes_vietnamese():
    assert tokenize("To\u0323a ĐỘ, LOD-300!") == ["tọa", "độ", "lod", "300"]


def test_bm25_hand_computed():
    assert BM25(["a b", "a a c", "d"]).scores("a") == pytest.approx([0.470004, 0.578466, 0], abs=1e-6)


def test_rrf_hand_computed():
    items, scores = zip(*rrf([list("ABC"), list("BCA")]))
    assert items == ("B", "A", "C")
    assert scores == pytest.approx([0.032522, 0.032266, 0.032002], abs=1e-6)


def test_ranking_metrics():
    ranked, rel = ["x", "A", "y", "B"], {"A", "B"}
    assert recall_at_k(ranked, rel, 2) == 0.5
    assert mrr(ranked, rel) == 0.5
    assert ndcg_at_k(ranked, rel, 4) == pytest.approx(0.650921, abs=1e-6)
    assert recall_at_k(["A", "A", "B"], rel, 2) == 1.0  # mục trùng chỉ tính một lần


def test_lsa_unknown_words_score_zero():
    assert not LSA(["a b", "b c", "c d"]).scores("zzz").any()


@pytest.mark.parametrize("method", METHODS)
def test_permission_is_filtered_before_top_k(method):
    index = Index(CHUNKS)
    public = sum(c.nhom == "chung" for c in CHUNKS)
    # Câu hỏi nhắm thẳng vào tài liệu quản lý, và một câu toàn từ lạ.
    for query in ("đơn giá giờ công và mốc thanh toán", "cấp quyền quản trị tài khoản", "zzz"):
        for k in (5, public, public + 10):
            hits = index.search(query, {"chung"}, k=k, method=method)
            assert {c.nhom for c in hits} == {"chung"}
            assert len(hits) == min(k, public)
    assert index.search("mốc thanh toán", set(), method=method) == []
    assert index.search("mốc thanh toán", {"chung", "quan-ly"}, method=method)[0].nhom == "quan-ly"


def ids(index, query, nhom, method):
    return [c.id for c in index.search(query, nhom, k=len(CHUNKS), method=method)]


@pytest.mark.parametrize("method", METHODS)
def test_restricted_docs_do_not_affect_public_ranking(method):
    full = Index(CHUNKS, dim=8)
    public = Index([c for c in CHUNKS if c.nhom == "chung"], dim=8)
    ids(full, "layer", {"chung", "quan-ly"}, method)  # tìm với quyền rộng trước không được làm bẩn cache
    for q in load_questions():
        assert ids(full, q["cau_hoi"], {"chung"}, method) == ids(public, q["cau_hoi"], {"chung"}, method)


@pytest.mark.parametrize("method", METHODS)
def test_hidden_word_cannot_be_probed(method):
    words = {nhom: {w for c in CHUNKS if c.nhom == nhom for w in tokenize(c.text)}
             for nhom in ("chung", "quan-ly")}
    hidden = sorted(words["quan-ly"] - words["chung"])
    assert hidden
    index = Index(CHUNKS, dim=8)
    for base in ("", "xuất bản vẽ "):
        expected = ids(index, base + "zzzqx", {"chung"}, method)
        leaked = [w for w in hidden if ids(index, base + w, {"chung"}, method) != expected]
        assert leaked == []


# Một tài liệu thì SVD không tính được tỷ lệ phương sai; cảnh báo đó vô hại.
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.parametrize("method", METHODS)
def test_single_allowed_chunk(method):
    one = next(c for c in CHUNKS if c.nhom == "quan-ly")
    index = Index([one, *(c for c in CHUNKS if c.nhom == "chung")])
    assert index.search("đơn giá", {"quan-ly"}, method=method) == [one]


def test_search_requires_permission_set():
    index = Index(CHUNKS)
    with pytest.raises(TypeError):
        index.search("layer")
    with pytest.raises(TypeError):
        index.search("layer", "chung")


def check_chunks(doc, chunks):
    assert all(doc.text[c.start:c.end] == c.text and c.nhom == doc.nhom for c in chunks)
    covered = {i for c in chunks for i in range(c.start, c.end)}
    assert all(i in covered for i, ch in enumerate(doc.text) if not ch.isspace())


@pytest.mark.parametrize("cut", [chunk_by_section, chunk_fixed])
def test_chunks_cover_text(cut):
    long = Doc("# T\n\n## Một\n" + "chữ " * 500 + "\n\n## Hai\n" + "x" * 900 + "\n", "chung")
    for doc in [long, *DOCS.values()]:
        chunks = cut("d", doc)
        check_chunks(doc, chunks)
        assert all(len(c.text) <= 600 for c in chunks)
        assert len({c.id for c in chunks}) == len(chunks)


def test_section_chunks_do_not_mix_sections():
    long = Doc("# T\n\n## Một\n" + "chữ " * 500 + "\n\n## Hai\nngắn\n", "chung")
    for doc in [long, *DOCS.values()]:
        spans = {name: (a, b) for name, a, b in section_spans(doc.text)}
        for c in chunk_by_section("d", doc):
            a, b = spans[c.section]
            assert a <= c.start and c.end <= b
    assert len(chunk_by_section("d", long)) > 3


def test_missing_group_label_is_an_error(tmp_path):
    (tmp_path / "a.md").write_text("# Không nhãn\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_corpus(tmp_path)


def test_corpus_and_questions_are_consistent():
    assert len(DOCS) == 14 and sum(d.nhom == "quan-ly" for d in DOCS.values()) == 3
    for doc in DOCS.values():
        assert 150 <= len(doc.text.split()) <= 350
        assert 3 <= len(section_spans(doc.text)) <= 5
    questions = load_questions()
    ids = [q["id"] for q in questions]
    assert sorted(ids) == list(range(1, 41)), json.dumps(ids)
    real = {f"{d}#{name}" for d, doc in DOCS.items() for name, _, _ in section_spans(doc.text)}
    for q in questions:
        assert set(q["muc_dung"]) <= real
        assert bool(q["muc_dung"]) == (q["loai"] != "khong_co_dap_an")
    for loai, total in [("tu_khoa", 16), ("dien_dat_lai", 16), ("khong_co_dap_an", 8)]:
        parity = [q["id"] % 2 for q in questions if q["loai"] == loai]
        assert len(parity) == total and sum(parity) == total // 2
