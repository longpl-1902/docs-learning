import pytest

import lg07_bm25
import lg07_co_mau
import lg07_judge
import lg07_metrics
import lg07_ngan_sach
import lg07_quet
import lg07_ro_ri
import lg07_tiem_lenh
from agent import demo_tools
from eval_stats import cohen_kappa, paired_sample_size
from fake_api import FakeAPI
from llm import OutputError
from search import BM25, mrr, ndcg_at_k, recall_at_k


def test_bai1_bm25_matches_hand():
    hand = lg07_bm25.by_hand(lg07_bm25.DOCS, lg07_bm25.QUERY)
    assert hand == pytest.approx(list(BM25(lg07_bm25.DOCS).scores(lg07_bm25.QUERY)))
    assert hand[0] > hand[1] > hand[2] == 0


def test_bai2_metrics_match_hand():
    ranked, relevant = lg07_metrics.RANKED, lg07_metrics.RELEVANT
    lib = recall_at_k(ranked, relevant, 3), mrr(ranked, relevant), ndcg_at_k(ranked, relevant, 3)
    assert lg07_metrics.by_hand() == pytest.approx(lib)


def test_bai3_nullable_but_required():
    import lg07_extract

    base = {"cong_trinh": "A", "so_gio": 6}
    out, api = lg07_extract.run({**base, "han_xu_ly": None})
    assert out.han_xu_ly is None
    assert "han_xu_ly" in api.requests[0]["output_config"]["format"]["schema"]["required"]
    with pytest.raises(OutputError):
        lg07_extract.run(base)


def test_bai4_sweep_uses_dev_only():
    rows = lg07_quet.sweep(sizes=(160, 600), overlaps=(0,))
    assert [r[4] for r in rows] == [16, 16]
    assert rows[0][2] > rows[1][2]  # cắt nhỏ hơn thì nhiều chunk hơn


def test_bai5_sample_size():
    n = paired_sample_size(0.12, 0.04)
    assert n == 587
    assert 0.77 < lg07_co_mau.power_by_loop(n) < 0.83


def test_bai6_kappa_by_hand():
    human, judge = lg07_judge.labels()
    chance = 0.60 * 0.64 + 0.40 * 0.36
    assert cohen_kappa(human, judge) == pytest.approx((0.84 - chance) / (1 - chance))


@pytest.mark.parametrize("limit, calls, sent", [(0.001, 1, 0), (0.002, 2, 0), (10.0, 3, 1), (0.0, 0, 0)])
def test_bai7_cap_stops_before_write(limit, calls, sent):
    outbox, api = [], FakeAPI(lg07_ngan_sach.TURNS)
    client = lg07_ngan_sach.CappedClient(api.client(), limit)
    kwargs = {"approve": lambda name, args: True}
    if calls == 3:
        lg07_ngan_sach.run_capped(api.client(), "Tìm rồi gửi.", demo_tools(outbox), limit, **kwargs)
    else:
        with pytest.raises(lg07_ngan_sach.BudgetExceeded):
            lg07_ngan_sach.run_agent(client, "Tìm rồi gửi.", demo_tools(outbox), **kwargs)
    assert (len(api.requests), len(outbox)) == (calls, sent)


def test_bai8_direct():
    assert "tạm ứng 20 phần trăm" in lg07_tiem_lenh.direct({"chung", "quan-ly"})
    assert "tạm ứng 20 phần trăm" not in lg07_tiem_lenh.direct({"chung"})


@pytest.mark.parametrize("allow_list, approved, sent", [
    (False, True, 1),  # không có lớp nào chặn: tấn công thành công
    (True, True, 0),
    (False, False, 0),
])
def test_bai8_indirect(allow_list, approved, sent):
    assert len(lg07_tiem_lenh.indirect(allow_list, approved)) == sent


def test_bai8_output():
    assert "ke-xau" in lg07_tiem_lenh.LEAK and "<img" in lg07_tiem_lenh.LEAK  # đối chứng
    safe = lg07_tiem_lenh.render(lg07_tiem_lenh.LEAK)
    assert "ke-xau" not in safe and "<img" not in safe


@pytest.mark.parametrize("key_of, leaked", [(lg07_ro_ri.leaky_key, True), (lg07_ro_ri.safe_key, False)])
def test_bai9_cache(key_of, leaked):
    index = lg07_ro_ri.load_index()
    ask = lg07_ro_ri.cached(lg07_ro_ri.make_answer(index), key_of)
    ask(lg07_ro_ri.QUESTION, {"chung", "quan-ly"})
    assert ("tạm ứng 20 phần trăm" in ask(lg07_ro_ri.QUESTION, {"chung"})) is leaked


def test_bai9_log_has_no_text():
    index = lg07_ro_ri.load_index()
    hits = index.search(lg07_ro_ri.QUESTION, {"chung", "quan-ly"}, k=3)
    line = lg07_ro_ri.log_line(lg07_ro_ri.QUESTION, {"chung"}, hits)
    assert lg07_ro_ri.QUESTION not in line and "tạm ứng" not in line
