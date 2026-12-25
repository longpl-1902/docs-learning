"""Test cho lời giải chương 06.

Chạy:  pytest loi-giai/code/ch06 -q
"""
import base64
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from lg06_ba_lop import dem_lan_goi
from lg06_backoff import cho_toi_da
from lg06_huy import KhoCoHuy
from lg06_ngat_ket_noi import thi_nghiem
from lg06_phan_trang import CursorSai, liet_ke
from lg06_token_bucket import TokenBucket, tao_app


def test_cursor_pages_cover_everything_once_even_with_ties_and_inserts(tmp_path):
    store = KhoCoHuy(tmp_path / "jobs.db", now=lambda: 1.0)  # mọi job cùng thời điểm
    cu = {store.submit("an", {"i": i}).id for i in range(7)}
    store.submit("binh", {})
    thay, cursor = [], None
    while True:
        trang, cursor = liet_ke(store, "an", cursor, limit=3)
        thay += [j.id for j in trang]
        store.submit("an", {"moi": len(thay)})
        if cursor is None or len(thay) > 30:
            break
    assert len(thay) == len(set(thay))
    assert cu <= set(thay)
    assert all(j.owner == "an" for j in liet_ke(store, "an", limit=100)[0])


def test_cursor_order_is_newest_first_without_gaps(tmp_path):
    gio = [0.0]
    store = KhoCoHuy(tmp_path / "jobs.db", now=lambda: gio[0])
    ids = []
    for i in range(5):
        gio[0] = i
        ids.append(store.submit("an", {}).id)
    trang1, c = liet_ke(store, "an", limit=2)
    trang2, c = liet_ke(store, "an", c, limit=2)
    trang3, c = liet_ke(store, "an", c, limit=2)
    assert [j.id for j in trang1 + trang2 + trang3] == ids[::-1] and c is None
    b64 = lambda s: base64.urlsafe_b64encode(s.encode()).decode()
    for rac in ("!!!", "aGVsbG8=", "WzFd", b64("[1, 2]"), b64("[1" + "0" * 400 + ', "a"]'),
                b64('[1, "\\ud800"]'), b64("[" * 5000)):
        with pytest.raises(CursorSai):
            liet_ke(store, "an", rac)


def test_max_wait():
    assert cho_toi_da(4) == [0.5, 1.0, 2.0]
    assert cho_toi_da(8)[-3:] == [8.0, 8.0, 8.0]
    assert cho_toi_da(4, retry_after="30") == [30.5, 31.0, 32.0]


def test_token_bucket_with_fake_clock():
    gio = [0.0]
    b = TokenBucket(rate=0.5, burst=3, now=lambda: gio[0])
    assert [b.xin("an") for _ in range(4)] == [0, 0, 0, 2.0]
    assert b.xin("binh") == 0
    gio[0] = 2
    assert b.xin("an") == 0 and b.xin("an") > 0
    gio[0] = 1000
    assert [b.xin("an") == 0 for _ in range(4)] == [True, True, True, False]  # không tích quá burst


def test_token_bucket_is_thread_safe():
    b = TokenBucket(rate=1, burst=50, now=lambda: 0.0)
    rao = threading.Barrier(8)

    def nhieu_lan(_):
        rao.wait(timeout=10)
        return sum(b.xin("an") == 0 for _ in range(100))

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(nhieu_lan, range(8))) == 50


def test_rate_limit_over_http():
    with TestClient(tao_app(TokenBucket(rate=0.1, burst=2, now=lambda: 0.0), {"t": "an"})) as c:
        assert c.post("/viec").status_code == 401
        h = {"Authorization": "Bearer t"}
        assert [c.post("/viec", headers=h).status_code for _ in range(3)] == [200, 200, 429]
        assert c.post("/viec", headers=h).headers["retry-after"] == "10"


def test_cancel_queued_running_done(tmp_path):
    store = KhoCoHuy(tmp_path / "jobs.db")
    cho = store.submit("an", {})
    assert store.cancel(cho.id, "binh") is False
    assert store.cancel(cho.id, "an") is True
    assert store.cancel(cho.id, "an") is False
    assert store.claim("w") is None

    store.submit("an", {})
    job = store.claim("w")
    assert store.con_giu_viec(job) is True
    assert store.cancel(job.id, "an") is True
    assert store.con_giu_viec(job) is False
    assert store.finish(job, 1) is False and store.fail(job, "x") is False
    assert store.get(job.id, "an").status == "cancelled"

    store.submit("an", {})
    job = store.claim("w")
    assert store.finish(job, 1) is True
    assert store.cancel(job.id, "an") is False


def test_cancel_and_finish_race_has_exactly_one_winner(tmp_path):
    path = tmp_path / "jobs.db"
    a, b = KhoCoHuy(path), KhoCoHuy(path)
    with ThreadPoolExecutor(2) as pool:
        for _ in range(30):
            a.submit("an", {})
            job = a.claim("w")
            rao = threading.Barrier(2)

            def sau_rao(viec):
                rao.wait(timeout=10)
                return viec()

            f = pool.submit(sau_rao, lambda: a.finish(job, 1))
            h = pool.submit(sau_rao, lambda: b.cancel(job.id, "an"))
            xong, huy = f.result(timeout=30), h.result(timeout=30)
            assert xong != huy
            assert a.get(job.id, "an").status == ("done" if xong else "cancelled")


def test_three_layers_multiply():
    assert dem_lan_goi([3, 3, 3]) == 27
    assert dem_lan_goi([1, 1, 3]) == 3
    assert dem_lan_goi([3, 3, 3], ngan_sach=2) == 3


def test_disconnect_stops_generation():
    so, da_dong = thi_nghiem(n=200, doc=3)
    assert da_dong
    assert 3 <= so < 100
