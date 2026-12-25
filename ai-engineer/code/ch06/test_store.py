"""Ngữ nghĩa của kho job, kiểm bằng nhiều kết nối trên cùng một file SQLite.

Chạy:  pytest code/ch06/test_store.py -q
"""
import json
import logging
import random
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from retry import LoiHTTP
from store import IdempotencyConflict, JobStore
from worker import ChetDotNgot, chay_mai, run_once

SO_LUONG = 8


class DongHo:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def gio():
    return DongHo()


@pytest.fixture
def path(tmp_path):
    return tmp_path / "jobs.db"


def dong_loat(viec):
    """Chạy viec(i) trên nhiều luồng xuất phát cùng lúc; lỗi trong luồng nổi lên ở result()."""
    rao = threading.Barrier(SO_LUONG)

    def chay(i):
        rao.wait(timeout=10)
        return viec(i)

    with ThreadPoolExecutor(SO_LUONG) as pool:
        return [f.result(timeout=60) for f in [pool.submit(chay, i) for i in range(SO_LUONG)]]


def test_concurrent_claims_never_hand_out_a_job_twice(path):
    so_job = 120
    goc = JobStore(path)
    da_gui = {goc.submit("an", {"i": i}).id for i in range(so_job)}

    def tho(i):
        store = JobStore(path)  # mỗi "worker" một đối tượng, mỗi thao tác một kết nối
        nhan = []
        while (job := store.claim(f"w{i}", lease_s=600)) is not None:
            nhan.append(job)
        return nhan

    tat_ca = [job for nhan in dong_loat(tho) for job in nhan]
    assert len(tat_ca) == so_job
    assert {j.id for j in tat_ca} == da_gui
    assert {j.attempt for j in tat_ca} == {1}


def test_only_one_of_many_workers_gets_the_same_job(path):
    goc = JobStore(path)
    stores = [JobStore(path) for _ in range(SO_LUONG)]
    for vong in range(10):
        goc.submit("an", {"vong": vong})
        nhan = dong_loat(lambda i: stores[i].claim(f"w{i}", lease_s=600))
        assert sum(job is not None for job in nhan) == 1


def test_concurrent_first_use_of_a_new_file(path):
    dong_loat(lambda i: JobStore(path).submit("an", {"i": i}))


def test_concurrent_submits_with_one_key_create_one_job(path):
    JobStore(path)
    ids = dong_loat(lambda i: JobStore(path).submit("an", {"a": 1}, idem_key="k").id)
    assert len(set(ids)) == 1


def test_idempotency_key(path):
    store = JobStore(path)
    a = store.submit("an", {"a": 1, "b": 2}, idem_key="k")
    assert store.submit("an", {"b": 2, "a": 1}, idem_key="k").id == a.id  # thứ tự khóa không quan trọng
    with pytest.raises(IdempotencyConflict):
        store.submit("an", {"a": 9}, idem_key="k")
    assert store.submit("binh", {"a": 9}, idem_key="k").id != a.id  # khóa tính theo từng người
    assert store.submit("an", {"a": 1}).id != store.submit("an", {"a": 1}).id


def test_expired_lease_is_reclaimed_and_stale_worker_cannot_write(path, gio):
    store, khac = JobStore(path, now=gio), JobStore(path, now=gio)
    job_id = store.submit("an", {}).id
    cu = store.claim("w1", lease_s=30)
    gio.t += 29
    assert khac.claim("w2", lease_s=30) is None
    gio.t += 1
    moi = khac.claim("w2", lease_s=30)
    assert (moi.id, moi.attempt, moi.worker) == (job_id, 2, "w2")
    assert store.finish(cu, "cũ") is False
    assert store.fail(cu, "cũ") is False
    assert store.get(job_id, "an").status == "running"
    assert khac.finish(moi, "mới") is True
    assert store.finish(cu, "cũ") is False
    assert store.get(job_id, "an").result == "mới"


def test_same_worker_name_with_old_attempt_cannot_write(path, gio):
    store = JobStore(path, now=gio)
    store.submit("an", {})
    cu = store.claim("w1", lease_s=30)
    gio.t += 31
    moi = store.claim("w1", lease_s=30)
    assert store.finish(cu, "cũ") is False
    assert store.fail(cu, "cũ") is False
    assert store.finish(moi, "mới") is True
    assert store.finish(moi, "lần hai") is False


def test_fail_requeues_until_max_tries(path):
    store = JobStore(path)
    job_id = store.submit("an", {}).id
    for lan in (1, 2, 3):
        job = store.claim("w")
        assert job.attempt == lan
        assert store.fail(job, "Hỏng", max_tries=3) is True
        assert store.fail(job, "Hỏng", max_tries=3) is False
    assert store.get(job_id, "an").status == "failed"
    assert store.claim("w") is None


def test_get_is_scoped_to_owner(path):
    store = JobStore(path)
    job = store.submit("an", {})
    assert store.get(job.id, "an").id == job.id
    assert store.get(job.id, "binh") is None


def test_job_that_keeps_killing_workers_ends_up_failed(path, gio):
    store = JobStore(path, now=gio)
    job_id = store.submit("an", {}).id
    goi = []

    def handler(job):
        goi.append(job.attempt)
        raise ChetDotNgot

    for _ in range(3):
        with pytest.raises(ChetDotNgot):
            run_once(store, handler, "w", max_tries=3)
        gio.t += 31
    assert run_once(store, handler, "w", max_tries=3) is True
    assert goi == [1, 2, 3]
    assert store.get(job_id, "an").status == "failed"
    assert run_once(store, handler, "w") is False


def test_run_once_stores_result_and_only_the_error_type(path):
    store = JobStore(path)
    tot = store.submit("an", {"x": 2}).id
    assert run_once(store, lambda j: j.payload["x"] * 2, "w") is True
    assert store.get(tot, "an").result == 4

    hong = store.submit("an", {}).id

    def handler(job):
        raise ValueError("dữ liệu riêng của người dùng")

    run_once(store, handler, "w", max_tries=1)
    assert store.get(hong, "an").error == "ValueError"


def test_long_job_that_extends_its_lease_runs_only_once(path, gio):
    store, khac = JobStore(path, now=gio), JobStore(path, now=gio)
    job_id = store.submit("an", {}).id
    chen_ngang = []

    def handler(job):
        for _ in range(5):  # 100 giây làm việc với lease 30 giây
            gio.t += 20
            assert store.extend(job, 30)
            chen_ngang.append(run_once(khac, lambda j: "của w2", "w2"))
        return "xong"

    run_once(store, handler, "w1", lease_s=30)
    job = store.get(job_id, "an")
    assert (job.status, job.attempt, job.result) == ("done", 1, "xong")
    assert chen_ngang == [False] * 5


def test_extend_is_refused_once_the_turn_is_lost(path, gio):
    store = JobStore(path, now=gio)
    job_id = store.submit("an", {}).id
    cu = store.claim("w1", lease_s=30)
    gio.t += 31
    moi = store.claim("w2", lease_s=30)
    assert store.extend(cu, 1000) is False
    assert store.get(job_id, "an").lease_until == moi.lease_until
    assert store.finish(moi, 1) is True
    assert store.extend(moi, 30) is False


def test_one_minute_outage_does_not_fail_the_queue(path, gio):
    random.seed(0)
    store = JobStore(path, now=gio)
    ids = [store.submit("an", {}).id for _ in range(20)]
    bat_dau = gio.t

    def handler(job):
        if gio.t < bat_dau + 60:
            raise ConnectionError("dịch vụ phía sau đang hỏng")
        return "ok"

    while gio.t < bat_dau + 3600:
        if not run_once(store, handler, "w"):
            if all(store.get(i, "an").status != "queued" for i in ids):
                break
            gio.t += 10
    assert [store.get(i, "an").status for i in ids] == ["done"] * 20


@pytest.mark.parametrize("ket_qua", [{1, 2}, float("nan"), "\ud800"])
def test_result_that_cannot_be_served_fails_the_job_not_the_worker(path, ket_qua):
    store = JobStore(path)
    job_id = store.submit("an", {}).id
    assert run_once(store, lambda j: ket_qua, "w") is True
    job = store.get(job_id, "an")
    assert (job.status, job.attempt, job.result) == ("failed", 1, None)


@pytest.mark.parametrize("loi, trang_thai", [
    (LoiHTTP(400), "failed"), (LoiHTTP(404), "failed"), (ValueError(), "failed"), (KeyError("x"), "failed"),
    (LoiHTTP(429), "queued"), (LoiHTTP(503), "queued"), (ConnectionError(), "queued"),
    (RuntimeError(), "queued"), (json.JSONDecodeError("x", "", 0), "queued"),
])
def test_only_permanent_errors_fail_on_the_first_try(path, loi, trang_thai):
    store = JobStore(path)
    job_id = store.submit("an", {}).id

    def handler(job):
        raise loi

    run_once(store, handler, "w")
    assert store.get(job_id, "an").status == trang_thai


def test_endless_worker_stops_cleanly_on_ctrl_c_and_survives_a_busy_store(path, gio):
    store = JobStore(path, now=gio)
    job_id = store.submit("an", {}).id
    lan = []

    def claim_ban(worker, lease_s):
        lan.append(1)
        if len(lan) == 1:
            raise sqlite3.OperationalError("database is locked")
        return JobStore.claim(store, worker, lease_s)

    store.claim = claim_ban

    def handler(job):
        raise KeyboardInterrupt  # người dùng bấm Ctrl+C giữa chừng

    assert chay_mai(store, handler, "w", nghi=0) is None
    assert len(lan) == 2
    assert store.get(job_id, "an").status == "running"  # hết lease thì worker khác nhận lại


@pytest.mark.parametrize("handler_tra_ve", [False, True])
def test_failed_handler_logs_type_and_location_but_not_the_message(path, caplog, handler_tra_ve):
    store = JobStore(path)
    job_id = store.submit("an", {}).id
    rieng = "-".join(["DỮ", "LIỆU", "RIÊNG"])  # ghép lúc chạy: dòng code trong traceback không chứa nó

    def handler(job):
        if handler_tra_ve:
            return {rieng}  # kết quả không thành JSON được
        raise KeyError(rieng)

    with caplog.at_level(logging.ERROR, logger="ch06.worker"):
        run_once(store, handler, "w")
    assert f"job={job_id} lượt=1 lỗi {'TypeError' if handler_tra_ve else 'KeyError'}" in caplog.text
    assert 'File "' in caplog.text and ("worker.py" if handler_tra_ve else "test_store.py") in caplog.text
    assert rieng not in caplog.text
