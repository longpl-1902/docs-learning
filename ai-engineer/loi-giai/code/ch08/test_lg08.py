import numpy as np
import pytest

from lg08_brier import check_brier, qua_tu_tin
from lg08_canary import dung_ban_moi, xo
from lg08_mau_200 import make_logs, thu
from lg08_nhan_tre import (CHANGE_DAY, DAYS, acc_theo_ngay_du_doan, acc_theo_nhan_da_ve, first_alert,
                           simulate)
from lg08_psi import CUR, REF, terms
from lg08_trace import tao_trace
from slo import error_budget  # các module lg08_ ở trên đã thêm code/ch08 vào sys.path
from tracing import span_cost


def test_budget():
    assert error_budget(0.995, 28) == pytest.approx(201.6)


def test_psi_by_hand():
    assert sum(t for _, _, t in terms(REF, CUR)) == pytest.approx(0.1 * np.log(2) + 0.1 * np.log(4 / 3))


def test_slowest_step_is_not_the_most_expensive():
    _, *steps = tao_trace().spans
    assert max(steps, key=lambda s: s.duration).name == "tool:doc_file"
    assert max(steps, key=span_cost).name == "goi_model"


def test_canary_is_stable_and_monotonic():
    users = [f"u{i}" for i in range(20_000)]
    five = {u for u in users if dung_ban_moi(u, 5, "s")}
    assert 0.043 < len(five) / len(users) < 0.057
    assert five <= {u for u in users if dung_ban_moi(u, 20, "s")}
    assert not any(dung_ban_moi(u, 0, "s") for u in users)
    assert all(dung_ban_moi(u, 100, "s") for u in users)
    assert any(xo(u, "s") != xo(u, "t") for u in users[:10])


def test_canary_bucket_is_the_same_in_another_process():
    import subprocess
    import sys
    from pathlib import Path

    code = "from lg08_canary import xo; print(xo('u1', 's'))"
    run = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent, capture_output=True, text=True,
                         check=True, timeout=60)
    assert int(run.stdout) == xo("u1", "s")


def test_brier_gate():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 4000)
    y = (rng.random(4000) < p).astype(int)
    assert check_brier(y, p, p).ok
    worse = qua_tu_tin(p)
    assert ((worse > 0.5) == (p > 0.5)).all()  # accuracy không đổi
    assert not check_brier(y, p, worse).ok
    assert check_brier(y, worse, p).ok  # tốt lên thì không được chặn


def test_delayed_labels():
    days, baseline = simulate()
    alert = first_alert(days, baseline, lambda d, t: (r := acc_theo_ngay_du_doan(d, t)) and r[1])
    assert alert is not None and CHANGE_DAY + 14 <= alert < DAYS
    early, _ = simulate(delay_pos=2, delay_neg=14)
    today = CHANGE_DAY - 1
    assert acc_theo_nhan_da_ve(early, today) < acc_theo_ngay_du_doan(early, today)[1] - 0.05


def test_sampling_200():
    logs = make_logs()
    truth = np.mean([r["dung"] for r in logs])
    even, heavy = thu(logs, 1, 100), thu(logs, 49, 100)
    assert abs(even[1] - truth) < 0.01 and abs(heavy[1] - truth) < 0.01
    assert heavy[3] > 2 * even[3]  # lấy dư nhiều: nhiều ca sai để đọc hơn
    assert heavy[2] > even[2]  # nhưng ước lượng tổng thể dao động hơn
