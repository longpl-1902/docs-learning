import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gate import check, check_security

rng = np.random.default_rng(0)
Y = rng.integers(0, 2, 4000)
OLD = np.where(rng.random(4000) < 0.15, 1 - Y, Y)  # đúng khoảng 85%
SLICE = np.arange(4000) < 400


def flip(pred, mask):
    return np.where(mask, 1 - pred, pred)


def failed(findings):
    return [f.name for f in findings if not f.ok]


def test_identical_models_pass():
    assert failed(check(Y, OLD, OLD, {"lat": SLICE})) == []


def test_worse_model_is_blocked():
    worse = flip(OLD, (OLD == Y) & (rng.random(4000) < 0.05))
    assert "tong_the" in failed(check(Y, OLD, worse, {}))


def test_better_on_average_but_broken_slice_is_blocked():
    better = np.where(~SLICE & (rng.random(4000) < 0.5), Y, OLD)
    broken = np.where(SLICE & (rng.random(4000) < 0.2), 1 - Y, better)
    assert (broken == Y).mean() > (OLD == Y).mean()
    assert failed(check(Y, OLD, broken, {"lat": SLICE})) == ["lat"]


def test_tiny_slice_warns_instead_of_blocking():
    tiny = np.arange(4000) < 20
    finding = check(Y, OLD, flip(OLD, tiny & (OLD == Y)), {"nho": tiny})[1]
    assert finding.ok and finding.status == "CẢNH BÁO"


def test_too_few_discordant_pairs_is_a_warning_not_a_pass():
    statuses = [f.status for f in check(Y, OLD, OLD, {"lat": SLICE})]
    assert statuses == ["CẢNH BÁO", "CẢNH BÁO"]
    changed = np.where(np.arange(4000) < 40, Y, OLD)
    changed = flip(changed, (np.arange(4000) >= 3960) & (OLD == Y))
    assert check(Y, OLD, changed, {})[0].status == "ĐẠT"


def test_one_security_failure_blocks():
    cases = {f"ca{i}": True for i in range(100)}
    ok = check_security(cases)
    assert ok.ok and "3.0%" in ok.detail  # 0/100 vẫn chưa phải 0%: cận trên 1 - 0.05^(1/100)
    bad = check_security(cases | {"ca7": False})
    assert not bad.ok and "ca7" in bad.detail
    assert not check_security({}).ok


@pytest.mark.parametrize("candidate, code, blocked", [
    ("good", 0, None), ("bad", 1, "tong_the"), ("unsafe", 1, "bao_mat"),
])
def test_exit_code(candidate, code, blocked):
    run = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("gate.py")), "--candidate", candidate],
        capture_output=True, encoding="utf-8", env=os.environ | {"PYTHONUTF8": "1"}, timeout=60,
    )
    assert "Traceback" not in run.stderr, run.stderr  # lỗi code cũng cho mã 1, đừng nhầm là "chặn"
    assert run.returncode == code, run.stdout
    if blocked:
        assert f"[CHẶN] {blocked}" in run.stdout
    else:
        assert "[CHẶN]" not in run.stdout
