import numpy as np
import pytest
from eval_stats import (aa_false_alarm, cohen_kappa, corrected_rate, corrected_rate_ci,
                        mcnemar_exact, paired_bootstrap, paired_sample_size, simulate_judge,
                        simulated_power, wilson)
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score


def test_wilson_stays_inside_unit_interval():
    lo, hi = wilson(20, 20)
    assert 0.8 < lo < 1 and hi == pytest.approx(1)


def test_paired_bootstrap_direction_and_zero():
    a, b = np.r_[np.ones(60), np.zeros(40)], np.r_[np.ones(30), np.zeros(70)]
    diff, lo, hi = paired_bootstrap(a, b)
    assert diff == pytest.approx(0.3) and 0 < lo < diff < hi
    assert paired_bootstrap(a, a) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("disagree,delta,n", [(0.10, 0.03, 870), (0.15, 0.05, 469), (0.20, 0.02, 3923)])
def test_sample_size_and_power(disagree, delta, n):
    assert paired_sample_size(disagree, delta) == n
    assert simulated_power(n, disagree, delta) == pytest.approx(0.80, abs=0.04)


def test_exact_power_is_lower_and_matches_mcnemar_exact():
    assert simulated_power(312, 0.10, 0.05, exact=True) < simulated_power(312, 0.10, 0.05)
    counts = np.random.default_rng(0).multinomial(100, [0.15, 0.05, 0.8], size=200)
    hits = [mcnemar_exact(np.repeat([1, 0, 1], c), np.repeat([0, 1, 1], c)) < 0.05 for c in counts]
    assert simulated_power(100, 0.2, 0.1, trials=200, exact=True) == np.mean(hits)


def test_sample_size_rejects_impossible_input():
    for disagree, delta in [(0.1, 0.2), (0.1, 0.0)]:
        with pytest.raises(ValueError):
            paired_sample_size(disagree, delta)


def test_aa_false_alarm_rate():
    boot, mc = aa_false_alarm(trials=1000)
    assert 0.02 <= boot <= 0.09
    assert mc <= 0.05 + 0.01  # kiểm định chính xác thiên về thận trọng


def test_kappa_matches_sklearn():
    rng = np.random.default_rng(0)
    for k in (2, 4):
        a = rng.integers(0, k, 200)
        b = np.where(rng.random(200) < 0.7, a, rng.integers(0, k, 200))
        assert cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))


def test_mcnemar_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.random(80) < 0.8, rng.random(80) < 0.7
        only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
        assert mcnemar_exact(a, b) == pytest.approx(binomtest(only_a, only_a + only_b).pvalue)
    assert mcnemar_exact([1, 0], [1, 0]) == 1.0


def test_corrected_rate():
    assert corrected_rate(0.75, 0.9, 0.6) == pytest.approx(0.70)
    assert corrected_rate(0.1, 0.9, 0.6) == 0.0 and corrected_rate(0.99, 0.9, 0.9) == 1.0
    with pytest.raises(ValueError):
        corrected_rate(0.5, 0.5, 0.5)


def test_corrected_rate_is_closer_to_truth_on_average():
    rng = np.random.default_rng(0)
    raw, fixed = [], []
    for seed in range(300):
        judge_all, judge_gold, human_gold = simulate_judge(rng)
        point, lo, hi = corrected_rate_ci(judge_all, judge_gold, human_gold, n_boot=500, seed=seed)
        assert lo <= point <= hi
        raw.append(judge_all.mean())
        fixed.append(point)
    assert abs(np.mean(fixed) - 0.7) < abs(np.mean(raw) - 0.7)
