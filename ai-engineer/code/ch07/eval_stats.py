"""Thống kê cho eval: khoảng tin cậy, so sánh theo cặp, cỡ mẫu và hiệu chỉnh judge.

Mọi số liệu ở đây đến từ mô phỏng, không gọi model thật.

Chạy:  python code/ch07/eval_stats.py
"""
from math import ceil, comb, sqrt
from statistics import NormalDist

import numpy as np
from scipy.stats import binom


def wilson(k, n, z=1.96):
    """Khoảng Wilson: dùng được cả khi n nhỏ hoặc tỷ lệ gần 0 hay 1."""
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


def paired_bootstrap(a, b, n_boot=10_000, seed=0):
    """(diff, lo, hi) của trung bình a - b, khoảng 95%. a[i] và b[i] là cùng một câu."""
    d = np.asarray(a, float) - np.asarray(b, float)
    # Rút n hiệu có hoàn lại = rút multinomial trên số lần xuất hiện của từng giá trị.
    values, counts = np.unique(d, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(len(d), counts / len(d), size=n_boot)
    lo, hi = np.quantile(draws @ values / len(d), [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def mcnemar_exact(a, b):
    """p-value hai phía, chỉ nhìn các câu mà đúng/sai của a và b khác nhau."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2**n)


def cohen_kappa(a, b):
    """Mức đồng thuận giữa hai người chấm, đã trừ phần trùng do may rủi."""
    a, b = np.asarray(a), np.asarray(b)
    agree = np.mean(a == b)
    chance = sum(np.mean(a == c) * np.mean(b == c) for c in np.union1d(a, b))
    return float("nan") if chance == 1 else float((agree - chance) / (1 - chance))


def paired_sample_size(disagree, delta, alpha=0.05, power=0.8):
    """Số câu cần để thấy chênh delta, khi hai hệ bất đồng trên tỷ lệ disagree số câu."""
    if not 0 < abs(delta) <= disagree <= 1:
        raise ValueError("cần 0 < |delta| <= disagree <= 1")
    z_a = NormalDist().inv_cdf(1 - alpha / 2)
    z_b = NormalDist().inv_cdf(power)
    return ceil((z_a * sqrt(disagree) + z_b * sqrt(disagree - delta**2)) ** 2 / delta**2)


def corrected_rate(observed, sens, spec):
    """Tỷ lệ đạt thật, suy từ tỷ lệ judge báo và độ nhạy, độ đặc hiệu của judge."""
    if sens + spec <= 1:
        raise ValueError("sens + spec <= 1: judge không hơn đoán mò, không hiệu chỉnh được")
    return min(1.0, max(0.0, (observed + spec - 1) / (sens + spec - 1)))


def corrected_rate_ci(judge_all, judge_gold, human_gold, n_boot=10_000, seed=0):
    """(ước lượng, lo, hi). Bootstrap cả tập judge chấm lẫn tập có nhãn người.

    Mẫu bootstrap thiếu một lớp hoặc có sens + spec <= 1 thì bị bỏ.
    """
    judge_all = np.asarray(judge_all, bool)
    judge_gold, human_gold = np.asarray(judge_gold, bool), np.asarray(human_gold, bool)
    tp, fn = np.sum(human_gold & judge_gold), np.sum(human_gold & ~judge_gold)
    tn, fp = np.sum(~human_gold & ~judge_gold), np.sum(~human_gold & judge_gold)
    if tp + fn == 0 or tn + fp == 0:
        raise ValueError("tập vàng phải có cả câu đạt và câu không đạt")
    point = corrected_rate(judge_all.mean(), tp / (tp + fn), tn / (tn + fp))

    rng = np.random.default_rng(seed)
    rates = []
    for _ in range(n_boot):
        # Rút lại các câu vàng theo cặp: nhãn người và nhãn judge của một câu đi cùng nhau.
        i = rng.integers(0, len(human_gold), len(human_gold))
        human, judge = human_gold[i], judge_gold[i]
        if human.all() or not human.any():
            continue
        sens, spec = judge[human].mean(), (~judge[~human]).mean()
        if sens + spec <= 1:
            continue
        # Rút lại judge_all: chỉ cần số câu đạt, tức một lần rút nhị thức.
        observed = rng.binomial(len(judge_all), judge_all.mean()) / len(judge_all)
        rates.append(corrected_rate(observed, sens, spec))
    if not rates:
        raise ValueError("không mẫu bootstrap nào hiệu chỉnh được")
    lo, hi = np.quantile(rates, [0.025, 0.975])
    return point, float(lo), float(hi)


def simulated_power(n, disagree, delta, trials=20_000, seed=0, exact=False):
    """Tỷ lệ lần phát hiện được chênh lệch: kiểm định z, hoặc McNemar chính xác."""
    p = [(disagree + delta) / 2, (disagree - delta) / 2, 1 - disagree]
    up, down, _ = np.random.default_rng(seed).multinomial(n, p, size=trials).T
    if exact:
        # Cùng p-value với mcnemar_exact, nhưng tính cho cả mảng một lúc.
        p_value = np.minimum(1, 2 * binom.cdf(np.minimum(up, down), up + down, 0.5))
        return float(np.mean(p_value < 0.05))
    z = np.abs(up - down) / np.sqrt(np.maximum(up + down, 1))
    return float(np.mean(z > NormalDist().inv_cdf(0.975)))


def aa_false_alarm(n=200, disagree=0.2, trials=2000, n_boot=2000, seed=0):
    """A/A: hai hệ giỏi như nhau. Trả tỷ lệ báo 'khác nhau' của bootstrap và McNemar."""
    rng = np.random.default_rng(seed)
    p = [disagree / 2, disagree / 2, 1 - disagree]
    boot = mc = 0
    for t, counts in enumerate(rng.multinomial(n, p, size=trials)):
        a = np.repeat([1, 0, 1], counts)
        b = np.repeat([0, 1, 1], counts)
        _, lo, hi = paired_bootstrap(a, b, n_boot, seed=t)
        boot += lo > 0 or hi < 0
        mc += mcnemar_exact(a, b) < 0.05
    return boot / trials, mc / trials


def simulate_judge(rng, true_rate=0.7, sens=0.9, spec=0.6, n_all=2000, n_gold=200):
    """(judge_all, judge_gold, human_gold) giả lập."""
    p_cell = [(1 - true_rate) * spec, (1 - true_rate) * (1 - spec),
              true_rate * (1 - sens), true_rate * sens]
    cells = rng.multinomial(n_gold, p_cell)
    human_gold = np.repeat([False, False, True, True], cells)
    judge_gold = np.repeat([False, True, False, True], cells)
    k = rng.binomial(n_all, p_cell[1] + p_cell[3])
    return np.arange(n_all) < k, judge_gold, human_gold


if __name__ == "__main__":
    print("Cỡ mẫu khi so theo cặp (alpha=0,05, lực 80%); lực kiểm lại bằng mô phỏng")
    print("Công thức dành cho kiểm định z; McNemar chính xác thận trọng hơn nên cần thêm câu")
    print("bất đồng  chênh   số câu  lực z  lực McNemar chính xác")
    for psi, d in [(0.10, 0.03), (0.10, 0.05), (0.15, 0.05), (0.20, 0.05), (0.20, 0.02)]:
        n = paired_sample_size(psi, d)
        print(f"{psi:8.0%}  {d:5.0%}  {n:7d}  {simulated_power(n, psi, d):5.1%}  "
              f"{simulated_power(n, psi, d, exact=True):21.1%}")

    lo, hi = wilson(32, 40)
    print(f"\nWilson cho 32/40 câu đạt: [{lo:.1%}, {hi:.1%}]")

    boot, mc = aa_false_alarm()
    print("\nA/A mô phỏng: 200 câu, bất đồng 20%, 2000 lần, hai hệ giỏi như nhau")
    print(f"báo 'khác nhau': bootstrap theo cặp {boot:.1%}  McNemar chính xác {mc:.1%}")

    print("\nJudge mô phỏng: tỷ lệ thật 70%, sens 0,9, spec 0,6; judge chấm 2000 câu, người chấm 200 câu")
    judge_all, judge_gold, human_gold = simulate_judge(np.random.default_rng(0))
    point, lo, hi = corrected_rate_ci(judge_all, judge_gold, human_gold)
    print(f"một lần: judge báo {judge_all.mean():.1%}  hiệu chỉnh {point:.1%}  95% CI=[{lo:.1%}, {hi:.1%}]")

    rng = np.random.default_rng(1)
    estimates = {"judge thô": [], "hiệu chỉnh": [], "chỉ 200 nhãn người": [], "hiệu số": []}
    for _ in range(2000):
        judge_all, judge_gold, human_gold = simulate_judge(rng)
        sens = judge_gold[human_gold].mean()
        spec = (~judge_gold[~human_gold]).mean()
        estimates["judge thô"].append(judge_all.mean())
        estimates["hiệu chỉnh"].append(corrected_rate(judge_all.mean(), sens, spec))
        estimates["chỉ 200 nhãn người"].append(human_gold.mean())
        # Hiệu số: tỷ lệ người chấm, cộng độ lệch của judge_all so với judge trên tập vàng.
        estimates["hiệu số"].append(human_gold.mean() + judge_all.mean() - judge_gold.mean())
    for name, v in estimates.items():
        v = np.array(v)
        print(f"2000 lần, {name:18s}: trung bình {v.mean():.1%}  độ lệch chuẩn {v.std():.1%}  "
              f"sai số tuyệt đối trung bình {np.abs(v - 0.7).mean():.1%}")
    print("Ở đây corrected_rate hết lệch nhưng sai số lớn hơn việc chỉ dùng 200 nhãn người. Nó đáng thử khi judge\n"
          "rất tốt, tập vàng cố ý lấy lệch theo nhãn thật (không theo kết quả của judge), hoặc dùng lại sens/spec\n"
          "cho nhiều lần chạy.")
