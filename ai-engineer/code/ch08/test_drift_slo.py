import numpy as np
import pytest

from drift import ks_report, psi, psi_ty_le
from slo import budget_used, burn_rate, error_budget, multiwindow_alert
from train_model import make_data, train


def test_psi_matches_hand_computation():
    assert psi_ty_le([0.5, 0.3, 0.2], [0.4, 0.3, 0.3]) == pytest.approx(0.062861, abs=1e-6)


def test_aa_is_quiet_for_most_seeds():
    alarms = 0
    for seed in range(20):
        ref, _ = make_data(2000, seed=2 * seed)
        cur, _ = make_data(2000, seed=2 * seed + 1)
        alarms += any(r["drift"] for r in ks_report(ref, cur, 0.05))
        assert max(psi(ref[c], cur[c]) for c in ref) < 0.1
    assert alarms <= 3


def test_input_shift_is_flagged_only_where_it_happened():
    ref, _ = make_data(5000, seed=1)
    cur, _ = make_data(5000, seed=2, shift=0.6)
    flagged = {r["feature"] for r in ks_report(ref, cur) if r["drift"]}
    assert flagged == {"do_phuc_tap", "so_doi_tuong_nghin"}
    assert all(psi(ref[c], cur[c]) > 0.25 for c in flagged)


def test_concept_drift_hides_from_input_monitoring():
    model, _ = train(0)
    ref, yref = make_data(5000, seed=1)
    cur, ycur = make_data(5000, seed=2, concept=True)
    assert max(psi(ref[c], cur[c]) for c in ref) < 0.1
    assert (model.predict(cur) == ycur).mean() < (model.predict(ref) == yref).mean() - 0.1


def test_budget_and_burn_rate_numbers():
    assert error_budget(0.999, 30) == pytest.approx(43.2)
    assert budget_used(14.4, 1) == pytest.approx(0.02)
    assert burn_rate(2, 1000, 0.999) == pytest.approx(2)
    assert burn_rate(0, 0, 0.999) == 0


def series(bad_rate, minutes, healthy=3 * 1440):
    bad = np.concatenate([np.zeros(healthy), np.full(minutes, bad_rate * 1000)])
    return bad, np.full(len(bad), 1000)


def test_short_outage_pages_and_stops_after_recovery():
    bad, total = series(0.5, 10)
    assert "page nhanh (1h & 5m)" in multiwindow_alert(bad, total, 0.999)
    recovered = np.concatenate([bad, np.zeros(10)])
    assert "page nhanh (1h & 5m)" not in multiwindow_alert(recovered, np.full(len(recovered), 1000), 0.999)


def test_slow_leak_opens_a_ticket_but_never_pages():
    bad, total = series(0.002, 3 * 1440)
    assert multiwindow_alert(bad, total, 0.999) == ["ticket (3d & 6h)"]


@pytest.mark.parametrize("share", [1.0, 0.4])
def test_missing_values_raise_a_warning_instead_of_looking_fine(share):
    ref, _ = make_data(3000, seed=1)
    cur, _ = make_data(3000, seed=2)
    cur.loc[cur.sample(frac=share, random_state=0).index, "ngay_con_lai"] = np.nan
    row = {r["feature"]: r for r in ks_report(ref, cur)}["ngay_con_lai"]
    assert row["drift"] and row["thieu_bat_thuong"]
    assert row["thieu_cur"] == pytest.approx(share) and row["thieu_ref"] == 0


def test_one_missing_value_does_not_blind_the_tests():
    ref, _ = make_data(3000, seed=1)
    cur, _ = make_data(3000, seed=2, shift=0.6)
    cur.loc[0, "do_phuc_tap"] = np.nan
    row = {r["feature"]: r for r in ks_report(ref, cur)}["do_phuc_tap"]
    assert row["drift"] and row["ks_bao"] and not row["thieu_bat_thuong"]
    assert psi(ref["do_phuc_tap"], cur["do_phuc_tap"]) == pytest.approx(
        psi(ref["do_phuc_tap"], cur["do_phuc_tap"].dropna()))
