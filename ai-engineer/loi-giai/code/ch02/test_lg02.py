import numpy as np
from lg02_learning_rate import descend
from lg02_mse_grad import mse, mse_grad, numerical_grad, rel_error
from lg02_nhieu_lan import false_alarms


def test_mse_gradient():
    rng = np.random.default_rng(1)
    X, y, w = rng.normal(size=(20, 3)), rng.normal(size=20), rng.normal(size=3)
    assert rel_error(mse_grad(w, X, y), numerical_grad(lambda v: mse(v, X, y), w)) < 1e-7


def test_threshold_is_point_two():
    assert abs(descend(0.19)) < 1e-3
    assert abs(descend(0.2)) == 1.0
    assert abs(descend(0.21)) > 1e3


def test_false_alarm_rate_is_near_five_percent():
    assert 0.02 < false_alarms(200, n_boot=1000) / 200 < 0.10
