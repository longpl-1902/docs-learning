import numpy as np
import torch
from autograd import Tensor
from init_demo import layer_stds
from train_digits import Config, SmallCNN, load, overfit_one_batch, train


def test_autograd_matches_pytorch():
    rng = np.random.default_rng(0)
    X, W1, b, W2 = (rng.normal(size=s) for s in [(8, 5), (5, 7), (7,), (7, 3)])
    y = rng.integers(0, 3, 8)

    a = [Tensor(v) for v in (W1, b, W2)]
    h = (Tensor(X) @ a[0] + a[1]).relu()
    ((h * h) @ a[2]).cross_entropy(y).backward()  # h dùng hai lần: gradient phải cộng dồn

    t = [torch.tensor(v, requires_grad=True) for v in (W1, b, W2)]
    ht = torch.relu(torch.tensor(X) @ t[0] + t[1])
    torch.nn.functional.cross_entropy((ht * ht) @ t[2], torch.tensor(y)).backward()
    for ours, ref in zip(a, t):
        assert np.allclose(ours.grad, ref.grad.numpy())


def test_he_init_keeps_signal_alive():
    assert layer_stds(0.01)[-1] < 1e-10
    assert 0.1 < layer_stds((2 / 256) ** 0.5)[-1] < 10


def test_model_can_memorise_one_batch():
    torch.manual_seed(0)
    (X, y), *_ = load(0)
    assert overfit_one_batch(SmallCNN(p_drop=0.0), X[:32], y[:32])[1] == 1.0


def test_training_is_reproducible():
    cfg = Config(max_epochs=2)
    a, b = train(cfg, verbose=False), train(cfg, verbose=False)
    assert a[1] == b[1] and a[2] == b[2]
