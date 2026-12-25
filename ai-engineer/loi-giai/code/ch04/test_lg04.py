import numpy as np
import torch
import torch.nn as nn
from lg04_adam import compare
from lg04_autograd_ops import Tensor
from lg04_batchnorm import BatchNorm
from lg04_bugs import run as run_bug
from lg04_no_zero_grad import run
from lg04_residual import first_layer_grad_norm
from train_digits import SmallCNN


def test_tanh_exp_mean_match_pytorch():
    x = np.random.default_rng(0).normal(size=(4, 3))
    a = Tensor(x)
    (a.tanh().exp() * a).mean().backward()  # a dùng hai lần
    t = torch.tensor(x, requires_grad=True)
    (torch.tanh(t).exp() * t).mean().backward()
    assert np.allclose(a.grad, t.grad.numpy())


def test_smallcnn_parameter_count():
    counts = [sum(p.numel() for p in m.parameters()) for m in SmallCNN().children() if list(m.parameters())]
    assert counts == [160, 4640, 1290] and sum(counts) == 6090


def test_missing_zero_grad_hurts():
    ok, clipped, raw = run(True, epochs=3), run(False, epochs=3), run(False, clip=False, epochs=3)
    assert raw[-1][0] > ok[-1][0]
    assert clipped[-1][2] <= 1.0 + 1e-6 < raw[-1][2]  # clip co gradient cũ tại chỗ


def test_adam_matches_pytorch_every_step():
    assert max(compare()) < 1e-10


def test_batchnorm_matches_pytorch():
    torch.manual_seed(0)
    ours, ref = BatchNorm(4), nn.BatchNorm1d(4)
    for _ in range(5):
        x = torch.randn(8, 4) * 2 + 1
        a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
        out_a, out_b = ours(a), ref(b)
        assert torch.allclose(out_a, out_b, atol=1e-5)
        (out_a**3).sum().backward()
        (out_b**3).sum().backward()
        assert torch.allclose(a.grad, b.grad, atol=1e-3)
    assert torch.allclose(ours.running_mean, ref.running_mean)
    assert torch.allclose(ours.running_var, ref.running_var)
    ours.eval(), ref.eval()
    assert torch.allclose(ours(x), ref(x), atol=1e-5)


def test_skip_connection_keeps_first_layer_gradient():
    assert first_layer_grad_norm(residual=True)[0] > 1e3 * first_layer_grad_norm(residual=False)[0]


def test_label_shuffle_bug_stays_near_chance():
    assert run_bug("shuffle", epochs=2)[1] < 0.3
