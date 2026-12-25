import torch
from lg05_common import build, make_data, rope
from lg05_forward_answer import first_step_reaching, forward_order
from lg05_minus_embedding import OneTokenDelta
from lg05_mix import mix
from lg05_no_mask import cache_matches, future_leaks
from lg05_no_scale import max_weight
from lg05_sampling import filtered_probs, generate


def test_flex_attention_matches_chapter_model_by_default():
    from gpt import GPT

    idx = torch.randint(0, 13, (2, 9))
    torch.manual_seed(0)
    ref = GPT().eval()
    assert torch.allclose(build().eval()(idx)[0], ref(idx)[0])


def test_missing_scale_saturates_softmax():
    assert max_weight(64, False) > 2 * max_weight(64, True)


def test_cache_check_catches_wrong_position():
    """Xoay mọi token theo vị trí 0 khi dùng cache phải bị phát hiện."""
    import lg05_common

    model, good = build(use_rope=True), lg05_common.rope
    lg05_common.rope = lambda x, start: good(x, 0)
    try:
        assert not cache_matches(model)
    finally:
        lg05_common.rope = good


def test_missing_mask_is_caught():
    assert not future_leaks(build()) and cache_matches(build())
    broken = build(causal=False)
    assert future_leaks(broken) and not cache_matches(broken)


def test_kv_cache_memory():
    gib = 2 * 80 * 8 * 128 * 32_000 * 2 / 2**30
    assert round(gib, 2) == 9.77 and round(50 * gib) == 488


def test_forward_order_only_flips_answer():
    data = make_data("+")[0][:5]
    out = forward_order(data)
    assert torch.equal(out[:, :6], data[:, :6]) and torch.equal(out[:, 6:], data[:, 6:].flip(1))
    assert first_step_reaching([(50, 1.0, 0.2), (100, 0.1, 0.96)]) == 100


def test_rope_keeps_kv_cache_and_causality():
    model = build(use_rope=True)
    assert cache_matches(model) and not future_leaks(model)


def test_rope_depends_only_on_relative_position():
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(1, 1, 1, 32, generator=g), torch.randn(1, 1, 1, 32, generator=g)
    near = (rope(q, 5) * rope(k, 2)).sum()
    far = (rope(q, 105) * rope(k, 102)).sum()
    assert torch.allclose(near, far, atol=1e-3)
    assert not torch.allclose(near, (rope(q, 5) * rope(k, 4)).sum(), atol=1e-3)


def test_top_p_and_temperature():
    logits = torch.tensor([[0.5, 0.3, 0.15, 0.05]]).log()
    assert torch.allclose(filtered_probs(logits, top_p=0.7), torch.tensor([[0.625, 0.375, 0.0, 0.0]]))
    assert torch.allclose(filtered_probs(logits, top_p=0.01), torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    assert torch.allclose(filtered_probs(logits), logits.exp())
    assert filtered_probs(logits, temperature=0.1)[0, 0] > 0.99


def test_greedy_sampling_equals_generate():
    model = build().eval()
    idx = make_data("+")[0][:4, :6]
    assert torch.equal(generate(model, idx, 3, temperature=0), model.generate(idx, 3))


def test_mix_share():
    add, sub = make_data("+")[0], make_data("-")[0]
    data = mix(sub, add, 0.2)
    assert abs((len(data) - len(sub)) / len(data) - 0.2) < 1e-3


def test_only_one_token_embedding_changes():
    base = torch.nn.Embedding(13, 8)
    wrapped = OneTokenDelta(base, 11)
    with torch.no_grad():
        wrapped.delta.fill_(1.0)
    idx = torch.arange(13)
    changed = (wrapped(idx) - base(idx)).abs().sum(-1) > 0
    assert changed.nonzero().flatten().tolist() == [11]
