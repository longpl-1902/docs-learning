import pytest
import torch
from bpe import BPE, SAMPLE
from gpt import GPT, loss_fn, make_data
from lora import LoRALinear, add_lora, still_subtracts

torch.manual_seed(0)
model = GPT().eval()
idx = torch.randint(0, 13, (4, 9))


def test_bpe_roundtrip_even_for_unseen_text():
    tok = BPE().train(SAMPLE, 300)
    for s in ["Mô hình", "chưa từng thấy ≠ 🙂", ""]:
        assert tok.decode(tok.encode(s)) == s


def test_future_tokens_never_change_past_logits():
    changed = idx.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 13
    a, b = model(idx)[0], model(changed)[0]
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-6)
    assert not torch.allclose(a[:, 5:], b[:, 5:], atol=1e-3)


def test_kv_cache_equals_full_forward():
    full, _ = model(idx)
    out, caches = model(idx[:, :4])
    outs = [out]
    for t in range(4, 9):
        out, caches = model(idx[:, t : t + 1], caches)
        outs.append(out)
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-5)


def test_train_and_test_do_not_overlap():
    tr, te = make_data("+")
    assert not set(map(tuple, tr.tolist())) & set(map(tuple, te.tolist()))


@pytest.mark.parametrize("op", ["+", "-"])
def test_swapped_pairs_stay_on_same_side(op):
    """a op b ở test thì b op a cũng ở test, nếu không model đã thấy đáp án khi train."""
    tr, te = make_data(op)
    sides = [{(tuple(r[:2]), tuple(r[3:5])) for r in d.tolist()} for d in (tr, te)]
    assert all((b, a) in side for side in sides for a, b in side)
    assert len(tr) + len(te) == len(sides[0]) + len(sides[1]) == 10_000


def test_add_and_sub_data_are_aligned():
    """Phép đo "đổi dấu" cần hàng thứ i của hai bộ dữ liệu cùng một cặp (a, b)."""
    for add, sub in zip(make_data("+"), make_data("-")):
        assert torch.equal(add[:, [0, 1, 3, 4]], sub[:, [0, 1, 3, 4]])


def test_still_subtracts_counts_only_differing_answers():
    add, sub = make_data("+")[1][:200], make_data("-")[1][:200]

    class AlwaysSubtract(torch.nn.Module):
        def generate(self, idx, n):
            return answers

    differ = (add[:, 6:] != sub[:, 6:]).any(1)
    answers = sub[differ]
    assert still_subtracts(AlwaysSubtract(), add, sub) == 1.0


def test_loss_ignores_prompt_tokens():
    batch = make_data("+")[0][:8]
    logits, _ = model(batch[:, :-1])
    manual = torch.nn.functional.cross_entropy(logits[:, 5:].flatten(0, 1), batch[:, 6:].flatten())
    assert torch.allclose(manual, loss_fn(model, batch))


def test_lora_starts_as_identity_and_merges_exactly():
    m = GPT().eval()
    before = m(idx)[0]
    params = add_lora(m)
    assert torch.allclose(m(idx)[0], before)
    assert all(p.requires_grad for p in params)
    layer = LoRALinear(torch.nn.Linear(6, 5))
    torch.nn.init.normal_(layer.B)
    x = torch.randn(3, 6)
    assert torch.allclose(layer(x), layer.merged()(x), atol=1e-6)
