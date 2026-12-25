from types import SimpleNamespace

import pytest

from cost import cached_cost, cost, uncached_cost
from guardrail import MAX_CHARS, an_toan_html, che_du_lieu, loc_lien_ket

OK = ["example.com"]


def test_script_is_escaped():
    assert an_toan_html('<script>alert("x")</script>') == "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"


@pytest.mark.parametrize("text", [
    "![x](https://evil.test/p.png?d=bimat)",
    "[bấm](https://evil.test/?d=bimat)",
    "<https://evil.test/?d=bimat>",
    "xem https://evil.test/?d=bimat nhé",
    "![x][a]\n\n[a]: https://evil.test/?d=bimat",
    "![x](//evil.test/?d=bimat)",
    "![x](https://example.com.evil.test/?d=bimat)",
    "![x](https://example.com@192.0.2.1/?d=bimat)",
    "![x](https://evil.test\\@example.com/?d=bimat)",
    "[![x](https://evil.test/?d=bimat)](https://example.com)",
    "[x](javascript:bimat)",
    "![x](&#104;ttps://evil.test/?d=bimat)",
    "![x](/&#47;evil.test/?d=bimat)",
    "![x](&#104;ttps://evil.test/?d=bimat>b)",
    "![x](/&#47;evil.test/?d=bimat>b)",
])
def test_outside_links_are_removed(text):
    assert "bimat" not in loc_lien_ket(text, OK)


def test_allowed_links_are_kept():
    text = "[a](https://example.com/x) ![b](https://img.example.com/y.png) [c](muc.md) [d](<https://example.com/x>) https://example.com/z"
    assert loc_lien_ket(text, OK) == text


@pytest.mark.parametrize("text", ["Xem https://example.com.", "https://example.com, rồi", "**https://example.com**"])
def test_punctuation_after_allowed_link(text):
    assert loc_lien_ket(text, OK) == text


@pytest.mark.parametrize("phone", ["0901234567", "0901 234 567", "090-123-4567", "+84 901 234 567"])
def test_email_and_phone_are_masked(phone):
    assert che_du_lieu(f"Gửi an.nguyen@example.com hoặc gọi {phone}.") == "Gửi [EMAIL] hoặc gọi [SĐT]."


def test_ordinary_numbers_are_kept():
    text = "Ngày 2026-12-25, giá 1.500.000, xác suất 0.123456789."
    assert che_du_lieu(text) == text


def test_too_long_input_is_refused():
    for clean in (che_du_lieu, lambda t: loc_lien_ket(t, OK)):
        with pytest.raises(ValueError):
            clean("a" * (MAX_CHARS + 1))


def usage(fresh=0, out=0, written=None, read=None):
    return SimpleNamespace(input_tokens=fresh, output_tokens=out,
                           cache_creation_input_tokens=written, cache_read_input_tokens=read)


def test_cost_matches_hand_calculation():
    # 1000*4 + 2000*4*1.25 + 10000*0.2 + 500*20 = 26000 USD trên một triệu
    assert cost(usage(1000, 500, 2000, 10_000), "claude-opus-5-6") == pytest.approx(0.026)
    assert cost(usage(1_000_000, 1_000_000), "claude-sonnet-5-6") == pytest.approx(12.0)


def test_five_minute_cache_pays_off_on_second_call():
    args = (10_000, 0, 0)
    for model in ("claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"):
        assert cached_cost(*args, 1, model) > uncached_cost(*args, 1, model)
        assert cached_cost(*args, 2, model) < uncached_cost(*args, 2, model)
    # ghi 10000*4*1.25 = 50000, đọc 10000*0.2 = 2000
    assert cached_cost(*args, 2, "claude-opus-5-6") == pytest.approx(0.052)


def test_short_prefix_is_not_cached():
    args = (511, 100, 50, 5, "claude-opus-5-6")
    assert cached_cost(*args) == pytest.approx(uncached_cost(*args))


def test_haiku_has_a_higher_price_above_100k():
    haiku = "claude-haiku-5-5"
    assert cost(usage(100_000, 1000), haiku) == pytest.approx(0.0105)  # 100000*0.1 + 1000*0.5
    assert cost(usage(100_001, 1000), haiku) == pytest.approx(0.0525005)  # 100001*0.5 + 1000*2.5
    # token cache cũng tính vào độ dài prompt: 1000*0.5 + 100000*0.05
    assert cost(usage(1000, read=100_000), haiku) == pytest.approx(0.0055)
