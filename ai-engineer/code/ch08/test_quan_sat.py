import json

import numpy as np
import pytest
from anthropic.types import Usage

import do_tre
from sampling import che_nhay_cam, make_logs, sample_traffic, uoc_luong_co_trong_so
from tracing import ManualClock, Tracer, fake_turn, span_cost


def test_spans_form_a_tree_and_record_errors():
    tracer = Tracer()
    with tracer.span("goc"):
        with pytest.raises(ValueError), tracer.span("con"):
            raise ValueError("bí mật của người dùng")
        with tracer.span("con2", name="trùng tên tham số vẫn được"):
            pass
    root, child, sibling = tracer.spans
    assert [child.parent_id, sibling.parent_id, root.parent_id] == [root.span_id, root.span_id, None]
    assert child.error == "ValueError" and root.error is None
    assert all(s.end is not None for s in tracer.spans)
    assert "bí mật" not in repr(tracer.spans)


@pytest.mark.parametrize("capture", [False, True])
def test_content_is_recorded_only_when_asked(capture):
    clock = ManualClock()
    tracer = Tracer(capture_content=capture, clock=clock)
    fake_turn(tracer, clock)
    assert ("câu hỏi của người dùng" in repr(tracer.spans)) is capture
    assert ("quy trình duyệt" in repr(tracer.spans)) is capture


def test_cost_does_not_count_cache_reads_twice():
    tracer = Tracer()
    with tracer.span("goi_model", **{"gen_ai.usage.input_tokens": 3000,
                                     "gen_ai.usage.cache_read.input_tokens": 2000,
                                     "gen_ai.usage.output_tokens": 100}) as span:
        pass
    assert span_cost(span) == pytest.approx((1000 * 4 + 2000 * 0.2 + 100 * 20) / 1e6)


def test_redaction():
    out = che_nhay_cam("gửi a.b@example.com, gọi 0900 000 000 hoặc +84900000000")
    assert out == "gửi [EMAIL], gọi [SĐT] hoặc [SĐT]"


def test_weighting_removes_oversampling_bias():
    logs = make_logs()
    truth = np.mean([r["dung"] for r in logs])
    raw, weighted = [], []
    for seed in range(50):
        sample = sample_traffic(logs, 400, {"bao_loi": 19, "binh_thuong": 1}, seed)
        assert "@example.com" not in json.dumps(sample)
        raw.append(np.mean([r["dung"] for r in sample]))
        weighted.append(uoc_luong_co_trong_so(sample))
    assert truth - np.mean(raw) > 0.15
    assert abs(np.mean(weighted) - truth) < 0.01
    assert "@example.com" in logs[0]["noi_dung"]  # log gốc không bị sửa


def test_every_group_needs_a_weight():
    with pytest.raises(ValueError):
        sample_traffic(make_logs(100), 10, {"binh_thuong": 1}, 0)


def test_latency_marks_are_ordered_and_include_injected_delays():
    result = do_tre.measure(do_tre.fake_client(), "x")
    m, d = result["moc"], do_tre.DELAYS
    slack = 0.9  # đồng hồ và sleep có thể lệch vài ms
    assert m["message_start"] >= d["message_start"] * slack
    assert m["thinking_dau_tien"] - m["message_start"] >= d["thinking"] * slack
    assert m["chu_dau_tien"] - m["thinking_dau_tien"] >= d["text"] * slack  # stream không bị gom
    assert m["ket_thuc"] - m["chu_dau_tien"] >= d["delta"] * (len(do_tre.FAKE_PARTS) - 1) * slack
    assert result["usage"].output_tokens == 180 and result["usd"] == pytest.approx((1200 * 4 + 180 * 20) / 1e6)


def test_real_mode_without_key_stops_early(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(do_tre.anthropic, "Anthropic", lambda **k: pytest.fail("không được tạo client"))
    assert do_tre.main(["--that"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().out


def test_trace_and_latency_script_price_cache_writes_the_same():
    tracer = Tracer()
    # Cùng một lời gọi: API tách 1000 token mới / 2000 ghi cache / 2000 đọc cache; OTel gộp cả ba vào input.
    with tracer.span("goi_model", **{"gen_ai.usage.input_tokens": 5000,
                                     "gen_ai.usage.cache_write.input_tokens": 2000,
                                     "gen_ai.usage.cache_read.input_tokens": 2000,
                                     "gen_ai.usage.output_tokens": 100}) as span:
        pass
    usage = Usage(input_tokens=1000, cache_creation_input_tokens=2000, cache_read_input_tokens=2000,
                  output_tokens=100)
    assert span_cost(span) == pytest.approx((1000 * 4 + 2000 * 4 * 1.25 + 2000 * 0.2 + 100 * 20) / 1e6)
    assert span_cost(span) == pytest.approx(do_tre.cost(usage, "claude-opus-5-6"))


@pytest.mark.parametrize("key", ["gen_ai.tool.call.result", "gen_ai.system_instructions", "prompt"])
def test_keys_outside_the_allow_list_are_dropped_by_default(key):
    for capture in (False, True):
        tracer = Tracer(capture_content=capture)
        with tracer.span("tool:doc") as span:
            span.set({key: "nội dung riêng tư", "gen_ai.provider.name": "anthropic"})
        assert (key in span.attrs) is capture
        assert span.attrs["gen_ai.provider.name"] == "anthropic"
