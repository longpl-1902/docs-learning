"""Bài 3: một trace để đọc. Bước chậm nhất KHÔNG phải bước đắt nhất. MÔ PHỎNG.

Chạy:  python loi-giai/code/ch08/lg08_trace.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch08"))
from tracing import ManualClock, Tracer, format_tree, span_cost


def luot_hoi_dap(tracer, clock):
    def goi_model(seconds, total, out, written=0, read=0):
        with tracer.span("goi_model", **{"gen_ai.provider.name": "anthropic"}) as s:
            clock.now += seconds
            s.set({"gen_ai.usage.input_tokens": total, "gen_ai.usage.output_tokens": out,
                   "gen_ai.usage.cache_write.input_tokens": written,
                   "gen_ai.usage.cache_read.input_tokens": read})

    def tool(name, seconds):
        with tracer.span(name):
            clock.now += seconds

    with tracer.span("luot_agent"):
        goi_model(0.8, 1500, 90)
        tool("tool:tim", 0.1)
        tool("tool:doc_file", 4.5)
        goi_model(2.1, 30_000, 700, written=28_000)
        goi_model(1.0, 31_000, 60, read=28_000)


def tao_trace():
    clock = ManualClock()
    tracer = Tracer(clock=clock)
    luot_hoi_dap(tracer, clock)
    return tracer


def main():
    tracer = tao_trace()
    print("MÔ PHỎNG: thời gian và token là số đặt sẵn.\n")
    print(format_tree(tracer))
    root, *steps = tracer.spans
    slow = max(steps, key=lambda s: s.duration)
    costly = max(steps, key=span_cost)
    total = sum(map(span_cost, steps))
    print(f"\nchậm nhất: {slow.name} (bước {steps.index(slow) + 1}), "
          f"{slow.duration / root.duration:.0%} thời gian cả lượt")
    print(f"đắt nhất : {costly.name} (bước {steps.index(costly) + 1}), "
          f"{span_cost(costly) / total:.0%} chi phí cả lượt ${total:.5f}")


if __name__ == "__main__":
    main()
