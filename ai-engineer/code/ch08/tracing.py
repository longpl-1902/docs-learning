"""Tracing tối giản: span lồng nhau, thời gian, lỗi. Tên thuộc tính theo OpenTelemetry GenAI.

Đây là bản để hiểu khái niệm, không gửi dữ liệu đi đâu. Ngoài thực tế dùng OpenTelemetry.
Task asyncio tạo bên trong một span sẽ nhận span đó làm cha. Thread mới thì không (Python 3.12):
phải chạy qua contextvars.copy_context().run, nếu không span trong thread thành gốc.
Mặc định KHÔNG ghi nội dung người dùng: chỉ thuộc tính trong SAFE_KEYS được giữ, khóa lạ bị bỏ
(trừ khi capture_content=True), và lỗi chỉ ghi tên loại (thông điệp lỗi hay chứa dữ liệu).
Danh sách cho phép an toàn hơn danh sách chặn: quên khai báo thì mất một số đo, không lộ dữ liệu.
Tên span do bạn đặt và luôn được ghi, nên đừng nhét nội dung vào tên.

Lưu ý khi cộng token: gen_ai.usage.input_tokens ĐÃ GỒM token đọc và ghi cache, khác với
usage.input_tokens của Messages API.

Chạy:  python code/ch08/tracing.py
"""
import contextlib
import contextvars
import itertools
import time
from dataclasses import dataclass, field

SAFE_KEYS = {
    "gen_ai.provider.name", "gen_ai.conversation.id",
    "gen_ai.request.model", "gen_ai.operation.name", "gen_ai.tool.name",
    "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens",
    "gen_ai.usage.cache_read.input_tokens", "gen_ai.usage.cache_write.input_tokens",
}
# USD mỗi triệu token của claude-opus-5-6: vào, ra, đọc cache. Soạn ngày 2026-12-25, hãy kiểm lại.
PRICE_IN, PRICE_OUT, PRICE_CACHE_READ = 4.00, 20.00, 0.20
CACHE_WRITE = 1.25  # ghi cache 5 phút = 1,25 lần giá vào (cache 1 giờ là 2 lần)


@dataclass
class Span:
    name: str
    span_id: int
    parent_id: int | None
    start: float
    end: float | None = None
    error: str | None = None
    attrs: dict = field(default_factory=dict)
    capture_content: bool = False

    def set(self, attrs):
        self.attrs.update({k: v for k, v in attrs.items() if self.capture_content or k in SAFE_KEYS})

    @property
    def duration(self):
        return self.end - self.start


class Tracer:
    def __init__(self, capture_content=False, clock=time.perf_counter):
        self.capture_content, self.clock = capture_content, clock
        self.spans = []  # theo thứ tự bắt đầu
        self._ids = itertools.count(1)
        self._current = contextvars.ContextVar("span", default=None)  # span cha của ngữ cảnh đang chạy

    @contextlib.contextmanager
    def span(self, name, /, **attrs):
        parent = self._current.get()
        span = Span(name, next(self._ids), parent, self.clock(), capture_content=self.capture_content)
        span.set(attrs)
        self.spans.append(span)
        token = self._current.set(span.span_id)
        try:
            yield span
        except BaseException as error:
            span.error = type(error).__name__
            raise
        finally:
            span.end = self.clock()
            self._current.reset(token)


def span_cost(span):
    """USD của một span gọi model; span khác trả 0."""
    total = span.attrs.get("gen_ai.usage.input_tokens", 0)
    read = span.attrs.get("gen_ai.usage.cache_read.input_tokens", 0)
    written = span.attrs.get("gen_ai.usage.cache_write.input_tokens", 0)
    out = span.attrs.get("gen_ai.usage.output_tokens", 0)
    return ((total - read - written) * PRICE_IN + written * PRICE_IN * CACHE_WRITE
            + read * PRICE_CACHE_READ + out * PRICE_OUT) / 1e6


def format_tree(tracer):
    depth, lines = {None: -1}, []
    for s in tracer.spans:
        depth[s.span_id] = depth[s.parent_id] + 1
        line = f"{'  ' * depth[s.span_id] + s.name:<22}{s.duration * 1000:>8.0f} ms"
        if "gen_ai.usage.input_tokens" in s.attrs:
            line += (f"  vào={s.attrs['gen_ai.usage.input_tokens']:>5}"
                     f" (ghi cache {s.attrs.get('gen_ai.usage.cache_write.input_tokens', 0):>4},"
                     f" đọc {s.attrs.get('gen_ai.usage.cache_read.input_tokens', 0):>4})"
                     f"  ra={s.attrs['gen_ai.usage.output_tokens']:>4}  ${span_cost(s):.5f}")
        if s.error:
            line += f"  LỖI {s.error}"
        lines.append(line)
    return "\n".join(lines)


class ManualClock:
    """Đồng hồ giả: chỉ chạy khi bạn bảo, để đầu ra tất định."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def fake_turn(tracer, clock):
    """Một lượt agent MÔ PHỎNG: model -> tool -> model -> tool hỏng -> model."""
    def goi_model(seconds, total, written, read, out):
        with tracer.span("goi_model", **{"gen_ai.provider.name": "anthropic"}) as s:
            clock.now += seconds
            s.set({"gen_ai.usage.input_tokens": total, "gen_ai.usage.cache_write.input_tokens": written,
                   "gen_ai.usage.cache_read.input_tokens": read,
                   "gen_ai.usage.output_tokens": out,
                   "gen_ai.input.messages": "câu hỏi của người dùng"})  # bị bỏ theo mặc định

    with tracer.span("luot_agent", **{"gen_ai.conversation.id": "conv-demo"}):
        goi_model(1.2, 2100, 2000, 0, 150)  # lần đầu ghi cache
        with tracer.span("tool:tim", **{"gen_ai.tool.call.arguments": '{"q": "quy trình duyệt"}'}):
            clock.now += 0.08
        goi_model(0.9, 2900, 0, 2000, 120)
        with contextlib.suppress(TimeoutError), tracer.span("tool:doc"):
            clock.now += 3.0
            raise TimeoutError("không đọc được tài liệu")
        goi_model(1.5, 3100, 0, 2000, 400)


def main():
    clock = ManualClock()
    tracer = Tracer(clock=clock)
    fake_turn(tracer, clock)
    print("MÔ PHỎNG: thời gian và token là số đặt sẵn.\n")
    print(format_tree(tracer))
    calls = [s for s in tracer.spans if s.name == "goi_model"]  # chỉ cộng span gọi model
    print(f"\ntổng: vào={sum(s.attrs['gen_ai.usage.input_tokens'] for s in calls)} "
          f"ra={sum(s.attrs['gen_ai.usage.output_tokens'] for s in calls)} "
          f"chi phí=${sum(map(span_cost, calls)):.5f}")
    extra = sorted({k for s in tracer.spans for k in s.attrs} - SAFE_KEYS)
    print(f"thuộc tính ngoài danh sách cho phép đã ghi: {extra or 'không có'}")


if __name__ == "__main__":
    main()
