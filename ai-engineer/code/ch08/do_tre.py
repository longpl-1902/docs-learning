"""Đo độ trễ của một lời gọi streaming: message_start, thinking, chữ đầu tiên, kết thúc.

Mặc định dùng luồng SSE giả viết ngay trong file (MÔ PHỎNG), không cần key, không tốn tiền.
Cờ --that gọi API thật: cần ANTHROPIC_API_KEY và bị tính tiền.

Chạy:  python code/ch08/do_tre.py
"""
import argparse
import json
import os
import sys
import time

import anthropic
import httpx2

MODEL = os.environ.get("MODEL", "claude-opus-5-6")
# USD mỗi triệu token: vào, ra, đọc cache. Soạn ngày 2026-12-25.
# Ghi cache 5 phút = 1,25 lần giá vào; cache 1 giờ là 2 lần, hàm cost dưới đây không tính trường hợp đó.
PRICES = {"claude-opus-5-6": (4.00, 20.00, 0.20), "claude-sonnet-5-6": (2.00, 10.00, 0.10)}
DELAYS = {"message_start": 0.3, "thinking": 0.1, "text": 0.5, "delta": 0.05}  # giây, cho luồng giả
FAKE_PARTS = ["Đo ", "từng ", "mốc ", "thời ", "gian ", "của ", "luồng."]


class FakeStream(httpx2.SyncByteStream):
    """Phát lần lượt các sự kiện SSE, chờ trước mỗi mốc như một model đang chạy."""

    def __iter__(self):
        def event(kind, **data):
            return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode()

        time.sleep(DELAYS["message_start"])
        yield event("message_start", message={
            "id": "msg_fake", "type": "message", "role": "assistant", "model": MODEL, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1200, "output_tokens": 1}})
        time.sleep(DELAYS["thinking"])
        yield event("content_block_start", index=0,
                    content_block={"type": "thinking", "thinking": "", "signature": ""})
        time.sleep(DELAYS["text"])  # đang nghĩ: khối còn mở, chưa có chữ nào
        yield event("content_block_delta", index=0, delta={"type": "signature_delta", "signature": "sig"})
        yield event("content_block_stop", index=0)
        yield event("content_block_start", index=1, content_block={"type": "text", "text": ""})
        for i, part in enumerate(FAKE_PARTS):
            if i:
                time.sleep(DELAYS["delta"])
            yield event("content_block_delta", index=1, delta={"type": "text_delta", "text": part})
        yield event("content_block_stop", index=1)
        yield event("message_delta", delta={"stop_reason": "end_turn", "stop_sequence": None},
                    usage={"output_tokens": 180, "output_tokens_details": {"thinking_tokens": 150}})
        yield event("message_stop")


def fake_client():
    def handle(request):
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=FakeStream())

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handle))
    return anthropic.Anthropic(api_key="test", max_retries=0, http_client=http)


def cost(usage, model):
    """USD của một lời gọi, hoặc None nếu không có giá của model đó."""
    if model not in PRICES:
        return None
    price_in, price_out, price_read = PRICES[model]
    written = usage.cache_creation_input_tokens or 0
    read = usage.cache_read_input_tokens or 0
    return (usage.input_tokens * price_in + written * price_in * 1.25 + read * price_read
            + usage.output_tokens * price_out) / 1e6


def measure(client, prompt, model=MODEL, max_tokens=4096):
    """Trả về dict: các mốc (giây kể từ lúc gửi), stop_reason, usage, tốc độ sinh, chi phí."""
    marks = {}
    start = time.perf_counter()  # bấm giờ TRƯỚC khi mở stream

    def mark(name):
        marks.setdefault(name, time.perf_counter() - start)

    with client.messages.stream(model=model, max_tokens=max_tokens,
                                messages=[{"role": "user", "content": prompt}]) as stream:
        for event in stream:
            if event.type == "message_start":
                mark("message_start")
            elif event.type == "content_block_start" and event.content_block.type == "thinking":
                mark("thinking_dau_tien")  # mặc định chữ thinking rỗng, nên bắt lúc khối mở
            elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                mark("chu_dau_tien")
        mark("ket_thuc")
        final = stream.get_final_message()
    def rate(tokens, since):
        seconds = marks["ket_thuc"] - marks.get(since, marks["ket_thuc"])
        return tokens / seconds if seconds > 0 else None

    # output_tokens gồm cả thinking. Tốc độ gộp tính từ message_start; tốc độ phần chữ (thứ người dùng
    # thấy chạy ra) phải trừ token thinking và tính từ chữ đầu tiên.
    usage = final.usage
    details = usage.output_tokens_details
    thinking = None if details is None else details.thinking_tokens
    return {"moc": marks, "stop_reason": final.stop_reason, "usage": usage, "thinking_tokens": thinking,
            "token_moi_giay": rate(usage.output_tokens, "message_start"),
            "token_chu_moi_giay": None if thinking is None else rate(usage.output_tokens - thinking, "chu_dau_tien"),
            "usd": cost(usage, model)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Đo độ trễ streaming")
    parser.add_argument("--that", action="store_true", help="gọi API thật (tính tiền)")
    real = parser.parse_args(argv).that
    if real and not os.environ.get("ANTHROPIC_API_KEY"):
        print("Chưa có ANTHROPIC_API_KEY. Đặt biến này rồi chạy lại, hoặc bỏ --that để xem bản mô phỏng.")
        return 2
    client = anthropic.Anthropic(timeout=60, max_retries=0) if real else fake_client()  # retry làm sai số đo
    result = measure(client, "Giải thích time to first token trong hai câu.")

    print("GỌI THẬT" if real else "MÔ PHỎNG: luồng SSE giả, độ trễ và token là số đặt sẵn.", f" model={MODEL}")
    for name in ("message_start", "thinking_dau_tien", "chu_dau_tien", "ket_thuc"):
        value = result["moc"].get(name)
        print(f"{name:<18}", "không có" if value is None else f"{value:6.3f} s")
    usage = result["usage"]
    print(f"stop_reason={result['stop_reason']}  token vào={usage.input_tokens} ra={usage.output_tokens}")
    if result["thinking_tokens"] is not None:
        print(f"trong đó thinking={result['thinking_tokens']} token")
    if result["token_moi_giay"] is not None:
        print(f"tốc độ sinh gộp: {result['token_moi_giay']:.0f} token/s (cả thinking, tính từ message_start)")
    if result["token_chu_moi_giay"] is not None:
        print(f"tốc độ phần chữ: {result['token_chu_moi_giay']:.0f} token/s (bỏ thinking, tính từ chữ đầu tiên)")
    print("chi phí:", "không có giá cho model này" if result["usd"] is None else f"${result['usd']:.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
