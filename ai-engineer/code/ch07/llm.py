"""Gọi Claude: hỏi đáp thường và lấy dữ liệu có cấu trúc.

Gọi API thật thì tính tiền, nên main chỉ gọi khi có cờ --goi-that. Muốn thử không tốn tiền,
dùng fake_api.py. Đăng nhập: "ant auth login" hoặc biến môi trường ANTHROPIC_API_KEY.

Chạy:  python code/ch07/llm.py --goi-that
"""
import os
import sys
import time
from dataclasses import dataclass

import anthropic
import pydantic

MODEL = os.environ.get("MODEL", "claude-opus-5-6")
# Phần suy nghĩ của model cũng tính vào max_tokens, nên đừng đặt thấp.
MAX_TOKENS = 16_000


@dataclass
class Reply:
    text: str
    stop_reason: str
    usage: anthropic.types.Usage
    latency_s: float


class OutputError(RuntimeError):
    """Model không trả về dữ liệu dùng được."""


def make_client():
    # SDK đã tự retry lỗi 429, 5xx và lỗi mạng. Bọc thêm vòng retry nữa sẽ nhân số lần gọi lên.
    # Không đặt timeout ngắn: gọi không streaming thì hạn đó tính cho cả lần sinh câu trả lời,
    # quá hạn SDK gửi lại từ đầu. Để mặc định của SDK (10 phút).
    return anthropic.Anthropic(max_retries=2)


def ask(client, prompt, *, system=None, max_tokens=MAX_TOKENS, model=MODEL):
    """Một lượt hỏi đáp. Người gọi phải xem stop_reason: khác "end_turn" nghĩa là text chưa trọn."""
    extra = {} if system is None else {"system": system}
    start = time.perf_counter()
    response = client.messages.create(
        model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}], **extra
    )
    latency = time.perf_counter() - start
    text = "".join(b.text for b in response.content if b.type == "text")
    return Reply(text, response.stop_reason, response.usage, latency)


def extract(client, text, schema, *, system=None, max_tokens=MAX_TOKENS, model=MODEL):
    """Trích dữ liệu từ text thành một đối tượng pydantic kiểu schema."""
    extra = {} if system is None else {"system": system}
    try:
        response = client.messages.parse(
            model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": text}],
            output_format=schema, **extra,
        )
    except pydantic.ValidationError as error:
        # parse() kiểm JSON trước khi trả response, nên ở đây không còn đọc được stop_reason.
        raise OutputError("JSON không khớp schema: thường do bị cắt (max_tokens) hoặc bị từ chối") from error
    if response.stop_reason != "end_turn":
        raise OutputError(f"không có kết quả dùng được, stop_reason = {response.stop_reason}")
    if response.parsed_output is None:
        raise OutputError("phản hồi không có nội dung")
    return response.parsed_output


def main(argv=None):
    # Có thông tin đăng nhập chưa có nghĩa là bạn đồng ý trả tiền, nên đòi cờ riêng.
    if "--goi-that" not in (sys.argv[1:] if argv is None else argv):
        print("Chưa gọi gì. Thêm --goi-that để gọi API thật (tính tiền).")
        print('Đăng nhập trước: chạy "ant auth login" hoặc đặt biến môi trường ANTHROPIC_API_KEY.')
        print("Bản mô phỏng không tốn tiền: python code/ch07/agent.py")
        return 2
    try:
        reply = ask(make_client(), "Giải thích prompt caching trong hai câu.")
    # SDK 2.25 ném TypeError lúc gửi khi không tìm thấy thông tin đăng nhập nào.
    except (TypeError, anthropic.CredentialsError, anthropic.AuthenticationError):
        print('Chưa đăng nhập được: chạy "ant auth login" hoặc đặt ANTHROPIC_API_KEY.')
        return 2
    print(reply.text)
    print(f"stop_reason={reply.stop_reason}  {reply.latency_s:.1f}s  "
          f"token vào {reply.usage.input_tokens}, ra {reply.usage.output_tokens}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
