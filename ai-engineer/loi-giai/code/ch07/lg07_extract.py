"""Bài 3: thêm một trường có thể thiếu vào structured output. Model ở đây là MÔ PHỎNG.

Chạy:  python loi-giai/code/ch07/lg07_extract.py
"""
import json

from pydantic import BaseModel, Field
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch07"))

from fake_api import FakeAPI, text_turn
from llm import OutputError, extract


class PhieuPhatSinh(BaseModel):
    cong_trinh: str
    so_gio: int = Field(description="Số giờ ước tính")
    # Không có giá trị mặc định: trường bắt buộc XUẤT HIỆN, nhưng được phép là null.
    han_xu_ly: str | None = Field(description="Ngày YYYY-MM-DD. null nếu văn bản không nêu, đừng suy đoán")


def run(payload):
    api = FakeAPI([text_turn(json.dumps(payload, ensure_ascii=False))])
    return extract(api.client(), "Phiếu: công trình A, ước tính 6 giờ.", PhieuPhatSinh), api


def main():
    out, api = run({"cong_trinh": "A", "so_gio": 6, "han_xu_ly": None})
    schema = api.requests[0]["output_config"]["format"]["schema"]
    print("MÔ PHỎNG: câu trả lời của model là kịch bản.")
    print(f"required trong schema gửi đi: {schema['required']}")
    print(f"văn bản không nêu hạn: {out!r}")
    try:
        run({"cong_trinh": "A", "so_gio": 6})
    except OutputError as error:
        print(f"model bỏ hẳn trường: OutputError: {error}")
    print(f"model bịa ngày: {run({'cong_trinh': 'A', 'so_gio': 6, 'han_xu_ly': '2026-01-01'})[0].han_xu_ly!r} vẫn đúng schema")


if __name__ == "__main__":
    main()
