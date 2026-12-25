"""Bài 9: đường rò dữ liệu nằm ngoài bước truy hồi: cache câu trả lời và log.

Chạy:  python loi-giai/code/ch07/lg07_ro_ri.py
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch07"))

from rag import load_index

QUESTION = "Hợp đồng chia mấy đợt thanh toán, tạm ứng bao nhiêu phần trăm?"


def make_answer(index):
    """Thay cho lời gọi model: trả nguyên đoạn đầu tiên người này được xem."""
    return lambda question, nhom: index.search(question, nhom, k=1)[0].text


def cached(answer, key_of):
    store = {}

    def ask(question, nhom):
        key = key_of(question, nhom)
        if key not in store:
            store[key] = answer(question, nhom)
        return store[key]

    return ask


def leaky_key(question, nhom):
    return question  # thiếu quyền


def safe_key(question, nhom):
    return question, frozenset(nhom)


def log_line(question, nhom, hits):
    """Chỉ ghi id và mã băm: log thường được nhiều người đọc hơn tài liệu."""
    digest = hashlib.sha256(question.encode()).hexdigest()[:12]
    return f"q={digest} nhom={','.join(sorted(nhom))} chunks={','.join(c.id for c in hits)}"


def main():
    index = load_index()
    for name, key_of in [("key chỉ có câu hỏi", leaky_key), ("key có tập quyền", safe_key)]:
        ask = cached(make_answer(index), key_of)
        ask(QUESTION, {"chung", "quan-ly"})  # quản lý hỏi trước
        print(f"{name}: nhân viên thấy đoạn mật = {'tạm ứng 20 phần trăm' in ask(QUESTION, {'chung'})}")
    print(log_line(QUESTION, {"chung"}, index.search(QUESTION, {"chung"}, k=2)))


if __name__ == "__main__":
    main()
