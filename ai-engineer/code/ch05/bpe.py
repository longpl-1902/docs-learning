"""Tokenizer BPE mức byte, bản tối giản để hiểu thuật toán.

Chạy:  python code/ch05/bpe.py
"""
from collections import Counter


def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPE:
    def train(self, text, vocab_size):
        ids = list(text.encode("utf-8"))
        self.merges, self.vocab = {}, {i: bytes([i]) for i in range(256)}
        for new_id in range(256, vocab_size):
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            pair = max(counts, key=lambda p: (counts[p], p))  # tiêu chí phụ để kết quả tất định
            if counts[pair] < 2:
                break
            ids = merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        return self

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) > 1:
            # Phải gộp theo đúng thứ tự đã học: cặp được học sớm nhất trước.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


SAMPLE = (
    "Mô hình ngôn ngữ dự đoán token tiếp theo dựa trên các token đứng trước. "
    "Mô hình không đọc chữ cái, mô hình đọc token. "
    "Ngôn ngữ nào ít xuất hiện trong dữ liệu thì cần nhiều token hơn cho cùng một ý. "
) * 5

if __name__ == "__main__":
    tok = BPE().train(SAMPLE, 256 + 60)
    for s in ["Mô hình ngôn ngữ", "The language model"]:
        ids = tok.encode(s)
        assert tok.decode(ids) == s
        print(f"{s!r}: {len(s)} ký tự, {len(s.encode())} byte, {len(ids)} token")
