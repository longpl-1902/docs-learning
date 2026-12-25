"""Truy hồi có phân quyền: BM25, LSA (TF-IDF + TruncatedSVD) và hybrid bằng RRF.

LSA không phải model embedding: nó chỉ biết các từ đã có trong corpus.
Cắt theo mục được chọn vì thiết kế (trích dẫn được, không trộn mục). Câu hỏi dev
(id chẵn) chỉ dùng để chỉnh dim; số báo cáo lấy trên test (id lẻ).

Bộ câu hỏi được sửa hai lần SAU khi đã xem kết quả test, nên test không còn là
tập giữ kín:
  1. câu 17, 18, 20, 23, 26, 28, 30: nhãn hoặc câu chữ mơ hồ;
  2. câu 17, 23, 26: bản sửa lần 1 dùng lại quá nhiều từ của mục đáp án, không còn
     là 'diễn đạt lại'. Viết lại theo ngưỡng trùng âm tiết <= 0,40 đặt từ đầu.
Sau lần 2 bộ câu hỏi đóng băng.

Chạy:  python code/ch07/search.py
"""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from chunking import chunk_by_section, chunk_fixed, load_corpus, section_spans
from eval_stats import mcnemar_exact, paired_bootstrap
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
METHODS = ("bm25", "lsa", "hybrid")


def tokenize(text):
    # Tiếng Việt: hai cách gõ dấu (NFC, NFD) nhìn giống nhau nhưng khác chuỗi.
    # NFC không gộp hai kiểu đặt dấu: "hoà" và "hòa" vẫn là hai token khác nhau.
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = np.array([sum(t.values()) for t in self.tf], float)
        self.df = Counter(w for t in self.tf for w in t)

    def scores(self, query):
        out = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / self.len.mean())
        for word in dict.fromkeys(tokenize(query)):
            n = self.df[word]
            if n == 0:
                continue
            idf = np.log(1 + (len(self.tf) - n + 0.5) / (n + 0.5))
            tf = np.array([t[word] for t in self.tf], float)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out


def _unit(m):
    norm = np.linalg.norm(m, axis=-1, keepdims=True)
    return np.where(norm > 1e-12, m / np.maximum(norm, 1e-12), 0.0)


class LSA:
    def __init__(self, docs, dim=32, seed=0):
        self.tfidf = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
        x = self.tfidf.fit_transform(docs)
        self.svd = TruncatedSVD(max(1, min(dim, min(x.shape) - 1)), random_state=seed)
        self.docs = _unit(self.svd.fit_transform(x))

    def scores(self, query):
        """Cosine. Câu toàn từ lạ cho vector 0, nên mọi điểm bằng 0."""
        q = _unit(self.svd.transform(self.tfidf.transform([query])))[0]
        return self.docs @ q


def rrf(rankings, k=60):
    """Trộn nhiều bảng hạng: [(phần tử, điểm)], điểm = tổng 1/(k + hạng)."""
    score = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            score[item] = score.get(item, 0.0) + 1 / (k + rank)
    return sorted(score.items(), key=lambda kv: -kv[1])


def recall_at_k(ranked, relevant, k):
    return len(set(list(dict.fromkeys(ranked))[:k]) & set(relevant)) / len(set(relevant))


def mrr(ranked, relevant, k=None):
    for rank, item in enumerate(list(dict.fromkeys(ranked))[:k], 1):
        if item in relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(ranked, relevant, k):
    top = list(dict.fromkeys(ranked))[:k]
    dcg = sum(1 / np.log2(i + 2) for i, item in enumerate(top) if item in relevant)
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(set(relevant)), k)))
    return float(dcg / ideal)


class Index:
    """Mỗi tập quyền có BM25 và LSA riêng, chỉ học từ chunk được phép xem.

    Nếu học chung rồi mới lọc, IDF và SVD mang thông tin của tài liệu mật vào thứ
    hạng, và người không có quyền dò được một từ có nằm trong đó hay không.
    """

    def __init__(self, chunks, dim=32, seed=0):
        self.chunks = list(chunks)
        self.dim, self.seed = dim, seed
        self._cache = {}

    def _build(self, nhom):
        """(chunk được phép, BM25, LSA), dựng một lần cho mỗi tập quyền."""
        if nhom not in self._cache:
            chunks = [c for c in self.chunks if c.nhom in nhom]
            texts = [c.text for c in chunks]
            self._cache[nhom] = chunks and (chunks, BM25(texts), LSA(texts, self.dim, self.seed))
        return self._cache[nhom]

    def search(self, query, nhom_duoc_xem, k=5, method="hybrid"):
        if method not in METHODS:
            raise ValueError(f"method phải thuộc {METHODS}")
        if isinstance(nhom_duoc_xem, str):
            raise TypeError("nhom_duoc_xem là tập tên nhóm, không phải chuỗi")
        # Lọc TRƯỚC khi xếp hạng: lọc sau top-k sẽ trả thiếu kết quả.
        built = self._build(frozenset(nhom_duoc_xem))
        if not built:
            return []
        chunks, bm25, lsa = built

        def rank(scores):
            return sorted(range(len(chunks)), key=lambda i: -scores[i])

        if method == "bm25":
            order = rank(bm25.scores(query))
        elif method == "lsa":
            order = rank(lsa.scores(query))
        else:
            keyword = bm25.scores(query)
            # Điểm BM25 bằng 0 là không khớp từ nào: thứ tự của chúng vô nghĩa, bỏ đi.
            order = [i for i, _ in rrf([[i for i in rank(keyword) if keyword[i] > 0],
                                        rank(lsa.scores(query))])]
        return [chunks[i] for i in order[:k]]


def sections_of(chunk, text):
    """Các mục mà chunk được tính là 'trúng': chứa >= 50% mục, hoặc mục chiếm >= 50% chunk."""
    out = []
    for name, a, b in section_spans(text):
        common = min(chunk.end, b) - max(chunk.start, a)
        if common >= 0.5 * len(text[a:b].rstrip()) or common >= 0.5 * (chunk.end - chunk.start):
            out.append(f"{chunk.doc_id}#{name}")
    return out


def load_questions(path=HERE / "cau_hoi.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def evaluate(index, docs, questions, method, budget=1500):
    """Mảng (số câu, 4): recall@5, MRR, nDCG@5 theo MỤC, và trúng trong budget ký tự.

    Cột cuối đọc chunk theo hạng tới khi chunk kế tiếp làm tổng vượt budget, nên so
    được hai cách cắt có độ dài chunk khác nhau. Chỉ nhận câu có đáp án.
    """
    rows = []
    for q in questions:
        # Đo chất lượng tìm với người xem được mọi nhóm; phân quyền được test riêng.
        hits = index.search(q["cau_hoi"], {"chung", "quan-ly"}, k=len(index.chunks), method=method)
        per_chunk = [sections_of(c, docs[c.doc_id].text) for c in hits]
        ranked = [s for sections in per_chunk for s in sections]
        rel = q["muc_dung"]
        used, found = 0, False
        for chunk, sections in zip(hits, per_chunk):
            used += len(chunk.text)
            if used > budget:
                break
            found = found or bool(set(sections) & set(rel))
        rows.append((recall_at_k(ranked, rel, 5), mrr(ranked, rel), ndcg_at_k(ranked, rel, 5), found))
    return np.array(rows, float)


def main():
    docs = load_corpus(HERE / "corpus")
    questions = load_questions()
    answerable = [q for q in questions if q["muc_dung"]]
    dev = [q for q in answerable if q["id"] % 2 == 0]
    test = [q for q in answerable if q["id"] % 2 == 1]
    groups = [("tất cả", np.ones(len(test), bool))]
    groups += [(loai, np.array([q["loai"] == loai for q in test])) for loai in ("tu_khoa", "dien_dat_lai")]

    print(f"{len(docs)} tài liệu, {len(questions)} câu hỏi "
          f"({len(questions) - len(answerable)} không có đáp án); dev {len(dev)} và test {len(test)} câu có đáp án")
    print("Chấm theo mục: chunk trúng một mục nếu chứa >= 50% mục đó, hoặc mục đó chiếm >= 50% chunk")
    print("Cột '1500 ký tự': số câu có mục đúng nằm trong các chunk đầu bảng, tổng không quá 1500 ký tự")

    main_results = None
    for name, cut, note in [("theo mục", chunk_by_section, "cấu hình chính, chọn vì thiết kế"),
                            ("cố định", chunk_fixed, "để tham khảo")]:
        chunks = [c for d, doc in docs.items() for c in cut(d, doc)]
        indexes = {dim: Index(chunks, dim=dim) for dim in (8, 16, 32)}
        dev_score = {dim: evaluate(ix, docs, dev, "hybrid")[:, 2].mean() for dim, ix in indexes.items()}
        dim = max(dev_score, key=dev_score.get)
        results = {m: evaluate(indexes[dim], docs, test, m) for m in METHODS}
        main_results = main_results or results

        print(f"\nCắt {name}: {len(chunks)} chunk ({note})")
        print("  dev, nDCG@5 của hybrid: " + "  ".join(f"dim={d}: {s:.3f}" for d, s in dev_score.items())
              + f"  -> chọn dim={dim}")
        print("loại           n   phương pháp  recall@5    MRR  nDCG@5  1500 ký tự")
        for loai, mask in groups:
            for method in METHODS:
                r, m, n = results[method][mask, :3].mean(axis=0)
                found = int(results[method][mask, 3].sum())
                print(f"{loai:13s} {mask.sum():2d}   {method:11s}  {r:8.3f}  {m:5.3f}  {n:6.3f}  "
                      f"{found:7d}/{mask.sum()}")

    print("\nGiới hạn: chunk trúng hai mục thì xếp theo thứ tự tài liệu, nên MRR và nDCG của cắt cố định bị thiệt")
    print("khong_co_dap_an: không áp dụng recall, MRR, nDCG (không có mục đúng)")

    print(f"\nHiệu hybrid - BM25 trên {len(test)} câu test, cắt theo mục (95% CI, bootstrap theo cặp)")
    for i, metric in enumerate(("recall@5", "MRR", "nDCG@5")):
        diff, lo, hi = paired_bootstrap(main_results["hybrid"][:, i], main_results["bm25"][:, i])
        print(f"{metric:9s} {diff:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
    a, b = main_results["hybrid"][:, 0], main_results["bm25"][:, 0]
    # Recall mỗi câu ở đây là 0 hoặc 1 (một mục đúng), nên dùng được McNemar.
    print(f"recall@5 khác nhau ở {int((a != b).sum())}/{len(test)} câu; McNemar chính xác p={mcnemar_exact(a, b):.2f}")


if __name__ == "__main__":
    main()
