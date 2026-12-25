"""Đọc corpus và cắt tài liệu thành chunk: theo mục '##' hoặc theo độ dài cố định.

Module được search.py dùng. Mỗi chunk giữ vị trí (start, end) trong văn bản gốc
để trích dẫn lại được, và giữ nhãn nhóm để lọc quyền.
"""
import re
from dataclasses import dataclass
from pathlib import Path

NHOM = ("chung", "quan-ly")


@dataclass(frozen=True)
class Doc:
    text: str
    nhom: str


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    section: str
    text: str
    start: int
    end: int
    nhom: str


def load_corpus(folder):
    """{tên file: Doc}. Dòng 'nhom: ...' là siêu dữ liệu, không nằm trong text."""
    docs = {}
    for path in sorted(Path(folder).glob("*.md")):
        if path.name == "README.md":
            continue
        head, _, text = path.read_text(encoding="utf-8").partition("\n")
        nhom = head.removeprefix("nhom:").strip()
        # Thiếu nhãn thì dừng, không đoán là "chung": đoán sai là lộ tài liệu.
        if not head.startswith("nhom:") or nhom not in NHOM:
            raise ValueError(f"{path.name}: dòng đầu phải là 'nhom: chung' hoặc 'nhom: quan-ly'")
        docs[path.stem] = Doc(text, nhom)
    return docs


def section_spans(text):
    """[(tên mục, start, end)]. Phần trước '##' đầu tiên (tiêu đề) đi cùng mục đầu."""
    heads = list(re.finditer(r"(?m)^## +(.+?) *$", text))
    if not heads:
        return [("", 0, len(text))]
    starts = [0] + [h.start() for h in heads[1:]]
    return [(h.group(1), s, e) for h, s, e in zip(heads, starts, starts[1:] + [len(text)])]


def _windows(text, start, end, size, overlap):
    """Các cửa sổ dài tối đa size trong [start, end), ưu tiên cắt ở khoảng trắng."""
    if not 0 <= overlap < size:
        raise ValueError("cần 0 <= overlap < size")
    a = start
    while True:
        b = min(a + size, end)
        if b < end:
            cut = max(text.rfind(" ", a + overlap + 1, b), text.rfind("\n", a + overlap + 1, b))
            b = cut if cut > 0 else b
        yield a, b
        if b >= end:
            return
        a = b - overlap
        # Đừng mở đầu chunk bằng nửa từ: dời tới sau khoảng trắng đầu tiên trong phần gối.
        space = re.compile(r"\s").search(text, a, b)
        a = space.end() if space else a


def _make(doc_id, doc, spans):
    out = []
    for section, a, b in spans:
        b = a + len(doc.text[a:b].rstrip())
        if doc.text[a:b].strip():
            out.append(Chunk(f"{doc_id}:{len(out)}", doc_id, section, doc.text[a:b], a, b, doc.nhom))
    return out


def chunk_by_section(doc_id, doc, max_chars=600, overlap=80):
    """Mỗi mục một chunk; mục dài hơn max_chars thì cắt tiếp, không lấn sang mục khác.

    Mọi mục trong corpus luyện tập đều ngắn hơn 600 ký tự, nên nhánh cắt tiếp chỉ chạy trong test.
    """
    spans = [
        (name, a, b)
        for name, s, e in section_spans(doc.text)
        for a, b in _windows(doc.text, s, e, max_chars, overlap)
    ]
    return _make(doc_id, doc, spans)


def chunk_fixed(doc_id, doc, size=600, overlap=80):
    """Cắt theo độ dài, mặc kệ ranh giới mục. section là mục chiếm nhiều ký tự nhất."""
    sections = section_spans(doc.text)
    spans = []
    for a, b in _windows(doc.text, 0, len(doc.text), size, overlap):
        name = max(sections, key=lambda s: min(b, s[2]) - max(a, s[1]))[0]
        spans.append((name, a, b))
    return _make(doc_id, doc, spans)
