"""Kiểm định dạng và link của repo. Chỉ dùng thư viện chuẩn.

Chạy:  python _cong-cu/kiem_tra.py [thư mục hoặc file ...]   (mặc định: cả repo)
Trong repo git: kiểm file đã track và file mới chưa bị ignore, nên chạy được trước khi git add.
In "file:dòng: lỗi", thoát mã 1 nếu có lỗi.
Trong bai-lam/ chỉ tìm khóa bí mật, email và đường dẫn máy, không kiểm định dạng.
"""
from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import token
import tokenize
import unicodedata
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

REPO = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "runs", "__pycache__", ".pytest_cache"}

FENCE = re.compile(r"^\s*(?:>\s*)*(`{3,}|~{3,})(.*)$")
CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)")
LINKS = [
    re.compile(r"""\]\(\s*(<[^>]*>|(?:[^()\s]|\([^()\s]*\))+)(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)"""),
    re.compile(r"^ {0,3}\[[^\]^][^\]]*\]:\s*(<[^>]*>|\S+)"),  # định nghĩa link kiểu tham chiếu
    re.compile(r"""<(?:a|img)\b[^>]*?\b(?:href|src)=["']([^"']+)["']"""),
]
PLACEHOLDER = re.compile(r"\{\{.*?\}\}")
MACHINE_PATH = re.compile(
    r"(?i:(?<![a-z])[a-z]:[\\/]+users\b)"  # Windows
    r"|(?i:(?<![\w.])/(?:mnt/|cygdrive/)?[a-z]/users/)"  # Git Bash, WSL, Cygwin
    r"|(?<![\w.\])}])/Users/[\w.-]+"  # macOS
    r"|(?<![\w.\])}])/home/(?!app/|user/)[\w.-]+/"  # Linux, trừ tên chung hay gặp trong Dockerfile
)
SECRET = re.compile(
    r"sk-ant-[\w-]{20,}|ghp_[A-Za-z0-9]{30,}|github_pat_\w{22,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
EMAIL = re.compile(r"[\w.%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}")
TABLE_RULE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$")


def git(folder, *args):
    """Đầu ra của lệnh git, hoặc None nếu không có git hay không nằm trong repo."""
    try:
        run = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return run.stdout.decode("utf-8", errors="surrogateescape")


@lru_cache(maxsize=None)
def listing(top):
    names = git(top, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    files = {top / n for n in names.split("\0") if n}
    return files, {top} | {d for f in files for d in f.parents if d.is_relative_to(top)}


@lru_cache(maxsize=None)
def published(folder):
    """(gốc repo, file sẽ lên GitHub, thư mục chứa chúng), hoặc None nếu ngoài repo git."""
    up = git(folder, "rev-parse", "--show-cdup")
    if up is None:
        return None
    top = (folder / up.strip()).resolve()
    return (top, *listing(top))


@lru_cache(maxsize=None)
def template_blanks():
    """Các chỗ cần điền `<...>` trong khuôn khóa mới."""
    texts = (p.read_text(encoding="utf-8") for p in (REPO / "_mau-khoa-hoc").glob("*.md"))
    return {blank for text in texts for blank in re.findall(r"`<[^`\n]+>`", text)}


def split_markdown(text):
    """Trả về (các dòng ngoài khối code, dòng mở của khối chưa đóng hoặc None)."""
    prose, fence, start = [], "", None
    for no, line in enumerate(text.split("\n"), 1):
        m = FENCE.match(line)
        if fence:
            if m and m[1].startswith(fence) and not m[2].strip():
                fence, start = "", None
        elif m and not (m[1][0] == "`" and "`" in m[2]):
            fence, start = m[1], no
        else:
            prose.append((no, line))
    return prose, start


def mask_code(line):
    """Che nội dung inline code, giữ nguyên độ dài dòng."""
    return CODE_SPAN.sub(lambda m: m[1] + "x" * len(m[2]) + m[1], line)


def anchors(path):
    """Anchor theo cách GitHub sinh từ heading, cộng các thẻ có id hoặc name."""
    found, seen = set(), {}
    for _, line in split_markdown(path.read_text(encoding="utf-8-sig", errors="replace"))[0]:
        found.update(re.findall(r"""<a\s+(?:id|name)=["']([^"']+)["']""", line))
        m = re.match(r"^ {0,3}#{1,6}\s+(.*?)(?:\s+#+)?\s*$", line)
        if not m:
            continue
        title = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", m[1])
        parts = re.split(r"`([^`]*)`", title)  # phần lẻ là inline code, giữ nguyên
        parts[::2] = [re.sub(r"<[^>]*>|[*~]", "", p) for p in parts[::2]]
        text = "".join(parts).lower()
        slug = "".join(c for c in text if c in " -_" or unicodedata.category(c)[0] in "LMN").replace(" ", "-")
        name = slug
        while name in found:
            seen[slug] = seen.get(slug, 0) + 1
            name = f"{slug}-{seen[slug]}"
        found.add(name)
    return found


def check_link(source, target, root):
    """Trả về thông báo lỗi, hoặc None nếu link đúng (link ngoài không kiểm)."""
    target = target.strip("<>")
    if re.match(r"[A-Za-z][A-Za-z0-9+.-]*:|//", target):
        return None
    path, _, anchor = target.partition("#")
    current = source
    repo = published(source.parent)
    if path:
        current = source.parent
        if path.startswith("/"):  # GitHub tính từ gốc repo
            current = repo[0] if repo else root
        for part in unquote(path.split("?")[0]).split("/"):
            if part == "..":
                current = current.parent
            elif part not in ("", "."):
                names = os.listdir(current) if current.is_dir() else []
                if part not in names:
                    case = any(n.lower() == part.lower() for n in names)
                    return f"{'link sai hoa thường' if case else 'link hỏng'}: {target}"
                current = current / part
        if repo and current not in repo[1] and current not in repo[2]:
            return f"link trỏ tới file bị gitignore hoặc ngoài repo: {target}"
    if anchor and current.suffix == ".md" and current.is_file() and unquote(anchor) not in anchors(current):
        return f"anchor không khớp heading nào: {target}"
    return None


def check_markdown(path, text, root):
    prose, unclosed = split_markdown(text)
    parts = Path(os.path.relpath(path, REPO)).parts if path.is_relative_to(REPO) else path.parts[-1:]
    # File trong khuôn (_*) và mẫu tài liệu (mau/) cố ý để trống
    blanks = set() if parts[0].startswith("_") or "mau" in parts else template_blanks()
    if unclosed:
        yield unclosed, "khối code chưa đóng"
    in_table, previous = False, (0, "")
    for no, line in prose:
        bare = mask_code(line)
        for blank in sorted(blanks):
            if blank in line:
                yield no, f"chưa điền chỗ trống của khuôn: {blank}"
        if PLACEHOLDER.search(bare):
            yield no, "còn sót {{...}}"
        for pattern in LINKS:
            for m in pattern.finditer(bare):
                error = check_link(path, line[m.start(1) : m.end(1)], root)
                if error:
                    yield no, error
        follows = no == previous[0] + 1
        header = follows and "|" in previous[1] and bool(TABLE_RULE.match(line))
        in_table = header or (in_table and follows and "|" in line)
        if header and not previous[1].lstrip().startswith("|") and "\\|" in previous[1]:
            yield previous[0], "có \\| trong dòng bảng"
        if (in_table or line.lstrip().startswith("|")) and "\\|" in line:
            yield no, "có \\| trong dòng bảng"
        previous = (no, line)


def without_matmul(text):
    """Xóa toán tử @ của Python, để phép nhân ma trận không bị hiểu là email."""
    lines = text.split("\n")
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.exact_type in (token.AT, token.ATEQUAL):
                row, col = tok.start
                lines[row - 1] = lines[row - 1][:col] + " " + lines[row - 1][col + 1 :]
    except (tokenize.TokenError, SyntaxError):
        pass  # file Python hỏng: quét nguyên văn
    return "\n".join(lines)


def is_private_email(address):
    local, domain = address.lower().rsplit("@", 1)
    return not (
        local == "git"  # địa chỉ SSH kiểu git@github.com
        or address.lower() == "noreply@anthropic.com"
        or domain in ("users.noreply.github.com", "example.com")
        or domain.endswith(".example.com")
    )


def scan_lines(text, suffix):
    """Sinh ra (dòng, lỗi) cho đường dẫn máy, email và khóa bí mật."""
    emails = without_matmul(text) if suffix == ".py" else text
    for no, (line, code) in enumerate(zip(text.split("\n"), emails.split("\n")), 1):
        if MACHINE_PATH.search(line):
            yield no, "có đường dẫn máy cá nhân"
        if any(is_private_email(m[0]) for m in EMAIL.finditer(code)):
            yield no, "có địa chỉ email"
        if SECRET.search(line):
            yield no, "có chuỗi giống khóa bí mật"


def check_file(path, root):
    """Sinh ra các cặp (dòng, lỗi) của một file."""
    repo = published(path.parent)
    learner = "bai-lam" in path.relative_to(repo[0] if repo else root.parent).parts[:-1]
    raw = path.read_bytes()
    utf16 = raw.startswith((b"\xff\xfe", b"\xfe\xff"))
    binary = b"\0" in raw and not utf16  # UTF-16 có byte 0 nhưng vẫn là văn bản
    if learner:  # bài làm: chỉ tìm thứ bị lộ, đọc được tới đâu quét tới đó
        if not binary:
            text = raw.decode("utf-16" if utf16 else "utf-8-sig", errors="replace").replace("\r\n", "\n")
            yield from scan_lines(text, path.suffix.lower())
        return
    name = path.relative_to(root).as_posix()
    if not name.isascii() or " " in name:
        yield 1, "tên file hoặc thư mục phải là ASCII, không dấu cách"
    if binary:
        return  # UTF-16 không bị coi là nhị phân, sẽ bị báo ở bước giải mã
    if raw.startswith(b"\xef\xbb\xbf"):
        yield 1, "có BOM"
    if b"\r\n" in raw:
        yield raw[: raw.index(b"\r\n")].count(b"\n") + 1, "xuống dòng CRLF, phải là LF"
    try:
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeDecodeError as e:
        yield raw[: e.start].count(b"\n") + 1, "không phải UTF-8"
        return
    yield from scan_lines(text, path.suffix.lower())
    if path.suffix.lower() == ".md":
        yield from check_markdown(path, text, root)


def files_under(target):
    if target.is_file():
        yield target, target.parent
        return
    repo = published(target)
    listed = sorted(f for f in repo[1] if f.is_relative_to(target) and f.is_file()) if repo else []
    for path in listed:
        if not SKIP.intersection(path.relative_to(target).parts[:-1]):
            yield path, target
    if listed:
        return
    for folder, dirs, files in os.walk(target):  # ngoài git, hoặc thư mục bị ignore được chỉ đích danh
        dirs[:] = sorted(d for d in dirs if d not in SKIP)
        for f in sorted(files):
            yield Path(folder) / f, target


def show(path):
    try:
        return Path(os.path.relpath(path)).as_posix()
    except ValueError:  # khác ổ đĩa trên Windows
        return path.as_posix()


def main(args):
    sys.stdout.reconfigure(encoding="utf-8")
    errors = 0
    for target in [Path(a).resolve() for a in args] or [REPO]:
        if not target.exists():
            print(f"{show(target)}:0: không tồn tại")
            errors += 1
            continue
        for path, root in files_under(target):
            for line, message in check_file(path, root):
                print(f"{show(path)}:{line}: {message}")
                errors += 1
    print(f"{errors} lỗi" if errors else "Không có lỗi")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
