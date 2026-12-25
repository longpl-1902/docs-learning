"""Lọc đầu vào và đầu ra của ứng dụng LLM.

Đây là LỚP PHỤ. Số điện thoại chỉ nhận mẫu Việt Nam: 0 hoặc +84, thêm 9-10 chữ số, mỗi chỗ
cách tối đa một dấu cách, chấm hoặc gạch. Che nhầm: mã 10-11 chữ số bắt đầu bằng 0.
Số CCCD 12 chữ số KHÔNG được che.

Cách vượt còn lại dù gọi đủ chuỗi hàm:
  - open redirect trên tên miền được phép (https://example.com/redirect?u=...);
  - www.ke-xau.invalid/... khi giao diện tự biến chữ thành link;
  - email viết "[at]" hoặc dùng ký tự ＠; số điện thoại viết bằng chữ;
  - 84901234567 không có dấu +, (+84), số nước khác.
Chỉ gọi loc_lien_ket mà bỏ an_toan_html thì còn lọt URL viết bằng mã entity trong nhãn lồng
nhau, trong trích dẫn ">", hoặc xuống dòng sau "[a]:".

Nó không thay phân quyền: thứ người dùng không được xem thì đừng đưa vào prompt, thao tác
nguy hiểm thì phải được duyệt ở phía code.

Dùng:  an_toan_html(loc_lien_ket(che_du_lieu(tra_loi), ["example.com"]))
"""
import html
import re
from urllib.parse import urlsplit

MAX_CHARS = 20_000  # regex có thể chạy chậm theo bình phương độ dài, nên chặn đầu vào quá dài
_EMAIL = re.compile(r"[\w.+-]{1,64}@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<![\w+.,])(?:\+84|0(?![.,]\d{4}))(?:[ .-]?\d){9,10}(?!\d)")

_INLINE = re.compile(r"(!?)\[([^\]]*)\]\(\s*<?([^)\s]*)(?:\s[^)]*)?\)")  # [chữ](url) và ![chữ](url)
_REFERENCE = re.compile(r"^[ \t]*\[[^\]]+\]:[ \t]*<?([^\s>]+)>?.*$", re.MULTILINE)  # [nhãn]: url
_BARE = re.compile(r"(?:\b(?:https?|ftp):|(?<![:\w/]))//[^\s<>()\[\]\"']+", re.IGNORECASE)


def _check_length(text):
    if len(text) > MAX_CHARS:
        raise ValueError(f"đoạn văn dài quá {MAX_CHARS} ký tự: từ chối, không lọc nửa vời")


def che_du_lieu(text):
    _check_length(text)
    return _PHONE.sub("[SĐT]", _EMAIL.sub("[EMAIL]", text))


def _allowed(url, domains):
    url = html.unescape(url)  # Markdown giải mã &#104; thành h trước khi tải
    if "\\" in url:  # trình duyệt đọc \ như / nên tên miền thật có thể khác cái ta phân tích
        return False
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return False
    if not parts.scheme and not parts.netloc:
        return True  # đường dẫn tương đối, không ra ngoài
    if parts.scheme not in ("", "http", "https") or not host:
        return False
    return any(host == d.lower() or host.endswith("." + d.lower()) for d in domains)


def loc_lien_ket(text, ten_mien_cho_phep):
    """Gỡ link và ảnh trỏ ra ngoài danh sách cho phép.

    Ảnh là kênh rò dữ liệu: giao diện tự tải ảnh, nên URL mang theo dữ liệu được gửi đi mà
    người dùng không cần bấm gì.
    """
    _check_length(text)

    def inline(match):
        image, label, url = match.groups()
        if _allowed(url.rstrip(">"), ten_mien_cho_phep):
            return match.group(0)
        return "[đã gỡ ảnh]" if image else f"{label} [đã gỡ liên kết]"

    text = _INLINE.sub(inline, text)
    text = _REFERENCE.sub(lambda m: m[0] if _allowed(m[1], ten_mien_cho_phep) else "[đã gỡ liên kết]", text)
    # Bỏ dấu câu cuối trước khi xét, để "https://example.com." không bị coi là tên miền lạ.
    return _BARE.sub(
        lambda m: m[0] if _allowed(m[0].rstrip(".,;:!?*_"), ten_mien_cho_phep) else "[đã gỡ liên kết]", text
    )


def an_toan_html(text):
    """Escape trước khi chèn vào HTML: coi đầu ra của model như dữ liệu người dùng nhập."""
    return html.escape(text, quote=True)
