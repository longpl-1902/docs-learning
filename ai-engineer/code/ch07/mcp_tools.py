"""MCP server nhỏ với hai tool chỉ đọc trên tài liệu có sẵn trong file.

Server nói chuyện qua stdio: stdout là kênh giao thức, nên không được print ở đây.
Chạy trực tiếp thì server đứng chờ client gửi request (bấm Ctrl+C để thoát).

Chạy:  python code/ch07/mcp_tools.py
"""
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

TAI_LIEU = {
    "nghi-phep": "Nghỉ phép: mỗi năm 12 ngày, xin trước 3 ngày.",
    "lam-viec-tu-xa": "Làm việc từ xa: tối đa 2 ngày mỗi tuần, báo trước cho nhóm.",
    "bao-mat": "Bảo mật: không dán khóa hay mật khẩu vào công cụ chat.",
}
READ_ONLY = ToolAnnotations(read_only_hint=True)  # chỉ là gợi ý, client không được tin tuyệt đối

server = MCPServer("tai-lieu", log_level="WARNING")


@server.tool(annotations=READ_ONLY)
def tim_tai_lieu(tu_khoa: Annotated[str, Field(min_length=1, max_length=100)]) -> list[str]:
    """Tìm mã các tài liệu có chứa từ khóa."""
    return [ma for ma, text in TAI_LIEU.items() if tu_khoa.lower() in text.lower()]


@server.tool(annotations=READ_ONLY)
def doc_tai_lieu(ma: Annotated[str, Field(max_length=100)]) -> str:
    """Đọc toàn văn một tài liệu theo mã."""
    if ma not in TAI_LIEU:
        # ToolError: thông báo được gửi cho client. Exception khác bị SDK che nội dung.
        raise ToolError(f"không có tài liệu mã {ma!r}")
    return TAI_LIEU[ma]


if __name__ == "__main__":
    server.run()  # mặc định là stdio
