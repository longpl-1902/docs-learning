import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from mcp_tools import TAI_LIEU, server  # noqa: E402

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def test_protocol_version_and_tool_list():
    async with Client(server) as client:
        assert client.protocol_version == "2026-07-28"
        tools = (await client.list_tools()).tools
    assert [t.name for t in tools] == ["tim_tai_lieu", "doc_tai_lieu"]
    assert all(t.annotations.read_only_hint for t in tools)


async def test_tools_return_data():
    async with Client(server) as client:
        found = await client.call_tool("tim_tai_lieu", {"tu_khoa": "Phép"})
        read = await client.call_tool("doc_tai_lieu", {"ma": "nghi-phep"})
    assert found.is_error is False and found.structured_content == {"result": ["nghi-phep"]}
    assert read.content[0].text == TAI_LIEU["nghi-phep"]


@pytest.mark.parametrize("name, args, message", [
    ("doc_tai_lieu", {"ma": "khong-co"}, "không có tài liệu"),  # tool chạy hỏng
    ("tim_tai_lieu", {"tu_khoa": ""}, "validation error"),  # đầu vào sai
    # Đặc tả MCP coi tool lạ là lỗi giao thức -32602. Python SDK 2.4.1 lại trả kết quả
    # is_error giống lỗi tool. Test này ghi lại hành vi thật của SDK.
    ("xoa_het", {}, "Unknown tool"),
])
async def test_errors(name, args, message):
    async with Client(server) as client:
        result = await client.call_tool(name, args)
    assert result.is_error is True and message in result.content[0].text
