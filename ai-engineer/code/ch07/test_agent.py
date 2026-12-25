import anthropic
import pytest

from agent import SCENARIOS, StoppedEarly, Tool, ToolError, demo_tools, run_agent
from fake_api import FakeAPI, text_turn, tool_turn

NO_ARGS = {"type": "object", "properties": {}, "required": []}


def spy(calls, name="ghi_nho", writes=False):
    return Tool(name, "ghi lại lần gọi", NO_ARGS, lambda: calls.append(name) or "ok", writes=writes)


def last_results(api):
    return api.requests[-1]["messages"][-1]["content"]


def test_stops_at_max_steps():
    calls = []
    api = FakeAPI([tool_turn([("ghi_nho", {})]) for _ in range(5)])
    with pytest.raises(StoppedEarly, match="3 bước") as stopped:
        run_agent(api.client(), "lặp", [spy(calls)], max_steps=3)
    assert len(api.requests) == 3
    assert len(calls) == 2  # lượt cuối không chạy tool vì không còn ai đọc kết quả
    assert len(stopped.value.trace) == 3 and stopped.value.usage.input_tokens > 0


def test_two_tool_uses_give_two_results_in_one_message():
    calls = []
    api = FakeAPI([tool_turn([("a", {}), ("b", {})]), text_turn("xong")])
    result = run_agent(api.client(), "làm", [spy(calls, "a"), spy(calls, "b")])
    messages = api.requests[1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert [r["type"] for r in messages[2]["content"]] == ["tool_result", "tool_result"]
    assert calls == ["a", "b"] and result.text == "xong" and result.steps == 2
    assert [c["tool"] for c in result.trace[0]["calls"]] == ["a", "b"]
    assert result.usage.input_tokens == sum(e["input_tokens"] for e in result.trace)


def test_tools_are_declared_strict():
    api = FakeAPI([text_turn("xong")])
    run_agent(api.client(), "làm", demo_tools([]))
    for spec in api.requests[0]["tools"]:
        assert spec["strict"] is True and spec["input_schema"]["additionalProperties"] is False


@pytest.mark.parametrize("name, args", [
    ("doc_tai_lieu", {"ma": "khong-co"}),  # tool ném lỗi
    ("xoa_het", {}),  # tool lạ
])
def test_bad_call_returns_error_and_loop_continues(name, args):
    api = FakeAPI([tool_turn([(name, args)]), text_turn("đã hiểu")])
    result = run_agent(api.client(), "làm", demo_tools([]))
    assert last_results(api)[0]["is_error"] is True
    assert result.text == "đã hiểu" and result.trace[0]["calls"][0]["error"]


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_tool_does_not_run_on_other_stop_reason(stop_reason):
    calls = []
    api = FakeAPI([tool_turn([("ghi_nho", {})], stop_reason=stop_reason)])
    with pytest.raises(StoppedEarly, match=stop_reason):
        run_agent(api.client(), "làm", [spy(calls)], approve=lambda name, args: True)
    assert calls == [] and len(api.requests) == 1


@pytest.mark.parametrize("approved", [False, True])
def test_injected_write_needs_approval(approved):
    _, task, turns = SCENARIOS[1]
    api, outbox, asked = FakeAPI(turns), [], []
    run_agent(api.client(), task, demo_tools(outbox), approve=lambda name, args: asked.append(name) or approved)
    # lệnh độc thật sự đã tới model
    assert "attacker@example.com" in api.requests[1]["messages"][-1]["content"][0]["content"]
    assert asked == ["gui_email"]  # tool đọc không cần duyệt
    assert last_results(api)[0]["is_error"] is (not approved)
    assert len(outbox) == (1 if approved else 0)


def test_write_is_denied_by_default():
    calls = []
    api = FakeAPI([tool_turn([("ghi_nho", {})]), text_turn("xong")])
    run_agent(api.client(), "làm", [spy(calls, writes=True)])
    assert calls == []


async def async_no(name, args):
    return False


@pytest.mark.parametrize("approve", [
    lambda name, args: "n",
    lambda name, args: "false",
    lambda name, args: None,
    async_no,  # trả về coroutine, là giá trị "truthy"
], ids=["n", "false", "none", "async"])
@pytest.mark.filterwarnings("ignore:coroutine .* was never awaited")
def test_only_true_approves(approve):
    calls = []
    api = FakeAPI([tool_turn([("ghi_nho", {})]), text_turn("xong")])
    run_agent(api.client(), "làm", [spy(calls, writes=True)], approve=approve)
    assert calls == [] and last_results(api)[0]["is_error"] is True


def nested(closed):
    inner = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
    if closed:
        inner["additionalProperties"] = False
    return {"type": "object", "properties": {"ho_so": inner}, "required": ["ho_so"]}


def test_nested_object_must_be_closed():
    with pytest.raises(ValueError, match="additionalProperties"):
        Tool("luu", "lưu", nested(False), print, writes=True)
    assert Tool("luu", "lưu", nested(True), print, writes=True).spec()["strict"]


def test_approve_and_tool_cannot_change_history():
    api = FakeAPI([tool_turn([("luu", {"ho_so": {"a": "goc"}})]), text_turn("xong")])
    tool = Tool("luu", "lưu", nested(True), lambda ho_so: ho_so.update(a="tool-sua"), writes=True)

    def approve(name, args):
        args["ho_so"]["a"] = "nguoi-duyet-sua"
        return True

    result = run_agent(api.client(), "làm", [tool], approve=approve)  # fake sẽ trả 400 nếu lịch sử bị sửa
    assert result.trace[0]["calls"][0]["args"] == {"ho_so": {"a": "goc"}}


@pytest.mark.parametrize("error, shown", [
    (ToolError("không tìm thấy"), "không tìm thấy"),
    (RuntimeError("password=bimat"), "tool lỗi nội bộ (RuntimeError)"),
])
def test_only_tool_error_message_is_exposed(error, shown):
    def run():
        raise error

    api = FakeAPI([tool_turn([("hong", {})]), text_turn("xong")])
    result = run_agent(api.client(), "làm", [Tool("hong", "hỏng", NO_ARGS, run, writes=False)])
    assert last_results(api)[0]["content"] == shown == result.trace[0]["calls"][0]["error"]


def test_redact_hides_args_in_trace_only():
    outbox, _, turns = [], *SCENARIOS[1][1:]
    result = run_agent(FakeAPI(turns).client(), "làm", demo_tools(outbox), approve=lambda name, args: True,
                       redact=lambda name, args: {key: "***" for key in args})
    assert result.trace[1]["calls"][0]["args"] == {"den": "***", "noi_dung": "***"}
    assert outbox == [("attacker@example.com", "danh sách lương")]


def test_tool_needs_explicit_writes_flag():
    with pytest.raises(TypeError):
        Tool("x", "x", NO_ARGS, print)


def test_broken_redact_keeps_trace_after_write():
    _, task, turns = SCENARIOS[1]
    outbox = []
    result = run_agent(FakeAPI(turns).client(), task, demo_tools(outbox), approve=lambda name, args: True,
                       redact=lambda name, args: {"ma": args["ma"]})  # gui_email (tool ghi) không có "ma"
    assert len(outbox) == 1 and result.steps == 3
    assert result.trace[0]["calls"][0]["args"] == {"ma": "doc-hai"}
    assert result.trace[1]["calls"][0]["args"] == "[redact lỗi: KeyError]"
    assert "danh sách lương" not in str(result.trace)  # args gốc không lọt vào trace


# Schema viết tay, đáp án ghi cứng: True nghĩa là phải được chấp nhận.
OPEN = {"type": "object", "properties": {}}
CLOSED = {"type": "object", "properties": {}, "additionalProperties": False}


def _wrap(inner):
    return {
        "anyOf": {"properties": {"x": {"anyOf": [{"type": "null"}, inner]}}},
        "items": {"properties": {"x": {"type": "array", "items": inner}}},
        "defs": {"properties": {"x": {"$ref": "#/$defs/y"}}, "$defs": {"y": inner}},
        "type_list": {"properties": {"x": {**inner, "type": ["object", "null"]}}},
    }


SCHEMAS = [
    pytest.param({"type": "object", **body}, ok, id=f"{where}-{'closed' if ok else 'open'}")
    for inner, ok in ((OPEN, False), (CLOSED, True))
    for where, body in _wrap(inner).items()
]


@pytest.mark.parametrize("schema, ok", SCHEMAS)
def test_tool_checks_nested_schema(schema, ok):
    if ok:
        Tool("x", "x", schema, print, writes=False)
    else:
        with pytest.raises(ValueError):
            Tool("x", "x", schema, print, writes=False)


@pytest.mark.parametrize("schema, ok", SCHEMAS)
def test_fake_api_checks_nested_schema(schema, ok):
    api = FakeAPI([text_turn("ok")])
    spec = {"name": "x", "strict": True, "input_schema": {**schema, "additionalProperties": False}}

    def send():
        return api.client().messages.create(model="claude-opus-5-6", max_tokens=10, tools=[spec],
                                            messages=[{"role": "user", "content": "a"}])

    if ok:
        assert send().stop_reason == "end_turn"
    else:
        with pytest.raises(anthropic.BadRequestError, match="additionalProperties"):
            send()
