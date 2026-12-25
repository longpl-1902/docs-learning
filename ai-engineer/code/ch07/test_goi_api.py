import anthropic
import pytest
from pydantic import BaseModel

from fake_api import FakeAPI, error_turn, text_turn, tool_turn
from llm import OutputError, ask, extract, main

HI = [{"role": "user", "content": "chào"}]


class Person(BaseModel):
    name: str
    age: int


def create(client, **overrides):
    kwargs = {"model": "claude-opus-5-6", "max_tokens": 100, "messages": HI, **overrides}
    return client.messages.create(**kwargs)


@pytest.mark.parametrize("bad, word", [
    ({"extra_body": {"max_tokens": None}}, "max_tokens"),  # SDK bắt buộc tham số này, phải ép qua extra_body
    ({"extra_body": {"temperature": 0.5}}, "temperature"),
    ({"extra_body": {"top_p": 0.9}}, "top_p"),
    ({"extra_body": {"top_k": 5}}, "top_k"),
    ({"thinking": {"type": "disabled"}}, "thinking"),
    ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, "thinking"),
    ({"tool_choice": {"type": "any"}}, "tool_choice"),
    ({"tool_choice": {"type": "tool", "name": "x"}}, "tool_choice"),
    ({"messages": HI + [{"role": "assistant", "content": "{"}]}, "end with a user"),
    ({"messages": [{"role": "assistant", "content": "a"}] + HI}, "first message"),
    ({"thinking": {"type": "between_tools"}}, "thinking"),
    ({"thinking": {"type": "enabled"}}, "thinking"),
    ({"tools": [{"name": "x", "strict": True, "input_schema": {"type": "object", "properties": {}}}]},
     "additionalProperties"),
])
def test_fake_rejects_bad_request(bad, word):
    api = FakeAPI([text_turn("không tới lượt này")])
    with pytest.raises(anthropic.BadRequestError, match=word):
        create(api.client(), **bad)
    assert len(api.turns) == 1  # request sai không tiêu mất kịch bản


def _after_tool_turn():
    api = FakeAPI([tool_turn([("a", {}), ("b", {})]), text_turn("ok")])
    client = api.client()
    response = create(client)
    results = [{"type": "tool_result", "tool_use_id": b.id, "content": "r"}
               for b in response.content if b.type == "tool_use"]
    return client, response.content, results


def send(client, content, results):
    messages = HI + [{"role": "assistant", "content": content}, {"role": "user", "content": results}]
    return create(client, messages=messages)


def test_fake_accepts_unchanged_turn():
    client, content, results = _after_tool_turn()
    assert send(client, content, results).stop_reason == "end_turn"


@pytest.mark.parametrize("broken", ["missing", "wrong_id"])
def test_fake_rejects_unanswered_tool_use(broken):
    client, content, results = _after_tool_turn()
    results = results[:1] if broken == "missing" else [results[0], {**results[1], "tool_use_id": "toolu_khac"}]
    with pytest.raises(anthropic.BadRequestError, match="tool_result"):
        send(client, content, results)


@pytest.mark.parametrize("broken", ["no_thinking", "new_signature"])
def test_fake_rejects_edited_assistant_content(broken):
    client, content, results = _after_tool_turn()
    blocks = [b.model_dump(exclude_unset=True) for b in content]
    if broken == "no_thinking":
        blocks = blocks[1:]
    else:
        blocks[0]["signature"] = "khac"
    with pytest.raises(anthropic.BadRequestError, match="modified"):
        send(client, blocks, results)


TOOLS = [{"name": n, "description": n, "input_schema": {"type": "object"}} for n in ("a", "b")]


def _history():
    """Một hội thoại đã qua một lượt có thinking, sẵn để gửi tiếp."""
    api = FakeAPI([tool_turn([("a", {})]), text_turn("ok")])
    client = api.client()
    first = create(client, system="giữ nguyên", tools=TOOLS)
    results = [{"type": "tool_result", "tool_use_id": first.content[1].id, "content": "r"}]
    messages = HI + [{"role": "assistant", "content": first.content}, {"role": "user", "content": results}]
    return client, messages


@pytest.mark.parametrize("change", [
    {"system": "bây giờ là 10:01"},
    {"tools": TOOLS[:1]},
    {"tools": [{**TOOLS[0], "description": "khác"}, TOOLS[1]]},
    {"first": "câu hỏi đã bị sửa"},
], ids=["system", "drop_tool", "edit_tool", "old_message"])
def test_fake_rejects_changed_prefix(change):
    client, messages = _history()
    if "first" in change:
        messages[0] = {"role": "user", "content": change.pop("first")}
    with pytest.raises(anthropic.BadRequestError, match="append-only"):
        create(client, **{"system": "giữ nguyên", "tools": TOOLS, "messages": messages, **change})


def test_fake_accepts_equivalent_prefix():
    client, messages = _history()
    cache = {"cache_control": {"type": "ephemeral"}}
    messages[0] = {"role": "user", "content": [{"type": "text", "text": "chào", **cache}]}
    response = create(client, system=[{"type": "text", "text": "giữ nguyên", **cache}],
                      tools=[TOOLS[1], {**TOOLS[0], **cache}], messages=messages)
    assert response.stop_reason == "end_turn"


@pytest.mark.parametrize("argv, code", [([], 2), (["--khac"], 2)])
def test_main_does_not_call_without_flag(argv, code, monkeypatch, capsys):
    monkeypatch.setattr("llm.make_client", lambda: pytest.fail("không được tạo client"))
    assert main(argv) == code
    out = capsys.readouterr().out
    assert "--goi-that" in out and "ant auth login" in out and "ANTHROPIC_API_KEY" in out


def test_fake_accepts_cache_control_on_replayed_tool_use():
    client, content, results = _after_tool_turn()
    blocks = [b.model_dump(exclude_unset=True) for b in content]
    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    assert send(client, blocks, results).stop_reason == "end_turn"


@pytest.mark.parametrize("change, ok", [
    (None, True), ("system", False), ("old_message", False),
], ids=["unchanged", "system", "old_message"])
def test_text_only_conversation_with_thinking_is_append_only(change, ok):
    api = FakeAPI([text_turn("một", thinking=True), text_turn("hai")])
    client = api.client()
    first = create(client, system="s")
    messages = HI + [{"role": "assistant", "content": first.content}, {"role": "user", "content": "tiếp"}]
    system = "khác" if change == "system" else "s"
    if change == "old_message":
        messages[0] = {"role": "user", "content": "đã sửa"}
    if ok:
        assert create(client, system=system, messages=messages).stop_reason == "end_turn"
    else:
        with pytest.raises(anthropic.BadRequestError, match="append-only"):
            create(client, system=system, messages=messages)


# Nhánh --goi-that: make_client được thay bằng client giả, không có request nào ra mạng.
def test_main_with_flag_prints_reply(monkeypatch, capsys):
    api = FakeAPI([text_turn("câu trả lời giả", thinking=True)])
    monkeypatch.setattr("llm.make_client", api.client)
    assert main(["--goi-that"]) == 0
    out = capsys.readouterr().out
    assert "câu trả lời giả" in out and "stop_reason=end_turn" in out
    assert len(api.requests) == 1


def _no_credentials():
    raise TypeError("Could not resolve authentication method")  # thông báo mô phỏng


@pytest.mark.parametrize("factory", [_no_credentials, lambda: FakeAPI([error_turn(401)]).client()],
                         ids=["no_credentials", "rejected"])
def test_main_with_flag_explains_login(factory, monkeypatch, capsys):
    monkeypatch.setattr("llm.make_client", factory)
    assert main(["--goi-that"]) == 2
    assert "Chưa đăng nhập được" in capsys.readouterr().out


def test_fake_reports_exhausted_script():
    with pytest.raises(anthropic.BadRequestError, match="hết kịch bản"):
        create(FakeAPI([]).client())


def test_ask_returns_text_and_metadata():
    api = FakeAPI([text_turn("xin chào", stop_reason="max_tokens")])
    reply = ask(api.client(), "chào", system="ngắn gọn")
    assert (reply.text, reply.stop_reason) == ("xin chào", "max_tokens")
    assert reply.usage.input_tokens > 0 and reply.latency_s >= 0
    assert api.requests[0]["system"] == "ngắn gọn"


def test_extract_returns_object():
    api = FakeAPI([text_turn('{"name": "An", "age": 30}')])
    assert extract(api.client(), "An 30 tuổi", Person) == Person(name="An", age=30)
    assert api.requests[0]["output_config"]["format"]["type"] == "json_schema"


@pytest.mark.parametrize("turn", [
    text_turn('{"name": "An", "a', stop_reason="max_tokens"),
    text_turn('{"name": "An", "age": 30}', stop_reason="max_tokens"),  # JSON trọn nhưng vẫn bị cắt
    text_turn("Tôi không thể giúp.", stop_reason="refusal"),
    {"status": 200, "stop_reason": "refusal", "content": []},
    text_turn('{"name": "An", "age": 30}', stop_reason="schema_enforcement_failed"),
    {"status": 200, "stop_reason": "schema_enforcement_failed", "content": []},
])
def test_extract_rejects_unusable_output(turn):
    with pytest.raises(OutputError):
        extract(FakeAPI([turn]).client(), "An 30 tuổi", Person)


def test_sdk_retries_overloaded_once():
    api = FakeAPI([error_turn(529), text_turn("ok")])
    assert ask(api.client(max_retries=1), "chào").text == "ok"
    assert len(api.requests) == 2
