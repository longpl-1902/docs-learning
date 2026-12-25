"""Claude API giả chạy trong tiến trình: không cần key, không tốn tiền, kết quả tất định.

Mọi số liệu sinh ra ở đây (câu trả lời, token) đều là MÔ PHỎNG. FakeAPI chỉ trả đúng kịch
bản bạn đưa vào, nên nó kiểm được code của bạn chứ không nói gì về chất lượng model.

Nó cũng từ chối (400) những request sai theo luật của claude-opus-5-6, bất kể bạn ghi model nào.
Một chỗ nghiêm hơn cho chắc: bỏ khối thinking của lượt gọi tool cũng bị từ chối.
Luật "không sửa lịch sử" chỉ áp dụng sau lượt có khối thinking. API thật có thể trả khối này ở
bất kỳ lượt nào, nên khi thử hội thoại nhiều lượt hãy dùng text_turn(..., thinking=True).

KHÔNG kiểm (chưa xác minh API thật xử lý thế nào): tool_result không có tool_use tương ứng,
max_tokens=0, content rỗng, tên tool trùng hoặc có dấu. Qua được FakeAPI chưa chắc qua API thật.

Dùng:  api = FakeAPI([tool_turn([("tim", {"q": "a"})]), text_turn("xong")])
       client = api.client()
"""
import itertools
import json

import anthropic
import httpx2

_ids = itertools.count(1)  # id phải duy nhất giữa mọi lượt


def _thinking_block():
    return {"type": "thinking", "thinking": "", "signature": f"sig-{next(_ids)}"}


def text_turn(text, stop_reason="end_turn", thinking=False):
    content = [_thinking_block()] if thinking else []
    content.append({"type": "text", "text": text})
    return {"status": 200, "stop_reason": stop_reason, "content": content}


def tool_turn(calls, thinking=True, stop_reason="tool_use"):
    """Một lượt gọi tool: calls là danh sách (tên, input)."""
    content = [_thinking_block()] if thinking else []
    for name, args in calls:
        content.append({"type": "tool_use", "id": f"toolu_{next(_ids)}", "name": name, "input": args})
    return {"status": 200, "stop_reason": stop_reason, "content": content}


def error_turn(status):
    kinds = {401: "authentication_error", 429: "rate_limit_error", 500: "api_error", 529: "overloaded_error"}
    return {"status": status, "error": kinds.get(status, "api_error")}


def _blocks(message):
    content = message["content"]
    return content if isinstance(content, list) else [{"type": "text", "text": content}]


def _strip_none(block):
    return {k: v for k, v in block.items() if v is not None}


def _clean(block):
    """Chuẩn hóa một khối để so sánh: bỏ cache_control và None, content chuỗi thành khối text."""
    block = {k: v for k, v in _strip_none(block).items() if k != "cache_control"}
    if block.get("type") == "tool_result" and "content" in block:
        block["content"] = [_clean(b) for b in _blocks(block)]
    return block


def _prefix(body, messages):
    """Dấu của mọi thứ đứng trước một lượt: system, danh sách tool và các message cũ."""
    system = body.get("system") or []
    if isinstance(system, str):
        system = [{"type": "text", "text": system}]
    tools = sorted(body.get("tools") or [], key=lambda t: t.get("name", ""))  # đổi thứ tự thì không sao
    return json.dumps([
        [_clean(b) for b in system],
        [{k: v for k, v in t.items() if k != "cache_control"} for t in tools],
        [[m["role"], [_clean(b) for b in _blocks(m)]] for m in messages],
    ], sort_keys=True)


def _has_open_object(schema):
    """Viết riêng, không dùng chung với code được kiểm: nếu chung, một lỗi sẽ lọt cả hai phía."""
    pending = [schema]
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(node)
        elif isinstance(node, dict):
            kinds = node.get("type")
            kinds = kinds if isinstance(kinds, list) else [kinds]
            if "object" in kinds and node.get("additionalProperties") is not False:
                return True
            pending.extend(node.values())
    return False


class FakeAPI:
    def __init__(self, turns):
        self.turns = list(turns)
        self.requests = []  # body của mọi request, kể cả request bị từ chối
        self._issued = {}  # id của tool_use -> content của lượt đã phát
        self._prefixes = {}  # signature của khối thinking -> dấu của phần đứng trước nó

    def client(self, max_retries=0):
        transport = httpx2.MockTransport(self._handle)
        return anthropic.Anthropic(
            api_key="test", max_retries=max_retries, http_client=anthropic.DefaultHttpxClient(transport=transport)
        )

    def _check(self, body):
        """Trả về thông báo lỗi, hoặc None nếu request hợp lệ."""
        if body.get("max_tokens") is None:
            return "max_tokens: Field required"
        for name in ("temperature", "top_p", "top_k"):
            if name in body:
                return f"{name} is not supported for this model"
        thinking = body.get("thinking") or {}
        if thinking and (thinking.get("type") != "adaptive" or "budget_tokens" in thinking):
            return "thinking: only adaptive (or omitted) is supported for this model"
        for tool in body.get("tools") or []:
            if tool.get("strict") and _has_open_object(tool.get("input_schema")):
                return "strict tool schema: every object needs additionalProperties: false"
        if (body.get("tool_choice") or {}).get("type") in ("any", "tool"):
            return 'tool_choice: type "tool" and "any" are not supported for this model'
        messages = body.get("messages") or []
        if not messages or messages[-1]["role"] == "assistant":
            return "the conversation must end with a user message"
        if messages[0]["role"] != "user":
            return "the first message must be from the user"
        for i, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            blocks = _blocks(message)
            for block in blocks:
                seen = self._prefixes.get(block.get("signature"))
                if seen is not None and _prefix(body, messages[:i]) not in seen:
                    return "system, tools or earlier messages changed after a thinking block (keep history append-only)"
            used = [b["id"] for b in blocks if b["type"] == "tool_use"]
            for tool_id in used:
                issued = self._issued.get(tool_id)
                if issued is not None and [_clean(b) for b in blocks] != [_clean(b) for b in issued]:
                    return "assistant content was modified: send response.content back unchanged"
            # message cuối là user (đã kiểm ở trên) nên messages[i + 1] luôn tồn tại
            answered = {b.get("tool_use_id") for b in _blocks(messages[i + 1]) if b["type"] == "tool_result"}
            if used and (messages[i + 1]["role"] != "user" or not set(used) <= answered):
                return "tool_use ids were found without tool_result blocks in the next message"
        return None

    def _handle(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        problem = self._check(body)
        if problem is None and not self.turns:
            problem = "FakeAPI: hết kịch bản, code gọi nhiều lần hơn dự kiến"
        if problem:
            return self._error(400, "invalid_request_error", problem)
        turn = self.turns.pop(0)
        if turn["status"] != 200:
            return self._error(turn["status"], turn["error"], "lỗi mô phỏng")
        for block in turn["content"]:
            if block["type"] == "thinking":
                self._prefixes.setdefault(block["signature"], set()).add(_prefix(body, body["messages"]))
            if block["type"] == "tool_use":
                self._issued[block["id"]] = turn["content"]
        usage = {  # ước lượng thô theo số ký tự, chỉ để có số mà cộng
            "input_tokens": len(request.content) // 4,
            "output_tokens": len(json.dumps(turn["content"])) // 4,
        }
        return httpx2.Response(200, json={
            "id": f"msg_{next(_ids)}", "type": "message", "role": "assistant", "model": body.get("model", ""),
            "content": turn["content"], "stop_reason": turn["stop_reason"], "stop_sequence": None, "usage": usage,
        })

    @staticmethod
    def _error(status, kind, message):
        return httpx2.Response(
            status,
            headers={"retry-after-ms": "1"},  # để SDK retry ngay, test không phải chờ
            json={"type": "error", "error": {"type": kind, "message": message}},
        )
