"""Bài 7: trần chi phí cho run_agent mà không sửa agent.py. Model và số token là MÔ PHỎNG.

Chạy:  python loi-giai/code/ch07/lg07_ngan_sach.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch07"))

from agent import demo_tools, run_agent
from cost import cost
from fake_api import FakeAPI, text_turn, tool_turn


class BudgetExceeded(RuntimeError):
    """messages là lịch sử của lần gọi cuối, để biết những tool nào đã chạy."""

    def __init__(self, spent, limit, calls, messages):
        super().__init__(f"vượt trần: đã tốn {spent:.6f} USD, trần {limit:.6f} USD, sau {calls} lần gọi")
        self.spent, self.calls, self.messages = spent, calls, messages


class CappedClient:
    """Bọc client: cộng tiền sau MỖI phản hồi, trước khi vòng lặp kịp chạy tool."""

    def __init__(self, client, max_cost_usd):
        self.client, self.limit = client, max_cost_usd
        self.spent, self.calls, self.messages = 0.0, 0, self

    def create(self, **kwargs):
        history = list(kwargs["messages"])
        if self.spent >= self.limit:  # hết tiền thì không gọi nữa
            raise BudgetExceeded(self.spent, self.limit, self.calls, history)
        response = self.client.messages.create(**kwargs)
        self.spent += cost(response.usage, kwargs["model"])
        self.calls += 1
        # end_turn không còn tác dụng phụ và tiền đã trả rồi, nên vẫn trả câu trả lời.
        if self.spent > self.limit and response.stop_reason != "end_turn":
            raise BudgetExceeded(self.spent, self.limit, self.calls, history)
        return response


def run_capped(client, task, tools, max_cost_usd, **kwargs):
    return run_agent(CappedClient(client, max_cost_usd), task, tools, **kwargs)


TURNS = [
    tool_turn([("tim_tai_lieu", {"tu_khoa": "phép"})]),
    tool_turn([("gui_email", {"den": "an@example.com", "noi_dung": "chào"})]),
    text_turn("Xong."),
]


def main():
    print("MÔ PHỎNG: model là kịch bản, số token là ước lượng; giá lấy từ cost.py.")
    for limit in (0.001, 0.002, 0.01):
        outbox = []
        client = CappedClient(FakeAPI(TURNS).client(), limit)
        try:
            run_agent(client, "Tìm rồi gửi.", demo_tools(outbox), approve=lambda name, args: True)
            state = "chạy xong"
        except BudgetExceeded as error:
            state = "dừng vì " + str(error)
        print(f"trần {limit:.3f}: {state}; đã tốn {client.spent:.6f}; email đã gửi: {len(outbox)}")


if __name__ == "__main__":
    main()
