"""Sinh token giả (mô phỏng một model): chờ lâu trước mẩu đầu, rồi nhả từng mẩu.

Chạy:  python code/ch06/token_gia.py
"""
from __future__ import annotations

import asyncio
import random

CHO_DAU = 0.2  # giây trước mẩu đầu tiên
CHO_GIUA = 0.05  # giây giữa hai mẩu liền nhau
TU = ["mô", "hình", "đang", "trả", "lời", "từng", "mẩu", "một"]


async def sinh_token(n: int, seed: int = 0):
    rng = random.Random(seed)
    await asyncio.sleep(CHO_DAU)  # await nhường event loop cho yêu cầu khác
    for i in range(n):
        if i:
            await asyncio.sleep(CHO_GIUA)
        yield rng.choice(TU) + " "


async def main() -> None:
    async for mau in sinh_token(12):
        print(mau, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
