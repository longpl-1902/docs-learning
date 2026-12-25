"""Bài 4: chia 5% traffic cho bản mới bằng hash, ổn định theo người dùng.

Chạy:  python loi-giai/code/ch08/lg08_canary.py
"""
import hashlib

SO_XO = 10_000  # độ mịn 0,01%


def xo(user_id, salt):
    """Người dùng này rơi vào xô nào. Không dùng hash(): nó đổi theo tiến trình với chuỗi."""
    digest = hashlib.sha256(f"{salt}:{user_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % SO_XO


def dung_ban_moi(user_id, percent, salt):
    """salt riêng cho mỗi đợt phát hành, để không phải lúc nào cũng cùng một nhóm chịu rủi ro."""
    return xo(user_id, salt) < percent * SO_XO / 100


def main():
    users = [f"u{i}" for i in range(100_000)]
    five = {u for u in users if dung_ban_moi(u, 5, "v0002")}
    twenty = {u for u in users if dung_ban_moi(u, 20, "v0002")}
    other = {u for u in users if dung_ban_moi(u, 5, "v0003")}
    print(f"5% của {len(users)} người dùng: {len(five) / len(users):.2%}")
    print(f"tăng lên 20%: {len(twenty) / len(users):.2%}, người đã ở bản mới còn nguyên: {five <= twenty}")
    print(f"đổi salt: {len(five & other) / len(five):.1%} người của đợt trước lại bị chọn (ngẫu nhiên thì khoảng 5%)")


if __name__ == "__main__":
    main()
