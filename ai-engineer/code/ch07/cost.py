"""Ước tính chi phí gọi Claude, có và không có prompt caching.

Giá tính bằng USD cho một triệu token, lấy theo tài liệu SDK, soạn ngày 2026-12-25.
Giá thay đổi được: kiểm lại trang giá chính thức trước khi dùng để quyết định.

Chạy:  python code/ch07/cost.py
"""
PRICES = {  # model: (vào, ra, đọc cache)
    "claude-opus-5-6": (4.00, 20.00, 0.20),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),  # mức cho prompt tối đa 100K token
}
# Prompt dài hơn 100K token thì cả request tính theo mức này.
HAIKU_LONG = (0.50, 2.50, 0.05)
CACHE_WRITE = 1.25  # ghi cache 5 phút = 1,25 lần giá vào
MIN_PREFIX = 512  # prefix ngắn hơn thì không được cache, và API không báo lỗi
HAIKU_LIMIT = 100_000


def _price(model, prompt_tokens):
    if model == "claude-haiku-5-5" and prompt_tokens > HAIKU_LIMIT:
        return HAIKU_LONG
    return PRICES[model]


def cost(usage, model):
    """Tiền của một lần gọi, từ response.usage. input_tokens KHÔNG gồm token cache.

    Chỉ đúng với cache 5 phút: mọi token ghi cache được tính 1,25 lần giá vào. Cache 1 giờ
    có giá ghi 2 lần, hàm này sẽ tính thiếu.
    """
    fresh = usage.input_tokens
    written = usage.cache_creation_input_tokens or 0
    read = usage.cache_read_input_tokens or 0
    price_in, price_out, price_read = _price(model, fresh + written + read)
    total = fresh * price_in + written * price_in * CACHE_WRITE + read * price_read + usage.output_tokens * price_out
    return total / 1e6


def cached_cost(prefix, suffix, out, n, model):
    """Tiền của n lần gọi chung một prefix được cache 5 phút.

    Giả định: lần đầu ghi cache, mọi lần sau đều trúng (các lần gọi cách nhau dưới 5 phút).
    """
    price_in, price_out, price_read = _price(model, prefix + suffix)
    rest = n * (suffix * price_in + out * price_out)
    if n == 0 or prefix < MIN_PREFIX:
        return (rest + n * prefix * price_in) / 1e6
    return (rest + prefix * price_in * CACHE_WRITE + (n - 1) * prefix * price_read) / 1e6


def uncached_cost(prefix, suffix, out, n, model):
    price_in, price_out, _ = _price(model, prefix + suffix)
    return n * ((prefix + suffix) * price_in + out * price_out) / 1e6


def main():
    prefix, suffix, out = 10_000, 500, 300
    print("Giá soạn ngày 2026-12-25, hãy kiểm lại. Đơn vị: USD.")
    print(f"Prefix {prefix} token, phần đổi {suffix} token, đầu ra {out} token mỗi lần gọi.")
    print("Giá Haiku trong bảng là mức cho prompt tối đa 100K token.\n")
    print(f"{'model':<19}{'số lần':>8}{'không cache':>14}{'có cache':>12}{'tiết kiệm':>11}")
    for model in PRICES:
        for n in (1, 2, 10, 100):
            plain, cached = uncached_cost(prefix, suffix, out, n, model), cached_cost(prefix, suffix, out, n, model)
            print(f"{model:<19}{n:>8}{plain:>14.5f}{cached:>12.5f}{1 - cached / plain:>11.0%}")


if __name__ == "__main__":
    main()
