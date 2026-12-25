"""Retry: có trần, chờ trong biên, theo Retry-After, không thử lại lỗi của mình.

Chạy:  pytest code/ch06/test_retry.py -q
"""
import random
import time
from email.utils import formatdate

import httpx2
import pytest

from retry import LoiHTTP, retry_call


def luon_hong(exc):
    goi, cho = [], []

    def fn():
        goi.append(1)
        raise exc

    return fn, goi, cho


@pytest.mark.parametrize("seed", range(20))
def test_attempts_are_capped_and_waits_stay_in_bounds(seed):
    fn, goi, cho = luon_hong(LoiHTTP(503))
    with pytest.raises(LoiHTTP):
        retry_call(fn, tries=6, base=0.5, cap=3, rng=random.Random(seed), sleep=cho.append)
    assert len(goi) == 6
    assert len(cho) == 5  # không chờ sau lần cuối
    for c, tran in zip(cho, [0.5, 1, 2, 3, 3]):
        assert 0 <= c <= tran


@pytest.mark.parametrize("status, so_lan", [(400, 1), (401, 1), (404, 1), (409, 1), (422, 1),
                                            (408, 4), (429, 4), (500, 4), (503, 4)])
def test_which_status_codes_are_retried(status, so_lan):
    fn, goi, cho = luon_hong(LoiHTTP(status))
    with pytest.raises(LoiHTTP):
        retry_call(fn, sleep=cho.append)
    assert len(goi) == so_lan


@pytest.mark.parametrize("loi, so_lan", [(ConnectionError(), 4), (TimeoutError(), 4),
                                         (httpx2.ConnectTimeout("x"), 4), (ValueError(), 1)])
def test_which_exceptions_are_retried(loi, so_lan):
    fn, goi, cho = luon_hong(loi)
    with pytest.raises(type(loi)):
        retry_call(fn, sleep=cho.append)
    assert len(goi) == so_lan


def test_retry_after_is_honoured_even_above_cap():
    fn, goi, cho = luon_hong(LoiHTTP(429, "12"))
    with pytest.raises(LoiHTTP):
        retry_call(fn, tries=3, base=0.5, cap=8, sleep=cho.append)
    # Không bao giờ sớm hơn server yêu cầu, cộng jitter để các client không quay lại cùng lúc.
    assert 12 <= cho[0] <= 12.5 and 12 <= cho[1] <= 13


@pytest.mark.parametrize("header", ["2", "0"])
def test_retry_after_still_has_jitter(header):
    cho = set()
    for seed in range(5):
        fn, _, da_cho = luon_hong(LoiHTTP(429, header))
        with pytest.raises(LoiHTTP):
            retry_call(fn, tries=2, rng=random.Random(seed), sleep=da_cho.append)
        cho.add(da_cho[0])
    assert len(cho) == 5 and min(cho) > float(header)


def test_retry_after_as_http_date_on_a_real_httpx_error():
    request = httpx2.Request("GET", "http://example.com")
    response = httpx2.Response(503, headers={"Retry-After": formatdate(time.time() + 20, usegmt=True)}, request=request)
    fn, goi, cho = luon_hong(httpx2.HTTPStatusError("x", request=request, response=response))
    with pytest.raises(httpx2.HTTPStatusError):
        retry_call(fn, tries=2, sleep=cho.append)
    assert len(cho) == 1 and 17 <= cho[0] <= 20.5


def test_gives_up_when_server_asks_for_too_long():
    fn, goi, cho = luon_hong(LoiHTTP(429, "3600"))
    with pytest.raises(LoiHTTP):
        retry_call(fn, sleep=cho.append)
    assert (len(goi), cho) == (1, [])


def test_unreadable_retry_after_falls_back_to_backoff():
    for rac in ("sớm thôi", "nan", "inf"):
        fn, goi, cho = luon_hong(LoiHTTP(429, rac))
        with pytest.raises(LoiHTTP):
            retry_call(fn, tries=2, base=0.5, sleep=cho.append)
        assert 0 <= cho[0] <= 0.5


def test_returns_first_success():
    loi = [LoiHTTP(500)]

    def fn():
        if loi:
            raise loi.pop()
        return 7

    assert retry_call(fn, sleep=lambda s: None) == 7
    with pytest.raises(ValueError):
        retry_call(fn, tries=0)
