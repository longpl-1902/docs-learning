"""Hợp đồng HTTP: mã trạng thái, kiểm đầu vào, xác thực, phân quyền, log.

Chạy:  pytest code/ch06/test_api.py -q
"""
import logging

import pytest
from fastapi.testclient import TestClient

import token_gia
from api import MAX_BODY, create_app
from store import JobStore

AN = {"Authorization": "Bearer token-an"}
BINH = {"Authorization": "Bearer token-binh"}
TOKENS = {"token-an": "an", "token-binh": "binh"}


@pytest.fixture
def store(tmp_path):
    return JobStore(tmp_path / "jobs.db")


@pytest.fixture
def client(store):
    with TestClient(create_app(store, TOKENS)) as c:
        yield c


def gui(client, body, headers=AN, key=None):
    return client.post("/jobs", json=body, headers=headers | ({"Idempotency-Key": key} if key else {}))


def test_create_then_read(client):
    r = gui(client, {"prompt": "xin chào"})
    assert r.status_code == 202
    assert r.headers["location"] == f"/jobs/{r.json()['id']}"
    assert client.get(r.headers["location"], headers=AN).json()["status"] == "queued"


def test_idempotency_key_over_http(client):
    a = gui(client, {"prompt": "x"}, key="k1")
    b = gui(client, {"prompt": "x"}, key="k1")
    assert a.status_code == b.status_code == 202
    assert a.json()["id"] == b.json()["id"]
    assert gui(client, {"prompt": "khác"}, key="k1").status_code == 409


def test_other_users_job_looks_exactly_like_a_missing_one(client):
    duong = gui(client, {"prompt": "x"}).headers["location"]
    cua_an = client.get(duong, headers=BINH)
    khong_co = client.get("/jobs/khong-co", headers=BINH)
    assert cua_an.status_code == khong_co.status_code == 404
    assert cua_an.json() == khong_co.json()


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer sai"}, {"Authorization": "token-an"},
                                     {"Authorization": b"Bearer t\xe9"}])
def test_missing_or_wrong_token_is_401(client, headers):
    for r in (client.post("/jobs", json={"prompt": "x"}, headers=headers),
              client.get("/jobs/abc", headers=headers),
              client.get("/stream", headers=headers)):
        assert r.status_code == 401
        assert r.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("body", [{}, {"prompt": ""}, {"prompt": "x" * 2001}, {"prompt": "x", "la": 1},
                                  {"prompt": "x", "max_tokens": "5"}, {"prompt": "x", "max_tokens": 0}, [1]])
def test_bad_body_is_422(client, body):
    assert gui(client, body).status_code == 422


def test_oversized_body_is_413(client):
    assert gui(client, {"prompt": "x" * MAX_BODY}).status_code == 413
    khuc = (b"x" * 1024 for _ in range(40))  # không có Content-Length
    assert client.post("/jobs", content=khuc, headers=AN).status_code == 413


def test_healthz_needs_no_token(client):
    assert client.get("/healthz").json() == {"status": "ok"}


def test_log_has_request_id_and_no_content(client, caplog):
    with caplog.at_level(logging.INFO, logger="ch06.api"):
        r = gui(client, {"prompt": "BÍ-MẬT-TRONG-PROMPT"}, key="khoa-bi-mat")
        client.get("/jobs/duong-dan-la?q=bi-mat-query", headers=AN)
    log = caplog.text
    assert f"request_id={r.headers['x-request-id']}" in log
    assert "path=/jobs/{job_id} status=404" in log
    for cam in ("BÍ-MẬT", "token-an", "khoa-bi-mat", "duong-dan-la", "bi-mat-query"):
        assert cam not in log


def test_stream_frames_and_error_event(store, monkeypatch, caplog):
    monkeypatch.setattr(token_gia, "CHO_DAU", 0)
    monkeypatch.setattr(token_gia, "CHO_GIUA", 0)
    with TestClient(create_app(store, TOKENS)) as c:
        r = c.get("/stream?n=3", headers=AN)
        assert r.headers["content-type"].startswith("text/event-stream")
        assert r.text.count("data: ") == 4 and r.text.endswith("event: done\ndata: {}\n\n")
        assert c.get("/stream?n=201", headers=AN).status_code == 422

    async def hong(n):
        yield "a\nb"
        raise RuntimeError("chi tiết nội bộ")

    with TestClient(create_app(store, TOKENS, sinh=hong)) as c:
        r = c.get("/stream", headers=AN)
    assert r.status_code == 200  # header đã đi trước khi lỗi xảy ra
    assert 'data: {"text": "a\\nb"}\n\n' in r.text
    assert "event: error" in r.text and "nội bộ" not in r.text
    assert f"request_id={r.headers['x-request-id']} stream hỏng: RuntimeError" in caplog.text
    assert "nội bộ" not in caplog.text


def test_500_has_request_id_and_log_has_no_message(tmp_path, caplog):
    class Hong(JobStore):
        def submit(self, owner, payload, idem_key=None):
            raise RuntimeError("nội dung: " + payload["prompt"])

    with TestClient(create_app(Hong(tmp_path / "jobs.db"), TOKENS), raise_server_exceptions=False) as c:
        with caplog.at_level(logging.INFO):
            r = gui(c, {"prompt": "PROMPT-RIÊNG"})
    assert r.status_code == 500
    assert f"request_id={r.headers['x-request-id']} lỗi RuntimeError" in caplog.text
    assert "PROMPT-RIÊNG" not in caplog.text


@pytest.mark.parametrize("than", [b'{"prompt": "\\ud800"}', b'{"prompt": "x", "\\ud800": 1}', b'{"prompt":'])
def test_hostile_body_is_422_and_input_is_not_echoed(store, than):
    with TestClient(create_app(store, TOKENS), raise_server_exceptions=False) as c:
        r = c.post("/jobs", content=than, headers=AN | {"Content-Type": "application/json"})
    assert r.status_code == 422
    assert all(set(loi) == {"loc", "msg", "type"} for loi in r.json()["detail"])
