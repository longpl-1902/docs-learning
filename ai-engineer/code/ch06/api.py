"""Dịch vụ nhận việc chạy lâu: xác thực, phân quyền, idempotency và streaming SSE.

Chạy:  đặt biến môi trường JOBS_DB và API_TOKENS (dạng "token:user,token2:user2"), rồi
       uvicorn api:app_from_env --factory --app-dir code/ch06
"""
import json
import logging
import os
import secrets
import time
import traceback
import uuid
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from store import IdempotencyConflict, JobStore
from token_gia import sinh_token

log = logging.getLogger("ch06.api")
MAX_BODY = 16_384  # byte


class JobIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    prompt: str = Field(min_length=1, max_length=2000)
    max_tokens: int = Field(default=50, ge=1, le=200)


class Bien:
    """Middleware ASGI thuần: gắn request_id, chặn thân quá lớn, ghi log không kèm nội dung."""

    def __init__(self, app, max_body: int = MAX_BODY):
        self.app = app
        self.max_body = max_body

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = uuid.uuid4().hex[:12]
        scope["request_id"] = request_id  # để handler ghi log lỗi kèm đúng id
        status, bat_dau, da_tra_dau = 500, time.perf_counter(), False

        async def gui(message):
            nonlocal status, da_tra_dau
            if message["type"] == "http.response.start":
                da_tra_dau = True
                status = message["status"]
                message["headers"] = [*message.get("headers", []), (b"x-request-id", request_id.encode())]
            await send(message)

        try:
            # Đọc thân ở đây để dừng sớm, trước khi bất cứ ai giữ cả khối lớn trong bộ nhớ.
            than = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                than += message.get("body", b"")
                if len(than) > self.max_body:
                    return await JSONResponse({"detail": "thân yêu cầu quá lớn"}, 413)(scope, receive, gui)
                if not message.get("more_body"):
                    break
            da_phat = False

            async def phat_lai():
                nonlocal da_phat
                if da_phat:
                    return await receive()  # để lớp trong vẫn biết khi client ngắt kết nối
                da_phat = True
                return {"type": "http.request", "body": bytes(than), "more_body": False}

            await self.app(scope, phat_lai, gui)
        except Exception as e:
            # Bắt ở đây và KHÔNG ném tiếp: lớp ngoài sẽ ghi nguyên message, có thể chứa prompt.
            vi_tri = "".join(traceback.format_tb(e.__traceback__))  # file và dòng, không có message
            log.error("request_id=%s lỗi %s\n%s", request_id, type(e).__name__, vi_tri)
            if not da_tra_dau:  # header đã đi thì không đổi được mã, server sẽ tự cắt kết nối
                await JSONResponse({"detail": "lỗi phía server"}, 500)(scope, receive, gui)
        finally:
            # Ghi mẫu đường dẫn (/jobs/{job_id}), không ghi URL thật, query hay thân.
            duong = getattr(scope.get("route"), "path", "-")
            ms = (time.perf_counter() - bat_dau) * 1000
            log.info("request_id=%s method=%s path=%s status=%s ms=%.1f", request_id, scope["method"], duong, status, ms)


def create_app(store: JobStore, tokens: dict[str, str], *, sinh=sinh_token) -> FastAPI:
    app = FastAPI()
    app.add_middleware(Bien)
    bearer = HTTPBearer(auto_error=False)

    @app.exception_handler(RequestValidationError)
    async def dau_vao_sai(request: Request, exc: RequestValidationError):
        # Bỏ "input": không chép lại dữ liệu. json.dumps mặc định chỉ sinh ASCII nên không vỡ vì surrogate.
        loi = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return Response(json.dumps({"detail": loi}), 422, media_type="application/json")

    def nguoi_dung(cred: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> str:
        """Xác thực: từ token suy ra người dùng. Không bao giờ tin tên do client tự khai."""
        user = None
        if cred is not None:
            gui_len = cred.credentials.encode()
            for token, ten in tokens.items():  # so hết, không dừng sớm
                if secrets.compare_digest(gui_len, token.encode()):
                    user = ten
        if user is None:
            raise HTTPException(401, "thiếu token hoặc token sai", headers={"WWW-Authenticate": "Bearer"})
        return user

    User = Annotated[str, Depends(nguoi_dung)]

    @app.post("/jobs", status_code=202)
    def tao_job(
        body: JobIn,
        response: Response,
        user: User,
        idempotency_key: Annotated[str | None, Header(min_length=1, max_length=128)] = None,
    ):
        try:
            job = store.submit(user, body.model_dump(), idem_key=idempotency_key)
        except IdempotencyConflict:
            raise HTTPException(409, "Idempotency-Key đã dùng cho một nội dung khác") from None
        response.headers["Location"] = f"/jobs/{job.id}"
        return {"id": job.id, "status": job.status}

    @app.get("/jobs/{job_id}")
    def xem_job(job_id: str, user: User):
        job = store.get(job_id, user)  # phân quyền: chỉ thấy job của chính mình
        if job is None:
            raise HTTPException(404, "không tìm thấy job")
        return {"id": job.id, "status": job.status, "attempt": job.attempt, "result": job.result, "error": job.error}

    @app.get("/stream")
    async def stream(request: Request, user: User, n: Annotated[int, Query(ge=1, le=200)] = 20):
        # Chỉ nhận số lượng. Prompt thật phải đi trong thân POST: URL nằm trong access log.
        async def phat():
            try:
                so = 0
                async for mau in sinh(n):
                    # json.dumps để ký tự xuống dòng trong mẩu không phá khung SSE.
                    yield f"id: {so}\ndata: {json.dumps({'text': mau}, ensure_ascii=False)}\n\n"
                    so += 1
                yield "event: done\ndata: {}\n\n"
            except Exception as e:  # mã 200 đã gửi đi rồi, chỉ còn cách báo lỗi bằng sự kiện
                log.error("request_id=%s stream hỏng: %s", request.scope["request_id"], type(e).__name__)
                yield 'event: error\ndata: {"detail": "lỗi khi sinh"}\n\n'

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(phat(), media_type="text/event-stream", headers=headers)

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    return app


def app_from_env() -> FastAPI:
    """Bí mật đến từ môi trường, không nằm trong code."""
    tokens = dict(cap.split(":", 1) for cap in os.environ["API_TOKENS"].split(","))
    if not all(tokens) or not all(tokens.values()):
        raise ValueError("API_TOKENS có token hoặc user rỗng")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return create_app(JobStore(os.environ["JOBS_DB"]), tokens)
