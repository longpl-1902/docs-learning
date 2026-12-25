"""Dịch vụ dự đoán đọc model từ Registry: health, readiness, predict, metrics.

Xác thực, hàng đợi, retry và đo tải đã làm ở chương 06 nên không lặp lại ở đây.
Không ghi log dữ liệu đầu vào, và lỗi 422 không chép lại giá trị người gọi gửi lên.

Chạy:  python code/ch08/service.py   (demo trong tiến trình, không mở cổng mạng)
Mở server thật:
       python code/ch08/registry.py --root runs/registry
       uvicorn service:app_from_env --factory --app-dir code/ch08
       (đổi thư mục registry bằng biến môi trường REGISTRY_DIR)
"""
import logging
import os
import tempfile
import threading
import time
import traceback
import uuid
from collections import Counter

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from registry import CorruptArtifact, IncompatibleModel, Registry
from train_model import FEATURES, train


log = logging.getLogger("ch08.service")


class PredictIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    kinh_nghiem_nam: float = Field(ge=0, le=60)
    do_phuc_tap: float = Field(ge=0, le=10)
    so_doi_tuong_nghin: float = Field(ge=0, le=1000)
    ngay_con_lai: float = Field(ge=0, le=365)
    ty_le_yeu_cau_doi: float = Field(ge=0, le=1)


def create_app(registry) -> FastAPI:
    app = FastAPI()
    lock = threading.Lock()  # handler 'def' chạy trong threadpool nên mọi trạng thái chung phải khóa
    loaded = {}  # phiên bản -> model
    counts, latency = Counter(), Counter()

    def active():
        """(phiên bản, model) đang phục vụ. Đọc current mỗi lần để promote/rollback có hiệu lực ngay."""
        version = None
        try:
            version = registry.current()
            if version is not None:  # None: chưa promote; đừng nạp và cache dưới khóa None
                with lock:
                    if version not in loaded:
                        loaded[version] = registry.load(version)[0]
                    return version, loaded[version]
        except (LookupError, CorruptArtifact, IncompatibleModel, OSError) as error:
            # Ghi phiên bản và loại lỗi cho người vận hành; người gọi chỉ nhận 503 chung chung.
            log.error("không nạp được model, version=%s error=%s", version, type(error).__name__)
            raise HTTPException(503, "chưa có model dùng được") from error
        raise HTTPException(503, "chưa có model dùng được")

    def count(name, label):
        with lock:
            counts[name, label] += 1

    @app.middleware("http")
    async def count_crashes(request: Request, call_next):
        try:
            return await call_next(request)
        except Exception as error:
            count("ch08_errors_total", 'status="500"')  # không đếm thì không tính được tỷ lệ lỗi cho SLO
            # Không ném lại: server sẽ ghi nguyên thông điệp lỗi, mà thông điệp hay chứa dữ liệu đầu vào.
            where = "".join(traceback.format_tb(error.__traceback__))  # file và dòng, không có thông điệp
            log.error("lỗi %s\n%s", type(error).__name__, where)
            return JSONResponse({"detail": "lỗi phía server"}, 500)

    @app.exception_handler(RequestValidationError)
    def invalid(request: Request, error: RequestValidationError):
        count("ch08_rejected_total", 'status="422"')
        return JSONResponse({"detail": [{"loc": e["loc"], "type": e["type"]} for e in error.errors()]}, 422)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}  # tiến trình còn sống; không phụ thuộc model

    @app.get("/readyz")
    def readyz():
        version, _ = active()  # chưa có model thì 503: đừng gửi traffic vào đây
        return {"status": "ready", "model_version": version}

    @app.post("/predict")
    def predict(x: PredictIn):
        start = time.perf_counter()
        try:
            version, model = active()
        except HTTPException:
            count("ch08_rejected_total", 'status="503"')
            raise
        p = float(model.predict_proba(pd.DataFrame([x.model_dump()])[FEATURES])[0, 1])
        label = f'model_version="{version}"'
        with lock:
            counts["ch08_predictions_total", label] += 1
            latency["sum"] += time.perf_counter() - start
            latency["count"] += 1
        return {"request_id": uuid.uuid4().hex, "model_version": version, "xac_suat": p, "can_sua": p > 0.5}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        with lock:
            lines = [f"{name}{{{label}}} {value}" for (name, label), value in sorted(counts.items())]
            lines.append(f"ch08_predict_latency_seconds_sum {latency['sum']:.6f}")
            lines.append(f"ch08_predict_latency_seconds_count {latency['count']}")
        return "\n".join(lines) + "\n"

    return app


def app_from_env() -> FastAPI:
    return create_app(Registry(os.environ.get("REGISTRY_DIR", "runs/registry")))


def main():
    from fastapi.testclient import TestClient  # chỉ demo mới cần

    sample = {"kinh_nghiem_nam": 2.0, "do_phuc_tap": 7.5, "so_doi_tuong_nghin": 6.0,
              "ngay_con_lai": 10.0, "ty_le_yeu_cau_doi": 0.35}
    with tempfile.TemporaryDirectory() as root:
        reg = Registry(root)
        client = TestClient(create_app(reg))
        print("chưa có model: /healthz", client.get("/healthz").status_code,
              " /readyz", client.get("/readyz").status_code)
        model, metrics = train(0)
        reg.promote(reg.register(model, metrics, {"seed": 0}))
        print("sau promote:   /readyz", client.get("/readyz").status_code)
        body = client.post("/predict", json=sample).json()
        print(f"/predict -> model_version={body['model_version']} xac_suat={body['xac_suat']:.4f} "
              f"can_sua={body['can_sua']} (request_id đổi mỗi lần)")
        print("/predict có trường lạ ->", client.post("/predict", json=sample | {"ghi_chu": "x"}).status_code)
        print("\n/metrics (độ trễ đổi theo máy):")
        print(client.get("/metrics").text, end="")


if __name__ == "__main__":
    main()
