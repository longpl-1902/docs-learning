import json

import pytest
from fastapi.testclient import TestClient

from registry import Registry
from registry import main as registry_main
from service import PredictIn, app_from_env, create_app
from train_model import FEATURES, train

SAMPLE = dict(zip(FEATURES, [2.0, 7.5, 6.0, 10.0, 0.35]))


@pytest.fixture
def setup(tmp_path):
    reg = Registry(tmp_path)
    return reg, TestClient(create_app(reg))


def publish(reg, seed, C=1.0):
    version = reg.register(*train(seed, C), {})
    reg.promote(version)
    return version


def test_schema_matches_training_features():
    assert list(PredictIn.model_fields) == FEATURES


def test_no_model_means_alive_but_not_ready(setup):
    _, client = setup
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 503
    assert client.post("/predict", json=SAMPLE).status_code == 503


def test_promote_and_rollback_reach_the_running_service(setup):
    reg, client = setup
    publish(reg, 0)
    first = client.post("/predict", json=SAMPLE).json()
    publish(reg, 1, C=0.01)
    second = client.post("/predict", json=SAMPLE).json()
    reg.rollback()
    third = client.post("/predict", json=SAMPLE).json()
    assert [first["model_version"], second["model_version"]] == ["v0001", "v0002"]
    assert first["xac_suat"] != second["xac_suat"]
    assert (third["model_version"], third["xac_suat"]) == ("v0001", first["xac_suat"])
    assert first["request_id"] != third["request_id"]


@pytest.mark.parametrize("body", [
    '{"do_phuc_tap": 987654}',
    '{"kinh_nghiem_nam": NaN, "do_phuc_tap": 987654}',
])
def test_bad_input_is_rejected_without_echoing_it(setup, body):
    reg, client = setup
    publish(reg, 0)
    response = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert "987654" not in response.text


def test_crash_returns_500_and_never_logs_the_input(setup, monkeypatch, caplog):
    reg, client = setup  # client này để exception lọt ra ngoài app, đúng chỗ uvicorn sẽ ghi log
    publish(reg, 0)

    class Broken:
        def predict_proba(self, X):
            raise ValueError(f"giá trị lạ: {X.to_dict('records')}")

    monkeypatch.setattr(reg, "load", lambda version: (Broken(), {}))
    response = client.post("/predict", json=SAMPLE | {"do_phuc_tap": 7.4321})
    assert response.status_code == 500
    assert "7.4321" not in response.text + caplog.text
    assert "ValueError" in caplog.text and "predict_proba" in caplog.text  # đủ để tìm lỗi
    assert 'ch08_errors_total{status="500"} 1' in client.get("/metrics").text


@pytest.mark.parametrize("break_it, error_name", [
    (lambda root: (root / "v0001" / "model.joblib").write_bytes(b"hong"), "CorruptArtifact"),
    (lambda root: (root / "current.json").write_text("{", encoding="utf-8"), "CorruptArtifact"),
])
def test_broken_registry_gives_503_and_logs_why(setup, caplog, break_it, error_name):
    reg, client = setup
    publish(reg, 0)
    break_it(reg.root)
    assert client.get("/readyz").status_code == 503
    assert client.post("/predict", json=SAMPLE).status_code == 503
    assert error_name in caplog.text


@pytest.mark.parametrize("field, value", [("sklearn_version", "0.1"), ("features", ["sai"])])
def test_incompatible_model_is_not_served_after_promote(setup, caplog, field, value):
    reg, client = setup
    publish(reg, 0)
    path = reg.root / "v0001" / "info.json"  # như thể môi trường được dựng lại sau khi đã promote
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | {field: value}), encoding="utf-8")
    assert client.get("/readyz").status_code == 503
    assert client.post("/predict", json=SAMPLE).status_code == 503
    assert "version=v0001 error=IncompatibleModel" in caplog.text


def test_promote_between_two_reads_never_serves_a_null_version(setup, monkeypatch):
    reg, client = setup
    monkeypatch.setattr(reg, "current", lambda: None)
    monkeypatch.setattr(reg, "load", lambda version: (train(0)[0], {}))  # như thể vừa có bản promote
    assert client.post("/predict", json=SAMPLE).status_code == 503


def test_app_from_env_serves_a_published_registry(tmp_path, monkeypatch):
    registry_main(["--root", str(tmp_path)])
    monkeypatch.setenv("REGISTRY_DIR", str(tmp_path))
    assert TestClient(app_from_env()).post("/predict", json=SAMPLE).json()["model_version"] == "v0001"


def test_metrics_count_predictions_and_rejections(setup, caplog):
    reg, client = setup
    publish(reg, 0)
    caplog.set_level("DEBUG")
    client.post("/predict", json=SAMPLE | {"so_doi_tuong_nghin": 123.456})
    client.post("/predict", json=SAMPLE | {"la": 1})
    text = client.get("/metrics").text
    assert 'ch08_predictions_total{model_version="v0001"} 1' in text
    assert 'ch08_rejected_total{status="422"} 1' in text
    assert "123.456" not in caplog.text
