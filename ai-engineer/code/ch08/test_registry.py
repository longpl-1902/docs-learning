import json
import os

import numpy as np
import pytest

import registry
from registry import CorruptArtifact, Registry
from train_model import FEATURES, make_data, train

OLD, NEW = train(0), train(1, C=0.01)
X, _ = make_data(200, seed=3)


@pytest.fixture
def reg(tmp_path):
    r = Registry(tmp_path)
    for model, metrics in (OLD, NEW):
        r.register(model, metrics, {})
    return r


def proba(reg):
    return reg.load()[0].predict_proba(X)


def test_register_records_checksum_and_does_not_serve(reg):
    _, info = reg.load("v0001")
    assert info["features"] == FEATURES and len(info["sha256"]) == 64 and info["sklearn_version"]
    assert reg.current() is None
    with pytest.raises(LookupError):
        reg.load()


def test_rollback_gives_exactly_the_old_predictions(reg):
    reg.promote("v0001")
    before = proba(reg)
    reg.promote("v0002")
    assert not np.array_equal(proba(reg), before)
    assert reg.rollback() == "v0001"
    np.testing.assert_array_equal(proba(reg), before)


def test_repeated_rollback_keeps_going_back(reg):
    reg.register(*OLD, {})
    for v in ("v0001", "v0002", "v0003"):
        reg.promote(v)
    assert [reg.rollback(), reg.rollback()] == ["v0002", "v0001"]
    with pytest.raises(LookupError):
        reg.rollback()
    assert reg.current() == "v0001"


def test_one_flipped_byte_is_caught_before_unpickling(reg, monkeypatch):
    reg.promote("v0001")
    path = reg.root / "v0002" / "model.joblib"
    data = bytearray(path.read_bytes())
    data[100] ^= 1
    path.write_bytes(bytes(data))
    monkeypatch.setattr(registry.joblib, "load", lambda *a: pytest.fail("đã giải nén file hỏng"))
    with pytest.raises(CorruptArtifact):
        reg.load("v0002")
    with pytest.raises(CorruptArtifact):
        reg.promote("v0002")
    assert reg.current() == "v0001"


def test_crash_during_promote_leaves_current_unchanged(reg, monkeypatch):
    reg.promote("v0001")
    before = (reg.root / "current.json").read_bytes()

    def boom(*args):
        raise OSError("mất điện giữa chừng")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        reg.promote("v0002")
    assert (reg.root / "current.json").read_bytes() == before
    assert json.loads(before) == {"history": ["v0001"]}
    assert not list(reg.root.glob("*.tmp"))


def test_transient_permission_error_is_retried_then_given_up(reg, monkeypatch):
    real, calls = os.replace, []

    def busy_twice(*args):
        calls.append(1)
        if len(calls) <= 2:
            raise PermissionError("file đang bị mở")
        real(*args)

    monkeypatch.setattr(os, "replace", busy_twice)
    reg.promote("v0001")
    assert reg.current() == "v0001" and len(calls) == 3

    def always_busy():
        raise PermissionError("không có quyền thật")

    with pytest.raises(PermissionError):
        registry._retry(always_busy, attempts=3)


def test_permission_error_is_not_reported_as_corruption(reg, monkeypatch):
    def denied(self):
        raise PermissionError("không có quyền đọc")

    monkeypatch.setattr(registry.Path, "read_bytes", denied)
    with pytest.raises(PermissionError):
        reg.load("v0001")


@pytest.mark.parametrize("field, value", [("sklearn_version", "0.1"), ("features", ["sai"])])
def test_promote_refuses_an_incompatible_model(reg, field, value):
    path = reg.root / "v0001" / "info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(info | {field: value}), encoding="utf-8")
    with pytest.raises(registry.IncompatibleModel):
        reg.promote("v0001")
    assert reg.current() is None


@pytest.mark.parametrize("version", ["v0099", "../v0001", "abc"])
def test_unknown_version_is_rejected(reg, version):
    with pytest.raises(LookupError):
        reg.promote(version)
    assert reg.current() is None
