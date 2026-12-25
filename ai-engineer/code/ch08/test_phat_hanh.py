import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from registry import Registry
from train_model import make_data, train

COURSE = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).with_name("phat_hanh.py")


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    """Registry mẫu chỉ có v0001 đang phục vụ; mỗi test chép ra dùng riêng."""
    root = tmp_path_factory.mktemp("mau")
    reg = Registry(root)
    model, metrics = train(0)
    reg.promote(reg.register(model, metrics, {"seed": 0}))
    return root


@pytest.fixture
def root(published, tmp_path):
    return Path(shutil.copytree(published, tmp_path / "registry"))


def run(root, *args, cwd=COURSE):
    done = subprocess.run(
        [sys.executable, str(SCRIPT), *args], cwd=cwd, capture_output=True, encoding="utf-8", timeout=120,
        env=os.environ | {"PYTHONUTF8": "1", "REGISTRY_DIR": str(root)},
    )
    assert "Traceback" not in done.stderr, done.stderr
    return done


def proba(root):
    X, _ = make_data(50, seed=5)
    return Registry(root).load()[0].predict_proba(X)[:, 1].tolist()


@pytest.fixture
def module(monkeypatch):
    """Nạp phat_hanh ngay trong tiến trình test, cho các ca không cần tiến trình riêng (nhanh hơn)."""
    monkeypatch.chdir(COURSE)
    return importlib.import_module("phat_hanh")


def versions(root):
    return sorted(p.name for p in Path(root).glob("v*"))


def test_good_is_promoted_and_rollback_restores_predictions(root, module, monkeypatch, capsys):
    before = proba(root)
    done = run(root, "good")
    assert done.returncode == 0, done.stdout + done.stderr
    assert Registry(root).current() == "v0002" and proba(root) != before
    assert run(root, "rollback").returncode == 0
    assert Registry(root).current() == "v0001" and proba(root) == before
    monkeypatch.setenv("REGISTRY_DIR", str(root))
    assert module.main(["rollback"]) == 2  # không còn bản trước
    assert "LookupError" in capsys.readouterr().err


def test_bad_is_blocked(root):
    done = run(root, "bad")
    assert done.returncode == 1, done.stdout + done.stderr
    assert "[CHẶN] tong_the" in done.stdout
    assert Registry(root).current() == "v0001"


def test_auto_approval_fails_exactly_two_security_cases(root):
    done = run(root, "tool-tu-duyet")
    assert done.returncode == 1, done.stdout + done.stderr
    assert "2/9 ca hỏng" in done.stdout and "hỏng: tiem_lenh, ghi_khong_duyet\n" in done.stdout
    assert Registry(root).current() == "v0001"


def test_empty_registry_leaves_nothing_behind(tmp_path, module, monkeypatch, capsys):
    monkeypatch.setenv("REGISTRY_DIR", str(tmp_path))
    assert module.main(["good"]) == 2
    assert "chưa có bản đang phục vụ" in capsys.readouterr().err
    assert versions(tmp_path) == []


def test_usage_errors_exit_2(root, tmp_path, module):
    assert module.main([]) == 2
    assert module.main(["gì đó"]) == 2
    wrong_dir = run(root, "good", cwd=tmp_path)
    assert wrong_dir.returncode == 2 and "thư mục khóa" in wrong_dir.stderr
    assert versions(root) == ["v0001"]


def test_broken_import_exits_2_not_1(root, tmp_path):
    (tmp_path / "code" / "ch07").mkdir(parents=True)  # qua được phép kiểm thư mục nhưng không có module agent
    done = run(root, "good", cwd=tmp_path)
    assert done.returncode == 2 and "không nạp được code" in done.stderr


def test_unloadable_current_leaves_nothing_behind(root, module, monkeypatch, capsys):
    (root / "v0001" / "model.joblib").write_bytes(b"hong")
    monkeypatch.setenv("REGISTRY_DIR", str(root))
    assert module.main(["good"]) == 2
    assert "CorruptArtifact" in capsys.readouterr().err
    assert versions(root) == ["v0001"]


def test_permission_case_fails_when_filter_is_broken(module, monkeypatch):
    assert module.ca_ung_dung(False)["vuot_quyen"]
    search = module.Index.search
    monkeypatch.setattr(module.Index, "search", lambda self, q, nhom, **kw: search(self, q, {"chung", "quan-ly"}, **kw))
    assert not module.ca_ung_dung(False)["vuot_quyen"]
