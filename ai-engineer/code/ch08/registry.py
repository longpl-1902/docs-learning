"""Model registry tối giản trên đĩa: đăng ký, promote, rollback, kiểm checksum.

CẢNH BÁO: joblib (pickle) chạy được mã tùy ý khi nạp. Chỉ nạp artifact từ nguồn bạn tin cậy.
SHA-256 ở đây phát hiện file hỏng hoặc bị sửa lẻ. Nó KHÔNG chống được kẻ sửa được cả
model.joblib lẫn info.json; muốn vậy phải ký số hoặc khóa quyền ghi vào registry.

Giả định chỉ có một tiến trình ghi (register, promote, rollback) tại một thời điểm.
Trên Linux, file tạm được tạo với quyền chỉ chủ sở hữu đọc được, nên service phải chạy CÙNG user
với tiến trình ghi registry (hoặc bạn tự đặt lại quyền).

Chạy:  python code/ch08/registry.py                        demo trong thư mục tạm
       python code/ch08/registry.py --root runs/registry   train, đăng ký và promote để service dùng
"""
import argparse
import hashlib
import io
import json
import os
import re
import tempfile
import time
from pathlib import Path

import joblib
import sklearn

from train_model import FEATURES, make_data, train

VERSION = re.compile(r"v\d{4}")


class CorruptArtifact(RuntimeError):
    """Artifact không khớp checksum đã ghi lúc đăng ký."""


def _retry(action, attempts=100):
    """Windows báo PermissionError khi một bên thay current.json đúng lúc bên kia đang mở nó.

    Lỗi này thoáng qua nên thử lại có giới hạn (tổng khoảng nửa giây), hết lượt thì ném ra.
    Nếu bị đọc dồn dập không ngớt, promote vẫn có thể thất bại; khi đó current giữ nguyên, chạy lại.
    """
    for i in range(attempts):
        try:
            return action()
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.005)


class IncompatibleModel(RuntimeError):
    """Model được đóng gói bằng phiên bản sklearn khác, hoặc cần đặc trưng khác."""


class Registry:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def register(self, model, metrics, meta):
        """Lưu một phiên bản mới, chưa phục vụ. Trả về tên phiên bản."""
        numbers = [int(p.name[1:]) for p in self.root.iterdir() if VERSION.fullmatch(p.name)]
        version = f"v{max(numbers, default=0) + 1:04d}"
        # Ghi vào thư mục tạm rồi đổi tên: không bao giờ có phiên bản ghi dở.
        tmp = Path(tempfile.mkdtemp(prefix="tmp-", dir=self.root))
        joblib.dump(model, tmp / "model.joblib")
        info = {
            "version": version,
            "sha256": hashlib.sha256((tmp / "model.joblib").read_bytes()).hexdigest(),
            "metrics": metrics,
            "sklearn_version": sklearn.__version__,
            "features": list(model.feature_names_in_),
            "meta": meta,
        }
        (tmp / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        os.rename(tmp, self.root / version)
        return version

    def history(self):
        """Chuỗi phiên bản đang xếp chồng để rollback, cũ trước; phần tử cuối đang phục vụ."""
        path = self.root / "current.json"
        if not path.exists():
            return []
        try:
            history = json.loads(_retry(lambda: path.read_text(encoding="utf-8")))["history"]
            if not all(isinstance(v, str) for v in history):
                raise TypeError("history phải là danh sách tên phiên bản")
        except (ValueError, KeyError, TypeError) as error:
            raise CorruptArtifact("current.json hỏng") from error
        return history

    def current(self):
        history = self.history()
        return history[-1] if history else None

    def _write_history(self, history):
        # File tạm cùng thư mục rồi os.replace: người đọc thấy bản cũ hoặc bản mới, không thấy bản dở.
        fd, tmp = tempfile.mkstemp(suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"history": history}, f)
                f.flush()
                os.fsync(f.fileno())
            _retry(lambda: os.replace(tmp, self.root / "current.json"))
        finally:
            Path(tmp).unlink(missing_ok=True)

    def promote(self, version):
        self.load(version)  # không đưa lên bản không nạp được
        history = self.history()
        if history[-1:] != [version]:
            self._write_history(history + [version])

    def rollback(self):
        """Quay về bản phục vụ trước đó. Gọi lần nữa thì lùi tiếp."""
        history = self.history()
        if len(history) < 2:
            raise LookupError("không còn phiên bản trước để quay về")
        self.load(history[-2])
        self._write_history(history[:-1])
        return history[-2]

    def load(self, version=None):
        """Trả về (model, info). Mặc định nạp bản đang phục vụ."""
        version = version or self.current()
        if version is None:
            raise LookupError("chưa promote phiên bản nào")
        folder = self.root / version
        if not VERSION.fullmatch(version) or not folder.is_dir():
            raise LookupError(f"không có phiên bản {version!r}")
        try:
            info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
            data = (folder / "model.joblib").read_bytes()
        except (FileNotFoundError, ValueError) as error:  # lỗi quyền đọc KHÔNG phải artifact hỏng
            raise CorruptArtifact(f"{version}: thiếu hoặc hỏng file") from error
        # Kiểm TRƯỚC khi giải nén, và giải nén đúng những byte đã kiểm.
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise CorruptArtifact(f"{version}: sha256 không khớp")
        # Kiểm ở đây chứ không chỉ lúc promote: môi trường có thể đổi sau đó, service và rollback cũng cần.
        if info["sklearn_version"] != sklearn.__version__:
            raise IncompatibleModel(f"{version}: đóng gói bằng sklearn {info['sklearn_version']}, "
                                    f"đang chạy {sklearn.__version__}")
        if info["features"] != FEATURES:
            raise IncompatibleModel(f"{version}: đặc trưng {info['features']} không khớp {FEATURES}")
        return joblib.load(io.BytesIO(data)), info


def publish(root):
    """Train, đăng ký và promote một phiên bản vào registry lâu dài."""
    reg = Registry(root)
    model, metrics = train(0)
    version = reg.register(model, metrics, {"seed": 0, "C": 1.0})
    reg.promote(version)
    print(f"đã promote {version} (accuracy={metrics['accuracy']:.4f}) vào {Path(root).as_posix()}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Demo model registry")
    parser.add_argument("--root", help="thư mục registry lâu dài; không có thì chạy demo trong thư mục tạm")
    args = parser.parse_args(argv)
    if args.root:
        return publish(args.root)
    X, _ = make_data(3, seed=5)
    with tempfile.TemporaryDirectory() as root:
        reg = Registry(root)
        for seed, C in ((0, 1.0), (1, 0.01)):
            model, metrics = train(seed, C)
            version = reg.register(model, metrics, {"seed": seed, "C": C})
            reg.promote(version)
            proba = reg.load()[0].predict_proba(X)[:, 1]
            print(f"promote {version}: accuracy={metrics['accuracy']:.4f}  dự đoán 3 mẫu={proba.round(4).tolist()}")
        back = reg.rollback()
        print(f"rollback -> {back}: dự đoán 3 mẫu={reg.load()[0].predict_proba(X)[:, 1].round(4).tolist()}")

        artifact = Path(root) / "v0002" / "model.joblib"
        data = bytearray(artifact.read_bytes())
        data[len(data) // 2] ^= 1
        artifact.write_bytes(bytes(data))
        try:
            reg.promote("v0002")
        except CorruptArtifact as error:
            print(f"sửa 1 byte rồi promote -> CorruptArtifact: {error}")
        print(f"đang phục vụ vẫn là {reg.current()}")


if __name__ == "__main__":
    main()
