"""Test cho kiem_tra.py.

Chạy:  python -m unittest discover -s _cong-cu
Mẫu xấu được ghép chuỗi lúc chạy, để chính file này qua được kiem_tra.py.
"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import kiem_tra

AT, SL, BS = "@", "/", chr(92)


def messages(text, suffix=".md"):
    return [message for _, message in kiem_tra.scan_lines(text, suffix)]


class ScanLines(unittest.TestCase):
    def check(self, samples, expected, suffix=".md"):
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(messages(sample, suffix), expected)

    def test_machine_paths(self):
        bad = [
            "C:" + BS + "Users" + BS + "an",
            "c:" + BS + "users" + BS + "an",
            "D:" + SL + "Users" + SL + "an",
            SL + "c" + SL + "Users" + SL + "an",
            SL + "mnt" + SL + "c" + SL + "Users" + SL + "an",
            SL + "cygdrive" + SL + "c" + SL + "Users" + SL + "an",
            SL + "Users" + SL + "an",
            SL + "home" + SL + "an" + SL + "x",
        ]
        self.check(bad, ["có đường dẫn máy cá nhân"])

    def test_allowed_paths(self):
        good = [
            "/home/app/data",
            "/home/user/x",
            "https://x.test/home/docs/a",
            "https://x.test/c/users/a",
            "src/Users/model.py",
            "${ROOT}/home/a/b",
        ]
        self.check(good, [])

    def test_emails(self):
        bad = ["an" + AT + "congty.vn", "noreply" + AT + "congty.com", "a.b+c" + AT + "mail.example.org"]
        self.check(bad, ["có địa chỉ email"])
        good = [
            "git" + AT + "github.com:ten/repo.git",
            "1+an" + AT + "users.noreply.github.com",
            "noreply" + AT + "anthropic.com",
            "a" + AT + "example.com",
        ]
        self.check(good, [])

    def test_matrix_operator_in_python(self):
        self.check(["y = X" + AT + "self.w.sum()"], [], ".py")
        self.check(["# hỏi an" + AT + "congty.vn", 's = "an' + AT + 'congty.vn"'], ["có địa chỉ email"], ".py")

    def test_secrets(self):
        body = "a1B2" * 10
        bad = [
            "sk-" + "ant-api03-" + body,
            "gh" + "p_" + body,
            "github" + "_pat_" + body,
            "AK" + "IA" + "ABCD1234" * 2,
            "-----BEGIN " + "RSA PRIVATE KEY-----",
        ]
        self.check(bad, ["có chuỗi giống khóa bí mật"])
        self.check(["sk-" + "ant-...", "gh" + "p_xxx", "-----BEGIN CERTIFICATE-----"], [])


@unittest.skipUnless(shutil.which("git"), "cần git")
class GitFiles(unittest.TestCase):
    def test_untracked_is_checked_and_ignored_link_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder).resolve()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / ".gitignore").write_text("data/\n", encoding="utf-8", newline="\n")
            (repo / "data").mkdir()
            (repo / "data" / "x.md").write_text("[hỏng](khong-co.md)\n", encoding="utf-8", newline="\n")
            page = repo / "a.md"
            page.write_text("[x](data/x.md) [ok](b.md)\n", encoding="utf-8", newline="\n")
            (repo / "b.md").write_text("b\n", encoding="utf-8", newline="\n")

            checked = sorted(p.name for p, _ in kiem_tra.files_under(repo))
            self.assertEqual(checked, [".gitignore", "a.md", "b.md"])
            errors = [message for _, message in kiem_tra.check_file(page, repo)]
            self.assertEqual(errors, ["link trỏ tới file bị gitignore hoặc ngoài repo: data/x.md"])
            page.write_text("[ra ngoài](../) [gốc](.)\n", encoding="utf-8", newline="\n")
            errors = [message for _, message in kiem_tra.check_file(page, repo)]
            self.assertEqual(errors, ["link trỏ tới file bị gitignore hoặc ngoài repo: ../"])

    def test_learner_work_is_only_scanned_for_leaks(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder).resolve()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            work = repo / "khoa" / "bai-lam" / "ch01"
            work.mkdir(parents=True)
            key = "sk-" + "ant-api03-" + "a1B2" * 10
            (work / "ghi chú.md").write_bytes(("[hỏng](khong-co.md) {" + "{x}}\r\n" + key + "\r\n").encode())
            (work / "ps.txt").write_bytes((key + "\n").encode("utf-16"))  # PowerShell 5 ghi UTF-16

            found = [
                (path.name, line, message)
                for path, root in kiem_tra.files_under(repo)
                for line, message in kiem_tra.check_file(path, root)
            ]
            leak = "có chuỗi giống khóa bí mật"
            self.assertEqual(found, [("ghi chú.md", 2, leak), ("ps.txt", 1, leak)])


if __name__ == "__main__":
    unittest.main()
