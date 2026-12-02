import contextlib
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify


class VerifyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        root_patch = patch.object(verify, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.report = self.root / "REPORT.md"
        self.report.write_text(
            "# App kiểm tra hàng\n\n"
            + "\n\n".join(
                f"## {name}\nThông tin đủ để người đọc hiểu và chạy lại bài nộp.\n"
                + ("Kết quả test: Accuracy = 87,5%\n" if name == "Đo trung thực" else "")
                for name in verify.SECTIONS
            ),
            encoding="utf-8",
        )
        self.docs = self.root / "docs"
        self.docs.mkdir()

    def run_check(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = verify.main()
        return code, stdout.getvalue()

    def append_to_app(self, body):
        text = self.report.read_text(encoding="utf-8")
        self.report.write_text(text.replace("## Thử nghiệm", body + "\n\n## Thử nghiệm"), encoding="utf-8")

    def add_demo(self):
        (self.docs / "demo.png").write_bytes(b"demo file")

    def test_valid_demo_file_or_declared_link(self):
        self.add_demo()
        code, output = self.run_check()
        self.assertEqual(code, 0, output)
        self.assertIn("ĐẠT KIỂM TRA ĐỊNH DẠNG · 0 lỗi, 1 file demo, 0 link", output)
        (self.docs / "demo.png").unlink()
        self.append_to_app("Demo: https://example.org/my-demo")
        code, output = self.run_check()
        self.assertEqual(code, 0, output)
        self.assertIn("ĐẠT KIỂM TRA ĐỊNH DẠNG · 0 lỗi, 0 file demo, 1 link", output)
        self.assertIn("quyền mở các link", output)

    def test_weights_link_is_not_a_demo(self):
        with self.report.open("a", encoding="utf-8") as report:
            report.write("\nTrọng số: https://example.org/final.pt\n")
        code, output = self.run_check()
        self.assertEqual(code, 1, output)
        self.assertIn("không thấy demo", output)
        self.append_to_app("https://example.org/final.pt")
        self.assertEqual(self.run_check()[0], 1)

    def test_demo_directory_and_empty_demo_are_rejected(self):
        (self.docs / "demo.png").mkdir()
        (self.docs / "empty.gif").touch()
        code, output = self.run_check()
        self.assertEqual(code, 1, output)
        self.assertIn("không thấy demo", output)

    def test_error_images_alone_do_not_satisfy_demo_check(self):
        for name in ("error1.png", "error2.png", "error3.png"):
            (self.docs / name).write_bytes(b"example error")
        code, output = self.run_check()
        self.assertEqual(code, 1, output)
        self.assertIn("không thấy demo", output)
        (self.docs / "app-screen.png").write_bytes(b"actual demo")
        self.append_to_app("Demo: [ảnh chạy app](docs/app-screen.png)")
        self.assertEqual(self.run_check()[0], 0)

    def test_image_id_is_not_a_metric(self):
        self.add_demo()
        text = self.report.read_text(encoding="utf-8")
        self.report.write_text(text.replace("Kết quả test: Accuracy = 87,5%", "Ảnh 001 dùng để xem lỗi."),
                               encoding="utf-8")
        code, output = self.run_check()
        self.assertEqual(code, 1, output)
        self.assertIn("metric", output)

    def test_legacy_metric_written_in_prose_is_accepted(self):
        self.add_demo()
        text = self.report.read_text(encoding="utf-8")
        claims = (
            "Test có accuracy 0.875.",
            "Test: 64 ảnh, 151 vật, cổng 3 ngày 2. Ở conf 0.4: recall khong_mu 0.74, precision 0.81.",
        )
        for claim in claims:
            with self.subTest(claim=claim):
                self.report.write_text(text.replace("Kết quả test: Accuracy = 87,5%", claim),
                                       encoding="utf-8")
                code, output = self.run_check()
                self.assertEqual(code, 0, output)

    def test_val_metric_is_not_test_metric(self):
        self.add_demo()
        text = self.report.read_text(encoding="utf-8")
        self.report.write_text(
            text.replace("Kết quả test: Accuracy = 87,5%", "Test: chưa chạy, hiện chỉ có val accuracy 0.875."),
            encoding="utf-8",
        )
        code, output = self.run_check()
        self.assertEqual(code, 1, output)
        self.assertIn("metric", output)

    def test_unlabeled_test_requires_validation_metric_instead_of_fake_test_score(self):
        self.add_demo()
        text = self.report.read_text(encoding="utf-8")
        honest_result = (
            "Tập test chưa có nhãn nên không thể tính accuracy. "
            "Validation Accuracy = 0.9379."
        )
        self.report.write_text(
            text.replace("Kết quả test: Accuracy = 87,5%", honest_result),
            encoding="utf-8",
        )
        code, output = self.run_check()
        self.assertEqual(code, 0, output)
        self.assertNotIn("nên kèm ảnh", output)

        self.report.write_text(
            text.replace(
                "Kết quả test: Accuracy = 87,5%",
                "Tập test chưa có nhãn nên chưa có chỉ số đánh giá.",
            ),
            encoding="utf-8",
        )
        code, output = self.run_check()
        self.assertEqual(code, 1, output)
        self.assertIn("metric", output)

    @unittest.skipUnless(shutil.which("git"), "Cần Git cho ca kiểm tra file bài nộp")
    def test_ignored_local_file_is_skipped_until_staged(self):
        self.add_demo()
        (self.root / ".gitignore").write_text(".venv/\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        local_file = self.root / ".venv" / "cache.bin"
        local_file.parent.mkdir()
        with local_file.open("wb") as stream:
            stream.seek(50_000_000)
            stream.write(b"x")
        code, output = self.run_check()
        self.assertEqual(code, 0, output)
        subprocess.run(["git", "-C", str(self.root), "add", "-f", ".venv/cache.bin"], check=True)
        code, output = self.run_check()
        self.assertEqual(code, 1, output)
        self.assertIn("file > 50 MB", output)
