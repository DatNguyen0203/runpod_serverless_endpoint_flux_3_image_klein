import base64
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        env_file = Path(self.temp.name) / "test.env"
        env_file.write_text("RUNPOD_API_KEY=fake-key\nRUNPOD_ENDPOINT_ID=test-endpoint\n")
        self.environment = patch.dict(os.environ, {"ENV_FILE": str(env_file)}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        spec = importlib.util.spec_from_file_location("runpod_client_test", ROOT / "scripts/runpod_client.py")
        self.client = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.client)
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()

    def invoke(self, args, responses):
        with patch.object(self.client, "_call", side_effect=responses), \
             patch.object(self.client.time, "sleep"), \
             contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            return self.client.main(args + ["--out-dir", self.temp.name])

    def test_completed_output_for_sync_and_status(self):
        for image in ["data:image/webp;base64," + base64.b64encode(b"image").decode(), "https://example.com/image.webp"]:
            for command in [["run", "--sync", "--prompt", "test"], ["status", "job"]]:
                with self.subTest(image=image, command=command):
                    result = {"id": "job", "status": "COMPLETED", "output": {"images": [image]}}
                    self.assertEqual(self.invoke(command, [result]), 0)
                    if image.startswith("data:"):
                        self.assertEqual((Path(self.temp.name) / "job_0.webp").read_bytes(), b"image")
                    else:
                        self.assertIn(image, self.stdout.getvalue())

    def test_failures_for_sync_and_status(self):
        results = [
            {"status": "COMPLETED", "output": {"error": "model failure"}},
            {"status": "FAILED", "error": "job failure"},
            {"status": "CANCELLED"},
            {"status": "TIMED_OUT"},
        ]
        for result in results:
            for command in [["run", "--sync", "--prompt", "test"], ["status", "job"]]:
                with self.subTest(result=result, command=command):
                    self.stdout = io.StringIO()
                    self.stderr = io.StringIO()
                    self.assertNotEqual(self.invoke(command, [result]), 0)
                    error = result.get("error") or result.get("output", {}).get("error")
                    if error:
                        self.assertEqual((self.stdout.getvalue() + self.stderr.getvalue()).count(error), 1)

    def test_queue_submission_and_watch(self):
        self.assertEqual(self.invoke(["run", "--prompt", "test"], [{"id": "job", "status": "IN_QUEUE"}]), 0)
        self.assertEqual(self.invoke(["status", "job", "--watch", "--interval", "0"], [
            {"status": "IN_QUEUE"},
            {"status": "COMPLETED", "output": {"images": []}},
        ]), 0)

    def test_sync_pending_shows_status_command(self):
        self.assertNotEqual(self.invoke(["run", "--sync", "--prompt", "test"], [
            {"id": "job", "status": "IN_QUEUE"}
        ]), 0)
        self.assertIn("status job", self.stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
