import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voice_daemon as daemon


class ModelDownloadTests(unittest.TestCase):
    def setUp(self):
        self.server = daemon.create_server(auth_token="secret")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1/models/download"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, method, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url, data=data, method=method, headers={
            "Authorization": "Bearer secret", "Content-Type": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=3) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    def wait_for(self, status):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            _, result = self.request("GET")
            if result["status"] == status:
                return result
            time.sleep(0.01)
        self.fail(f"Download did not reach {status}: {result}")

    def test_selected_model_progress_cancel_and_retry(self):
        started = threading.Event()
        calls = []

        class FakeProc:
            def __init__(self, cmd, first_call):
                self.cmd = cmd
                self.first_call = first_call
                self.terminated = threading.Event()
                self.rc = None

                def lines():
                    yield 'PROGRESS:{"downloaded_bytes": 20, "total_bytes": 100}\n'
                    started.set()
                    if self.first_call:
                        self.terminated.wait(timeout=2)
                        self.rc = -15
                    else:
                        yield 'PROGRESS:{"downloaded_bytes": 100, "total_bytes": 100}\n'
                        self.rc = 0

                self.stdout = lines()

            def poll(self):
                return self.rc

            def terminate(self):
                self.terminated.set()
                self.rc = -15

            def kill(self):
                self.terminated.set()
                self.rc = -9

            def wait(self, timeout=None):
                if self.rc is None:
                    self.terminated.wait(timeout=timeout)
                    if self.rc is None:
                        self.rc = 0
                return self.rc

        def fake_popen(cmd, **kwargs):
            calls.append(cmd[3])
            return FakeProc(cmd, first_call=(len(calls) == 1))

        with mock.patch.object(daemon.subprocess, "Popen", side_effect=fake_popen), \
             mock.patch.object(daemon, "model_cached", return_value=True):
            self.assertEqual(self.request("POST", {"model": "qwen"})[0], 202)
            self.assertTrue(started.wait(timeout=2))
            self.wait_for("running")
            self.assertEqual(self.request("GET")[1]["downloaded_bytes"], 20)
            self.assertEqual(self.request("POST", {"model": "chatterbox"})[0], 409)
            self.assertEqual(self.request("DELETE")[1]["status"], "cancelling")
            self.wait_for("cancelled")
            self.assertEqual(self.request("POST", {"model": "qwen"})[0], 202)
            self.wait_for("completed")
        self.assertEqual(calls, [daemon.DEFAULT_QWEN_MODEL, daemon.DEFAULT_QWEN_MODEL])

    def test_unknown_model_is_rejected(self):
        self.assertEqual(self.request("POST", {"model": "unknown"})[0], 400)

    def test_partially_cached_models_are_not_ready(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cached_file = Path(temp_dir) / "cached"
            cached_file.write_bytes(b"complete")
            for name, (_, _, required_files) in daemon.MODEL_DOWNLOADS.items():
                for missing in required_files:
                    with self.subTest(model=name, missing=missing), mock.patch(
                        "huggingface_hub.try_to_load_from_cache",
                        side_effect=lambda repo, filename, revision: None if filename == missing else str(cached_file),
                    ):
                        self.assertFalse(daemon.model_cached(name))
                with mock.patch("huggingface_hub.try_to_load_from_cache", return_value=str(cached_file)):
                    self.assertTrue(daemon.model_cached(name))


if __name__ == "__main__":
    unittest.main()
