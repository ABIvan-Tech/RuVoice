#!/usr/bin/env python3
"""Integration & security tests for voice_daemon.py and ruvoice core modules."""

import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voice_daemon as vd  # noqa: E402


class MockEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp_dir.name) / "data"
        self.voice_dir = Path(self.tmp_dir.name) / "voices"
        self.voice_dir.mkdir(parents=True, exist_ok=True)
        self.sample_wav = self.voice_dir / "voice.wav"
        sf.write(str(self.sample_wav), np.zeros(2400, dtype=np.float32), 24000)

        self.token = "test-secret-token-12345"
        self.loaded_engines: list[str] = []
        self.synth_calls: list[tuple[str, str]] = []
        self.synth_delay = 0.0
        self.force_short_first = False

        def mock_loader(engine: str):
            self.loaded_engines.append(engine)
            if engine == "voice_design":
                class _MockVoiceDesignModel:
                    def __init__(self, outer):
                        self.outer = outer

                    def generate_voice_design(self, **kwargs):
                        self.outer.voice_design_calls.append(kwargs)
                        sr = 24000
                        dur = 0.4
                        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
                        res = type("Res", (), {"audio": 0.2 * np.sin(2 * np.pi * 330 * t), "sample_rate": sr})()
                        yield res

                return _MockVoiceDesignModel(self)
            return {"mock_engine": engine}

        self.voice_design_calls: list[dict] = []

        def mock_synth(model, engine: str, text: str, sample_path: Path, ref_text: str, on_beat=None, **kwargs):
            self.synth_calls.append((engine, text))
            if self.synth_delay > 0:
                time.sleep(self.synth_delay)
            if on_beat is not None:
                on_beat(1, 1, text)
            sr = 24000
            dur = 0.1 if self.force_short_first else 0.5
            t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
            return 0.2 * np.sin(2 * np.pi * 440 * t), sr

        def mock_preparer(sample_path: Path) -> str:
            return "Автотранскрипт"

        self.manager = vd.EngineManager(
            model_loader=mock_loader,
            synthesizer=mock_synth,
            voice_preparer=mock_preparer,
            data_dir=self.data_dir,
            voice_root=self.voice_dir,
        )
        self.manager.grant_consent(str(self.voice_dir))
        self.coordinator = vd.JobCoordinator(self.manager)
        self.server = vd.create_server(
            host="127.0.0.1",
            port=0,
            manager=self.manager,
            coordinator=self.coordinator,
            auth_token=self.token,
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmp_dir.cleanup()

    def test_partial_synthesis_and_utterance_export(self):
        def segment(text, group):
            return {"type": "segment", "speaker_tag": "voice1", "text": text,
                    "sample_path": str(self.sample_wav), "ref_text": "голос", "utterance_index": group}

        items = [segment("Привет.", 1), {"type": "pause", "seconds": 0.3, "utterance_index": 1},
                 segment("Пока.", 1), segment("Хорошо.", 2)]
        initial = self.manager.synthesize_batch("qwen", items)
        self.assertEqual(len(initial["utterances"]), 2)
        audio, sr = sf.read(initial["utterances"][0]["wav_path"])
        self.assertAlmostEqual(len(audio) / sr, 1.3, places=2)
        self.synth_calls.clear()

        changed = [dict(item) for item in items]
        changed[0]["text"] = "Здравствуй."
        updated = self.manager.synthesize_batch("qwen", changed, previous_job_id=initial["job_id"])
        self.assertEqual([text for _, text in self.synth_calls], ["Здравствуй.", "Пока."])
        self.synth_calls.clear()

        paused = [dict(item) for item in changed]
        paused[1]["seconds"] = 0.5
        updated_pause = self.manager.synthesize_batch("qwen", paused, previous_job_id=updated["job_id"])
        self.assertEqual(self.synth_calls, [])
        audio, sr = sf.read(updated_pause["utterances"][0]["wav_path"])
        self.assertAlmostEqual(len(audio) / sr, 1.5, places=2)

        self.manager.synthesize_batch("qwen", paused, previous_job_id=updated_pause["job_id"])
        self.assertEqual(len(self.synth_calls), 3)

        self.synth_calls.clear()
        moved = [segment("Хорошо.", 1), segment("Здравствуй.", 2), segment("Пока.", 2)]
        self.manager.synthesize_batch("qwen", moved, previous_job_id=updated_pause["job_id"])
        self.assertEqual(len(self.synth_calls), 3)

    def test_partial_synthesis_accepts_transcript_prepared_by_previous_run(self):
        items = [
            {"type": "segment", "speaker_tag": "voice1", "text": "Первый.",
             "sample_path": str(self.sample_wav), "utterance_index": 1},
            {"type": "segment", "speaker_tag": "voice1", "text": "Второй.",
             "sample_path": str(self.sample_wav), "utterance_index": 2},
        ]
        first = self.manager.synthesize_batch("qwen", items)
        changed = [dict(item, ref_text="Автотранскрипт") for item in items]
        changed[0]["text"] = "Новый."
        self.synth_calls.clear()
        self.manager.synthesize_batch("qwen", changed, previous_job_id=first["job_id"])
        self.assertEqual([text for _, text in self.synth_calls], ["Новый."])

    def test_job_api_uses_previous_successful_audio(self):
        items = [
            {"type": "segment", "speaker_tag": "voice1", "text": "Первый.",
             "sample_path": str(self.sample_wav), "ref_text": "голос", "utterance_index": 1},
            {"type": "segment", "speaker_tag": "voice1", "text": "Второй.",
             "sample_path": str(self.sample_wav), "ref_text": "голос", "utterance_index": 2},
        ]
        status, body, _ = self._post_json("/v1/jobs", {"engine": "qwen", "items": items})
        self.assertEqual(status, 202)
        first_id = json.loads(body)["job_id"]
        _, events, _ = self._request("GET", f"/v1/jobs/{first_id}/events")
        self.assertIn("event: done", events)
        self.synth_calls.clear()
        changed = [dict(item) for item in items]
        changed[0]["text"] = "Новый."
        status, body, _ = self._post_json("/v1/jobs", {
            "engine": "qwen", "items": changed, "previous_job_id": first_id,
        })
        self.assertEqual(status, 202)
        _, events, _ = self._request("GET", f"/v1/jobs/{json.loads(body)['job_id']}/events")
        self.assertIn("event: done", events)
        self.assertEqual([text for _, text in self.synth_calls], ["Новый."])

    def _request(
        self,
        method: str,
        path: str,
        body: dict | bytes | None = None,
        headers: dict[str, str] | None = None,
        include_auth: bool = True,
    ) -> tuple[int, str, dict]:
        req_headers = dict(headers or {})
        if include_auth:
            req_headers.setdefault("Authorization", f"Bearer {self.token}")
        data_bytes: bytes | None = None
        if isinstance(body, dict):
            data_bytes = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        elif isinstance(body, bytes):
            data_bytes = body

        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data_bytes,
            headers=req_headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read().decode("utf-8"), dict(resp.headers)
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8"), dict(e.headers)

    def _post_json(self, path: str, body: dict) -> tuple[int, str, dict]:
        return self._request("POST", path, body=body)

    def test_health_and_ephemeral_port(self):
        self.assertGreater(self.port, 0)
        status, raw, _ = self._request("GET", "/health", include_auth=False)
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertEqual(data["status"], "ok")
        self.assertIsNone(data["active_engine"])
        self.assertEqual(data["supported_engines"], ["qwen", "chatterbox"])
        self.assertEqual(
            set(data["model_cache"].keys()),
            {
                "qwen",
                "qwen_ru_8bit",
                "qwen_ru_4bit",
                "qwen_17b_base_bf16",
                "qwen_17b_base_8bit",
                "qwen_17b_base_6bit",
                "qwen_17b_base_4bit",
                "qwen_06b_base_8bit",
                "chatterbox",
                "whisper",
                "dpdfnet2",
                "voice_design",
                "voice_design_4bit",
                "voice_design_6bit",
                "voice_design_bf16",
                "custom_06b_8bit",
                "custom_17b_8bit",
                "custom_17b_bf16",
            },
        )

    def test_voice_design_endpoint(self):
        status, raw, _ = self._request(
            "POST",
            "/v1/voice-design",
            body={
                "text": "Когда солнце скрылось за лесом.",
                "instruct": "Низкий спокойный мужской баритон",
                "language": "russian",
                "temperature": 0.7,
                "max_tokens": 4096,
                "top_k": 40,
                "top_p": 0.95,
                "repetition_penalty": 1.1,
                "verbose": True,
                "stream": False,
                "streaming_interval": 1.5,
            },
        )
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertTrue(Path(data["wav_path"]).is_file())
        self.assertEqual(data["text"], "Когда солнце скрылось за лесом.")
        self.assertGreater(data["duration_ms"], 0)
        self.assertEqual(len(self.voice_design_calls), 1)
        call = self.voice_design_calls[0]
        self.assertEqual(call["instruct"], "Низкий спокойный мужской баритон")
        self.assertEqual(call["language"], "russian")
        self.assertEqual(call["temperature"], 0.7)
        self.assertEqual(call["max_tokens"], 4096)
        self.assertEqual(call["top_k"], 40)
        self.assertEqual(call["top_p"], 0.95)
        self.assertEqual(call["repetition_penalty"], 1.1)
        self.assertTrue(call["verbose"])
        self.assertFalse(call["stream"])
        self.assertEqual(call["streaming_interval"], 1.5)

    def test_security_auth_host_content_type_and_path_scope(self):
        # 1. Missing token -> 401
        st, _, _ = self._request(
            "POST",
            "/v1/preprocess",
            body={"text": "Привет", "engine": "qwen"},
            include_auth=False,
        )
        self.assertEqual(st, 401)

        # 2. Evil Host header -> 403
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.putrequest("GET", "/health", skip_host=True)
        conn.putheader("Host", "evil.com")
        conn.endheaders()
        resp = conn.getresponse()
        self.assertEqual(resp.status, 403)
        conn.close()

        # 3. Non-JSON Content-Type -> 415
        st, _, _ = self._request(
            "POST",
            "/v1/preprocess",
            body=b'{"text":"hi"}',
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(st, 415)

        # 4. sample_path outside voice_root -> 400
        outside_wav = Path(self.tmp_dir.name) / "outside.wav"
        sf.write(str(outside_wav), np.zeros(2400, dtype=np.float32), 24000)
        st, raw, _ = self._post_json(
            "/v1/jobs",
            {
                "engine": "qwen",
                "items": [
                    {
                        "type": "segment",
                        "speaker_tag": "voice1",
                        "text": "Привет мир!",
                        "sample_path": str(outside_wav),
                    }
                ],
            },
        )
        self.assertEqual(st, 400)
        self.assertIn("outside allowed voice folder", raw)

        # 5. Removed /v1/speech/stream -> 404
        st, _, _ = self._post_json("/v1/speech/stream", {"text": "Привет"})
        self.assertEqual(st, 404)

    def test_limits_body_size_pauses_and_lru_cache(self):
        # 1. Oversized Content-Length -> 413
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request(
            "POST",
            "/v1/preprocess",
            body=b"{}",
            headers={
                "Host": f"127.0.0.1:{self.port}",
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Content-Length": str(100 * 1024 * 1024),
            },
        )
        resp = conn.getresponse()
        self.assertEqual(resp.status, 413)
        conn.close()

        # 2. Extreme speaker_change_pause -> 400
        st, _, _ = self._post_json(
            "/v1/jobs",
            {
                "engine": "qwen",
                "speaker_change_pause": 1e9,
                "items": [
                    {
                        "type": "segment",
                        "speaker_tag": "voice1",
                        "text": "Тест.",
                        "sample_path": str(self.sample_wav),
                    }
                ],
            },
        )
        self.assertEqual(st, 400)

        # 3. Extreme pause item -> 400
        st, _, _ = self._post_json(
            "/v1/jobs",
            {
                "engine": "qwen",
                "speaker_change_pause": 0.4,
                "items": [
                    {"type": "pause", "seconds": 1e9},
                    {
                        "type": "segment",
                        "speaker_tag": "voice1",
                        "text": "Тест.",
                        "sample_path": str(self.sample_wav),
                    },
                ],
            },
        )
        self.assertEqual(st, 400)

        # 4. Conditionals LRU cache caps at MAX_CONDITIONALS_CACHE (8)
        class FakeCondModel:
            def prepare_conditionals(self, path: str, sr: int):
                return {"path": path}

        fake_model = FakeCondModel()
        for i in range(10):
            p = self.voice_dir / f"v{i}.wav"
            p.write_bytes(b"RIFF")
            with self.manager._lock:
                self.manager.get_conditionals_locked(fake_model, p)
        self.assertEqual(len(self.manager._conditionals_cache), 8)
        self.assertNotIn(str((self.voice_dir / "v0.wav").resolve()), self.manager._conditionals_cache)
        self.assertNotIn(str((self.voice_dir / "v1.wav").resolve()), self.manager._conditionals_cache)

    def test_scan_voice_folder_and_cp1251_fallback(self):
        (self.voice_dir / "narrator.wav").write_bytes(b"RIFF")
        # CP1251-encoded Russian transcript must not fail the scan.
        (self.voice_dir / "narrator.txt").write_bytes("Текст диктора в Windows-1251".encode("cp1251"))
        sub = self.voice_dir / "algenib"
        sub.mkdir()
        (sub / "sample.mp3").write_bytes(b"ID3")
        # Corrupt / non-UTF8 bytes file next to another sample still succeeds cleanly.
        (self.voice_dir / "other.wav").write_bytes(b"RIFF")
        (self.voice_dir / "other.txt").write_bytes(b"\x98\xff\xfe\x80")

        status, raw, _ = self._post_json("/v1/voices/scan", {"folder": str(self.voice_dir)})
        self.assertEqual(status, 200)
        data = json.loads(raw)
        by_id = {v["id"]: v for v in data["voices"]}
        self.assertIn("narrator", by_id)
        self.assertTrue(by_id["narrator"]["has_transcript"])
        self.assertEqual(by_id["narrator"]["transcript"], "Текст диктора в Windows-1251")
        self.assertIn("algenib/sample", by_id)
        self.assertFalse(by_id["algenib/sample"]["has_transcript"])
        self.assertIn("other", by_id)

    def test_preprocess_preview(self):
        status, raw, _ = self._post_json(
            "/v1/preprocess",
            {"text": "Он шел 14 октября на северо-запад.", "engine": "qwen"},
        )
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertIn("шёл", data["preprocessed_text"])
        self.assertIn("се\u0301вероза\u0301пад", data["preprocessed_text"])

    def test_numerals_million_ordinal_no_keyerror(self):
        from ruvoice import normalize_numbers_for_russian_tts

        out = normalize_numbers_for_russian_tts("в номере 1000000")
        self.assertEqual(out, "в номере миллионном")

    def test_parallel_batches_have_exclusive_engine_monopoly(self):
        items = [
            {
                "type": "segment",
                "speaker_tag": "voice1",
                "text": f"Сегмент номер {i} для теста.",
                "sample_path": str(self.sample_wav),
            }
            for i in range(6)
        ]
        errors: list[Exception] = []

        def run_one(eng: str):
            try:
                self.manager.synthesize_batch(engine=eng, items=items)
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=run_one, args=("qwen",))
        t2 = threading.Thread(target=run_one, args=("chatterbox",))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

        self.assertEqual(errors, [])
        # Two batches -> at most 2 model loads (1 per engine), never interleaved 12 loads.
        self.assertEqual(len(self.loaded_engines), 2)
        self.assertEqual(set(self.loaded_engines), {"qwen", "chatterbox"})

    def test_batch_sse_streams_wav_to_disk_without_base64(self):
        payload = {
            "engine": "qwen",
            "speaker_change_pause": 0.4,
            "items": [
                {"type": "pause", "seconds": 0.2},  # Leading pause before first segment (Appendix A)
                {"type": "segment", "speaker_tag": "voice1", "text": "Привет!", "sample_path": str(self.sample_wav)},
                {"type": "pause", "seconds": 0.5},
                {"type": "segment", "speaker_tag": "voice2", "text": "Пока!", "sample_path": str(self.sample_wav)},
            ],
        }
        status, raw, _ = self._post_json("/v1/synthesize/batch", payload)
        self.assertEqual(status, 200)

        events = []
        for block in raw.strip().split("\n\n"):
            lines = block.splitlines()
            ev = lines[0].replace("event: ", "", 1)
            dt = json.loads(lines[1].replace("data: ", "", 1))
            events.append((ev, dt))

        done_events = [d for e, d in events if e == "done"]
        self.assertEqual(len(done_events), 1)
        done = done_events[0]

        self.assertNotIn("audio_base64", done)
        self.assertIn("wav_path", done)
        wav_path = Path(done["wav_path"])
        self.assertTrue(wav_path.exists())

        audio_arr, sr = sf.read(str(wav_path))
        self.assertEqual(sr, 24000)
        self.assertGreater(len(audio_arr), 24000)
        self.assertEqual(len(done["segments"]), 2)
        self.assertGreater(done["segments"][1]["start_ms"], done["segments"][0]["end_ms"])

    def test_job_lifecycle_conflict_cancel_and_segment_regenerate(self):
        # 1. Start slow job and verify 409 conflict + cancellation
        self.synth_delay = 0.25
        slow_items = [
            {
                "type": "segment",
                "speaker_tag": "voice1",
                "text": f"Длинный тестовый сегмент номер {i}.",
                "sample_path": str(self.sample_wav),
            }
            for i in range(4)
        ]
        st, raw, _ = self._post_json("/v1/jobs", {"engine": "qwen", "items": slow_items})
        self.assertEqual(st, 202)
        job_id = json.loads(raw)["job_id"]

        # Second concurrent job must get 409
        st2, _, _ = self._post_json("/v1/jobs", {"engine": "qwen", "items": slow_items})
        self.assertEqual(st2, 409)

        # Cancel active job via DELETE
        st_del, _, _ = self._request("DELETE", f"/v1/jobs/{job_id}")
        self.assertEqual(st_del, 200)

        # Subscribe to SSE events and confirm cancelled terminal event
        st_ev, ev_raw, _ = self._request("GET", f"/v1/jobs/{job_id}/events")
        self.assertEqual(st_ev, 200)
        self.assertIn("event: cancelled", ev_raw)

        # Wait briefly for worker lock release
        time.sleep(0.1)
        self.synth_delay = 0.0

        # 2. Degenerate synthesis -> marked failed -> regenerate succeeds
        self.force_short_first = True
        items = [
            {
                "type": "segment",
                "speaker_tag": "voice1",
                "text": "Это достаточно длинная русская фраза для проверки длительности.",
                "sample_path": str(self.sample_wav),
            }
        ]
        st, raw, _ = self._post_json("/v1/jobs", {"engine": "qwen", "items": items})
        self.assertEqual(st, 202)
        jid2 = json.loads(raw)["job_id"]

        st_ev, ev_raw, _ = self._request("GET", f"/v1/jobs/{jid2}/events")
        self.assertEqual(st_ev, 200)
        self.assertIn("event: done", ev_raw)
        done_block = [b for b in ev_raw.strip().split("\n\n") if b.startswith("event: done")][-1]
        done_data = json.loads(done_block.splitlines()[1].replace("data: ", "", 1))
        self.assertEqual(done_data["failed_segments"], 1)
        self.assertTrue(done_data["segments"][0]["failed"])

        # Now regenerate segment 1 with healthy duration (longer mock audio)
        self.force_short_first = False
        # Override mock to produce 2.0s for the long sentence so sanity check passes (>1.5s)
        orig_synth = self.manager._synthesizer

        def long_mock(model, engine, text, sample_path, ref_text, on_beat=None, **kwargs):
            sr = 24000
            dur = 2.5
            t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
            return 0.2 * np.sin(2 * np.pi * 440 * t), sr

        self.manager._synthesizer = long_mock
        try:
            st_reg, raw_reg, _ = self._post_json(f"/v1/jobs/{jid2}/segments/1/regenerate", {})
            self.assertEqual(st_reg, 200)
            regen_data = json.loads(raw_reg)
            self.assertEqual(regen_data["failed_segments"], 0)
            self.assertFalse(regen_data["segments"][0]["failed"])
            self.assertTrue(Path(regen_data["wav_path"]).exists())
        finally:
            self.manager._synthesizer = orig_synth

    def test_concurrent_accentizer_init_loads_once(self):
        from ruvoice import stress, yoficator

        orig_acc = stress._accentizer
        orig_yo = yoficator._yo_dict
        load_calls = 0
        count_lock = threading.Lock()

        def fake_load_accentor():
            nonlocal load_calls
            time.sleep(0.05)
            with count_lock:
                load_calls += 1
            return lambda s: s

        try:
            stress._accentizer = None
            yoficator._yo_dict = None
            with mock.patch("silero_stress.load_accentor", side_effect=fake_load_accentor):
                barrier = threading.Barrier(8)
                results = []

                def worker():
                    barrier.wait()
                    results.append(stress.get_accentizer())

                threads = [threading.Thread(target=worker) for _ in range(8)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=5)

            self.assertEqual(load_calls, 1)
            self.assertEqual(len(results), 8)
        finally:
            stress._accentizer = orig_acc
            yoficator._yo_dict = orig_yo

    def test_ensure_russian_transcript_caches_ru_and_marks_nonru(self):
        from ruvoice import ensure_russian_transcript

        with tempfile.TemporaryDirectory() as tmp:
            ru_wav = Path(tmp) / "ru_voice.wav"
            en_wav = Path(tmp) / "en_voice.wav"
            ru_wav.write_bytes(b"RIFF")
            en_wav.write_bytes(b"RIFF")

            got_ru = ensure_russian_transcript(
                ru_wav,
                transcriber=lambda _p: {"language": "ru", "text": "Привет, это тест."},
            )
            self.assertEqual(got_ru, "Привет, это тест.")
            self.assertEqual(ru_wav.with_suffix(".txt").read_text(encoding="utf-8"), "Привет, это тест.")

            got_en = ensure_russian_transcript(
                en_wav,
                transcriber=lambda _p: {"language": "en", "text": "Step into the shadow."},
            )
            self.assertEqual(got_en, "")
            self.assertTrue(en_wav.with_suffix(".nonru").exists())
            self.assertFalse(en_wav.with_suffix(".txt").exists())

    def test_download_helper_skips_cached_local_path(self):
        from ruvoice import ensure_hf_model_downloaded, is_hf_model_cached

        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(is_hf_model_cached(tmp))
            events = []
            res = ensure_hf_model_downloaded(tmp, label="Local", on_progress=events.append)
            self.assertEqual(res, tmp)
            self.assertEqual(events, [])

    def test_resume_interrupted_job_skips_completed_segments(self):
        items = [
            {"type": "segment", "speaker_tag": "voice1", "text": "Первый.", "sample_path": str(self.sample_wav), "ref_text": "голос", "utterance_index": 1},
            {"type": "segment", "speaker_tag": "voice1", "text": "Второй.", "sample_path": str(self.sample_wav), "ref_text": "голос", "utterance_index": 2},
            {"type": "segment", "speaker_tag": "voice1", "text": "Третий.", "sample_path": str(self.sample_wav), "ref_text": "голос", "utterance_index": 3},
        ]
        orig_synth = self.manager._synthesizer
        call_num = 0

        def fail_on_second(model, engine, text, sample_path, ref_text, on_beat=None, **kwargs):
            nonlocal call_num
            call_num += 1
            if call_num == 2:
                raise RuntimeError("Simulated crash")
            return orig_synth(model, engine, text, sample_path, ref_text, on_beat=on_beat, **kwargs)

        self.manager._synthesizer = fail_on_second
        with self.assertRaises(RuntimeError):
            self.manager.synthesize_batch("qwen", items, job_id="abcdef123456")

        job_dir = self.data_dir / "jobs" / "abcdef123456"
        self.assertTrue((job_dir / "plan.json").is_file())
        self.assertFalse((job_dir / "track.wav").is_file())
        checkpoint = json.loads((job_dir / "checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual(checkpoint["completed_segments"], 1)
        self.assertEqual(checkpoint["total_segments"], 3)

        self.manager._synthesizer = orig_synth
        self.synth_calls.clear()
        status, body, _ = self._post_json("/v1/jobs/abcdef123456/resume", {})
        self.assertEqual(status, 202)
        _, events, _ = self._request("GET", "/v1/jobs/abcdef123456/events")
        self.assertIn("event: done", events)
        self.assertEqual([text for _, text in self.synth_calls], ["Второй.", "Третий."])
        self.assertTrue((job_dir / "track.wav").is_file())

    def test_interrupted_job_reuses_segments_when_pauses_change(self):
        items = [
            {"type": "segment", "speaker_tag": "voice1", "text": "Первый.", "sample_path": str(self.sample_wav), "ref_text": "голос", "utterance_index": 1},
            {"type": "pause", "seconds": 0.2, "utterance_index": 1},
            {"type": "segment", "speaker_tag": "voice1", "text": "Второй.", "sample_path": str(self.sample_wav), "ref_text": "голос", "utterance_index": 1},
        ]
        orig_synth = self.manager._synthesizer
        call_num = 0

        def fail_on_second(model, engine, text, sample_path, ref_text, on_beat=None, **kwargs):
            nonlocal call_num
            call_num += 1
            if call_num == 2:
                raise RuntimeError("Simulated crash")
            return orig_synth(model, engine, text, sample_path, ref_text, on_beat=on_beat, **kwargs)

        self.manager._synthesizer = fail_on_second
        with self.assertRaises(RuntimeError):
            self.manager.synthesize_batch("qwen", items, job_id="123456abcdef")

        self.manager._synthesizer = orig_synth
        self.synth_calls.clear()
        paused = [dict(item) for item in items]
        paused[1]["seconds"] = 0.8
        resumed = self.manager.synthesize_batch("qwen", paused, previous_job_id="123456abcdef")
        self.assertEqual([text for _, text in self.synth_calls], ["Второй."])
        self.assertTrue(Path(resumed["wav_path"]).is_file())

    def test_user_dictionary_stem_and_persistence(self):
        from ruvoice.stress import set_user_dictionary

        try:
            status, body, _ = self._request("GET", "/v1/dictionary")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["entries"], [])

            entries = [
                {"word": "Аэлир", "pronunciation": "Аэли\u0301р", "stem": True},
                {"word": "GitHub", "pronunciation": "гитха\u0301б", "stem": False},
            ]
            req = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/v1/dictionary",
                data=json.dumps({"entries": entries}).encode("utf-8"),
                method="PUT",
                headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)

            status, pre_body, _ = self._post_json("/v1/preprocess", {
                "text": "Аэлир, Аэлира и Аэлиру открыли GitHub и за\u0301мок.",
                "engine": "qwen",
            })
            self.assertEqual(status, 200)
            parsed = json.loads(pre_body)
            out = parsed["preprocessed_text"]
            self.assertIn("Аэли\u0301р", out)
            self.assertIn("Аэли\u0301ра", out)
            self.assertIn("Аэли\u0301ру", out)
            self.assertIn("Гитха\u0301б", out)
            self.assertIn("за\u0301мок", out)

            set_user_dictionary([])
            reloaded = vd.EngineManager(data_dir=self.data_dir, voice_root=self.voice_dir)
            self.assertEqual(len(reloaded.get_dictionary()), 2)
        finally:
            set_user_dictionary([])

    def test_mcp_handshake_and_full_synthesis_cycle(self):
        import ruvoice_mcp as mcp

        # Missing daemon.json returns a user-friendly error without spawning a daemon.
        err_resp = mcp.handle_rpc(
            self.data_dir,
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_voices", "arguments": {}}},
        )
        self.assertTrue(err_resp["result"]["isError"])
        self.assertIn("RuVoice не запущен", err_resp["result"]["content"][0]["text"])

        # Handshake + tools/list
        init_resp = mcp.handle_rpc(self.data_dir, {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {}})
        self.assertEqual(init_resp["result"]["protocolVersion"], mcp.PROTOCOL_VERSION)
        tools_resp = mcp.handle_rpc(self.data_dir, {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}})
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {"list_voices", "preprocess_text", "synthesize", "get_job", "cancel_job", "export_audio", "export_pipeline"},
        )

        # Write daemon.json pointing to test server and run list_voices -> synthesize -> get_job -> export_audio
        (self.data_dir / "daemon.json").write_text(
            json.dumps({"port": self.port, "token": self.token, "pid": 999999}),
            encoding="utf-8",
        )
        voices_resp = mcp.handle_rpc(
            self.data_dir,
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_voices", "arguments": {}}},
        )
        voices_data = json.loads(voices_resp["result"]["content"][0]["text"])
        self.assertEqual(len(voices_data["voices"]), 1)

        synth_resp = mcp.handle_rpc(
            self.data_dir,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "synthesize",
                    "arguments": {
                        "text": "<voice1>Привет мир.</voice1>",
                        "engine": "qwen",
                        "voice_mapping": {"voice1": "voice"},
                    },
                },
            },
        )
        self.assertFalse(synth_resp["result"].get("isError", False))
        job_id = json.loads(synth_resp["result"]["content"][0]["text"])["job_id"]

        # Wait for SSE completion, then check get_job & export_audio via MCP
        _, events, _ = self._request("GET", f"/v1/jobs/{job_id}/events")
        self.assertIn("event: done", events)

        get_resp = mcp.handle_rpc(
            self.data_dir,
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "get_job", "arguments": {"job_id": job_id}}},
        )
        self.assertEqual(json.loads(get_resp["result"]["content"][0]["text"])["status"], "completed")

        exp_resp = mcp.handle_rpc(
            self.data_dir,
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "export_audio", "arguments": {"job_id": job_id}}},
        )
        exp_data = json.loads(exp_resp["result"]["content"][0]["text"])
        self.assertTrue(Path(exp_data["wav_path"]).is_file())

        with tempfile.TemporaryDirectory() as out_tmp:
            pipe_resp = mcp.handle_rpc(
                self.data_dir,
                {
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {
                        "name": "export_pipeline",
                        "arguments": {"job_id": job_id, "output_dir": out_tmp, "normalize_lufs": False},
                    },
                },
            )
            pipe_data = json.loads(pipe_resp["result"]["content"][0]["text"])
            self.assertEqual(pipe_data["job_id"], job_id)
            out_dir = Path(out_tmp)
            self.assertTrue((out_dir / "subtitles.srt").is_file())
            self.assertTrue((out_dir / "script.rpy").is_file())
            self.assertTrue((out_dir / "manifest.csv").is_file())
            self.assertTrue((out_dir / "manifest.json").is_file())
            self.assertTrue((out_dir / "track.wav").is_file())

    def test_lufs_normalization_shared_gain(self):
        from ruvoice.audio import measure_lufs
        from ruvoice.lufs_normalize import normalize_folder

        sr = 24000
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        tone = 0.05 * np.sin(2 * np.pi * 440 * t)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "audio"
            d.mkdir()
            sf.write(str(d / "utt_0001.wav"), tone, sr, subtype="PCM_16")
            sf.write(str(d / "utt_0002.wav"), tone * 0.5, sr, subtype="PCM_16")
            track = root / "track.wav"
            sf.write(str(track), np.concatenate([tone, tone * 0.5]), sr, subtype="PCM_16")
            res = normalize_folder(d, target_lufs=-16.0, extra_files=[track])
            self.assertEqual(res["files"], 3)
            a1, _ = sf.read(str(d / "utt_0001.wav"), dtype="float32")
            a2, _ = sf.read(str(d / "utt_0002.wav"), dtype="float32")
            tr, _ = sf.read(str(track), dtype="float32")
            combined_lufs = measure_lufs(np.concatenate([a1, a2]), sr)
            self.assertAlmostEqual(combined_lufs, -16.0, delta=1.0)
            self.assertAlmostEqual(measure_lufs(tr, sr), combined_lufs, delta=0.2)
            # Relative loudness preserved (~6 dB difference)
            self.assertAlmostEqual(
                measure_lufs(a1, sr) - measure_lufs(a2, sr), 6.0, delta=0.5
            )

    def test_preview_utterance_cache_and_conflict(self):
        self.synth_calls.clear()
        status, body, _ = self._post_json("/v1/preview", {
            "engine": "qwen",
            "text": "Короткая реплика.",
            "sample_path": str(self.sample_wav),
            "ref_text": "голос",
            "draft": True,
        })
        self.assertEqual(status, 200)
        first = json.loads(body)
        self.assertFalse(first["cached"])
        self.assertTrue(Path(first["wav_path"]).is_file())
        self.assertEqual(len(self.synth_calls), 1)

        # Second call hits cache without calling synthesizer
        status2, body2, _ = self._post_json("/v1/preview", {
            "engine": "qwen",
            "text": "Короткая реплика.",
            "sample_path": str(self.sample_wav),
            "ref_text": "голос",
            "draft": True,
        })
        self.assertEqual(status2, 200)
        self.assertTrue(json.loads(body2)["cached"])
        self.assertEqual(len(self.synth_calls), 1)

        # Uncached preview while _batch_lock is held returns 409 Conflict
        self.assertTrue(self.manager._batch_lock.acquire(blocking=False))
        try:
            status3, _, _ = self._post_json("/v1/preview", {
                "engine": "qwen",
                "text": "Другая реплика.",
                "sample_path": str(self.sample_wav),
                "ref_text": "голос",
            })
            self.assertEqual(status3, 409)
        finally:
            self.manager._batch_lock.release()

    def test_preview_cache_prune(self):
        for i in range(4):
            p = self.manager._preview_dir / f"prev_test_{i}.wav"
            p.write_bytes(b"0" * 100)
            os.utime(p, (1000 + i, 1000 + i))
        removed = self.manager._prune_preview_cache(max_files=2, max_bytes=1024)
        self.assertEqual(removed, 2)
        remaining = sorted(p.name for p in self.manager._preview_dir.glob("prev_test_*.wav"))
        self.assertEqual(remaining, ["prev_test_2.wav", "prev_test_3.wav"])

    def test_server_consent_blocks_until_granted(self):
        consent_file = self.data_dir / "consent.json"
        if consent_file.exists():
            consent_file.unlink()

        status_p, _, _ = self._post_json("/v1/preview", {
            "engine": "qwen",
            "text": "Проверка согласия.",
            "sample_path": str(self.sample_wav),
            "ref_text": "голос",
        })
        self.assertEqual(status_p, 403)

        status_j, _, _ = self._post_json("/v1/jobs", {
            "engine": "qwen",
            "items": [{
                "type": "segment",
                "speaker_tag": "voice1",
                "utterance_index": 1,
                "text": "Проверка.",
                "sample_path": str(self.sample_wav),
                "ref_text": "голос",
            }],
        })
        self.assertEqual(status_j, 403)

        status_c, body_c, _ = self._post_json("/v1/consent", {"voice_folder": str(self.voice_dir)})
        self.assertEqual(status_c, 200)
        self.assertIn(str(self.voice_dir.resolve()), json.loads(body_c)["folders"])

        status_p2, _, _ = self._post_json("/v1/preview", {
            "engine": "qwen",
            "text": "Проверка согласия.",
            "sample_path": str(self.sample_wav),
            "ref_text": "голос",
        })
        self.assertEqual(status_p2, 200)

        status_j2, _, _ = self._post_json("/v1/jobs", {
            "engine": "qwen",
            "items": [{
                "type": "segment",
                "speaker_tag": "voice1",
                "utterance_index": 1,
                "text": "Проверка.",
                "sample_path": str(self.sample_wav),
                "ref_text": "голос",
            }],
        })
        self.assertEqual(status_j2, 202)

    def test_preview_respects_pause_tags(self):
        status1, body1, _ = self._post_json("/v1/preview", {
            "engine": "qwen",
            "text": "Не тот <pause=0.8>замок",
            "sample_path": str(self.sample_wav),
            "ref_text": "голос",
        })
        self.assertEqual(status1, 200)
        d1 = json.loads(body1)["duration_ms"]

        status2, body2, _ = self._post_json("/v1/preview", {
            "engine": "qwen",
            "text": "Не тот <pause=2.8>замок",
            "sample_path": str(self.sample_wav),
            "ref_text": "голос",
        })
        self.assertEqual(status2, 200)
        d2 = json.loads(body2)["duration_ms"]
        self.assertAlmostEqual(d2 - d1, 2000, delta=50)
        # <pause=...> tags must not be passed verbatim into the TTS synthesizer
        self.assertTrue(all("<pause" not in str(c) for c in self.synth_calls))

    def test_clear_cache_full_and_fragment(self):
        # Create two preview cache entries and a 2-segment job
        self._post_json("/v1/preview", {
            "engine": "qwen",
            "text": "Первый фрагмент.",
            "sample_path": str(self.sample_wav),
            "ref_text": "голос",
        })
        self._post_json("/v1/preview", {
            "engine": "qwen",
            "text": "Второй фрагмент.",
            "sample_path": str(self.sample_wav),
            "ref_text": "голос",
        })
        self.assertEqual(len(list(self.manager._preview_dir.glob("prev_*.wav"))), 2)

        _, jbody, _ = self._post_json("/v1/jobs", {
            "engine": "qwen",
            "items": [
                {
                    "type": "segment",
                    "speaker_tag": "voice1",
                    "utterance_index": 1,
                    "text": "Первый фрагмент.",
                    "sample_path": str(self.sample_wav),
                    "ref_text": "голос",
                },
                {
                    "type": "segment",
                    "speaker_tag": "voice1",
                    "utterance_index": 2,
                    "text": "Второй фрагмент.",
                    "sample_path": str(self.sample_wav),
                    "ref_text": "голос",
                },
            ],
        })
        jid = json.loads(jbody)["job_id"]
        # Wait for job completion
        for _ in range(50):
            _, sbody, _ = self._request("GET", f"/v1/jobs/{jid}")
            if json.loads(sbody)["status"] == "completed":
                break
            time.sleep(0.05)

        # Clear only first fragment
        st1, cbody1, _ = self._post_json("/v1/cache/clear", {
            "job_id": jid,
            "text": "Первый фрагмент.",
            "engine": "qwen",
            "sample_path": str(self.sample_wav),
        })
        self.assertEqual(st1, 200)
        res1 = json.loads(cbody1)
        self.assertEqual(res1["cleared_preview"], 1)
        self.assertEqual(res1["cleared_segments"], 1)
        self.assertEqual(len(list(self.manager._preview_dir.glob("prev_*.wav"))), 1)
        self.assertFalse((self.manager._jobs_dir / jid / "segments" / "seg_0001.wav").exists())
        self.assertTrue((self.manager._jobs_dir / jid / "segments" / "seg_0002.wav").exists())

        # Clear all remaining cache
        st2, cbody2, _ = self._post_json("/v1/cache/clear", {"job_id": jid})
        self.assertEqual(st2, 200)
        res2 = json.loads(cbody2)
        self.assertEqual(res2["cleared_preview"], 1)
        self.assertEqual(res2["cleared_segments"], 1)
        self.assertEqual(len(list(self.manager._preview_dir.glob("prev_*.wav"))), 0)

    def test_trim_edge_silence_removes_long_trailing_silence(self):
        from ruvoice import trim_edge_silence

        sr = 24000
        lead = np.zeros(int(0.5 * sr), dtype=np.float32)
        speech = (0.3 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr) / sr)).astype(np.float32)
        tail = np.zeros(int(4.0 * sr), dtype=np.float32)
        trimmed = trim_edge_silence(np.concatenate([lead, speech, tail]), sr)
        # Should keep ~1.0s speech + 0.06s lead + 0.15s tail (~1.21s), well under 5.5s
        self.assertGreaterEqual(len(trimmed), sr)
        self.assertLess(len(trimmed), int(1.35 * sr))

    def test_qwen_model_change_invalidates_reusable_segments_and_persists_plan(self):
        items = [
            {
                "type": "segment",
                "speaker_tag": "voice1",
                "utterance_index": 1,
                "text": "Первый сегмент.",
                "sample_path": str(self.sample_wav),
                "ref_text": "голос",
            },
            {
                "type": "segment",
                "speaker_tag": "voice1",
                "utterance_index": 2,
                "text": "Второй сегмент.",
                "sample_path": str(self.sample_wav),
                "ref_text": "голос",
            },
        ]
        first = self.manager.synthesize_batch("qwen", items, qwen_model="qwen_ru_8bit")
        plan_data = json.loads((self.data_dir / "jobs" / first["job_id"] / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan_data.get("qwen_model"), "qwen_ru_8bit")

        # Partial change with a different Qwen model must not reuse previous segments.
        changed = [dict(item) for item in items]
        changed[1]["text"] = "Второй новый."
        self.synth_calls.clear()
        self.manager.synthesize_batch(
            "qwen",
            changed,
            previous_job_id=first["job_id"],
            qwen_model="qwen_17b_base_8bit",
        )
        self.assertEqual(
            [text for _, text in self.synth_calls],
            ["Первый сегмент.", "Второй новый."],
        )

        # Regenerating a segment of the completed first job must use its persisted qwen_model.
        self.manager.regenerate_segment(first["job_id"], 1)
        self.assertEqual(self.manager._active_qwen_key, "qwen_ru_8bit")
        plan_after_regen = json.loads((self.data_dir / "jobs" / first["job_id"] / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan_after_regen.get("qwen_model"), "qwen_ru_8bit")

    def test_reusable_segments_rejects_missing_qwen_model(self):
        items = [
            {
                "type": "segment",
                "speaker_tag": "voice1",
                "utterance_index": 1,
                "text": "Первый.",
                "sample_path": str(self.sample_wav),
                "ref_text": "голос",
            },
            {
                "type": "segment",
                "speaker_tag": "voice1",
                "utterance_index": 2,
                "text": "Второй.",
                "sample_path": str(self.sample_wav),
                "ref_text": "голос",
            },
        ]
        first = self.manager.synthesize_batch("qwen", items, qwen_model="qwen_ru_8bit")
        job_dir = self.data_dir / "jobs" / first["job_id"]
        legacy_plan = json.loads((job_dir / "plan.json").read_text(encoding="utf-8"))
        legacy_plan.pop("qwen_model", None)

        changed_plan = [dict(e) for e in legacy_plan["input_plan"]]
        changed_plan[1]["text"] = "Другой."
        reused = vd._reusable_segments(
            changed_plan,
            legacy_plan,
            "qwen",
            job_dir / "segments",
            qwen_model="qwen_ru_8bit",
        )
        self.assertEqual(reused, set())

    def test_mcp_export_pipeline_preserves_utterance_metadata_and_timings(self):
        import csv
        import ruvoice_mcp

        items = [
            {
                "type": "segment",
                "speaker_tag": "narrator",
                "utterance_index": 1,
                "text": "Первая реплика.",
                "sample_path": str(self.sample_wav),
                "ref_text": "голос",
            },
            {
                "type": "segment",
                "speaker_tag": "hero",
                "utterance_index": 2,
                "text": "Вторая реплика.",
                "sample_path": str(self.sample_wav),
                "ref_text": "голос",
            },
        ]
        res = self.manager.synthesize_batch("qwen", items)
        self.assertEqual(len(res["utterances"]), 2)
        self.assertEqual(res["utterances"][0]["speaker"], "narrator")
        self.assertEqual(res["utterances"][0]["text"], "Первая реплика.")
        self.assertGreater(res["utterances"][0]["end_ms"], res["utterances"][0]["start_ms"])
        self.assertGreater(res["utterances"][1]["start_ms"], res["utterances"][0]["end_ms"])

        export_dir = Path(self.tmp_dir.name) / "mcp_export"
        summary = ruvoice_mcp._export_pipeline(
            res["job_id"],
            res,
            str(export_dir),
            "{index:04d}_{speaker}",
            normalize_lufs=False,
        )
        self.assertEqual(summary["utterances_count"], 2)

        manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["utterances"][0]["speaker"], "narrator")
        self.assertEqual(manifest["utterances"][0]["text"], "Первая реплика.")
        self.assertGreater(manifest["utterances"][0]["duration_ms"], 0)
        self.assertEqual(manifest["utterances"][1]["speaker"], "hero")
        self.assertEqual(manifest["utterances"][1]["text"], "Вторая реплика.")

        srt_text = (export_dir / "subtitles.srt").read_text(encoding="utf-8")
        self.assertIn("Первая реплика.", srt_text)
        self.assertIn("Вторая реплика.", srt_text)
        self.assertNotIn("00:00:00,000 --> 00:00:00,000", srt_text)

        rpy_text = (export_dir / "script.rpy").read_text(encoding="utf-8")
        self.assertIn('voice "audio/0001_narrator.wav"', rpy_text)
        self.assertIn('"Первая реплика."', rpy_text)

        with (export_dir / "manifest.csv").open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(rows[0]["speaker"], "narrator")
        self.assertEqual(rows[1]["speaker"], "hero")
        self.assertGreater(int(rows[1]["start_ms"]), int(rows[0]["end_ms"]))

        # Verify fallback reconstruction from res["segments"] if utterance metadata is stripped.
        stripped_res = {
            **res,
            "utterances": [
                {"utterance_index": u["utterance_index"], "wav_path": u["wav_path"]}
                for u in res["utterances"]
            ],
        }
        fallback_dir = Path(self.tmp_dir.name) / "mcp_export_fallback"
        ruvoice_mcp._export_pipeline(
            res["job_id"],
            stripped_res,
            str(fallback_dir),
            "{index:04d}_{speaker}",
            normalize_lufs=False,
        )
        fb_manifest = json.loads((fallback_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(fb_manifest["utterances"][0]["speaker"], "narrator")
        self.assertEqual(fb_manifest["utterances"][0]["text"], "Первая реплика.")
        self.assertEqual(fb_manifest["utterances"][0]["start_ms"], res["utterances"][0]["start_ms"])


class FeatureEnhancementTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.voices_dir = self.root / "voices"
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self.sample_wav = self.voices_dir / "hero.wav"
        sr = 24000
        t = np.linspace(0, 3.2, int(sr * 3.2), endpoint=False)
        speech = (0.25 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        pause = (0.001 * np.random.default_rng(42).standard_normal(int(sr * 0.8))).astype(np.float32)
        sig = np.concatenate([pause, speech])
        sf.write(str(self.sample_wav), sig, sr, format="WAV", subtype="PCM_16")
        (self.voices_dir / "hero.txt").write_text("Привет, проверка голоса.", encoding="utf-8")

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_idle_unload_and_manual_unload(self):
        def fake_loader(engine):
            return {"engine": engine}

        mgr = vd.EngineManager(
            model_loader=fake_loader,
            data_dir=self.root / "data",
            voice_root=self.voices_dir,
            idle_unload_seconds=0.05,
        )
        with mgr._lock:
            mgr.ensure_engine_locked("qwen")
        self.assertEqual(mgr.active_engine, "qwen")
        self.assertFalse(mgr.maybe_unload_idle())
        time.sleep(0.08)
        self.assertTrue(mgr.maybe_unload_idle())
        self.assertIsNone(mgr.active_engine)

        with mgr._lock:
            mgr.ensure_engine_locked("chatterbox")
        res = mgr.unload_now()
        self.assertTrue(res["unloaded"])
        self.assertEqual(res["previous_engine"], "chatterbox")
        self.assertIsNone(mgr.active_engine)

    def test_optimal_reference_clip_trims_long_audio(self):
        from ruvoice.voices import prepare_optimal_reference_clip

        short_clip = prepare_optimal_reference_clip(self.sample_wav, self.root / "ref_cache", max_seconds=12.0)
        self.assertEqual(short_clip, self.sample_wav)

        long_wav = self.voices_dir / "long_hero.wav"
        sr = 24000
        t = np.linspace(0, 20.0, int(sr * 20.0), endpoint=False)
        sig = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        sf.write(str(long_wav), sig, sr, format="WAV", subtype="PCM_16")

        trimmed = prepare_optimal_reference_clip(long_wav, self.root / "ref_cache", max_seconds=12.0)
        self.assertNotEqual(trimmed, long_wav)
        self.assertAlmostEqual(sf.info(str(trimmed)).duration, 12.0, delta=0.1)

    def test_speech_marks_sanitization(self):
        from ruvoice.speech_marks import sanitize_speech_marks

        src = "[laugh] Привет, [whisper] это тест [sigh] речи [fast]!"
        self.assertEqual(sanitize_speech_marks(src, "qwen"), "Привет, это тест речи!")
        self.assertEqual(sanitize_speech_marks(src, "chatterbox"), "[laugh] Привет, это тест [sigh] речи!")

    def test_voice_sample_quality_audit(self):
        from ruvoice.audio import analyze_voice_sample

        ok_res = analyze_voice_sample(self.sample_wav)
        self.assertEqual(ok_res["status"], "ok")

        short_wav = self.voices_dir / "short.wav"
        sf.write(str(short_wav), np.ones(24000, dtype=np.float32) * 0.2, 24000, format="WAV", subtype="PCM_16")
        bad_res = analyze_voice_sample(short_wav)
        self.assertEqual(bad_res["status"], "bad")

        clip_wav = self.voices_dir / "clipped.wav"
        sf.write(str(clip_wav), np.ones(24000 * 4, dtype=np.float32), 24000, format="WAV", subtype="PCM_16")
        warn_res = analyze_voice_sample(clip_wav)
        self.assertEqual(warn_res["status"], "warn")

    def test_denoise_voice_sample_pipeline(self):
        from ruvoice import denoise

        class FakeSession:
            def run(self, _outs, feeds):
                spec = feeds["spec"]
                return spec, feeds["state"]

        class FakeModel:
            def __init__(self):
                self.win = 960
                self.hop = 480
                self.delay = self.win * 2
                self.init_state = np.zeros(8, dtype=np.float32)
                s = np.sin(0.5 * np.pi * (np.arange(self.win) + 0.5) / self.hop)
                self.window = np.sin(0.5 * np.pi * s * s).astype(np.float32)
                self.names = ("spec", "state", "out_spec", "out_state")
                self.session = FakeSession()

        with mock.patch.object(denoise, "_get_model", return_value=FakeModel()):
            res = denoise.denoise_voice_sample(self.sample_wav, model_path=Path("fake.onnx"))

        out_wav = Path(res["output_path"])
        self.assertTrue(out_wav.is_file())
        self.assertTrue(out_wav.with_suffix(".txt").is_file())
        self.assertEqual(out_wav.name, "hero_clean.wav")
        self.assertIn("quality", res)
        self.assertIn("before_quality", res)


if __name__ == "__main__":
    unittest.main()
