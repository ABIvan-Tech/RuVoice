#!/usr/bin/env python3
"""RuVoice stdio MCP server — thin JSON-RPC 2.0 wrapper over the running local daemon."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "ruvoice-mcp", "version": "0.1.0"}
APP_IDENTIFIER = "com.ruvoice.studio"
JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_voices",
        "description": "List available voice samples from the active voice folder in RuVoice.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "preprocess_text",
        "description": "Apply Russian stress marks (U+0301), yofication, and user dictionary to text.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Russian text to preprocess."},
                "engine": {"type": "string", "enum": ["qwen", "chatterbox"], "default": "qwen"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "synthesize",
        "description": "Start a synthesis job in RuVoice for plain text or <voiceN>...</voiceN> markup.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text or markup (<voice1>...</voice1>, <pause=0.8>)."},
                "engine": {"type": "string", "enum": ["qwen", "chatterbox"], "default": "qwen"},
                "voice_mapping": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Map speaker tag (e.g. 'narrator', 'voice1') to voice name or path from list_voices.",
                },
                "speaker_change_pause": {"type": "number", "default": 0.45},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_job",
        "description": "Get status, progress, and result (including wav_path) of a synthesis job.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cancel_job",
        "description": "Cancel an active synthesis job by job_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_audio",
        "description": "Return generated WAV and per-utterance file paths for a completed job inside RuVoice data_dir.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_pipeline",
        "description": "Assemble a ready-to-use Ren'Py / SRT / CSV / JSON voiceover bundle (with optional -16 LUFS normalization) for a completed job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "output_dir": {"type": "string"},
                "filename_template": {"type": "string"},
                "normalize_lufs": {"type": "boolean"},
            },
            "required": ["job_id", "output_dir"],
            "additionalProperties": False,
        },
    },
]

RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "ruvoice://dictionary",
        "name": "Pronunciation Dictionary",
        "description": "Current user pronunciation and stress dictionary.",
        "mimeType": "application/json",
    },
    {
        "uri": "ruvoice://latest-job",
        "name": "Latest Synthesis Job",
        "description": "Metadata and audio path for the most recent job.",
        "mimeType": "application/json",
    },
]


def default_data_dir() -> Path:
    env_dir = os.environ.get("RUVOICE_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_IDENTIFIER
    return Path.home() / ".local" / "share" / APP_IDENTIFIER


class DaemonNotRunningError(RuntimeError):
    pass


class McpToolError(RuntimeError):
    pass


def _load_daemon_info(data_dir: Path) -> tuple[str, str]:
    info_path = data_dir / "daemon.json"
    if not info_path.is_file():
        raise DaemonNotRunningError("RuVoice не запущен. Откройте приложение RuVoice и повторите запрос.")
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        port = int(info["port"])
        token = str(info["token"])
    except Exception as exc:
        raise DaemonNotRunningError(f"Повреждён файл состояния демона ({exc}). Перезапустите RuVoice.") from exc
    return f"http://127.0.0.1:{port}", token


def _http_json(
    data_dir: Path,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base, token = _load_daemon_info(data_dir)
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {token}"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base}{path}", data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            msg = json.loads(raw).get("error") or raw
        except Exception:
            msg = raw
        if exc.code == 409:
            raise McpToolError(f"Конфликт: в RuVoice уже идёт другая генерация ({msg}).") from exc
        raise McpToolError(f"Ошибка демона ({exc.code}): {msg}") from exc
    except urllib.error.URLError as exc:
        raise DaemonNotRunningError(
            f"Нет связи с демоном RuVoice ({exc.reason}). Откройте приложение RuVoice."
        ) from exc


def _validate_job_id(job_id: Any) -> str:
    jid = str(job_id or "").strip()
    if not JOB_ID_RE.fullmatch(jid):
        raise McpToolError("Некорректный job_id (ожидается 12 hex-символов).")
    return jid


def _parse_markup_simple(text: str) -> list[dict[str, Any]]:
    """Parse <voice>...</voice> and <pause=N> tags into daemon batch items."""
    tag_re = re.compile(r"<(/?)([a-zA-Z0-9_]+)(?:=([0-9.]+))?>")
    items: list[dict[str, Any]] = []
    pos = 0
    active_speaker = "narrator"
    utterance_idx = 0

    def push_segment(raw: str, speaker: str, u_idx: int) -> None:
        cleaned = raw.strip()
        if cleaned:
            items.append({
                "type": "segment",
                "speaker_tag": speaker,
                "utterance_index": u_idx,
                "text": cleaned,
            })

    for m in tag_re.finditer(text):
        chunk = text[pos : m.start()]
        if chunk.strip():
            utterance_idx += 1
            push_segment(chunk, active_speaker, utterance_idx)
        is_close, tag, val = m.group(1) == "/", m.group(2), m.group(3)
        if tag == "pause" and val is not None:
            try:
                sec = float(val)
                if sec > 0:
                    items.append({"type": "pause", "seconds": sec, "utterance_index": max(utterance_idx, 1)})
            except ValueError:
                pass
        elif is_close:
            active_speaker = "narrator"
        else:
            active_speaker = tag
        pos = m.end()

    tail = text[pos:]
    if tail.strip():
        utterance_idx += 1
        push_segment(tail, active_speaker, utterance_idx)
    return items


def _resolve_voice_sample(ref: str | None, voices: list[dict[str, Any]]) -> dict[str, Any]:
    if not voices:
        raise McpToolError("В RuVoice не выбрана папка голосов (list_voices пуст).")
    if not ref:
        return voices[0]
    ref_norm = ref.strip()
    for v in voices:
        if v["name"] == ref_norm or v["id"] == ref_norm or v["path"] == ref_norm:
            return v
    raise McpToolError(f"Голос '{ref_norm}' не найден среди доступных голосов в папке RuVoice.")


def call_tool(data_dir: Path, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "list_voices":
        return _http_json(data_dir, "GET", "/v1/voices")

    if name == "preprocess_text":
        text = str(args.get("text") or "")
        if not text.strip():
            raise McpToolError("Поле 'text' не может быть пустым.")
        engine = str(args.get("engine") or "qwen")
        return _http_json(data_dir, "POST", "/v1/preprocess", {"text": text, "engine": engine})

    if name == "synthesize":
        text = str(args.get("text") or "")
        if not text.strip():
            raise McpToolError("Поле 'text' не может быть пустым.")
        engine = str(args.get("engine") or "qwen")
        pause = float(args.get("speaker_change_pause", 0.45))
        mapping = args.get("voice_mapping") or {}
        if not isinstance(mapping, dict):
            raise McpToolError("Поле 'voice_mapping' должно быть объектом.")

        voices_resp = _http_json(data_dir, "GET", "/v1/voices")
        voices = voices_resp.get("voices") or []
        parsed_items = _parse_markup_simple(text)
        if not any(it["type"] == "segment" for it in parsed_items):
            raise McpToolError("В тексте нет сегментов для озвучивания.")

        for it in parsed_items:
            if it["type"] == "segment":
                sample = _resolve_voice_sample(mapping.get(it["speaker_tag"]), voices)
                it["sample_path"] = sample["path"]
                it["ref_text"] = sample.get("transcript") or ""

        return _http_json(
            data_dir,
            "POST",
            "/v1/jobs",
            {"engine": engine, "speaker_change_pause": pause, "items": parsed_items},
        )

    if name == "get_job":
        jid = _validate_job_id(args.get("job_id"))
        return _http_json(data_dir, "GET", f"/v1/jobs/{jid}")

    if name == "cancel_job":
        jid = _validate_job_id(args.get("job_id"))
        return _http_json(data_dir, "DELETE", f"/v1/jobs/{jid}")

    if name in ("export_audio", "export_pipeline"):
        jid = _validate_job_id(args.get("job_id"))
        job = _http_json(data_dir, "GET", f"/v1/jobs/{jid}")
        if job.get("status") != "completed" or not job.get("result"):
            raise McpToolError(f"Задача '{jid}' ещё не завершена (статус: {job.get('status')}).")
        res = job["result"]
        if name == "export_audio":
            return {
                "job_id": jid,
                "wav_path": res.get("wav_path"),
                "duration_ms": res.get("duration_ms"),
                "utterances": res.get("utterances", []),
            }
        return _export_pipeline(
            jid,
            res,
            str(args.get("output_dir") or ""),
            str(args.get("filename_template") or "{index:04d}_{speaker}"),
            bool(args.get("normalize_lufs", True)),
        )

    raise McpToolError(f"Неизвестный инструмент: {name}")


def _fmt_srt_time(ms: int) -> str:
    ms = max(0, int(ms))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _format_utt_filename(template: str, index: int, speaker: str) -> str:
    safe_speaker = re.sub(r"[^a-zA-Z0-9_-]", "_", speaker or "voice")
    name = (
        template.replace("{index:04d}", f"{index:04d}")
        .replace("{index}", str(index))
        .replace("{speaker}", safe_speaker)
    )
    name = re.sub(r"[^a-zA-Z0-9._-]", "_", name).strip("_") or f"utt_{index:04d}"
    return name if name.lower().endswith(".wav") else f"{name}.wav"


def _export_pipeline(
    jid: str,
    res: dict[str, Any],
    output_dir_raw: str,
    filename_template: str,
    normalize_lufs: bool,
) -> dict[str, Any]:
    if not output_dir_raw or not output_dir_raw.strip():
        raise McpToolError("Поле 'output_dir' не должно быть пустым.")
    out_dir = Path(output_dir_raw).expanduser().resolve()
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    utterances = res.get("utterances") or []
    segments_by_utt: dict[int, list[dict[str, Any]]] = {}
    for seg in res.get("segments") or []:
        u_idx = seg.get("utterance_index")
        if u_idx is not None:
            segments_by_utt.setdefault(int(u_idx), []).append(seg)

    grouped: list[dict[str, Any]] = []
    for idx, u in enumerate(utterances, start=1):
        src = Path(u.get("wav_path", ""))
        if not src.is_file():
            raise McpToolError(f"Отсутствует файл реплики: {src}")
        u_idx = u.get("utterance_index")
        seg_group = segments_by_utt.get(int(u_idx), []) if u_idx is not None else []
        speaker = str(
            u.get("speaker")
            or (seg_group[0].get("speaker_tag") if seg_group else None)
            or "voice"
        )
        text = str(
            u.get("text")
            if u.get("text") is not None
            else " ".join(str(s.get("text") or "").strip() for s in seg_group if str(s.get("text") or "").strip())
        )
        fname = _format_utt_filename(filename_template, idx, speaker)
        shutil.copy2(src, audio_dir / fname)
        if "start_ms" in u and "end_ms" in u:
            start_ms = int(u["start_ms"])
            end_ms = int(u["end_ms"])
        elif seg_group:
            start_ms = int(seg_group[0].get("start_ms", 0))
            end_ms = int(seg_group[-1].get("end_ms", start_ms))
        else:
            start_ms = int(u.get("start_ms", 0))
            end_ms = int(u.get("end_ms", start_ms))
        grouped.append({
            "id": str(u.get("id") or f"utt_{idx:04d}"),
            "speaker": speaker,
            "text": text,
            "filename": fname,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "duration_ms": max(0, end_ms - start_ms),
        })

    exported_track = out_dir / "track.wav"
    track_src = Path(res.get("wav_path", "")) if res.get("wav_path") else None
    if track_src and track_src.is_file():
        shutil.copy2(track_src, exported_track)

    if normalize_lufs and grouped:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from ruvoice.lufs_normalize import normalize_folder

        extra = [exported_track] if exported_track.is_file() else []
        normalize_folder(audio_dir, target_lufs=-16.0, extra_files=extra)

    srt_lines = [
        f"{i}\n{_fmt_srt_time(g['start_ms'])} --> {_fmt_srt_time(g['end_ms'])}\n{g['text']}\n"
        for i, g in enumerate(grouped, start=1)
    ]
    (out_dir / "subtitles.srt").write_text("\n".join(srt_lines), encoding="utf-8")

    rpy_lines = []
    for g in grouped:
        esc = g["text"].replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
        rpy_lines.append(f'voice "audio/{g["filename"]}"\n"{esc}"\n')
    (out_dir / "script.rpy").write_text("\n".join(rpy_lines), encoding="utf-8")

    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(["id", "speaker", "text", "file", "duration_ms", "start_ms", "end_ms"])
    for g in grouped:
        writer.writerow([
            g["id"], g["speaker"], g["text"], f"audio/{g['filename']}",
            g["duration_ms"], g["start_ms"], g["end_ms"],
        ])
    (out_dir / "manifest.csv").write_text(csv_buf.getvalue(), encoding="utf-8")

    manifest_obj = {
        "job_id": jid,
        "normalized_lufs": -16.0 if normalize_lufs else None,
        "utterances": [{**g, "file": f"audio/{g['filename']}"} for g in grouped],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest_obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "job_id": jid,
        "output_dir": str(out_dir),
        "utterances_count": len(grouped),
        "normalized_lufs": -16.0 if normalize_lufs else None,
        "track_copied": exported_track.is_file(),
    }


def read_resource(data_dir: Path, uri: str) -> str:
    if uri == "ruvoice://dictionary":
        return json.dumps(_http_json(data_dir, "GET", "/v1/dictionary"), ensure_ascii=False, indent=2)
    if uri == "ruvoice://latest-job":
        latest_file = data_dir / "jobs" / "latest.txt"
        if not latest_file.is_file():
            return json.dumps({"job": None}, ensure_ascii=False)
        jid = latest_file.read_text(encoding="utf-8").strip()
        meta_file = data_dir / "jobs" / jid / "meta.json"
        if not meta_file.is_file():
            return json.dumps({"job_id": jid, "meta": None}, ensure_ascii=False)
        return meta_file.read_text(encoding="utf-8")
    raise McpToolError(f"Неизвестный ресурс: {uri}")


def handle_rpc(data_dir: Path, msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None

    def ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        return ok({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}, "resources": {}},
            "serverInfo": SERVER_INFO,
        })
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": TOOLS})
    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") or {}
        try:
            data = call_tool(data_dir, name, args)
            return ok({"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}]})
        except (DaemonNotRunningError, McpToolError) as exc:
            return ok({"content": [{"type": "text", "text": str(exc)}], "isError": True})
        except Exception as exc:
            return ok({"content": [{"type": "text", "text": f"Внутренняя ошибка: {exc}"}], "isError": True})
    if method == "resources/list":
        return ok({"resources": RESOURCES})
    if method == "resources/read":
        uri = str(params.get("uri") or "")
        try:
            text = read_resource(data_dir, uri)
            return ok({"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]})
        except (DaemonNotRunningError, McpToolError) as exc:
            return err(-32000, str(exc))

    if req_id is None:
        return None
    return err(-32601, f"Method not found: {method}")


def main() -> None:
    data_dir = default_data_dir()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_rpc(data_dir, msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
