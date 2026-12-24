use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Manager, RunEvent, State};
use tauri_plugin_dialog::{DialogExt, FilePath};

const MAX_TEXT_FILE_BYTES: u64 = 10 * 1024 * 1024; // 10 MiB
const MAX_SAMPLE_AUDIO_BYTES: u64 = 25 * 1024 * 1024; // 25 MiB
const MAX_LOG_FILE_BYTES: u64 = 5 * 1024 * 1024; // 5 MiB
const ALLOWED_AUDIO_EXTS: &[&str] = &["wav", "mp3", "aac"];

// CP1251 0x80..0xFF -> Unicode mapping table (zero extra crate dependencies).
const CP1251_HIGH: [char; 128] = [
    '\u{0402}', '\u{0403}', '\u{201A}', '\u{0453}', '\u{201E}', '\u{2026}', '\u{2020}', '\u{2021}',
    '\u{20AC}', '\u{2030}', '\u{0409}', '\u{2039}', '\u{040A}', '\u{040C}', '\u{040B}', '\u{040F}',
    '\u{0452}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}', '\u{2022}', '\u{2013}', '\u{2014}',
    '\u{FFFD}', '\u{2122}', '\u{0459}', '\u{203A}', '\u{045A}', '\u{045C}', '\u{045B}', '\u{045F}',
    '\u{00A0}', '\u{040E}', '\u{045E}', '\u{0408}', '\u{00A4}', '\u{0490}', '\u{00A6}', '\u{00A7}',
    '\u{0401}', '\u{00A9}', '\u{0404}', '\u{00AB}', '\u{00AC}', '\u{00AD}', '\u{00AE}', '\u{0407}',
    '\u{00B0}', '\u{00B1}', '\u{0406}', '\u{0456}', '\u{0491}', '\u{00B5}', '\u{00B6}', '\u{00B7}',
    '\u{0451}', '\u{2116}', '\u{0454}', '\u{00BB}', '\u{0458}', '\u{0405}', '\u{0455}', '\u{0457}',
    '\u{0410}', '\u{0411}', '\u{0412}', '\u{0413}', '\u{0414}', '\u{0415}', '\u{0416}', '\u{0417}',
    '\u{0418}', '\u{0419}', '\u{041A}', '\u{041B}', '\u{041C}', '\u{041D}', '\u{041E}', '\u{041F}',
    '\u{0420}', '\u{0421}', '\u{0422}', '\u{0423}', '\u{0424}', '\u{0425}', '\u{0426}', '\u{0427}',
    '\u{0428}', '\u{0429}', '\u{042A}', '\u{042B}', '\u{042C}', '\u{042D}', '\u{042E}', '\u{042F}',
    '\u{0430}', '\u{0431}', '\u{0432}', '\u{0433}', '\u{0434}', '\u{0435}', '\u{0436}', '\u{0437}',
    '\u{0438}', '\u{0439}', '\u{043A}', '\u{043B}', '\u{043C}', '\u{043D}', '\u{043E}', '\u{043F}',
    '\u{0440}', '\u{0441}', '\u{0442}', '\u{0443}', '\u{0444}', '\u{0445}', '\u{0446}', '\u{0447}',
    '\u{0448}', '\u{0449}', '\u{044A}', '\u{044B}', '\u{044C}', '\u{044D}', '\u{044E}', '\u{044F}',
];

struct DaemonProcess {
    port: u16,
    token: String,
    child: Child,
}

struct DaemonState {
    proc: Mutex<Option<DaemonProcess>>,
    status: Mutex<Option<String>>,
    error: Mutex<Option<String>>,
    allowed_voice_root: Mutex<Option<PathBuf>>,
    data_dir: PathBuf,
    log_path: PathBuf,
    http_client: reqwest::Client,
    stopping: AtomicBool,
    restart_gen: AtomicU64,
}

struct RuntimePaths {
    runtime_dir: PathBuf,
    venv_dir: PathBuf,
    requirements: PathBuf,
    requirements_lock: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressEvent {
    #[serde(default)]
    pub stage: Option<String>,
    pub segment_index: u32,
    pub total_segments: u32,
    pub speaker_tag: String,
    pub beat_index: u32,
    pub total_beats: u32,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub downloaded_bytes: Option<u64>,
    #[serde(default)]
    pub total_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedUiState {
    voice_folder: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedJob {
    job_id: String,
    engine: String,
    status: String,
    created_at: u64,
    updated_at: u64,
    #[serde(default)]
    progress: Option<Value>,
    #[serde(default)]
    result: Option<Value>,
    #[serde(default)]
    error: Option<String>,
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn decode_text_bytes(bytes: &[u8]) -> String {
    let stripped = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    if let Ok(s) = std::str::from_utf8(stripped) {
        return s.to_string();
    }
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        if b < 0x80 {
            out.push(b as char);
        } else {
            out.push(CP1251_HIGH[(b - 0x80) as usize]);
        }
    }
    out
}

fn generate_random_token() -> String {
    let mut buf = [0u8; 32];
    if let Ok(mut f) = File::open("/dev/urandom") {
        if f.read_exact(&mut buf).is_ok() {
            return buf.iter().map(|b| format!("{:02x}", b)).collect();
        }
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{:032x}{:08x}", nanos, std::process::id())
}

fn validate_job_id(job_id: &str) -> Result<(), String> {
    if job_id.is_empty()
        || job_id.len() > 64
        || !job_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err("Некорректный идентификатор задачи".to_string());
    }
    Ok(())
}

fn resolve_audio_sample_path(path: &str, allowed_root: Option<&Path>) -> Result<PathBuf, String> {
    let root = allowed_root
        .ok_or_else(|| "Папка голосов не выбрана: доступ к аудиофайлу запрещён".to_string())?;
    let canon_root = fs::canonicalize(root)
        .map_err(|_| "Разрешённая папка голосов недоступна".to_string())?;
    let canon_file = fs::canonicalize(path)
        .map_err(|e| format!("Не удалось открыть аудиофайл: {}", e))?;

    if !canon_file.starts_with(&canon_root) {
        return Err("Доступ запрещён: файл находится вне выбранной папки голосов".to_string());
    }

    let ext = canon_file
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !ALLOWED_AUDIO_EXTS.contains(&ext.as_str()) {
        return Err(format!("Недопустимое расширение аудиофайла: .{}", ext));
    }

    let meta = fs::metadata(&canon_file)
        .map_err(|e| format!("Не удалось прочитать метаданные файла: {}", e))?;
    if !meta.is_file() {
        return Err("Указанный путь не является файлом".to_string());
    }
    if meta.len() > MAX_SAMPLE_AUDIO_BYTES {
        return Err(format!(
            "Аудиосэмпл превышает лимит {} МБ",
            MAX_SAMPLE_AUDIO_BYTES / (1024 * 1024)
        ));
    }

    Ok(canon_file)
}

fn resolve_runtime_paths(app: &AppHandle, data_dir: &Path) -> Result<RuntimePaths, String> {
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.to_path_buf());
        }
    }

    for start in candidates {
        let mut cur: Option<&Path> = Some(start.as_path());
        while let Some(dir) = cur {
            if dir.join("scripts").join("voice_daemon.py").exists() {
                return Ok(RuntimePaths {
                    venv_dir: dir.join(".venv-mlx"),
                    requirements: dir.join("requirements.txt"),
                    requirements_lock: dir.join("requirements.lock"),
                    runtime_dir: dir.to_path_buf(),
                });
            }
            cur = dir.parent();
        }
    }

    if let Ok(res_dir) = app.path().resource_dir() {
        for base in [res_dir.clone(), res_dir.join("_up_").join("_up_")] {
            if base.join("scripts").join("voice_daemon.py").exists() {
                let _ = fs::create_dir_all(data_dir);
                return Ok(RuntimePaths {
                    venv_dir: data_dir.join(".venv-mlx"),
                    requirements: base.join("requirements.txt"),
                    requirements_lock: base.join("requirements.lock"),
                    runtime_dir: base,
                });
            }
        }
    }

    Err("Не удалось найти scripts/voice_daemon.py ни в репозитории, ни в ресурсах приложения".to_string())
}

fn find_system_python310() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = vec![
        "/opt/homebrew/bin/python3.12".into(),
        "/opt/homebrew/bin/python3.11".into(),
        "/opt/homebrew/bin/python3.13".into(),
        "/opt/homebrew/bin/python3".into(),
        "/opt/homebrew/opt/python@3.12/bin/python3.12".into(),
        "/opt/homebrew/opt/python@3.11/bin/python3.11".into(),
        "/opt/homebrew/opt/python@3.13/bin/python3.13".into(),
        "/usr/local/bin/python3.12".into(),
        "/usr/local/bin/python3.11".into(),
        "/usr/local/bin/python3.13".into(),
        "/usr/local/bin/python3".into(),
        "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12".into(),
        "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11".into(),
        "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13".into(),
    ];

    if let Ok(home) = std::env::var("HOME") {
        let uv_root = PathBuf::from(home).join(".local/share/uv/python");
        if let Ok(entries) = fs::read_dir(&uv_root) {
            for entry in entries.flatten() {
                let p = entry.path().join("bin/python3");
                if p.exists() {
                    candidates.push(p);
                }
            }
        }
    }

    candidates.extend([
        "python3.12".into(),
        "python3.11".into(),
        "python3.13".into(),
        "python3".into(),
        "/usr/bin/python3".into(),
    ]);

    for cand in candidates {
        let ok = Command::new(&cand)
            .args([
                "-c",
                "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok {
            return Some(cand);
        }
    }
    None
}

fn append_log_line(log_path: &Path, line: &str) {
    if let Some(parent) = log_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(f, "{}", line);
    }
}

fn rotate_log_if_needed(log_path: &Path) {
    if let Ok(meta) = fs::metadata(log_path) {
        if meta.len() > MAX_LOG_FILE_BYTES {
            let rotated = log_path.with_extension("log.1");
            let _ = fs::rename(log_path, rotated);
        }
    }
}

fn read_log_tail(log_path: &Path, max_lines: usize) -> String {
    let Ok(raw) = fs::read_to_string(log_path) else {
        return String::new();
    };
    let lines: Vec<&str> = raw.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

fn set_startup_status(app: &AppHandle, msg: impl Into<String>) {
    let state = app.state::<DaemonState>();
    if let Ok(mut guard) = state.status.lock() {
        *guard = Some(msg.into());
    };
}

fn ensure_venv_python(app: &AppHandle, paths: &RuntimePaths, log_path: &Path) -> Result<PathBuf, String> {
    let venv_python = paths.venv_dir.join("bin").join("python");
    let ready_marker = paths.venv_dir.join(".ready");

    if venv_python.exists() {
        if ready_marker.exists() {
            return Ok(venv_python);
        }
        // Check if an existing dev venv (created by install.sh) already has core imports.
        let imports_ok = Command::new(&venv_python)
            .args(["-c", "import mlx, soundfile, numpy, silero_stress"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if imports_ok {
            let _ = fs::write(&ready_marker, "ok\n");
            return Ok(venv_python);
        }
        append_log_line(
            log_path,
            "[RuVoice] Обнаружено неполное Python-окружение без .ready; пересоздаём…",
        );
        let _ = fs::remove_dir_all(&paths.venv_dir);
    }

    let sys_py = find_system_python310().ok_or_else(|| {
        "Не найден Python 3.10+. Установите Homebrew Python: brew install python@3.12 и нажмите «Повторить»."
            .to_string()
    })?;

    set_startup_status(app, "Первая настройка: создаём Python-окружение…");
    append_log_line(
        log_path,
        &format!("[RuVoice] Creating venv with {:?}", sys_py),
    );
    if let Some(parent) = paths.venv_dir.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let venv_status = Command::new(&sys_py)
        .arg("-m")
        .arg("venv")
        .arg(&paths.venv_dir)
        .status()
        .map_err(|e| format!("Не удалось создать venv ({:?}): {}", sys_py, e))?;
    if !venv_status.success() {
        let _ = fs::remove_dir_all(&paths.venv_dir);
        return Err("Ошибка при создании виртуального окружения Python".to_string());
    }

    set_startup_status(app, "Первая настройка: устанавливаем MLX и зависимости (1–3 мин)…");
    let pip_bin = paths.venv_dir.join("bin").join("pip");

    let mut pip_cmd = Command::new(&pip_bin);
    pip_cmd.arg("install");
    if paths.requirements_lock.exists() {
        append_log_line(log_path, "[RuVoice] Installing pinned dependencies with --require-hashes from requirements.lock");
        pip_cmd
            .arg("--require-hashes")
            .arg("-r")
            .arg(&paths.requirements_lock);
    } else {
        append_log_line(log_path, "[RuVoice] Installing dependencies from requirements.txt");
        pip_cmd.arg("-r").arg(&paths.requirements);
    }

    let pip_out_log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .ok();
    if let Some(f) = pip_out_log {
        if let Ok(f_err) = f.try_clone() {
            pip_cmd.stdout(Stdio::from(f)).stderr(Stdio::from(f_err));
        }
    }

    let pip_status = pip_cmd
        .status()
        .map_err(|e| format!("Не удалось запустить pip install: {}", e))?;
    if !pip_status.success() {
        let _ = fs::remove_dir_all(&paths.venv_dir);
        let tail = read_log_tail(log_path, 12);
        return Err(format!(
            "Не удалось установить Python/MLX зависимости. Последние строки лога:\n{}",
            tail
        ));
    }

    set_startup_status(app, "Первая настройка: проверяем зависимости…");
    let verify_ok = Command::new(&venv_python)
        .args(["-c", "import mlx, mlx_audio, mlx_whisper, silero_stress, soundfile, numpy"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !verify_ok {
        let _ = fs::remove_dir_all(&paths.venv_dir);
        return Err("Проверка установленных MLX-пакетов завершилась с ошибкой. Проверьте лог.".to_string());
    }

    let _ = fs::write(&ready_marker, "ok\n");
    Ok(venv_python)
}

fn spawn_python_daemon(app: &AppHandle, data_dir: &Path, log_path: &Path) -> Result<DaemonProcess, String> {
    rotate_log_if_needed(log_path);
    let paths = resolve_runtime_paths(app, data_dir)?;
    let python_bin = ensure_venv_python(app, &paths, log_path)?;

    set_startup_status(app, "Запуск локального MLX-демона…");
    let token = generate_random_token();
    let daemon_script = paths.runtime_dir.join("scripts").join("voice_daemon.py");

    let stderr_target = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());

    let mut child = Command::new(&python_bin)
        .arg(&daemon_script)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg("0")
        .arg("--data-dir")
        .arg(data_dir)
        .env("RUVOICE_DAEMON_TOKEN", &token)
        .env("RUVOICE_DATA_DIR", data_dir)
        .current_dir(&paths.runtime_dir)
        .stdout(Stdio::piped())
        .stderr(stderr_target)
        .spawn()
        .map_err(|e| format!("Не удалось запустить Python-демон ({:?}): {}", python_bin, e))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Не удалось перехватить stdout Python-демона".to_string())?;

    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let mut port: Option<u16> = None;

    for _ in 0..80 {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("Ошибка чтения stdout демона: {}", e))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        append_log_line(log_path, trimmed);
        if let Some(rest) = trimmed.strip_prefix("RUVOICE_DAEMON_PORT=") {
            if let Ok(p) = rest.parse::<u16>() {
                port = Some(p);
                break;
            }
        }
    }

    let bound_port = match port {
        Some(p) => p,
        None => {
            let _ = child.kill();
            let _ = child.wait();
            let tail = read_log_tail(log_path, 15);
            return Err(if tail.is_empty() {
                "Python-демон не сообщил RUVOICE_DAEMON_PORT".to_string()
            } else {
                format!("Python-демон завершился при запуске:\n{}", tail)
            });
        }
    };

    let bg_log_path = log_path.to_path_buf();
    std::thread::spawn(move || {
        let mut sink = String::new();
        while let Ok(n) = reader.read_line(&mut sink) {
            if n == 0 {
                break;
            }
            append_log_line(&bg_log_path, sink.trim_end());
            sink.clear();
        }
    });

    Ok(DaemonProcess {
        port: bound_port,
        token,
        child,
    })
}

fn start_daemon_supervisor(app: AppHandle) {
    std::thread::spawn(move || {
        let mut consecutive_failures: u32 = 0;

        loop {
            let state = app.state::<DaemonState>();
            if state.stopping.load(Ordering::Relaxed) {
                break;
            }
            let my_gen = state.restart_gen.load(Ordering::Relaxed);
            let data_dir = state.data_dir.clone();
            let log_path = state.log_path.clone();

            match spawn_python_daemon(&app, &data_dir, &log_path) {
                Ok(proc) => {
                    let started_at = std::time::Instant::now();
                    {
                        if let Ok(mut guard) = state.proc.lock() {
                            // A manual restart may have raced with a slow spawn: never leave
                            // the previous daemon running as an orphan on another port.
                            if let Some(mut old) = guard.take() {
                                let _ = old.child.kill();
                                let _ = old.child.wait();
                            }
                            *guard = Some(proc);
                        }
                        if let Ok(mut st) = state.status.lock() {
                            *st = None;
                        }
                        if let Ok(mut err) = state.error.lock() {
                            *err = None;
                        }
                    }

                    // Watch child process until it exits or restart is requested.
                    loop {
                        std::thread::sleep(Duration::from_millis(800));
                        if state.stopping.load(Ordering::Relaxed) {
                            return;
                        }
                        if state.restart_gen.load(Ordering::Relaxed) != my_gen {
                            break;
                        }
                        let exited = {
                            if let Ok(mut guard) = state.proc.lock() {
                                if let Some(ref mut p) = *guard {
                                    match p.child.try_wait() {
                                        Ok(Some(status)) => {
                                            *guard = None;
                                            Some(format!("{}", status))
                                        }
                                        Ok(None) => None,
                                        Err(e) => {
                                            *guard = None;
                                            Some(format!("wait error: {}", e))
                                        }
                                    }
                                } else {
                                    Some("cleared".to_string())
                                }
                            } else {
                                None
                            }
                        };

                        if let Some(reason) = exited {
                            if state.stopping.load(Ordering::Relaxed)
                                || state.restart_gen.load(Ordering::Relaxed) != my_gen
                            {
                                break;
                            }
                            if started_at.elapsed() > Duration::from_secs(30) {
                                consecutive_failures = 0;
                            } else {
                                consecutive_failures += 1;
                            }
                            append_log_line(
                                &log_path,
                                &format!("[Supervisor] Daemon exited unexpectedly: {}", reason),
                            );
                            if consecutive_failures >= 5 {
                                if let Ok(mut err) = state.error.lock() {
                                    *err = Some(format!(
                                        "MLX-демон упал несколько раз подряд ({}). Откройте лог или нажмите «Перезапустить».",
                                        reason
                                    ));
                                }
                                // Wait until manual restart or shutdown.
                                while !state.stopping.load(Ordering::Relaxed)
                                    && state.restart_gen.load(Ordering::Relaxed) == my_gen
                                {
                                    std::thread::sleep(Duration::from_millis(500));
                                }
                                consecutive_failures = 0;
                                break;
                            }

                            let backoff = Duration::from_secs(1u64 << consecutive_failures.min(3));
                            if let Ok(mut err) = state.error.lock() {
                                *err = Some(format!(
                                    "MLX-демон завершился ({}). Перезапуск через {} с…",
                                    reason,
                                    backoff.as_secs()
                                ));
                            }
                            std::thread::sleep(backoff);
                            break;
                        }
                    }
                }
                Err(e) => {
                    eprintln!("RuVoice daemon startup error: {}", e);
                    append_log_line(&log_path, &format!("[Supervisor] Startup error: {}", e));
                    if let Ok(mut err) = state.error.lock() {
                        *err = Some(e);
                    }
                    if let Ok(mut st) = state.status.lock() {
                        *st = None;
                    }
                    // Wait until user triggers restart_daemon or app closes.
                    while !state.stopping.load(Ordering::Relaxed)
                        && state.restart_gen.load(Ordering::Relaxed) == my_gen
                    {
                        std::thread::sleep(Duration::from_millis(500));
                    }
                    consecutive_failures = 0;
                }
            }
        }
    });
}

fn daemon_endpoint(state: &State<DaemonState>) -> Result<(String, String), String> {
    let guard = state
        .proc
        .lock()
        .map_err(|_| "Внутренняя ошибка блокировки DaemonState".to_string())?;
    match &*guard {
        Some(proc) => Ok((format!("http://127.0.0.1:{}", proc.port), proc.token.clone())),
        None => {
            if let Ok(err_guard) = state.error.lock() {
                if let Some(err) = &*err_guard {
                    return Err(err.clone());
                }
            }
            if let Ok(st_guard) = state.status.lock() {
                if let Some(st) = &*st_guard {
                    return Err(st.clone());
                }
            }
            Err("Python-демон не запущен".to_string())
        }
    }
}

fn daemon_endpoint_arc(state: &DaemonState) -> Result<(String, String), String> {
    let guard = state
        .proc
        .lock()
        .map_err(|_| "Внутренняя ошибка блокировки DaemonState".to_string())?;
    match &*guard {
        Some(proc) => Ok((format!("http://127.0.0.1:{}", proc.port), proc.token.clone())),
        None => Err("Python-демон не запущен".to_string()),
    }
}

fn jobs_dir_for(data_dir: &Path) -> PathBuf {
    data_dir.join("jobs")
}

fn save_persisted_job(data_dir: &Path, job: &PersistedJob) {
    let dir = jobs_dir_for(data_dir).join(&job.job_id);
    let _ = fs::create_dir_all(&dir);
    let meta_path = dir.join("meta.json");
    if let Ok(raw) = serde_json::to_string_pretty(job) {
        let tmp = dir.join("meta.json.tmp");
        if fs::write(&tmp, raw).is_ok() {
            let _ = fs::rename(tmp, meta_path);
        }
    }
    let latest_path = jobs_dir_for(data_dir).join("latest.txt");
    let _ = fs::write(latest_path, &job.job_id);
}

fn load_persisted_job(data_dir: &Path, job_id: &str) -> Option<PersistedJob> {
    validate_job_id(job_id).ok()?;
    let meta_path = jobs_dir_for(data_dir).join(job_id).join("meta.json");
    let raw = fs::read_to_string(meta_path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn read_job_checkpoint(data_dir: &Path, job_id: &str) -> Option<(u64, u64)> {
    let dir = jobs_dir_for(data_dir).join(job_id);
    let raw = fs::read_to_string(dir.join("checkpoint.json")).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let completed = val["completed_segments"].as_u64()?;
    let total = val["total_segments"].as_u64()?;
    Some((completed, total))
}

fn can_resume_job(data_dir: &Path, job_id: &str) -> bool {
    let dir = jobs_dir_for(data_dir).join(job_id);
    dir.join("plan.json").is_file() && !dir.join("track.wav").is_file()
}

fn mark_job_interrupted_or_failed(data_dir: &Path, job_id: &str, msg: &str) -> Value {
    let resumable = can_resume_job(data_dir, job_id);
    let checkpoint = read_job_checkpoint(data_dir, job_id);
    if let Some(mut j) = load_persisted_job(data_dir, job_id) {
        if j.status == "running" || j.status == "queued" {
            j.status = if resumable { "interrupted" } else { "failed" }.to_string();
            j.error = Some(msg.to_string());
            if let Some((completed, total)) = checkpoint {
                j.progress = Some(json!({
                    "completed_segments": completed,
                    "total_segments": total,
                }));
            }
            j.updated_at = now_unix_secs();
            save_persisted_job(data_dir, &j);
        }
    }
    if resumable {
        let (completed, total) = checkpoint.unwrap_or((0, 0));
        json!({
            "job_id": job_id,
            "message": msg,
            "interrupted": true,
            "completed_segments": completed,
            "total_segments": total,
        })
    } else {
        json!({ "job_id": job_id, "message": msg, "interrupted": false })
    }
}

fn ui_state_path(data_dir: &Path) -> PathBuf {
    data_dir.join("ui_state.json")
}

fn load_ui_state(data_dir: &Path) -> PersistedUiState {
    if let Ok(raw) = fs::read_to_string(ui_state_path(data_dir)) {
        if let Ok(parsed) = serde_json::from_str::<PersistedUiState>(&raw) {
            return parsed;
        }
    }
    PersistedUiState { voice_folder: None }
}

fn save_ui_state(data_dir: &Path, ui: &PersistedUiState) {
    let _ = fs::create_dir_all(data_dir);
    if let Ok(raw) = serde_json::to_string_pretty(ui) {
        let _ = fs::write(ui_state_path(data_dir), raw);
    }
}

async fn scan_folder_internal(state: &DaemonState, folder: &str, persist: bool) -> Result<Value, String> {
    let (base, token) = daemon_endpoint_arc(state)?;
    let resp = state
        .http_client
        .post(format!("{}/v1/voices/scan", base))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(30))
        .json(&json!({ "folder": folder }))
        .send()
        .await
        .map_err(|e| format!("Ошибка сканирования голосов: {}", e))?;
    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Ошибка разбора ответа: {}", e))?;
    if !status.is_success() {
        return Err(val["error"].as_str().unwrap_or("Ошибка сканирования").to_string());
    }
    if let Some(resolved_folder) = val["folder"].as_str() {
        if let Ok(mut guard) = state.allowed_voice_root.lock() {
            *guard = Some(PathBuf::from(resolved_folder));
        }
        if persist {
            save_ui_state(
                &state.data_dir,
                &PersistedUiState {
                    voice_folder: Some(resolved_folder.to_string()),
                },
            );
        }
    }
    Ok(val)
}

#[tauri::command]
async fn daemon_health(state: State<'_, DaemonState>) -> Result<Value, String> {
    let (base, _token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .get(format!("{}/health", base))
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .map_err(|e| format!("Ошибка подключения к демону: {}", e))?;
    if !resp.status().is_success() {
        return Err(format!("Демон вернул статус {}", resp.status()));
    }
    resp.json::<Value>()
        .await
        .map_err(|e| format!("Некорректный JSON от демона: {}", e))
}

#[tauri::command]
async fn start_model_download(state: State<'_, DaemonState>, model: String) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let response = state.http_client.post(format!("{}/v1/models/download", base))
        .bearer_auth(token).json(&json!({"model": model})).send().await
        .map_err(|e| format!("Не удалось начать загрузку: {}", e))?;
    let status = response.status();
    let body: Value = response.json().await.map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(body["error"].as_str().unwrap_or("Не удалось начать загрузку").to_string());
    }
    Ok(body)
}

#[tauri::command]
async fn get_model_download(state: State<'_, DaemonState>) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let response = state.http_client.get(format!("{}/v1/models/download", base))
        .bearer_auth(token).send().await.map_err(|e| e.to_string())?;
    if !response.status().is_success() {
        return Err(format!("Ошибка получения состояния загрузки: {}", response.status()));
    }
    response.json().await.map_err(|e| e.to_string())
}

#[tauri::command]
async fn cancel_model_download(state: State<'_, DaemonState>) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let response = state.http_client.delete(format!("{}/v1/models/download", base))
        .bearer_auth(token).send().await.map_err(|e| e.to_string())?;
    if !response.status().is_success() {
        return Err(format!("Ошибка отмены загрузки: {}", response.status()));
    }
    response.json().await.map_err(|e| e.to_string())
}

#[tauri::command]
async fn delete_model_cache(state: State<'_, DaemonState>, model: String) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let response = state
        .http_client
        .post(format!("{}/v1/models/delete", base))
        .bearer_auth(token)
        .json(&json!({ "model": model }))
        .send()
        .await
        .map_err(|e| format!("Не удалось удалить модель: {}", e))?;
    let status = response.status();
    let body: Value = response.json().await.map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(body["error"].as_str().unwrap_or("Не удалось удалить модель").to_string());
    }
    Ok(body)
}

#[tauri::command]
async fn denoise_voice_sample(
    state: State<'_, DaemonState>,
    sample_path: String,
) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .post(format!("{}/v1/voices/denoise", base))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(120))
        .json(&json!({ "sample_path": sample_path }))
        .send()
        .await
        .map_err(|e| format!("Ошибка шумоподавления: {}", e))?;
    let status = resp.status();
    let body: Value = resp
        .json()
        .await
        .map_err(|e| format!("Некорректный ответ шумодава: {}", e))?;
    if !status.is_success() {
        let msg = body["error"].as_str().unwrap_or("Ошибка шумоподавления");
        return Err(msg.to_string());
    }
    Ok(body)
}

#[tauri::command]
fn daemon_status(state: State<'_, DaemonState>) -> Value {
    let ready = state.proc.lock().map(|g| g.is_some()).unwrap_or(false);
    let status = state.status.lock().ok().and_then(|g| g.clone());
    let error = state.error.lock().ok().and_then(|g| g.clone());
    json!({
        "ready": ready,
        "status": status,
        "error": error,
        "log_path": state.log_path.to_string_lossy(),
    })
}

#[tauri::command]
fn restart_daemon(state: State<'_, DaemonState>) -> Result<(), String> {
    if let Ok(mut guard) = state.proc.lock() {
        if let Some(mut p) = guard.take() {
            let _ = p.child.kill();
            let _ = p.child.wait();
        }
    }
    if let Ok(mut err) = state.error.lock() {
        *err = None;
    }
    if let Ok(mut st) = state.status.lock() {
        *st = Some("Перезапуск MLX-демона…".to_string());
    }
    state.restart_gen.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

#[tauri::command]
fn open_log(state: State<'_, DaemonState>) -> Result<String, String> {
    if !state.log_path.exists() {
        append_log_line(&state.log_path, "[RuVoice] Лог создан.");
    }
    let status = Command::new("/usr/bin/open")
        .arg(&state.log_path)
        .status()
        .map_err(|e| format!("Не удалось открыть лог: {}", e))?;
    if !status.success() {
        return Err("Системная команда open не смогла открыть файл лога".to_string());
    }
    Ok(state.log_path.to_string_lossy().to_string())
}

#[tauri::command]
async fn pick_voice_folder(
    app: AppHandle,
    state: State<'_, DaemonState>,
) -> Result<Option<Value>, String> {
    let picked = tauri::async_runtime::spawn_blocking(move || {
        app.dialog()
            .file()
            .set_title("Выберите папку с голосами")
            .blocking_pick_folder()
    })
    .await
    .map_err(|e| format!("Ошибка диалога: {}", e))?;

    let Some(FilePath::Path(folder_path)) = picked else {
        return Ok(None);
    };
    let res = scan_folder_internal(&state, &folder_path.to_string_lossy(), true).await?;
    Ok(Some(res))
}

#[tauri::command]
async fn scan_saved_voices(state: State<'_, DaemonState>) -> Result<Option<Value>, String> {
    let saved = load_ui_state(&state.data_dir);
    let Some(folder) = saved.voice_folder else {
        return Ok(None);
    };
    if !Path::new(&folder).exists() {
        return Ok(None);
    }
    let res = scan_folder_internal(&state, &folder, false).await?;
    Ok(Some(res))
}

#[tauri::command]
async fn scan_demo_voices(app: AppHandle, state: State<'_, DaemonState>) -> Result<Value, String> {
    let runtime = resolve_runtime_paths(&app, &state.data_dir)?;
    let folder = runtime.runtime_dir.join("scripts").join("demo_voices");
    scan_folder_internal(&state, &folder.to_string_lossy(), false).await
}

#[tauri::command]
async fn preprocess_text(
    state: State<'_, DaemonState>,
    text: String,
    engine: String,
) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .post(format!("{}/v1/preprocess", base))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(30))
        .json(&json!({ "text": text, "engine": engine }))
        .send()
        .await
        .map_err(|e| format!("Ошибка препроцессинга: {}", e))?;
    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Ошибка разбора ответа: {}", e))?;
    if !status.is_success() {
        return Err(val["error"].as_str().unwrap_or("Ошибка препроцессинга").to_string());
    }
    Ok(val)
}

#[tauri::command]
async fn get_dictionary(state: State<'_, DaemonState>) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .get(format!("{}/v1/dictionary", base))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| format!("Ошибка загрузки словаря: {}", e))?;
    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Ошибка разбора словаря: {}", e))?;
    if !status.is_success() {
        return Err(val["error"].as_str().unwrap_or("Ошибка загрузки словаря").to_string());
    }
    Ok(val)
}

#[tauri::command]
async fn save_dictionary(state: State<'_, DaemonState>, entries: Vec<Value>) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .put(format!("{}/v1/dictionary", base))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(10))
        .json(&json!({ "entries": entries }))
        .send()
        .await
        .map_err(|e| format!("Ошибка сохранения словаря: {}", e))?;
    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Ошибка разбора ответа: {}", e))?;
    if !status.is_success() {
        return Err(val["error"].as_str().unwrap_or("Ошибка сохранения словаря").to_string());
    }
    Ok(val)
}

#[tauri::command]
async fn preview_utterance(
    state: State<'_, DaemonState>,
    text: String,
    engine: String,
    qwen_model: Option<String>,
    sample_path: String,
    ref_text: Option<String>,
    draft: Option<bool>,
) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .post(format!("{}/v1/preview", base))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(120))
        .json(&json!({
            "text": text,
            "engine": engine,
            "qwen_model": qwen_model,
            "sample_path": sample_path,
            "ref_text": ref_text.unwrap_or_default(),
            "draft": draft.unwrap_or(true),
        }))
        .send()
        .await
        .map_err(|e| format!("Ошибка предпрослушивания: {}", e))?;
    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Ошибка разбора ответа: {}", e))?;
    if !status.is_success() {
        return Err(val["error"].as_str().unwrap_or("Ошибка предпрослушивания").to_string());
    }
    Ok(val)
}

#[tauri::command]
async fn generate_voice_design(
    state: State<'_, DaemonState>,
    text: String,
    instruct: String,
    model_key: Option<String>,
    speaker: Option<String>,
    language: Option<String>,
    temperature: Option<f64>,
    max_tokens: Option<u32>,
    top_k: Option<u32>,
    top_p: Option<f64>,
    repetition_penalty: Option<f64>,
    verbose: Option<bool>,
    stream: Option<bool>,
    streaming_interval: Option<f64>,
) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .post(format!("{}/v1/voice-design", base))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(180))
        .json(&json!({
            "text": text,
            "instruct": instruct,
            "model_key": model_key.unwrap_or_else(|| "voice_design".to_string()),
            "speaker": speaker.unwrap_or_default(),
            "language": language.unwrap_or_else(|| "auto".to_string()),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_k": top_k,
            "top_p": top_p,
            "repetition_penalty": repetition_penalty,
            "verbose": verbose.unwrap_or(false),
            "stream": stream.unwrap_or(false),
            "streaming_interval": streaming_interval.unwrap_or(2.0),
        }))
        .send()
        .await
        .map_err(|e| format!("Ошибка генерации голоса: {}", e))?;
    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Ошибка разбора ответа: {}", e))?;
    if !status.is_success() {
        return Err(val["error"].as_str().unwrap_or("Ошибка генерации голоса").to_string());
    }
    Ok(val)
}

#[tauri::command]
async fn save_generated_voice(
    app: AppHandle,
    state: State<'_, DaemonState>,
    wav_path: String,
    text: String,
    default_dir: Option<String>,
    default_name: Option<String>,
) -> Result<Value, String> {
    let preview_root = state
        .data_dir
        .join("preview")
        .canonicalize()
        .map_err(|e| format!("Не найден каталог предпросмотра: {}", e))?;
    let src_wav = PathBuf::from(&wav_path)
        .canonicalize()
        .map_err(|_| "Сгенерированный WAV-файл не найден".to_string())?;
    if !src_wav.starts_with(&preview_root) || !src_wav.is_file() {
        return Err("Недопустимый путь к сгенерированному файлу".to_string());
    }

    let file_name = default_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| if s.to_lowercase().ends_with(".wav") { s.to_string() } else { format!("{}.wav", s) })
        .unwrap_or_else(|| "new_voice.wav".to_string());

    let dir_opt = default_dir
        .as_deref()
        .map(PathBuf::from)
        .filter(|p| p.is_dir());

    let dialog_app = app.clone();
    let picked = tauri::async_runtime::spawn_blocking(move || {
        let mut builder = dialog_app
            .dialog()
            .file()
            .set_title("Сохранить образец голоса")
            .set_file_name(&file_name)
            .add_filter("WAV", &["wav"]);
        if let Some(dir) = dir_opt {
            builder = builder.set_directory(dir);
        }
        builder.blocking_save_file()
    })
    .await
    .map_err(|e| format!("Ошибка диалога сохранения: {}", e))?;

    let Some(FilePath::Path(mut out_path)) = picked else {
        return Ok(json!({ "saved": false, "path": null }));
    };

    if out_path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("wav")) != Some(true) {
        out_path.set_extension("wav");
    }

    fs::copy(&src_wav, &out_path)
        .map_err(|e| format!("Не удалось сохранить WAV: {}", e))?;

    let txt_path = out_path.with_extension("txt");
    fs::write(&txt_path, text.trim())
        .map_err(|e| format!("Не удалось сохранить TXT-транскрипт: {}", e))?;

    Ok(json!({
        "saved": true,
        "path": out_path.to_string_lossy().to_string(),
    }))
}

#[tauri::command]
async fn clear_voice_cache(
    state: State<'_, DaemonState>,
    job_id: Option<String>,
    text: Option<String>,
    engine: Option<String>,
    sample_path: Option<String>,
) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .post(format!("{}/v1/cache/clear", base))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(10))
        .json(&json!({
            "job_id": job_id,
            "text": text,
            "engine": engine,
            "sample_path": sample_path,
        }))
        .send()
        .await
        .map_err(|e| format!("Ошибка очистки кэша: {}", e))?;
    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Ошибка разбора ответа: {}", e))?;
    if !status.is_success() {
        return Err(val["error"].as_str().unwrap_or("Ошибка очистки кэша").to_string());
    }
    Ok(val)
}

#[tauri::command]
async fn grant_clone_consent(
    voice_folder: String,
    state: State<'_, DaemonState>,
) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .post(format!("{}/v1/consent", base))
        .bearer_auth(&token)
        .json(&json!({ "voice_folder": voice_folder }))
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .map_err(|e| format!("Ошибка сохранения согласия: {}", e))?;
    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Некорректный ответ согласия: {}", e))?;
    if !status.is_success() {
        let msg = val["error"].as_str().unwrap_or("Ошибка сохранения согласия");
        return Err(msg.to_string());
    }
    Ok(val)
}

#[tauri::command]
async fn cancel_preview(state: State<'_, DaemonState>) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .post(format!("{}/v1/preview/cancel", base))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .map_err(|e| format!("Ошибка отмены превью: {}", e))?;
    resp.json::<Value>()
        .await
        .map_err(|e| format!("Ошибка разбора ответа: {}", e))
}

#[tauri::command]
async fn get_mcp_config(app: AppHandle, state: State<'_, DaemonState>) -> Result<Value, String> {
    let paths = resolve_runtime_paths(&app, &state.data_dir)?;
    let mcp_script = paths.runtime_dir.join("scripts").join("ruvoice_mcp.py");
    let python_bin = paths.venv_dir.join("bin").join("python");
    let daemon_running = daemon_endpoint(&state).is_ok();
    let python_str = python_bin.to_string_lossy().to_string();
    let script_str = mcp_script.to_string_lossy().to_string();
    let data_dir_str = state.data_dir.to_string_lossy().to_string();

    let json_config = json!({
        "mcpServers": {
            "ruvoice": {
                "command": python_str,
                "args": [script_str],
                "env": {
                    "RUVOICE_DATA_DIR": data_dir_str
                }
            }
        }
    });

    let codex_config = format!(
        "[mcp_servers.ruvoice]\ncommand = {:?}\nargs = [{:?}]\n\n[mcp_servers.ruvoice.env]\nRUVOICE_DATA_DIR = {:?}",
        python_str, script_str, data_dir_str
    );

    Ok(json!({
        "daemon_running": daemon_running,
        "python_path": python_str,
        "script_path": script_str,
        "data_dir": data_dir_str,
        "claude_cursor_json": serde_json::to_string_pretty(&json_config).unwrap_or_default(),
        "codex_toml": codex_config,
    }))
}

fn spawn_job_sse_listener(
    app: AppHandle,
    client: reqwest::Client,
    data_dir: PathBuf,
    base: String,
    token: String,
    job_id: String,
) {
    let sse_url = format!("{}/v1/jobs/{}/events", base, job_id);
    let jid_bg = job_id;

    tauri::async_runtime::spawn(async move {
        let stream_res = client
            .get(&sse_url)
            .bearer_auth(&token)
            .send()
            .await;

        let resp = match stream_res {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                let msg = format!("Ошибка подписки на прогресс задачи: {}", r.status());
                let payload = mark_job_interrupted_or_failed(&data_dir, &jid_bg, &msg);
                let _ = app.emit("job-error", payload);
                return;
            }
            Err(e) => {
                let msg = format!("Потеряна связь с демоном: {}", e);
                let payload = mark_job_interrupted_or_failed(&data_dir, &jid_bg, &msg);
                let _ = app.emit("job-error", payload);
                return;
            }
        };

        let mut stream = resp.bytes_stream();
        let mut buffer = String::new();
        let mut terminal_emitted = false;

        loop {
            let next_chunk = tokio::time::timeout(Duration::from_secs(120), stream.next()).await;
            let chunk_opt = match next_chunk {
                Ok(c) => c,
                Err(_) => {
                    let msg = "Таймаут ожидания прогресса от демона (120 с без отклика)".to_string();
                    let payload = mark_job_interrupted_or_failed(&data_dir, &jid_bg, &msg);
                    let _ = app.emit("job-error", payload);
                    return;
                }
            };

            let Some(chunk_res) = chunk_opt else {
                break;
            };
            let bytes = match chunk_res {
                Ok(b) => b,
                Err(e) => {
                    let msg = format!("Ошибка чтения SSE-потока: {}", e);
                    let payload = mark_job_interrupted_or_failed(&data_dir, &jid_bg, &msg);
                    let _ = app.emit("job-error", payload);
                    return;
                }
            };

            buffer.push_str(&String::from_utf8_lossy(&bytes));

            while let Some(pos) = buffer.find("\n\n") {
                let block = buffer[..pos].to_string();
                buffer.drain(..pos + 2);

                if block.trim().is_empty() || block.lines().all(|l| l.starts_with(':')) {
                    continue;
                }

                let mut event_name = String::new();
                let mut data_str = String::new();
                for line in block.lines() {
                    if let Some(ev) = line.strip_prefix("event: ") {
                        event_name = ev.trim().to_string();
                    } else if let Some(dt) = line.strip_prefix("data: ") {
                        data_str.push_str(dt.trim());
                    }
                }

                if event_name == "progress" {
                    if let Ok(payload) = serde_json::from_str::<ProgressEvent>(&data_str) {
                        let _ = app.emit("synthesis-progress", payload);
                    }
                } else if event_name == "done" {
                    terminal_emitted = true;
                    if let Ok(parsed) = serde_json::from_str::<Value>(&data_str) {
                        if let Some(mut j) = load_persisted_job(&data_dir, &jid_bg) {
                            j.status = "completed".to_string();
                            j.result = Some(parsed.clone());
                            j.error = None;
                            j.updated_at = now_unix_secs();
                            save_persisted_job(&data_dir, &j);
                        }
                        let _ = app.emit("job-done", json!({ "job_id": jid_bg, "result": parsed }));
                    }
                } else if event_name == "cancelled" {
                    terminal_emitted = true;
                    let parsed: Value = serde_json::from_str(&data_str).unwrap_or_default();
                    let msg = parsed["message"]
                        .as_str()
                        .unwrap_or("Генерация отменена")
                        .to_string();
                    if let Some(mut j) = load_persisted_job(&data_dir, &jid_bg) {
                        j.status = "cancelled".to_string();
                        j.error = Some(msg.clone());
                        j.updated_at = now_unix_secs();
                        save_persisted_job(&data_dir, &j);
                    }
                    let _ = app.emit("job-cancelled", json!({ "job_id": jid_bg, "message": msg }));
                } else if event_name == "error" {
                    terminal_emitted = true;
                    let parsed: Value = serde_json::from_str(&data_str).unwrap_or_default();
                    let msg = parsed["message"]
                        .as_str()
                        .unwrap_or("Ошибка синтеза в демоне")
                        .to_string();
                    let resumable = can_resume_job(&data_dir, &jid_bg);
                    let checkpoint = read_job_checkpoint(&data_dir, &jid_bg);
                    if let Some(mut j) = load_persisted_job(&data_dir, &jid_bg) {
                        j.status = if resumable { "interrupted" } else { "failed" }.to_string();
                        j.error = Some(msg.clone());
                        if let Some((completed, total)) = checkpoint {
                            j.progress = Some(json!({
                                "completed_segments": completed,
                                "total_segments": total,
                            }));
                        }
                        j.updated_at = now_unix_secs();
                        save_persisted_job(&data_dir, &j);
                    }
                    let (completed, total) = checkpoint.unwrap_or((0, 0));
                    let _ = app.emit("job-error", json!({
                        "job_id": jid_bg,
                        "message": msg,
                        "interrupted": resumable,
                        "completed_segments": completed,
                        "total_segments": total,
                    }));
                }
            }
        }

        if !terminal_emitted {
            let msg = "Поток задачи завершился неожиданно (демон перезапустился или отключился)".to_string();
            let payload = mark_job_interrupted_or_failed(&data_dir, &jid_bg, &msg);
            let _ = app.emit("job-error", payload);
        }
    });
}

#[tauri::command]
async fn start_job(
    app: AppHandle,
    state: State<'_, DaemonState>,
    engine: String,
    qwen_model: Option<String>,
    speaker_change_pause: f64,
    items: Vec<Value>,
    previous_job_id: Option<String>,
) -> Result<Value, String> {
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .post(format!("{}/v1/jobs", base))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(30))
        .json(&json!({
            "engine": engine,
            "qwen_model": qwen_model,
            "speaker_change_pause": speaker_change_pause,
            "items": items,
            "previous_job_id": previous_job_id
        }))
        .send()
        .await
        .map_err(|e| format!("Ошибка запуска задачи: {}", e))?;

    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Ошибка разбора ответа: {}", e))?;
    if !status.is_success() {
        return Err(val["error"].as_str().unwrap_or("Демон отклонил задачу").to_string());
    }

    let job_id = val["job_id"]
        .as_str()
        .ok_or_else(|| "Демон не вернул job_id".to_string())?
        .to_string();
    validate_job_id(&job_id)?;

    let created = PersistedJob {
        job_id: job_id.clone(),
        engine: engine.clone(),
        status: "running".to_string(),
        created_at: now_unix_secs(),
        updated_at: now_unix_secs(),
        progress: None,
        result: None,
        error: None,
    };
    save_persisted_job(&state.data_dir, &created);

    spawn_job_sse_listener(
        app,
        state.http_client.clone(),
        state.data_dir.clone(),
        base,
        token,
        job_id.clone(),
    );

    Ok(json!({ "job_id": job_id, "status": "running" }))
}

#[tauri::command]
async fn resume_job(
    app: AppHandle,
    state: State<'_, DaemonState>,
    job_id: String,
) -> Result<Value, String> {
    validate_job_id(&job_id)?;
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .post(format!("{}/v1/jobs/{}/resume", base, job_id))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| format!("Ошибка продолжения задачи: {}", e))?;

    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Ошибка разбора ответа: {}", e))?;
    if !status.is_success() {
        return Err(val["error"].as_str().unwrap_or("Демон отклонил продолжение задачи").to_string());
    }

    if let Some(mut existing) = load_persisted_job(&state.data_dir, &job_id) {
        existing.status = "running".to_string();
        existing.error = None;
        existing.updated_at = now_unix_secs();
        save_persisted_job(&state.data_dir, &existing);
    }

    spawn_job_sse_listener(
        app,
        state.http_client.clone(),
        state.data_dir.clone(),
        base,
        token,
        job_id.clone(),
    );

    Ok(json!({ "job_id": job_id, "status": "running" }))
}

#[tauri::command]
async fn cancel_job(state: State<'_, DaemonState>, job_id: String) -> Result<Value, String> {
    validate_job_id(&job_id)?;
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .delete(format!("{}/v1/jobs/{}", base, job_id))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| format!("Ошибка отмены задачи: {}", e))?;
    let status = resp.status();
    let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if !status.is_success() {
        return Err(val["error"].as_str().unwrap_or("Не удалось отменить задачу").to_string());
    }
    Ok(val)
}

#[tauri::command]
async fn get_job(state: State<'_, DaemonState>, job_id: String) -> Result<Value, String> {
    validate_job_id(&job_id)?;
    let persisted = load_persisted_job(&state.data_dir, &job_id)
        .ok_or_else(|| format!("Задача '{}' не найдена", job_id))?;
    serde_json::to_value(persisted).map_err(|e| e.to_string())
}

#[tauri::command]
async fn get_latest_job(state: State<'_, DaemonState>) -> Result<Option<Value>, String> {
    let latest_path = jobs_dir_for(&state.data_dir).join("latest.txt");
    let Ok(job_id) = fs::read_to_string(latest_path) else {
        return Ok(None);
    };
    let trimmed = job_id.trim();
    let Some(mut job) = load_persisted_job(&state.data_dir, trimmed) else {
        return Ok(None);
    };
    if job.status == "completed" {
        if let Some(ref res) = job.result {
            if let Some(wav_path) = res["wav_path"].as_str() {
                if !Path::new(wav_path).exists() {
                    return Ok(None);
                }
            }
        }
        return Ok(Some(serde_json::to_value(job).map_err(|e| e.to_string())?));
    }
    // If app restarted while a job was marked running, try syncing with daemon or mark interrupted.
    if job.status == "running" || job.status == "queued" {
        if let Ok((base, token)) = daemon_endpoint_arc(&state) {
            if let Ok(resp) = state
                .http_client
                .get(format!("{}/v1/jobs/{}", base, trimmed))
                .bearer_auth(&token)
                .timeout(Duration::from_secs(5))
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(live) = resp.json::<Value>().await {
                        return Ok(Some(live));
                    }
                }
            }
        }
        let resumable = can_resume_job(&state.data_dir, trimmed);
        job.status = if resumable { "interrupted" } else { "failed" }.to_string();
        job.error = Some("Задача была прервана при закрытии приложения".to_string());
        if let Some((completed, total)) = read_job_checkpoint(&state.data_dir, trimmed) {
            job.progress = Some(json!({
                "completed_segments": completed,
                "total_segments": total,
            }));
        }
        job.updated_at = now_unix_secs();
        save_persisted_job(&state.data_dir, &job);
    } else if job.status == "interrupted" {
        if let Some((completed, total)) = read_job_checkpoint(&state.data_dir, trimmed) {
            job.progress = Some(json!({
                "completed_segments": completed,
                "total_segments": total,
            }));
        }
    }
    Ok(Some(serde_json::to_value(job).map_err(|e| e.to_string())?))
}

#[tauri::command]
async fn regenerate_segment(
    state: State<'_, DaemonState>,
    job_id: String,
    segment_index: u32,
) -> Result<Value, String> {
    validate_job_id(&job_id)?;
    let (base, token) = daemon_endpoint(&state)?;
    let resp = state
        .http_client
        .post(format!(
            "{}/v1/jobs/{}/segments/{}/regenerate",
            base, job_id, segment_index
        ))
        .bearer_auth(&token)
        .timeout(Duration::from_secs(300))
        .json(&json!({}))
        .send()
        .await
        .map_err(|e| format!("Ошибка перегенерации сегмента: {}", e))?;

    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Ошибка разбора ответа: {}", e))?;
    if !status.is_success() {
        return Err(val["error"].as_str().unwrap_or("Ошибка перегенерации").to_string());
    }

    if let Some(mut job) = load_persisted_job(&state.data_dir, &job_id) {
        job.status = "completed".to_string();
        job.result = Some(val.clone());
        job.updated_at = now_unix_secs();
        save_persisted_job(&state.data_dir, &job);
    }
    Ok(val)
}

fn compute_wav_peaks_from_file(path: &Path, bars: usize) -> Result<Vec<f32>, String> {
    let bars = bars.clamp(16, 1024);
    let mut f = File::open(path).map_err(|e| format!("Не удалось открыть WAV: {}", e))?;
    let mut header = [0u8; 12];
    f.read_exact(&mut header)
        .map_err(|e| format!("Некорректный WAV-заголовок: {}", e))?;
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return Err("Файл не является корректным WAV".to_string());
    }

    let mut audio_format: u16 = 1;
    let mut bits_per_sample: u16 = 16;
    let mut data_size: u64 = 0;
    let mut found_data = false;

    let mut chunk_hdr = [0u8; 8];
    while f.read_exact(&mut chunk_hdr).is_ok() {
        let id = &chunk_hdr[0..4];
        let size = u32::from_le_bytes([chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]]) as u64;
        if id == b"fmt " {
            let mut fmt_buf = vec![0u8; size.min(64) as usize];
            f.read_exact(&mut fmt_buf)
                .map_err(|e| format!("Ошибка чтения fmt-чанка: {}", e))?;
            if size > 64 {
                f.seek(SeekFrom::Current((size - 64) as i64))
                    .map_err(|e| e.to_string())?;
            }
            if fmt_buf.len() >= 16 {
                audio_format = u16::from_le_bytes([fmt_buf[0], fmt_buf[1]]);
                bits_per_sample = u16::from_le_bytes([fmt_buf[14], fmt_buf[15]]);
            }
        } else if id == b"data" {
            data_size = size;
            found_data = true;
            break;
        } else {
            let skip = size + (size % 2);
            f.seek(SeekFrom::Current(skip as i64))
                .map_err(|e| e.to_string())?;
        }
    }

    if !found_data || data_size == 0 {
        return Ok(vec![0.0; bars]);
    }

    let bytes_per_sample = (bits_per_sample / 8).max(1) as u64;
    let total_samples = data_size / bytes_per_sample;
    if total_samples == 0 {
        return Ok(vec![0.0; bars]);
    }

    let mut peaks = vec![0.0f32; bars];
    let mut buf = vec![0u8; 64 * 1024];
    let mut sample_idx: u64 = 0;
    let mut leftover: Vec<u8> = Vec::new();
    let mut remaining = data_size;

    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        let n = f.read(&mut buf[..to_read]).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        remaining -= n as u64;

        leftover.extend_from_slice(&buf[..n]);
        let bps = bytes_per_sample as usize;
        let full_bytes = (leftover.len() / bps) * bps;
        for frame in leftover[..full_bytes].chunks_exact(bps) {
            let amp = match (audio_format, bits_per_sample) {
                (1, 16) => {
                    let v = i16::from_le_bytes([frame[0], frame[1]]);
                    (v as f32 / 32768.0).abs()
                }
                (3, 32) => {
                    let v = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
                    v.abs().min(1.0)
                }
                _ => 0.0,
            };
            let bar = ((sample_idx * bars as u64) / total_samples).min((bars - 1) as u64) as usize;
            if amp > peaks[bar] {
                peaks[bar] = amp;
            }
            sample_idx += 1;
        }
        leftover.drain(..full_bytes);
    }

    Ok(peaks)
}

#[tauri::command]
async fn get_wav_peaks(
    state: State<'_, DaemonState>,
    job_id: String,
    bars: Option<usize>,
) -> Result<Vec<f32>, String> {
    validate_job_id(&job_id)?;
    let wav_path = jobs_dir_for(&state.data_dir).join(&job_id).join("track.wav");
    if !wav_path.exists() {
        return Err("Аудиофайл задачи не найден".to_string());
    }
    let bar_count = bars.unwrap_or(180);
    tauri::async_runtime::spawn_blocking(move || compute_wav_peaks_from_file(&wav_path, bar_count))
        .await
        .map_err(|e| format!("Ошибка расчёта волноформы: {}", e))?
}

#[tauri::command]
async fn open_text_file(app: AppHandle) -> Result<Option<String>, String> {
    let picked = tauri::async_runtime::spawn_blocking(move || {
        app.dialog()
            .file()
            .set_title("Открыть текстовый файл")
            .add_filter("Текст", &["txt", "md"])
            .blocking_pick_file()
    })
    .await
    .map_err(|e| format!("Ошибка диалога: {}", e))?;

    let Some(FilePath::Path(file_path)) = picked else {
        return Ok(None);
    };

    let meta = fs::metadata(&file_path)
        .map_err(|e| format!("Не удалось открыть файл: {}", e))?;
    if meta.len() > MAX_TEXT_FILE_BYTES {
        return Err(format!(
            "Текстовый файл превышает лимит {} МБ",
            MAX_TEXT_FILE_BYTES / (1024 * 1024)
        ));
    }
    let bytes = fs::read(&file_path)
        .map_err(|e| format!("Не удалось прочитать файл: {}", e))?;
    Ok(Some(decode_text_bytes(&bytes)))
}

#[tauri::command]
fn read_audio_base64(state: State<'_, DaemonState>, path: String) -> Result<String, String> {
    let allowed = state
        .allowed_voice_root
        .lock()
        .map_err(|_| "Внутренняя ошибка блокировки".to_string())?;
    let canon = resolve_audio_sample_path(&path, allowed.as_deref())?;
    let bytes = fs::read(&canon).map_err(|e| format!("Не удалось прочитать аудиофайл: {}", e))?;
    Ok(BASE64.encode(bytes))
}

fn export_utterances_to_new_folder(sources: &[PathBuf], parent: &Path) -> Result<PathBuf, String> {
    let destination = (1u64..)
        .find_map(|index| {
            let name = if index == 1 {
                "RuVoice реплики".to_string()
            } else {
                format!("RuVoice реплики {}", index)
            };
            let path = parent.join(name);
            match fs::create_dir(&path) {
                Ok(()) => Some(Ok(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(error) => Some(Err(error)),
            }
        })
        .ok_or_else(|| "Не удалось выбрать имя папки для реплик".to_string())?
        .map_err(|error| format!("Не удалось создать папку для реплик: {}", error))?;

    for source in sources {
        let result = source.file_name()
            .ok_or_else(|| "Некорректное имя файла реплики".to_string())
            .and_then(|name| fs::copy(source, destination.join(name))
                .map(|_| ())
                .map_err(|error| format!("Не удалось сохранить реплику: {}", error)));
        if let Err(error) = result {
            return match fs::remove_dir_all(&destination) {
                Ok(()) => Err(error),
                Err(cleanup) => Err(format!("{}; не удалось удалить неполную папку: {}", error, cleanup)),
            };
        }
    }
    Ok(destination)
}

#[tauri::command]
async fn export_job_utterances(
    app: AppHandle,
    state: State<'_, DaemonState>,
    job_id: String,
    utterance_index: Option<u32>,
) -> Result<bool, String> {
    validate_job_id(&job_id)?;
    let dir = jobs_dir_for(&state.data_dir).join(&job_id).join("utterances");
    if let Some(index) = utterance_index {
        if index == 0 {
            return Err("Некорректный номер реплики".to_string());
        }
        let name = format!("utterance_{:04}.wav", index);
        let source = dir.join(&name);
        if !source.is_file() {
            return Err("Аудиофайл реплики не найден".to_string());
        }
        let picked = tauri::async_runtime::spawn_blocking(move || {
            app.dialog().file().set_title("Сохранить реплику")
                .set_file_name(&name).add_filter("WAV", &["wav"]).blocking_save_file()
        }).await.map_err(|e| format!("Ошибка диалога сохранения: {}", e))?;
        let Some(FilePath::Path(destination)) = picked else { return Ok(false); };
        fs::copy(source, destination).map_err(|e| format!("Не удалось сохранить реплику: {}", e))?;
    } else {
        let mut sources: Vec<_> = fs::read_dir(&dir)
            .map_err(|e| format!("Реплики не найдены: {}", e))?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "wav"))
            .collect();
        sources.sort();
        if sources.is_empty() {
            return Err("Нет готовых реплик для экспорта".to_string());
        }
        let picked = tauri::async_runtime::spawn_blocking(move || {
            app.dialog().file().set_title("Папка для сохранения реплик").blocking_pick_folder()
        }).await.map_err(|e| format!("Ошибка выбора папки: {}", e))?;
        let Some(FilePath::Path(destination)) = picked else { return Ok(false); };
        export_utterances_to_new_folder(&sources, &destination)?;
    }
    Ok(true)
}

#[tauri::command]
async fn export_job_audio(
    app: AppHandle,
    state: State<'_, DaemonState>,
    job_id: String,
    format: String,
) -> Result<bool, String> {
    validate_job_id(&job_id)?;
    if format != "wav" && format != "mp3" {
        return Err(format!("Неподдерживаемый формат экспорта: {}", format));
    }
    let src_wav = jobs_dir_for(&state.data_dir).join(&job_id).join("track.wav");
    if !src_wav.exists() {
        return Err("Готовый WAV-файл задачи не найден".to_string());
    }

    let fmt_upper = format.to_uppercase();
    let default_name = format!("ruvoice-output.{}", format);
    let fmt_ext = format.clone();
    let dialog_app = app.clone();
    let picked = tauri::async_runtime::spawn_blocking(move || {
        dialog_app.dialog()
            .file()
            .set_title(&format!("Сохранить аудио ({})", fmt_upper))
            .set_file_name(&default_name)
            .add_filter(&fmt_upper, &[&fmt_ext])
            .blocking_save_file()
    })
    .await
    .map_err(|e| format!("Ошибка диалога сохранения: {}", e))?;

    let Some(FilePath::Path(out_path)) = picked else {
        return Ok(false);
    };

    if format == "wav" {
        fs::copy(&src_wav, &out_path)
            .map_err(|e| format!("Не удалось сохранить WAV: {}", e))?;
        return Ok(true);
    }

    let runtime = resolve_runtime_paths(&app, &state.data_dir)?;
    let python = runtime.venv_dir.join("bin").join("python");
    let script = runtime.runtime_dir.join("scripts").join("ruvoice").join("mp3_export.py");
    let conversion = tauri::async_runtime::spawn_blocking(move || {
        Command::new(python)
            .arg(script)
            .arg(src_wav)
            .arg(out_path)
            .output()
    })
    .await
    .map_err(|e| format!("Ошибка запуска экспорта MP3: {}", e))?
    .map_err(|e| format!("Не удалось запустить экспорт MP3: {}", e))?;
    if !conversion.status.success() {
        return Err(format!(
            "Не удалось сохранить MP3: {}",
            String::from_utf8_lossy(&conversion.stderr).trim(),
        ));
    }
    Ok(true)
}

fn format_srt_time(ms: u64) -> String {
    let total_sec = ms / 1000;
    let millis = ms % 1000;
    let hours = total_sec / 3600;
    let minutes = (total_sec % 3600) / 60;
    let seconds = total_sec % 60;
    format!("{:02}:{:02}:{:02},{:03}", hours, minutes, seconds, millis)
}

fn sanitize_filename_part(raw: &str) -> String {
    raw.chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            _ => c,
        })
        .collect::<String>()
        .trim()
        .to_string()
}

fn format_utterance_filename(template: &str, index: u64, speaker: &str) -> String {
    let safe_speaker = sanitize_filename_part(speaker);
    let mut name = template
        .replace("{index:04d}", &format!("{:04}", index))
        .replace("{index}", &index.to_string())
        .replace("{speaker}", &safe_speaker);
    name = sanitize_filename_part(&name);
    if name.is_empty() {
        name = format!("utt_{:04}_{}", index, safe_speaker);
    }
    if !name.to_lowercase().ends_with(".wav") {
        name.push_str(".wav");
    }
    name
}

#[derive(Clone)]
struct PipelineUtt {
    index: u64,
    speaker: String,
    text: String,
    start_ms: u64,
    end_ms: u64,
    filename: String,
}

fn build_pipeline_files(
    job_id: &str,
    grouped: &[PipelineUtt],
    do_lufs: bool,
) -> (String, String, String, String) {
    let mut srt = String::new();
    let mut rpy = String::new();
    let mut csv = String::from("id,speaker,text,file,duration_ms,start_ms,end_ms\n");
    let mut manifest_items: Vec<Value> = Vec::new();

    for (pos, u) in grouped.iter().enumerate() {
        let rel_file = format!("audio/{}", u.filename);
        let dur_ms = u.end_ms.saturating_sub(u.start_ms);
        let utt_id = format!("utt_{:04}", u.index);

        srt.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            pos + 1,
            format_srt_time(u.start_ms),
            format_srt_time(u.end_ms),
            u.text
        ));

        let escaped_rpy = u.text.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', " ");
        rpy.push_str(&format!("voice \"{}\"\n\"{}\"\n\n", rel_file, escaped_rpy));

        let escaped_csv = format!("\"{}\"", u.text.replace('"', "\"\""));
        csv.push_str(&format!(
            "{},{},{},{},{},{},{}\n",
            utt_id, u.speaker, escaped_csv, rel_file, dur_ms, u.start_ms, u.end_ms
        ));

        manifest_items.push(json!({
            "id": utt_id,
            "speaker": u.speaker,
            "text": u.text,
            "file": rel_file,
            "duration_ms": dur_ms,
            "start_ms": u.start_ms,
            "end_ms": u.end_ms,
        }));
    }

    let manifest_json = serde_json::to_string_pretty(&json!({
        "job_id": job_id,
        "target_lufs": if do_lufs { json!(-16.0) } else { Value::Null },
        "utterances": manifest_items,
    }))
    .unwrap_or_default();

    (srt, rpy, csv, manifest_json)
}

#[tauri::command]
async fn export_job_pipeline(
    app: AppHandle,
    state: State<'_, DaemonState>,
    job_id: String,
    name_template: Option<String>,
    normalize_lufs: Option<bool>,
) -> Result<Value, String> {
    validate_job_id(&job_id)?;
    let job = load_persisted_job(&state.data_dir, &job_id)
        .ok_or_else(|| "Метаданные задачи не найдены".to_string())?;
    let result = job
        .result
        .ok_or_else(|| "Задача ещё не завершена".to_string())?;
    let segments = result["segments"]
        .as_array()
        .ok_or_else(|| "В задаче отсутствуют сегменты".to_string())?;

    let utt_dir = jobs_dir_for(&state.data_dir).join(&job_id).join("utterances");
    if !utt_dir.is_dir() {
        return Err("Папка реплик задачи не найдена".to_string());
    }

    let dialog_app = app.clone();
    let picked = tauri::async_runtime::spawn_blocking(move || {
        dialog_app
            .dialog()
            .file()
            .set_title("Экспорт пакета для пайплайна (Ren'Py / SRT / CSV / JSON)")
            .blocking_pick_folder()
    })
    .await
    .map_err(|e| format!("Ошибка выбора папки: {}", e))?;

    let Some(FilePath::Path(out_dir)) = picked else {
        return Ok(json!({ "exported": false }));
    };

    let audio_dir = out_dir.join("audio");
    fs::create_dir_all(&audio_dir)
        .map_err(|e| format!("Не удалось создать папку audio: {}", e))?;

    let tpl = name_template
        .unwrap_or_else(|| "utt_{index:04d}_{speaker}".to_string())
        .trim()
        .to_string();
    let effective_tpl = if tpl.is_empty() {
        "utt_{index:04d}_{speaker}".to_string()
    } else {
        tpl
    };

    let mut grouped: Vec<PipelineUtt> = Vec::new();
    for seg in segments {
        let u_idx = seg["utterance_index"]
            .as_u64()
            .or_else(|| seg["segment_index"].as_u64())
            .unwrap_or(1);
        let speaker = seg["speaker_tag"].as_str().unwrap_or("narrator").to_string();
        let text = seg["text"].as_str().unwrap_or("").trim().to_string();
        let start_ms = seg["start_ms"].as_u64().unwrap_or(0);
        let end_ms = seg["end_ms"].as_u64().unwrap_or(start_ms);

        if let Some(last) = grouped.last_mut().filter(|g| g.index == u_idx) {
            if !text.is_empty() {
                if !last.text.is_empty() {
                    last.text.push(' ');
                }
                last.text.push_str(&text);
            }
            last.end_ms = end_ms.max(last.end_ms);
        } else {
            let filename = format_utterance_filename(&effective_tpl, u_idx, &speaker);
            grouped.push(PipelineUtt {
                index: u_idx,
                speaker,
                text,
                start_ms,
                end_ms,
                filename,
            });
        }
    }

    for u in &grouped {
        let src_wav = utt_dir.join(format!("utterance_{:04}.wav", u.index));
        if !src_wav.is_file() {
            return Err(format!("Не найден файл реплики: {}", src_wav.display()));
        }
        let dst_wav = audio_dir.join(&u.filename);
        fs::copy(&src_wav, &dst_wav)
            .map_err(|e| format!("Не удалось скопировать {}: {}", u.filename, e))?;
    }

    let full_track = jobs_dir_for(&state.data_dir).join(&job_id).join("track.wav");
    let exported_track = out_dir.join("track.wav");
    if full_track.is_file() {
        let _ = fs::copy(&full_track, &exported_track);
    }

    let do_lufs = normalize_lufs.unwrap_or(true);
    let (srt, rpy, csv, manifest_json) = build_pipeline_files(&job_id, &grouped, do_lufs);
    if do_lufs && !grouped.is_empty() {
        let runtime = resolve_runtime_paths(&app, &state.data_dir)?;
        let python = runtime.venv_dir.join("bin").join("python");
        let script = runtime
            .runtime_dir
            .join("scripts")
            .join("ruvoice")
            .join("lufs_normalize.py");
        let audio_dir_bg = audio_dir.clone();
        let extra_track = exported_track.is_file().then_some(exported_track.clone());
        let norm_out = tauri::async_runtime::spawn_blocking(move || {
            let mut cmd = Command::new(python);
            cmd.arg(script)
                .arg(&audio_dir_bg)
                .arg("--target-lufs")
                .arg("-16.0");
            if let Some(track) = extra_track {
                cmd.arg("--extra").arg(track);
            }
            cmd.output()
        })
        .await
        .map_err(|e| format!("Ошибка нормализации LUFS: {}", e))?
        .map_err(|e| format!("Не удалось запустить нормализацию LUFS: {}", e))?;
        if !norm_out.status.success() {
            return Err(format!(
                "Ошибка нормализации громкости: {}",
                String::from_utf8_lossy(&norm_out.stderr).trim()
            ));
        }
    }

    fs::write(out_dir.join("subtitles.srt"), srt)
        .map_err(|e| format!("Ошибка записи subtitles.srt: {}", e))?;
    fs::write(out_dir.join("script.rpy"), rpy)
        .map_err(|e| format!("Ошибка записи script.rpy: {}", e))?;
    fs::write(out_dir.join("manifest.csv"), csv)
        .map_err(|e| format!("Ошибка записи manifest.csv: {}", e))?;
    fs::write(out_dir.join("manifest.json"), manifest_json)
        .map_err(|e| format!("Ошибка записи manifest.json: {}", e))?;

    Ok(json!({
        "exported": true,
        "count": grouped.len(),
        "out_dir": out_dir.to_string_lossy().to_string(),
    }))
}

pub fn run() {
    let http_client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .build()
        .expect("failed to build reqwest client");

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(move |app| {
            let data_dir = app
                .path()
                .app_data_dir()
                .map_err(|e| format!("Не удалось определить app_data_dir: {}", e))?;
            let _ = fs::create_dir_all(&data_dir);
            let _ = fs::create_dir_all(jobs_dir_for(&data_dir));
            let log_path = data_dir.join("logs").join("daemon.log");

            app.manage(DaemonState {
                proc: Mutex::new(None),
                status: Mutex::new(Some("Запуск локального MLX-демона…".to_string())),
                error: Mutex::new(None),
                allowed_voice_root: Mutex::new(None),
                data_dir,
                log_path,
                http_client,
                stopping: AtomicBool::new(false),
                restart_gen: AtomicU64::new(0),
            });

            start_daemon_supervisor(app.handle().clone());

            use tauri::menu::{AboutMetadata, Menu, MenuItem, PredefinedMenuItem, Submenu};

            let licenses_item = MenuItem::with_id(app, "menu-licenses", "Лицензии и права…", true, None::<&str>)?;

            let about_meta = AboutMetadata {
                name: Some("RuVoice".into()),
                version: Some("0.1.0".into()),
                copyright: Some("© 2026 Алексей Иванцов (MIT)".into()),
                comments: Some("Локальная студия русской озвучки на Apple Silicon (MLX).".into()),
                credits: Some("Движки: Qwen3-TTS 1.7B, Chatterbox Multilingual v3, Whisper, Silero Stress.".into()),
                license: Some("MIT License".into()),
                icon: app.default_window_icon().cloned(),
                ..Default::default()
            };

            let app_menu = Submenu::with_items(
                app,
                "RuVoice",
                true,
                &[
                    &PredefinedMenuItem::about(app, Some("О программе RuVoice"), Some(about_meta))?,
                    &licenses_item,
                    &PredefinedMenuItem::separator(app)?,
                    &PredefinedMenuItem::hide(app, Some("Скрыть RuVoice"))?,
                    &PredefinedMenuItem::hide_others(app, Some("Скрыть остальные"))?,
                    &PredefinedMenuItem::show_all(app, Some("Показать все"))?,
                    &PredefinedMenuItem::separator(app)?,
                    &PredefinedMenuItem::quit(app, Some("Выйти из RuVoice"))?,
                ],
            )?;

            let open_txt_item = MenuItem::with_id(app, "menu-open-txt", "Открыть .txt…", true, Some("CmdOrCtrl+O"))?;
            let pick_voices_item = MenuItem::with_id(app, "menu-pick-voices", "Выбрать папку голосов…", true, None::<&str>)?;
            let file_menu = Submenu::with_items(
                app,
                "Файл",
                true,
                &[
                    &open_txt_item,
                    &pick_voices_item,
                ],
            )?;

            let toggle_stress_item = MenuItem::with_id(app, "menu-toggle-stress", "Ударение (а\u{0301})", true, None::<&str>)?;
            let add_dict_item = MenuItem::with_id(app, "menu-add-dict", "В словарь…", true, None::<&str>)?;
            let dict_item = MenuItem::with_id(app, "menu-dict", "Словарь произношения…", true, None::<&str>)?;
            let insert_voice_item = MenuItem::with_id(app, "menu-insert-voice", "Вставить [voice]", true, None::<&str>)?;
            let insert_pause_item = MenuItem::with_id(app, "menu-insert-pause", "Вставить <pause>", true, None::<&str>)?;
            let edit_menu = Submenu::with_items(
                app,
                "Правка",
                true,
                &[
                    &PredefinedMenuItem::undo(app, Some("Отменить"))?,
                    &PredefinedMenuItem::redo(app, Some("Повторить"))?,
                    &PredefinedMenuItem::separator(app)?,
                    &PredefinedMenuItem::cut(app, Some("Вырезать"))?,
                    &PredefinedMenuItem::copy(app, Some("Копировать"))?,
                    &PredefinedMenuItem::paste(app, Some("Вставить"))?,
                    &PredefinedMenuItem::select_all(app, Some("Выделить всё"))?,
                    &PredefinedMenuItem::separator(app)?,
                    &toggle_stress_item,
                    &add_dict_item,
                    &dict_item,
                    &PredefinedMenuItem::separator(app)?,
                    &insert_voice_item,
                    &insert_pause_item,
                ],
            )?;

            let onboarding_item = MenuItem::with_id(app, "menu-onboarding", "С чего начать…", true, None::<&str>)?;
            let demo_item = MenuItem::with_id(app, "menu-demo", "Демосцена", true, None::<&str>)?;
            let stress_preview_item = MenuItem::with_id(app, "menu-stress-preview", "Просмотреть ударения", true, None::<&str>)?;
            let utt_preview_item = MenuItem::with_id(app, "menu-utt-preview", "Прослушать выделенное", true, None::<&str>)?;
            let denoise_item = MenuItem::with_id(app, "menu-denoise", "Убрать шум (DPDFNet2)…", true, None::<&str>)?;
            let models_item = MenuItem::with_id(app, "menu-models", "Модели…", true, None::<&str>)?;
            let mcp_item = MenuItem::with_id(app, "menu-mcp", "Подключение MCP…", true, None::<&str>)?;
            let tools_menu = Submenu::with_items(
                app,
                "Инструменты",
                true,
                &[
                    &onboarding_item,
                    &demo_item,
                    &stress_preview_item,
                    &utt_preview_item,
                    &denoise_item,
                    &PredefinedMenuItem::separator(app)?,
                    &models_item,
                    &mcp_item,
                ],
            )?;

            let window_menu = Submenu::with_items(
                app,
                "Окно",
                true,
                &[
                    &PredefinedMenuItem::minimize(app, Some("Свернуть"))?,
                    &PredefinedMenuItem::separator(app)?,
                    &PredefinedMenuItem::fullscreen(app, Some("На весь экран"))?,
                ],
            )?;

            let menu = Menu::with_items(app, &[&app_menu, &file_menu, &edit_menu, &tools_menu, &window_menu])?;
            app.set_menu(menu)?;

            Ok(())
        })
        .on_menu_event(|app, event| {
            let id = event.id().as_ref();
            if id.starts_with("menu-") {
                let _ = app.emit("menu-action", id);
            }
        })
        .invoke_handler(tauri::generate_handler![
            daemon_health,
            start_model_download,
            get_model_download,
            cancel_model_download,
            delete_model_cache,
            denoise_voice_sample,
            daemon_status,
            restart_daemon,
            open_log,
            pick_voice_folder,
            scan_saved_voices,
            scan_demo_voices,
            preprocess_text,
            get_dictionary,
            save_dictionary,
            get_mcp_config,
            preview_utterance,
            generate_voice_design,
            save_generated_voice,
            clear_voice_cache,
            cancel_preview,
            grant_clone_consent,
            start_job,
            resume_job,
            cancel_job,
            get_job,
            get_latest_job,
            regenerate_segment,
            get_wav_peaks,
            open_text_file,
            read_audio_base64,
            export_job_audio,
            export_job_utterances,
            export_job_pipeline
        ])
        .build(tauri::generate_context!())
        .expect("error while building RuVoice Tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            let state = app_handle.state::<DaemonState>();
            state.stopping.store(true, Ordering::Relaxed);
            if let Ok(mut guard) = state.proc.lock() {
                if let Some(mut proc) = guard.take() {
                    let _ = proc.child.kill();
                    let _ = proc.child.wait();
                }
            };
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn builds_pipeline_srt_rpy_csv_and_json() {
        let grouped = vec![
            PipelineUtt {
                index: 1,
                speaker: "voice1".to_string(),
                text: "Привет, \"мир\"!".to_string(),
                start_ms: 500,
                end_ms: 2480,
                filename: format_utterance_filename("utt_{index:04d}_{speaker}", 1, "voice1"),
            },
        ];
        let (srt, rpy, csv, json_str) = build_pipeline_files("abcdef123456", &grouped, true);
        assert!(srt.contains("00:00:00,500 --> 00:00:02,480"));
        assert!(rpy.contains("voice \"audio/utt_0001_voice1.wav\""));
        assert!(rpy.contains("\\\"мир\\\""));
        assert!(csv.contains("utt_0001,voice1,\"Привет, \"\"мир\"\"!\",audio/utt_0001_voice1.wav,1980,500,2480"));
        assert!(json_str.contains("-16.0"));
    }

    #[test]
    fn bulk_export_uses_new_folder_and_cleans_up_on_failure() {
        let root = std::env::temp_dir().join(format!("ruvoice_export_{}_{}", std::process::id(), now_unix_secs()));
        fs::create_dir(&root).unwrap();
        let first_source = root.join("utterance_0001.wav");
        fs::write(&first_source, b"first").unwrap();
        let first = export_utterances_to_new_folder(&[first_source.clone()], &root).unwrap();
        fs::write(&first_source, b"second").unwrap();
        let second = export_utterances_to_new_folder(&[first_source.clone()], &root).unwrap();
        assert_ne!(first, second);
        assert_eq!(fs::read(first.join("utterance_0001.wav")).unwrap(), b"first");
        assert_eq!(fs::read(second.join("utterance_0001.wav")).unwrap(), b"second");

        let missing = root.join("missing.wav");
        assert!(export_utterances_to_new_folder(&[first_source, missing], &root).is_err());
        assert!(!root.join("RuVoice реплики 3").exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn decodes_utf8_bom_and_cp1251() {
        let utf8 = "\u{FEFF}Привет, мир!".as_bytes();
        assert_eq!(decode_text_bytes(utf8), "Привет, мир!");

        // "Привет" in Windows-1251: П(0xCF) р(0xF0) и(0xE8) в(0xE2) е(0xE5) т(0xF2)
        let cp1251 = [0xCFu8, 0xF0, 0xE8, 0xE2, 0xE5, 0xF2];
        assert_eq!(decode_text_bytes(&cp1251), "Привет");
    }

    #[test]
    fn rejects_audio_outside_voice_root() {
        let tmp = std::env::temp_dir().join(format!("ruvoice_rust_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let voices = tmp.join("voices");
        let outside = tmp.join("outside");
        fs::create_dir_all(&voices).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let good_wav = voices.join("a.wav");
        let bad_wav = outside.join("b.wav");
        let bad_ext = voices.join("notes.txt");
        fs::write(&good_wav, b"RIFF").unwrap();
        fs::write(&bad_wav, b"RIFF").unwrap();
        fs::write(&bad_ext, b"hello").unwrap();

        assert!(resolve_audio_sample_path(good_wav.to_str().unwrap(), Some(&voices)).is_ok());
        assert!(resolve_audio_sample_path(bad_wav.to_str().unwrap(), Some(&voices)).is_err());
        assert!(resolve_audio_sample_path(bad_ext.to_str().unwrap(), Some(&voices)).is_err());
        assert!(resolve_audio_sample_path("/etc/passwd", Some(&voices)).is_err());
        assert!(resolve_audio_sample_path(good_wav.to_str().unwrap(), None).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn validates_job_id_against_traversal() {
        assert!(validate_job_id("abc123_def-4").is_ok());
        assert!(validate_job_id("../etc").is_err());
        assert!(validate_job_id("a/b").is_err());
        assert!(validate_job_id("").is_err());
    }

    #[test]
    fn computes_wav_peaks_streaming() {
        let tmp = std::env::temp_dir().join(format!("ruvoice_peaks_test_{}.wav", std::process::id()));
        // Build a tiny valid PCM16 mono WAV with 32 samples.
        let samples: Vec<i16> = (0..32).map(|i| if i == 16 { 16384 } else { 1000 }).collect();
        let data_bytes = (samples.len() * 2) as u32;
        let riff_size = 36 + data_bytes;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_size.to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16u32.to_le_bytes()); // fmt size
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&1u16.to_le_bytes()); // mono
        buf.extend_from_slice(&24000u32.to_le_bytes());
        buf.extend_from_slice(&48000u32.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        fs::write(&tmp, buf).unwrap();

        let peaks = compute_wav_peaks_from_file(&tmp, 16).unwrap();
        assert_eq!(peaks.len(), 16);
        assert!(peaks.iter().any(|&p| (p - 0.5).abs() < 0.01));
        let _ = fs::remove_file(&tmp);
        let _ = Cursor::new(vec![0u8]);
    }
}
