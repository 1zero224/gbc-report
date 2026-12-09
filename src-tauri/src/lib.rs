use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use tauri::{Emitter, Manager};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

const DEFAULT_CONFIG: &str = r#"scraper:
  host_uid: "524439141"
  cookie: ""
  user_agent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/148.0.0.0 Safari/537.36"
  dynamic_start_at: ""
  min_delay: 2.0
  max_delay: 5.0

classifier:
  api_mode: "gemini"
  api_base_url: "https://generativelanguage.googleapis.com"
  api_key: ""
  model: "gemini-4-hydrogen"
  max_concurrency: 5
  request_timeout: 60.0
"#;

#[derive(Serialize)]
struct AppPaths {
    app_dir: String,
    config_path: String,
    state_path: String,
    history_path: String,
    reports_dir: String,
    chrome_profile_dir: String,
}

#[derive(Clone, Serialize)]
struct SidecarLine {
    stream_id: String,
    stream: String,
    line: String,
}

#[derive(Clone, Serialize)]
struct SidecarClose {
    stream_id: String,
    code: i32,
}

#[derive(Deserialize)]
struct RunSidecarArgs {
    args: Vec<String>,
    stream_id: String,
}

#[tauri::command]
fn get_app_paths(app: tauri::AppHandle) -> Result<AppPaths, String> {
    ensure_layout(&app)
}

#[tauri::command]
fn read_config(app: tauri::AppHandle) -> Result<String, String> {
    let paths = ensure_layout(&app)?;
    fs::read_to_string(paths.config_path).map_err(|err| err.to_string())
}

#[tauri::command]
fn save_config(app: tauri::AppHandle, content: String) -> Result<(), String> {
    let paths = ensure_layout(&app)?;
    fs::write(paths.config_path, content).map_err(|err| err.to_string())
}

#[tauri::command]
fn read_history(app: tauri::AppHandle) -> Result<String, String> {
    let paths = ensure_layout(&app)?;
    fs::read_to_string(paths.history_path).map_err(|err| err.to_string())
}

#[tauri::command]
fn open_path(path: String) -> Result<(), String> {
    let target = PathBuf::from(&path);
    if !target.exists() {
        return Err(format!("路径不存在: {}", path));
    }

    #[cfg(target_os = "windows")]
    {
        if target.is_dir() {
            let mut command = Command::new("explorer");
            command.arg(target);
            hide_windows_console(&mut command);
            command.spawn().map_err(|err| err.to_string())?;
        } else {
            let mut command = Command::new("cmd");
            command.args(["/C", "start", "", &path]);
            hide_windows_console(&mut command);
            command.spawn().map_err(|err| err.to_string())?;
        }
        return Ok(());
    }

    #[cfg(not(target_os = "windows"))]
    {
        Err("第一版 portable 仅支持 Windows 打开路径".to_string())
    }
}

#[tauri::command]
async fn run_sidecar(app: tauri::AppHandle, request: RunSidecarArgs) -> Result<i32, String> {
    tauri::async_runtime::spawn_blocking(move || run_sidecar_blocking(app, request))
        .await
        .map_err(|err| err.to_string())?
}

fn ensure_layout(app: &tauri::AppHandle) -> Result<AppPaths, String> {
    let app_dir = app_data_dir(app)?;
    let reports_dir = app_dir.join("reports");
    let chrome_profile_dir = app_dir.join("chrome_profile");
    fs::create_dir_all(&reports_dir).map_err(|err| err.to_string())?;
    fs::create_dir_all(&chrome_profile_dir).map_err(|err| err.to_string())?;

    let config_path = app_dir.join("config.yaml");
    let state_path = app_dir.join("state.json");
    let history_path = app_dir.join("history.json");

    if !config_path.exists() {
        fs::write(&config_path, DEFAULT_CONFIG).map_err(|err| err.to_string())?;
    }
    if !history_path.exists() {
        fs::write(&history_path, "[]").map_err(|err| err.to_string())?;
    }

    Ok(AppPaths {
        app_dir: app_dir_to_string(app_dir),
        config_path: app_dir_to_string(config_path),
        state_path: app_dir_to_string(state_path),
        history_path: app_dir_to_string(history_path),
        reports_dir: app_dir_to_string(reports_dir),
        chrome_profile_dir: app_dir_to_string(chrome_profile_dir),
    })
}

fn run_sidecar_blocking(app: tauri::AppHandle, request: RunSidecarArgs) -> Result<i32, String> {
    let sidecar = resolve_sidecar_exe(&app)?;
    let mut command = Command::new(sidecar);
    command
        .args(request.args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hide_windows_console(&mut command);

    let mut child = command.spawn().map_err(|err| err.to_string())?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "无法读取 sidecar stdout".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "无法读取 sidecar stderr".to_string())?;

    let stdout_app = app.clone();
    let stdout_id = request.stream_id.clone();
    let stdout_thread = std::thread::spawn(move || {
        emit_lines(stdout_app, stdout_id, "stdout", stdout);
    });

    let stderr_app = app.clone();
    let stderr_id = request.stream_id.clone();
    let stderr_thread = std::thread::spawn(move || {
        emit_lines(stderr_app, stderr_id, "stderr", stderr);
    });

    let status = child.wait().map_err(|err| err.to_string())?;
    if stdout_thread.join().is_err() {
        return Err("读取 sidecar stdout 时发生异常".to_string());
    }
    if stderr_thread.join().is_err() {
        return Err("读取 sidecar stderr 时发生异常".to_string());
    }

    let code = status.code().unwrap_or(1);
    app.emit(
        "sidecar-close",
        SidecarClose {
            stream_id: request.stream_id,
            code,
        },
    )
    .map_err(|err| err.to_string())?;
    Ok(code)
}

fn emit_lines<R: std::io::Read>(
    app: tauri::AppHandle,
    stream_id: String,
    stream: &str,
    reader: R,
) {
    for line in BufReader::new(reader).lines().map_while(Result::ok) {
        let _ = app.emit(
            "sidecar-line",
            SidecarLine {
                stream_id: stream_id.clone(),
                stream: stream.to_string(),
                line,
            },
        );
    }
}

fn resolve_sidecar_exe(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let exe_dir = std::env::current_exe()
        .map_err(|err| err.to_string())?
        .parent()
        .ok_or_else(|| "无法定位程序目录".to_string())?
        .to_path_buf();

    let candidates = [
        exe_dir.join("resources").join("gbc-report-core.exe"),
        exe_dir.join("gbc-report-core.exe"),
        app.path()
            .resource_dir()
            .map_err(|err| err.to_string())?
            .join("gbc-report-core.exe"),
    ];

    for candidate in candidates {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    Err("未找到 gbc-report-core.exe，请检查 portable 包是否完整。".to_string())
}

fn hide_windows_console(command: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        command.creation_flags(CREATE_NO_WINDOW);
    }

    #[cfg(not(target_os = "windows"))]
    {
        let _ = command;
    }
}

fn app_data_dir(_app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let exe_dir = std::env::current_exe()
        .map_err(|err| err.to_string())?
        .parent()
        .ok_or_else(|| "无法定位程序目录".to_string())?
        .to_path_buf();
    Ok(exe_dir)
}

fn app_dir_to_string(path: PathBuf) -> String {
    path.to_string_lossy().to_string()
}

pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            get_app_paths,
            read_config,
            save_config,
            read_history,
            open_path,
            run_sidecar,
        ])
        .run(tauri::generate_context!())
        .expect("failed to run GBC Report");
}
