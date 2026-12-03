use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::core::{
    config::AppConfig,
    error::{AppError, RuntimeError, TranslateError},
};
use crate::runtime::{ArtifactKind, RuntimeManager, collect_llama_dll_search_dirs};
use crate::translate::validate_loopback_endpoint;

const MODEL_PRIORITY_IDS: &[&str] = &[
    "hy_mt3_7b_q4_k_m",
    "hy_mt3_30b_a3b_q4_k_m",
    "qwen3_8b_q4_k_m",
    "qwen3_4b_q4_k_m",
    "hy_mt3_1_8b_q4_k_m",
];

const MAX_STDERR_TAIL_BYTES: usize = 8 * 1024;
const CREATE_NO_WINDOW_FLAG: u32 = 0x0800_0000;

#[derive(Debug, Clone)]
pub struct LlamaServerConfig {
    pub server_exe: PathBuf,
    pub model_path: PathBuf,
    pub dll_search_dirs: Vec<PathBuf>,
    pub host: String,
    pub port: u16,
    pub ctx_size: u32,
    pub gpu_layers: i32,
    pub threads: Option<u32>,
    pub startup_timeout: Duration,
}

impl LlamaServerConfig {
    pub fn from_runtime(config: &AppConfig) -> Result<Self, AppError> {
        let rm = RuntimeManager::new(config.clone());
        let inv = rm.inspect();

        let server_exe = inv.llama_server_exe.clone().ok_or_else(|| RuntimeError::MissingAsset {
            name: "llama-server.exe".to_string(),
            expected_path: config
                .runtime_dir
                .join("llama")
                .join("llama-server.exe")
                .display()
                .to_string(),
        })?;

        let model_path = resolve_gguf_model_path(&inv, config).ok_or_else(|| {
            RuntimeError::MissingAsset {
                name: "GGUF translation model".to_string(),
                expected_path: config
                    .models_dir
                    .join("translate")
                    .join("Hy-MT3-7B-Q4_K_M.gguf")
                    .display()
                    .to_string(),
            }
        })?;

        let dll_search_dirs = collect_llama_dll_search_dirs(&server_exe, config);
        let gpu_layers = if !config.prefer_gpu
            || config.accelerator_backend == crate::core::config::AcceleratorBackend::Cpu
        {
            0
        } else if config.llama_gpu_layers < 0 {
            99
        } else {
            config.llama_gpu_layers
        };

        Ok(Self {
            server_exe,
            model_path,
            dll_search_dirs,
            host: "127.0.0.1".to_string(),
            port: config.llama_port,
            ctx_size: config.llama_ctx_size.max(2048),
            gpu_layers,
            threads: None,
            startup_timeout: Duration::from_secs(config.request_timeout_secs.max(120)),
        })
    }

    pub fn build_command_args(&self, port: u16, gpu_layers: i32) -> Vec<String> {
        let mut args = vec![
            "--host".to_string(),
            self.host.clone(),
            "--port".to_string(),
            port.to_string(),
            "-m".to_string(),
            self.model_path.to_string_lossy().into_owned(),
        ];
        if gpu_layers >= 0 {
            args.push("-ngl".to_string());
            args.push(gpu_layers.to_string());
        }
        args.extend([
            "--ctx-size".to_string(),
            self.ctx_size.to_string(),
            "--no-webui".to_string(),
        ]);
        if let Some(threads) = self.threads {
            args.push("-t".to_string());
            args.push(threads.to_string());
        }
        args
    }
}

fn resolve_gguf_model_path(
    inv: &crate::runtime::RuntimeInventory,
    config: &AppConfig,
) -> Option<PathBuf> {
    if let Some(ref explicit) = config.selected_gguf_path {
        if explicit.is_file() && explicit.metadata().map(|m| m.len() > 0).unwrap_or(false) {
            return Some(explicit.clone());
        }
    }

    for preferred_id in MODEL_PRIORITY_IDS {
        if let Some(path) = inv
            .artifacts
            .iter()
            .find(|a| {
                a.kind == ArtifactKind::GgufTranslationModel
                    && a.present
                    && a.id == *preferred_id
            })
            .and_then(|a| a.resolved_path.clone())
        {
            return Some(path);
        }
    }

    if let Some(path) = inv
        .artifacts
        .iter()
        .find(|a| a.kind == ArtifactKind::GgufTranslationModel && a.present)
        .and_then(|a| a.resolved_path.clone())
    {
        return Some(path);
    }

    for dir in [config.models_dir.join("translate"), config.models_dir.clone()] {
        if let Some(found) = find_first_gguf_in_dir(&dir) {
            return Some(found);
        }
    }

    None
}

fn find_first_gguf_in_dir(dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut ggufs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|ext| ext.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false)
                && std::fs::metadata(p).map(|m| m.len() > 0).unwrap_or(false)
        })
        .collect();
    ggufs.sort();
    ggufs.into_iter().next()
}

pub fn allocate_ephemeral_loopback_port() -> Result<u16, TranslateError> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| {
        TranslateError::ServerUnavailable(format!("Failed to bind ephemeral loopback port: {e}"))
    })?;
    let port = listener
        .local_addr()
        .map_err(|e| {
            TranslateError::ServerUnavailable(format!("Failed to inspect ephemeral port: {e}"))
        })?
        .port();
    Ok(port)
}

pub fn build_child_path_env(
    dll_dirs: &[PathBuf],
    existing_path: Option<&OsStr>,
) -> Result<OsString, TranslateError> {
    let mut combined: Vec<PathBuf> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    for dir in dll_dirs {
        if !dir.as_os_str().is_empty() && seen.insert(dir.clone()) {
            combined.push(dir.clone());
        }
    }

    if let Some(existing) = existing_path {
        for dir in std::env::split_paths(existing) {
            if !dir.as_os_str().is_empty() && seen.insert(dir.clone()) {
                combined.push(dir);
            }
        }
    }

    std::env::join_paths(combined).map_err(|e| {
        TranslateError::ServerUnavailable(format!("Failed to construct child PATH env: {e}"))
    })
}

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::process::{Child, Command, Stdio};
    use std::ptr::NonNull;

    use super::CREATE_NO_WINDOW_FLAG;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    pub(super) struct JobObjectBasicLimitInformation {
        pub per_process_user_time_limit: i64,
        pub per_job_user_time_limit: i64,
        pub limit_flags: u32,
        pub minimum_working_set_size: usize,
        pub maximum_working_set_size: usize,
        pub active_process_limit: u32,
        pub affinity: usize,
        pub priority_class: u32,
        pub scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    pub(super) struct IoCounters {
        pub read_operation_count: u64,
        pub write_operation_count: u64,
        pub other_operation_count: u64,
        pub read_transfer_count: u64,
        pub write_transfer_count: u64,
        pub other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    pub(super) struct JobObjectExtendedLimitInformation {
        pub basic_limit_information: JobObjectBasicLimitInformation,
        pub io_info: IoCounters,
        pub process_memory_limit: usize,
        pub job_memory_limit: usize,
        pub peak_process_memory_used: usize,
        pub peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn TerminateJobObject(h_job: *mut c_void, u_exit_code: u32) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub(super) struct WinJobObject {
        pub(super) handle: NonNull<c_void>,
    }

    unsafe impl Send for WinJobObject {}
    unsafe impl Sync for WinJobObject {}

    impl WinJobObject {
        pub(super) fn create_kill_on_close() -> Result<Self, std::io::Error> {
            let raw = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            let Some(handle) = NonNull::new(raw) else {
                return Err(std::io::Error::last_os_error());
            };
            let job = Self { handle };

            let mut info = JobObjectExtendedLimitInformation::default();
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = unsafe {
                SetInformationJobObject(
                    job.handle.as_ptr(),
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&info as *const JobObjectExtendedLimitInformation).cast::<c_void>(),
                    std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                )
            };
            if ok == 0 {
                return Err(std::io::Error::last_os_error());
            }

            Ok(job)
        }

        pub(super) fn assign_child(&self, child: &Child) -> Result<(), std::io::Error> {
            let ok = unsafe { AssignProcessToJobObject(self.handle.as_ptr(), child.as_raw_handle()) };
            if ok == 0 {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        pub(super) fn terminate_and_close(self) {
            let ok = unsafe { TerminateJobObject(self.handle.as_ptr(), 1) };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                tracing::debug!(error = %err, "TerminateJobObject returned failure during shutdown");
            }
            drop(self);
        }
    }

    impl Drop for WinJobObject {
        fn drop(&mut self) {
            unsafe {
                CloseHandle(self.handle.as_ptr());
            }
        }
    }

    pub(super) fn run_taskkill_tree_fallback(pid: u32) {
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW_FLAG)
            .status();
    }
}

pub struct LlamaServerProcess {
    child: Child,
    base_url: String,
    port: u16,
    active_gpu_layers: i32,
    stderr_tail: Arc<Mutex<String>>,
    stderr_thread: Option<std::thread::JoinHandle<()>>,
    #[cfg(windows)]
    job: Option<win_job::WinJobObject>,
    #[cfg(windows)]
    job_assigned: bool,
    shut_down: bool,
}

fn build_loopback_base_url(host: &str, port: u16) -> Result<String, TranslateError> {
    let mut url = url::Url::parse("http://127.0.0.1")
        .map_err(|e| TranslateError::NonLoopbackEndpoint(e.to_string()))?;
    url.set_host(Some(host))
        .map_err(|_| TranslateError::NonLoopbackEndpoint(host.to_string()))?;
    url.set_port(Some(port))
        .map_err(|_| TranslateError::NonLoopbackEndpoint(format!("{host}:{port}")))?;
    let base = url.as_str().trim_end_matches('/').to_string();
    validate_loopback_endpoint(&base)?;
    Ok(base)
}

enum SpawnAttemptError {
    EarlyExit {
        err: AppError,
        is_bind_error: bool,
    },
    TimeoutOrFatal(AppError),
}

fn error_suggests_gpu_oom(err: &AppError) -> bool {
    let lower = err.to_string().to_ascii_lowercase();
    lower.contains("out of memory")
        || lower.contains("cudamalloc")
        || lower.contains("cuda error")
        || lower.contains("ggml_cuda")
        || lower.contains("vram")
        || lower.contains("failed to allocate")
        || lower.contains("not enough memory")
}

fn stderr_suggests_bind_error(stderr: &str) -> bool {
    let lower = stderr.to_ascii_lowercase();
    lower.contains("address already in use")
        || lower.contains("port already in use")
        || lower.contains("wsaeaddrinuse")
        || lower.contains("eaddrinuse")
        || lower.contains("failed to bind")
        || lower.contains("unable to bind")
        || lower.contains("could not bind")
        || lower.contains("couldn't bind")
        || lower.contains("bind failed")
        || lower.contains("bind:")
        || lower.contains("failed to listen")
}

fn drain_stderr_reader<R: std::io::Read>(reader: R, tail_ref: Arc<Mutex<String>>) {
    let mut reader = BufReader::new(reader);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                let line = String::from_utf8_lossy(&buf);
                if let Ok(mut guard) = tail_ref.lock() {
                    guard.push_str(&line);
                    if guard.len() > MAX_STDERR_TAIL_BYTES {
                        let excess = guard.len() - MAX_STDERR_TAIL_BYTES;
                        let cut = guard
                            .char_indices()
                            .find(|(idx, _)| *idx >= excess)
                            .map(|(idx, _)| idx)
                            .unwrap_or(guard.len());
                        guard.drain(..cut);
                    }
                }
            }
        }
    }
}

impl LlamaServerProcess {
    fn from_spawned(
        child: Child,
        base_url: String,
        port: u16,
        active_gpu_layers: i32,
        stderr_tail: Arc<Mutex<String>>,
        stderr_thread: Option<std::thread::JoinHandle<()>>,
        #[cfg(windows)] job: Option<win_job::WinJobObject>,
        #[cfg(windows)] job_assigned: bool,
    ) -> Self {
        Self {
            child,
            base_url,
            port,
            active_gpu_layers,
            stderr_tail,
            stderr_thread,
            #[cfg(windows)]
            job,
            #[cfg(windows)]
            job_assigned,
            shut_down: false,
        }
    }

    pub async fn start(cfg: LlamaServerConfig) -> Result<Self, AppError> {
        let _ = build_loopback_base_url(&cfg.host, 8080)?;

        if !cfg.server_exe.is_file() {
            return Err(TranslateError::ServerUnavailable(format!(
                "llama-server executable not found at {}",
                cfg.server_exe.display()
            ))
            .into());
        }
        if !cfg.model_path.is_file() {
            return Err(TranslateError::ServerUnavailable(format!(
                "GGUF model not found at {}",
                cfg.model_path.display()
            ))
            .into());
        }

        let health_client = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_millis(200))
            .timeout(Duration::from_millis(800))
            .build()
            .map_err(|e| {
                TranslateError::ServerUnavailable(format!(
                    "Failed to build loopback health HTTP client: {e}"
                ))
            })?;

        if cfg.gpu_layers != 0 {
            match Self::spawn_and_wait_healthy(&cfg, cfg.gpu_layers, &health_client).await {
                Ok(proc) => return Ok(proc),
                Err(gpu_err) => {
                    if cfg.gpu_layers >= 99 && error_suggests_gpu_oom(&gpu_err) {
                        tracing::warn!(
                            "llama-server startup with -ngl {} hit GPU/VRAM error ({gpu_err}); trying auto-fit (omitting -ngl) before CPU fallback",
                            cfg.gpu_layers
                        );
                        match Self::spawn_and_wait_healthy(&cfg, -1, &health_client).await {
                            Ok(proc) => return Ok(proc),
                            Err(fit_err) => {
                                tracing::warn!(
                                    "llama-server auto-fit fallback failed ({fit_err}); falling back to CPU (-ngl 0)"
                                );
                            }
                        }
                    } else {
                        tracing::warn!(
                            "llama-server startup with -ngl {} failed ({gpu_err}); falling back to CPU (-ngl 0)",
                            cfg.gpu_layers
                        );
                    }
                }
            }
        }

        Self::spawn_and_wait_healthy(&cfg, 0, &health_client).await
    }

    async fn spawn_and_wait_healthy(
        cfg: &LlamaServerConfig,
        gpu_layers: i32,
        client: &reqwest::Client,
    ) -> Result<Self, AppError> {
        let max_port_attempts = if cfg.port == 0 { 2 } else { 1 };
        let mut last_err: Option<AppError> = None;

        for attempt in 0..max_port_attempts {
            let port = if cfg.port != 0 {
                cfg.port
            } else {
                allocate_ephemeral_loopback_port()?
            };

            match Self::spawn_on_port_and_wait(cfg, port, gpu_layers, client).await {
                Ok(proc) => return Ok(proc),
                Err(SpawnAttemptError::EarlyExit { err, is_bind_error }) => {
                    let can_retry_port =
                        cfg.port == 0 && is_bind_error && attempt + 1 < max_port_attempts;
                    last_err = Some(err);
                    if !can_retry_port {
                        break;
                    }
                }
                Err(SpawnAttemptError::TimeoutOrFatal(err)) => {
                    last_err = Some(err);
                    break;
                }
            }
        }

        Err(last_err.unwrap_or_else(|| {
            TranslateError::ServerUnavailable("Failed to start llama-server".to_string()).into()
        }))
    }

    async fn spawn_on_port_and_wait(
        cfg: &LlamaServerConfig,
        port: u16,
        gpu_layers: i32,
        client: &reqwest::Client,
    ) -> Result<Self, SpawnAttemptError> {
        let base_url = build_loopback_base_url(&cfg.host, port)
            .map_err(|e| SpawnAttemptError::TimeoutOrFatal(e.into()))?;
        let health_url = format!("{base_url}/health");
        validate_loopback_endpoint(&health_url)
            .map_err(|e| SpawnAttemptError::TimeoutOrFatal(e.into()))?;

        let args = cfg.build_command_args(port, gpu_layers);
        let child_path =
            build_child_path_env(&cfg.dll_search_dirs, std::env::var_os("PATH").as_deref())
                .map_err(|e| SpawnAttemptError::TimeoutOrFatal(e.into()))?;

        let mut cmd = Command::new(&cfg.server_exe);
        cmd.args(&args)
            .env("PATH", child_path)
            .env_remove("HTTP_PROXY")
            .env_remove("HTTPS_PROXY")
            .env_remove("ALL_PROXY")
            .env_remove("http_proxy")
            .env_remove("https_proxy")
            .env_remove("all_proxy")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW_FLAG);
        }

        #[cfg(windows)]
        let pre_job = win_job::WinJobObject::create_kill_on_close();

        let mut child = cmd.spawn().map_err(|e| {
            SpawnAttemptError::TimeoutOrFatal(
                TranslateError::ServerUnavailable(format!(
                    "Failed to spawn {}: {e}",
                    cfg.server_exe.display()
                ))
                .into(),
            )
        })?;

        #[cfg(windows)]
        let (job, job_assigned) = match pre_job {
            Ok(j) => match j.assign_child(&child) {
                Ok(()) => (Some(j), true),
                Err(e) => {
                    if matches!(child.try_wait(), Ok(None)) {
                        tracing::warn!(
                            pid = child.id(),
                            error = %e,
                            "AssignProcessToJobObject failed; will fall back to taskkill on shutdown"
                        );
                    }
                    (None, false)
                }
            },
            Err(e) => {
                tracing::warn!(
                    pid = child.id(),
                    error = %e,
                    "CreateJobObjectW failed; will fall back to taskkill on shutdown"
                );
                (None, false)
            }
        };

        let stderr_tail = Arc::new(Mutex::new(String::new()));
        let stderr_thread = child.stderr.take().map(|stderr| {
            let tail_ref = Arc::clone(&stderr_tail);
            std::thread::spawn(move || drain_stderr_reader(stderr, tail_ref))
        });

        let mut proc = Self::from_spawned(
            child,
            base_url,
            port,
            gpu_layers,
            stderr_tail,
            stderr_thread,
            #[cfg(windows)]
            job,
            #[cfg(windows)]
            job_assigned,
        );

        let deadline = Instant::now() + cfg.startup_timeout;
        loop {
            if let Some(status) = proc.child.try_wait().map_err(|e| {
                SpawnAttemptError::TimeoutOrFatal(
                    TranslateError::ServerUnavailable(format!(
                        "Failed to poll llama-server status: {e}"
                    ))
                    .into(),
                )
            })? {
                let tail = proc.finish_early_exit().await;
                let is_bind_error = stderr_suggests_bind_error(&tail);
                return Err(SpawnAttemptError::EarlyExit {
                    err: TranslateError::ServerUnavailable(format!(
                        "llama-server exited early with {status} (-ngl {gpu_layers}): {tail}"
                    ))
                    .into(),
                    is_bind_error,
                });
            }

            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let probe_budget = deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(800));

            validate_loopback_endpoint(&health_url)
                .map_err(|e| SpawnAttemptError::TimeoutOrFatal(e.into()))?;

            let mut exit_poll = tokio::time::interval(Duration::from_millis(30));
            exit_poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            exit_poll.tick().await;

            let send_fut = tokio::time::timeout(probe_budget, client.get(&health_url).send());
            tokio::pin!(send_fut);

            let mut probe_finished = false;
            loop {
                tokio::select! {
                    biased;
                    res = &mut send_fut => {
                        probe_finished = true;
                        if let Ok(Ok(resp)) = res && resp.status().is_success() {
                            return Ok(proc);
                        }
                        break;
                    }
                    _ = exit_poll.tick() => {
                        if let Some(status) = proc.child.try_wait().map_err(|e| {
                            SpawnAttemptError::TimeoutOrFatal(
                                TranslateError::ServerUnavailable(format!(
                                    "Failed to poll llama-server status: {e}"
                                ))
                                .into(),
                            )
                        })? {
                            let tail = proc.finish_early_exit().await;
                            let is_bind_error = stderr_suggests_bind_error(&tail);
                            return Err(SpawnAttemptError::EarlyExit {
                                err: TranslateError::ServerUnavailable(format!(
                                    "llama-server exited early with {status} (-ngl {gpu_layers}): {tail}"
                                ))
                                .into(),
                                is_bind_error,
                            });
                        }
                        if Instant::now() >= deadline {
                            break;
                        }
                    }
                }
            }

            if !probe_finished && Instant::now() >= deadline {
                break;
            }

            let sleep_for = deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(50));
            if !sleep_for.is_zero() {
                tokio::time::sleep(sleep_for).await;
            }
        }

        proc.shutdown();
        let tail = proc.stderr_tail();
        Err(SpawnAttemptError::TimeoutOrFatal(
            TranslateError::ServerUnavailable(format!(
                "Timed out waiting for llama-server /health at {health_url} after {}s: {tail}",
                cfg.startup_timeout.as_secs()
            ))
            .into(),
        ))
    }

    async fn finish_early_exit(&mut self) -> String {
        if !self.shut_down {
            self.shut_down = true;
            #[cfg(windows)]
            if let Some(job) = self.job.take() {
                job.terminate_and_close();
            }
            if matches!(self.child.try_wait(), Ok(None)) {
                #[cfg(windows)]
                if !self.job_assigned {
                    win_job::run_taskkill_tree_fallback(self.child.id());
                }
                let _ = self.child.kill();
            }
            let _ = self.child.wait();
            if let Some(handle) = self.stderr_thread.take() {
                let deadline = Instant::now() + Duration::from_millis(2000);
                while !handle.is_finished() && Instant::now() < deadline {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                if handle.is_finished() {
                    let _ = handle.join();
                }
            }
        }
        self.stderr_tail()
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn active_gpu_layers(&self) -> i32 {
        self.active_gpu_layers
    }

    pub fn stderr_tail(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|g| g.trim().to_string())
            .unwrap_or_default()
    }

    pub fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub fn shutdown(&mut self) {
        if self.shut_down {
            return;
        }
        self.shut_down = true;

        #[cfg(windows)]
        if let Some(job) = self.job.take() {
            job.terminate_and_close();
        }

        if matches!(self.child.try_wait(), Ok(None)) {
            #[cfg(windows)]
            if !self.job_assigned {
                win_job::run_taskkill_tree_fallback(self.child.id());
            }
            let _ = self.child.kill();
        }
        let _ = self.child.wait();

        if let Some(handle) = self.stderr_thread.take() {
            let deadline = Instant::now() + Duration::from_millis(250);
            while !handle.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            if handle.is_finished() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for LlamaServerProcess {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    static CMD_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), nanos))
    }

    #[test]
    fn from_runtime_returns_missing_asset_when_empty() {
        let root = unique_temp_dir("lmt_llama_missing");
        std::fs::create_dir_all(&root).unwrap();
        let mut cfg = AppConfig::from_base_dir(root.clone());
        // Force explicit bogus path so preinstalled user llama-server is not picked up unless present on PATH
        cfg.llama_server_path = Some(root.join("nonexistent_llama_server.exe"));

        // If PATH happens to have no llama-server.exe, from_runtime errors cleanly with MissingAsset
        // Note: discover_llama_server_with checks Unsloth path as fallback #4, so if Unsloth llama-server
        // is installed on the host machine, model_path will still be MissingAsset because models_dir is empty.
        let res = LlamaServerConfig::from_runtime(&cfg);
        assert!(
            matches!(res, Err(AppError::Runtime(RuntimeError::MissingAsset { .. }))),
            "expected RuntimeError::MissingAsset, got {res:?}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn from_runtime_discovers_gguf_by_priority_and_fallback() {
        let root = unique_temp_dir("lmt_llama_priority");
        let llama_dir = root.join("runtime").join("llama");
        let translate_dir = root.join("models").join("translate");
        std::fs::create_dir_all(&llama_dir).unwrap();
        std::fs::create_dir_all(&translate_dir).unwrap();

        let fake_exe = llama_dir.join("llama-server.exe");
        std::fs::write(&fake_exe, b"MZ").unwrap();

        let custom_gguf = translate_dir.join("custom-model.gguf");
        std::fs::write(&custom_gguf, b"gguf").unwrap();

        let mut cfg = AppConfig::from_base_dir(root.clone());
        cfg.llama_server_path = Some(fake_exe.clone());
        let resolved1 = LlamaServerConfig::from_runtime(&cfg).unwrap();
        assert_eq!(resolved1.server_exe, fake_exe);
        assert_eq!(resolved1.model_path, custom_gguf);
        assert_eq!(resolved1.gpu_layers, 99);

        let hy_1_8 = translate_dir.join("Hy-MT3-1.8B-Q4_K_M.gguf");
        std::fs::write(&hy_1_8, b"gguf18").unwrap();
        let resolved2 = LlamaServerConfig::from_runtime(&cfg).unwrap();
        assert_eq!(resolved2.model_path, hy_1_8);

        let hy_7 = translate_dir.join("Hy-MT3-7B-Q4_K_M.gguf");
        std::fs::write(&hy_7, b"gguf7").unwrap();
        cfg.prefer_gpu = false;
        let resolved3 = LlamaServerConfig::from_runtime(&cfg).unwrap();
        assert_eq!(resolved3.model_path, hy_7);
        assert_eq!(resolved3.gpu_layers, 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn command_args_and_path_env_prepend_dll_dirs() {
        let cfg = LlamaServerConfig {
            server_exe: PathBuf::from(r"C:\runtime\llama-server.exe"),
            model_path: PathBuf::from(r"C:\models\hy.gguf"),
            dll_search_dirs: vec![PathBuf::from(r"C:\torch\lib")],
            host: "127.0.0.1".to_string(),
            port: 18080,
            ctx_size: 4096,
            gpu_layers: 99,
            threads: Some(8),
            startup_timeout: Duration::from_secs(30),
        };

        let args = cfg.build_command_args(18080, 99);
        assert!(args.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
        assert!(args.windows(2).any(|w| w == ["--port", "18080"]));
        assert!(args.windows(2).any(|w| w == ["-ngl", "99"]));
        assert!(args.windows(2).any(|w| w == ["--ctx-size", "4096"]));
        assert!(args.contains(&"--no-webui".to_string()));
        assert!(args.windows(2).any(|w| w == ["-t", "8"]));

        let existing = std::env::join_paths([PathBuf::from(r"C:\Windows\System32")]).unwrap();
        let built = build_child_path_env(
            &[
                PathBuf::from(r"C:\torch\lib"),
                PathBuf::from(r"C:\Windows\System32"),
            ],
            Some(&existing),
        )
        .unwrap();
        let split: Vec<PathBuf> = std::env::split_paths(&built).collect();
        assert_eq!(split[0], PathBuf::from(r"C:\torch\lib"));
        assert_eq!(split[1], PathBuf::from(r"C:\Windows\System32"));
        assert_eq!(split.len(), 2);
    }

    #[test]
    fn allocate_ephemeral_loopback_port_returns_nonzero() {
        let p1 = allocate_ephemeral_loopback_port().unwrap();
        let p2 = allocate_ephemeral_loopback_port().unwrap();
        assert!(p1 > 0);
        assert!(p2 > 0);
    }

    #[cfg(windows)]
    mod win_test_helpers {
        use std::ffi::c_void;

        use super::super::win_job::WinJobObject;

        const JOB_OBJECT_BASIC_PROCESS_ID_LIST_CLASS: u32 = 3;
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        const SYNCHRONIZE: u32 = 0x0010_0000;
        const WAIT_OBJECT_0: u32 = 0;
        const STILL_ACTIVE: u32 = 259;

        #[repr(C)]
        struct JobObjectBasicProcessIdList {
            number_of_assigned_processes: u32,
            number_of_process_ids_in_list: u32,
            process_id_list: [usize; 64],
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn QueryInformationJobObject(
                h_job: *mut c_void,
                job_object_information_class: u32,
                lp_job_object_information: *mut c_void,
                cb_job_object_information_length: u32,
                lp_return_length: *mut u32,
            ) -> i32;
            fn OpenProcess(
                dw_desired_access: u32,
                b_inherit_handle: i32,
                dw_process_id: u32,
            ) -> *mut c_void;
            fn WaitForSingleObject(h_handle: *mut c_void, dw_milliseconds: u32) -> u32;
            fn GetExitCodeProcess(h_process: *mut c_void, lp_exit_code: *mut u32) -> i32;
            fn CloseHandle(h_object: *mut c_void) -> i32;
        }

        pub(super) fn query_job_pids(job: &WinJobObject) -> Vec<u32> {
            let mut list = JobObjectBasicProcessIdList {
                number_of_assigned_processes: 0,
                number_of_process_ids_in_list: 0,
                process_id_list: [0usize; 64],
            };
            let ok = unsafe {
                QueryInformationJobObject(
                    job.handle.as_ptr(),
                    JOB_OBJECT_BASIC_PROCESS_ID_LIST_CLASS,
                    (&mut list as *mut JobObjectBasicProcessIdList).cast::<c_void>(),
                    std::mem::size_of::<JobObjectBasicProcessIdList>() as u32,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Vec::new();
            }
            let count = (list.number_of_process_ids_in_list as usize).min(list.process_id_list.len());
            list.process_id_list[..count]
                .iter()
                .filter_map(|&pid| u32::try_from(pid).ok())
                .collect()
        }

        pub(super) fn assert_pid_exited(pid: u32) {
            let handle =
                unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, 0, pid) };
            if handle.is_null() {
                return;
            }
            let wait_res = unsafe { WaitForSingleObject(handle, 1500) };
            let mut exit_code: u32 = 0;
            let got_code = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
            unsafe {
                CloseHandle(handle);
            }
            assert_eq!(
                wait_res, WAIT_OBJECT_0,
                "PID {pid} did not exit within 1500ms after Job Object termination (wait_res={wait_res})"
            );
            assert!(
                got_code != 0 && exit_code != STILL_ACTIVE,
                "PID {pid} still active after termination (got_code={got_code}, exit_code={exit_code})"
            );
        }
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn win_job_struct_layouts_match_x64_abi() {
        assert_eq!(
            std::mem::size_of::<win_job::JobObjectBasicLimitInformation>(),
            64
        );
        assert_eq!(std::mem::size_of::<win_job::IoCounters>(), 48);
        assert_eq!(
            std::mem::size_of::<win_job::JobObjectExtendedLimitInformation>(),
            144
        );
    }

    #[tokio::test]
    async fn process_drop_kills_child_tree_and_early_exit_falls_back_cleanly() {
        let _cmd_guard = CMD_TEST_LOCK.lock().await;
        // Part 1: Drop kills an entire process tree (cmd.exe -> ping.exe) via Windows Job Object.
        let tree_root = unique_temp_dir("lmt_llama_tree_kill");
        std::fs::create_dir_all(&tree_root).unwrap();
        let tree_hang = tree_root.join("tree_hang.cmd");
        std::fs::write(&tree_hang, "@echo off\r\nping -n 30 127.0.0.1 > nul\r\n").unwrap();

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;

            let job = win_job::WinJobObject::create_kill_on_close()
                .expect("CreateJobObjectW should succeed");
            let child = Command::new(&tree_hang)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW_FLAG)
                .spawn()
                .expect("tree_hang.cmd should spawn on Windows");
            job.assign_child(&child)
                .expect("AssignProcessToJobObject should succeed");

            let mut proc = LlamaServerProcess::from_spawned(
                child,
                "http://127.0.0.1:1".to_string(),
                1,
                0,
                Arc::new(Mutex::new(String::new())),
                None,
                Some(job),
                true,
            );
            assert!(proc.is_running());

            let poll_deadline = Instant::now() + Duration::from_secs(15);
            let mut job_pids = Vec::new();
            while Instant::now() < poll_deadline {
                if let Some(ref j) = proc.job {
                    job_pids = win_test_helpers::query_job_pids(j);
                    if job_pids.len() >= 2 {
                        break;
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            assert!(
                job_pids.len() >= 2,
                "expected both cmd.exe and child PING.EXE in Job Object, got {job_pids:?}"
            );

            drop(proc);
            for pid in job_pids {
                win_test_helpers::assert_pid_exited(pid);
            }
        }
        let _ = std::fs::remove_dir_all(&tree_root);

        // Part 2: Early non-zero exit with gpu_layers=99 falls back to -ngl 0 well before 60s timeout.
        let root = unique_temp_dir("lmt_llama_fallback");
        std::fs::create_dir_all(&root).unwrap();
        let fake_exe = root.join("fake_llama.cmd");
        let attempts_log = root.join("attempts.log");
        let fake_model = root.join("fake.gguf");
        std::fs::write(&fake_model, b"gguf").unwrap();
        std::fs::write(
            &fake_exe,
            format!(
                "@echo off\r\necho %*>>\"{}\"\r\necho simulated gpu failure 1>&2\r\nexit /b 1\r\n",
                attempts_log.display()
            ),
        )
        .unwrap();

        let cfg = LlamaServerConfig {
            server_exe: fake_exe,
            model_path: fake_model,
            dll_search_dirs: Vec::new(),
            host: "127.0.0.1".to_string(),
            port: 0,
            ctx_size: 2048,
            gpu_layers: 99,
            threads: None,
            startup_timeout: Duration::from_secs(60),
        };

        let started = Instant::now();
        let err = LlamaServerProcess::start(cfg).await.err().unwrap();
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(30),
            "expected early-exit fallback well before 60s timeout (<30s), took {elapsed:?}"
        );

        let log_contents = std::fs::read_to_string(&attempts_log).unwrap();
        let lines: Vec<&str> = log_contents.lines().collect();
        assert_eq!(
            lines.len(),
            2,
            "expected 2 attempts (-ngl 99 then -ngl 0), got:\n{log_contents}"
        );
        assert!(
            lines[0].contains("-ngl 99"),
            "expected first attempt to pass -ngl 99, got: {}",
            lines[0]
        );
        assert!(
            lines[1].contains("-ngl 0"),
            "expected second attempt to pass -ngl 0, got: {}",
            lines[1]
        );

        match err {
            AppError::Translate(TranslateError::ServerUnavailable(msg)) => {
                assert!(
                    msg.contains("llama-server exited early"),
                    "expected early exit message, got: {msg}"
                );
                assert!(
                    msg.contains("(-ngl 0)"),
                    "expected final -ngl 0 context in error, got: {msg}"
                );
                assert!(
                    msg.contains("simulated gpu failure"),
                    "expected stderr tail in error, got: {msg}"
                );
            }
            other => panic!("expected ServerUnavailable, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn startup_timeout_does_not_retry_ephemeral_port() {
        let _cmd_guard = CMD_TEST_LOCK.lock().await;
        let root = unique_temp_dir("lmt_llama_timeout");
        std::fs::create_dir_all(&root).unwrap();
        let hang_exe = root.join("hang_llama.cmd");
        let attempts_log = root.join("attempts.log");
        let fake_model = root.join("fake.gguf");
        std::fs::write(&fake_model, b"gguf").unwrap();
        std::fs::write(
            &hang_exe,
            format!(
                "@echo off\r\nif \"%~1\"==\"--warmup\" (\r\n  ping -n 1 127.0.0.1 > nul\r\n  exit /b 0\r\n)\r\necho %*>>\"{}\"\r\nping -n 30 127.0.0.1 > nul\r\n",
                attempts_log.display()
            ),
        )
        .unwrap();

        let mut warmup_cmd = Command::new(&hang_exe);
        warmup_cmd
            .arg("--warmup")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            warmup_cmd.creation_flags(CREATE_NO_WINDOW_FLAG);
        }
        let warmup = warmup_cmd
            .status()
            .expect("warmup invocation of hang_llama.cmd should execute");
        assert!(
            warmup.success(),
            "warmup invocation of hang_llama.cmd failed: {warmup}"
        );

        let cfg = LlamaServerConfig {
            server_exe: hang_exe,
            model_path: fake_model,
            dll_search_dirs: Vec::new(),
            host: "127.0.0.1".to_string(),
            port: 0,
            ctx_size: 2048,
            gpu_layers: 0,
            threads: None,
            startup_timeout: Duration::from_secs(5),
        };

        let started = Instant::now();
        let err = LlamaServerProcess::start(cfg).await.err().unwrap();
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_millis(4800) && elapsed < Duration::from_secs(9),
            "expected single ~5s startup_timeout without 2x port retry (<9s), took {elapsed:?}"
        );

        let log_contents = std::fs::read_to_string(&attempts_log).unwrap_or_else(|e| {
            panic!(
                "failed to read attempts log at {} after {elapsed:?}: {e}",
                attempts_log.display()
            )
        });
        assert_eq!(
            log_contents.lines().count(),
            1,
            "expected exactly 1 spawn attempt on startup timeout, got:\n{log_contents}"
        );

        match err {
            AppError::Translate(TranslateError::ServerUnavailable(msg)) => {
                assert!(
                    msg.contains("Timed out waiting for llama-server /health"),
                    "expected timeout message, got: {msg}"
                );
            }
            other => panic!("expected ServerUnavailable timeout, got {other:?}"),
        }

        assert!(
            std::fs::remove_dir_all(&root).is_ok(),
            "expected clean temp dir removal with no lingering child processes"
        );
    }

    #[tokio::test]
    async fn early_exit_retries_ephemeral_port_only_on_bind_error() {
        let _cmd_guard = CMD_TEST_LOCK.lock().await;
        let root = unique_temp_dir("lmt_llama_bind_retry");
        std::fs::create_dir_all(&root).unwrap();
        let fake_model = root.join("fake.gguf");
        std::fs::write(&fake_model, b"gguf").unwrap();

        // Case A: non-bind early exit with port == 0 must NOT retry a second port.
        let non_bind_exe = root.join("non_bind_fail.cmd");
        let non_bind_log = root.join("non_bind_attempts.txt");
        std::fs::write(
            &non_bind_exe,
            format!(
                "@echo off\r\necho attempt>>\"{}\"\r\necho model file corrupted 1>&2\r\nexit /b 1\r\n",
                non_bind_log.display()
            ),
        )
        .unwrap();

        let cfg_non_bind = LlamaServerConfig {
            server_exe: non_bind_exe,
            model_path: fake_model.clone(),
            dll_search_dirs: Vec::new(),
            host: "127.0.0.1".to_string(),
            port: 0,
            ctx_size: 2048,
            gpu_layers: 0,
            threads: None,
            startup_timeout: Duration::from_secs(60),
        };

        let started = Instant::now();
        let err = LlamaServerProcess::start(cfg_non_bind).await.err().unwrap();
        assert!(started.elapsed() < Duration::from_secs(30));
        assert!(matches!(
            err,
            AppError::Translate(TranslateError::ServerUnavailable(_))
        ));
        let attempts_non_bind = std::fs::read_to_string(&non_bind_log).unwrap();
        assert_eq!(
            attempts_non_bind.lines().count(),
            1,
            "non-bind error should only attempt 1 port, got:\n{attempts_non_bind}"
        );

        // Case B: bind error on attempt 1 with port == 0 retries a second ephemeral port.
        let bind_exe = root.join("bind_fail.cmd");
        let bind_marker = root.join("bind_seen.txt");
        let bind_log = root.join("bind_attempts.txt");
        std::fs::write(
            &bind_exe,
            format!(
                "@echo off\r\necho attempt>>\"{log}\"\r\nif exist \"{marker}\" (\r\n  echo second port attempt failed 1>&2\r\n  exit /b 2\r\n)\r\necho first>\"{marker}\"\r\necho failed to bind: address already in use 1>&2\r\nexit /b 1\r\n",
                log = bind_log.display(),
                marker = bind_marker.display()
            ),
        )
        .unwrap();

        let cfg_bind = LlamaServerConfig {
            server_exe: bind_exe,
            model_path: fake_model.clone(),
            dll_search_dirs: Vec::new(),
            host: "127.0.0.1".to_string(),
            port: 0,
            ctx_size: 2048,
            gpu_layers: 0,
            threads: None,
            startup_timeout: Duration::from_secs(60),
        };

        let started_bind = Instant::now();
        let err_bind = LlamaServerProcess::start(cfg_bind).await.err().unwrap();
        assert!(started_bind.elapsed() < Duration::from_secs(30));
        let attempts_bind = std::fs::read_to_string(&bind_log).unwrap();
        assert_eq!(
            attempts_bind.lines().count(),
            2,
            "bind error should retry a second ephemeral port, got:\n{attempts_bind}"
        );
        match err_bind {
            AppError::Translate(TranslateError::ServerUnavailable(msg)) => {
                assert!(
                    msg.contains("second port attempt failed"),
                    "expected 2nd attempt stderr, got: {msg}"
                );
            }
            other => panic!("expected ServerUnavailable, got {other:?}"),
        }

        // Case C: non-socket "binding" wording must NOT trigger a port retry.
        let tensor_bind_exe = root.join("tensor_bind_fail.cmd");
        let tensor_bind_log = root.join("tensor_bind_attempts.txt");
        std::fs::write(
            &tensor_bind_exe,
            format!(
                "@echo off\r\necho attempt>>\"{}\"\r\necho tensor binding failed for layer 0 1>&2\r\nexit /b 1\r\n",
                tensor_bind_log.display()
            ),
        )
        .unwrap();

        let cfg_tensor = LlamaServerConfig {
            server_exe: tensor_bind_exe,
            model_path: fake_model,
            dll_search_dirs: Vec::new(),
            host: "127.0.0.1".to_string(),
            port: 0,
            ctx_size: 2048,
            gpu_layers: 0,
            threads: None,
            startup_timeout: Duration::from_secs(60),
        };

        let started_tensor = Instant::now();
        let err_tensor = LlamaServerProcess::start(cfg_tensor).await.err().unwrap();
        assert!(started_tensor.elapsed() < Duration::from_secs(30));
        assert!(matches!(
            err_tensor,
            AppError::Translate(TranslateError::ServerUnavailable(_))
        ));
        let attempts_tensor = std::fs::read_to_string(&tensor_bind_log).unwrap();
        assert_eq!(
            attempts_tensor.lines().count(),
            1,
            "tensor binding wording must not trigger port retry, got:\n{attempts_tensor}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn start_succeeds_against_mock_health_and_drop_cleans_up_tree() {
        let _cmd_guard = CMD_TEST_LOCK.lock().await;
        use crate::translate::client::LlamaCppClient;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(405))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&server)
            .await;

        let port = server
            .uri()
            .rsplit(':')
            .next()
            .and_then(|p| p.trim_end_matches('/').parse::<u16>().ok())
            .expect("wiremock URI should expose port");

        let root = unique_temp_dir("lmt_llama_mock_health");
        std::fs::create_dir_all(&root).unwrap();
        let hang_exe = root.join("hang_llama.cmd");
        let fake_model = root.join("fake.gguf");
        std::fs::write(&fake_model, b"gguf").unwrap();
        std::fs::write(&hang_exe, "@echo off\r\nping -n 30 127.0.0.1 > nul\r\n").unwrap();

        let cfg = LlamaServerConfig {
            server_exe: hang_exe,
            model_path: fake_model,
            dll_search_dirs: Vec::new(),
            host: "127.0.0.1".to_string(),
            port,
            ctx_size: 2048,
            gpu_layers: 0,
            threads: None,
            startup_timeout: Duration::from_secs(30),
        };

        let mut proc = LlamaServerProcess::start(cfg)
            .await
            .expect("LlamaServerProcess::start should succeed against mock /health");
        assert!(proc.is_running());
        assert_eq!(proc.base_url(), server.uri());

        #[cfg(windows)]
        let job_pids = {
            let poll_deadline = Instant::now() + Duration::from_secs(15);
            let mut pids = Vec::new();
            while Instant::now() < poll_deadline {
                if let Some(ref j) = proc.job {
                    pids = win_test_helpers::query_job_pids(j);
                    if pids.len() >= 2 {
                        break;
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            assert!(
                pids.len() >= 2,
                "expected cmd.exe and PING.EXE inside Job Object, got {pids:?}"
            );
            pids
        };

        let client = LlamaCppClient::from_server(proc, 30)
            .expect("LlamaCppClient::from_server should succeed");
        assert_eq!(client.endpoint_base(), server.uri());
        drop(client);

        #[cfg(windows)]
        for pid in job_pids {
            win_test_helpers::assert_pid_exited(pid);
        }

        assert!(
            std::fs::remove_dir_all(&root).is_ok(),
            "expected clean temp dir removal after client/server drop"
        );
    }

    #[test]
    fn stderr_drain_handles_non_utf8_and_bind_detection() {
        let raw: &[u8] = b"bad bytes: \xff\xfe\nrecovered line\n";
        let tail = Arc::new(Mutex::new(String::new()));
        drain_stderr_reader(std::io::Cursor::new(raw), Arc::clone(&tail));
        let collected = tail.lock().unwrap().clone();
        assert!(collected.contains("bad bytes:"));
        assert!(collected.contains("recovered line"));

        assert!(stderr_suggests_bind_error("listen tcp 127.0.0.1:8080: bind: WSAEADDRINUSE"));
        assert!(stderr_suggests_bind_error("Failed to bind port 8080: Address already in use"));
        assert!(!stderr_suggests_bind_error("CUDA out of memory while loading model"));
        assert!(!stderr_suggests_bind_error("tensor binding failed for layer 0"));
        assert!(!stderr_suggests_bind_error("vulkan bindless descriptor error"));
    }

    #[tokio::test]
    async fn oom_error_with_max_gpu_layers_tries_autofit_before_cpu() {
        let _cmd_guard = CMD_TEST_LOCK.lock().await;
        let root = unique_temp_dir("lmt_llama_oom_autofit");
        std::fs::create_dir_all(&root).unwrap();
        let fake_exe = root.join("oom_llama.cmd");
        let attempts_log = root.join("attempts.log");
        let fake_model = root.join("fake.gguf");
        std::fs::write(&fake_model, b"gguf").unwrap();
        std::fs::write(
            &fake_exe,
            format!(
                "@echo off\r\necho %*>>\"{}\"\r\necho CUDA out of memory 1>&2\r\nexit /b 1\r\n",
                attempts_log.display()
            ),
        )
        .unwrap();

        let cfg = LlamaServerConfig {
            server_exe: fake_exe,
            model_path: fake_model,
            dll_search_dirs: Vec::new(),
            host: "127.0.0.1".to_string(),
            port: 0,
            ctx_size: 2048,
            gpu_layers: 99,
            threads: None,
            startup_timeout: Duration::from_secs(60),
        };

        assert!(!cfg.build_command_args(18080, -1).contains(&"-ngl".to_string()));

        let err = LlamaServerProcess::start(cfg).await.err().unwrap();
        assert!(matches!(
            err,
            AppError::Translate(TranslateError::ServerUnavailable(_))
        ));

        let log_contents = std::fs::read_to_string(&attempts_log).unwrap();
        let lines: Vec<&str> = log_contents.lines().collect();
        assert_eq!(
            lines.len(),
            3,
            "expected 3 attempts (-ngl 99 -> auto-fit without -ngl -> -ngl 0), got:\n{log_contents}"
        );
        assert!(lines[0].contains("-ngl 99"), "line 0: {}", lines[0]);
        assert!(!lines[1].contains("-ngl"), "line 1 should omit -ngl: {}", lines[1]);
        assert!(lines[2].contains("-ngl 0"), "line 2: {}", lines[2]);

        let _ = std::fs::remove_dir_all(&root);
    }
}
