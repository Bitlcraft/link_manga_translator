use std::collections::HashSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use ort::environment::Environment;
use ort::ep::{self, ExecutionProvider};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

use crate::core::{
    config::AppConfig,
    error::{AppError, OcrError},
};
use crate::runtime::{RuntimeManager, collect_ort_dll_search_dirs};

static ORT_ENV: OnceLock<Environment> = OnceLock::new();
static ORT_INIT_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveProvider {
    Cuda,
    DirectMl,
    Cpu,
}

impl ActiveProvider {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cuda => "CUDAExecutionProvider",
            Self::DirectMl => "DmlExecutionProvider",
            Self::Cpu => "CPUExecutionProvider",
        }
    }
}

pub struct OrtSessionHandle {
    session: Mutex<Session>,
    provider: ActiveProvider,
    model_path: PathBuf,
}

impl OrtSessionHandle {
    pub fn load(
        env: &Environment,
        model_path: &Path,
        prefer_gpu: bool,
        intra_threads: usize,
    ) -> Result<Self, AppError> {
        if !model_path.is_file() {
            return Err(AppError::Ocr(OcrError::ModelMissing(format!(
                "ONNX model file not found: {}",
                model_path.display()
            ))));
        }

        let threads = intra_threads.max(1);
        let mut attempts: Vec<(ActiveProvider, Vec<ep::ExecutionProviderDispatch>)> = Vec::new();

        if prefer_gpu {
            if ep::CUDA::is_available().unwrap_or(false) {
                attempts.push((
                    ActiveProvider::Cuda,
                    vec![
                        ep::CUDA::default()
                            .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic)
                            .build()
                            .error_on_failure(),
                        ep::CPU::default().build(),
                    ],
                ));
            }
            if ep::DirectML::is_available().unwrap_or(false) {
                attempts.push((
                    ActiveProvider::DirectMl,
                    vec![
                        ep::DirectML::default().build().error_on_failure(),
                        ep::CPU::default().build(),
                    ],
                ));
            }
        }
        attempts.push((ActiveProvider::Cpu, vec![ep::CPU::default().build()]));

        let mut last_err: Option<String> = None;
        for (provider, eps) in attempts {
            let attempt_res: Result<Session, ort::Error> = (|| {
                let mut builder = Session::builder(env)?
                    .with_optimization_level(GraphOptimizationLevel::Level3)?
                    .with_intra_threads(threads)?
                    .with_execution_providers(eps)?;
                builder.commit_from_file(model_path)
            })();

            match attempt_res {
                Ok(session) => {
                    tracing::debug!(
                        provider = provider.as_str(),
                        model = %model_path.display(),
                        "Loaded ONNX session"
                    );
                    return Ok(Self {
                        session: Mutex::new(session),
                        provider,
                        model_path: model_path.to_path_buf(),
                    });
                }
                Err(err) => {
                    let msg = err.to_string();
                    if provider != ActiveProvider::Cpu {
                        tracing::warn!(
                            provider = provider.as_str(),
                            model = %model_path.display(),
                            error = %msg,
                            "GPU execution provider failed; falling back to next provider"
                        );
                    }
                    last_err = Some(msg);
                }
            }
        }

        Err(AppError::Ocr(OcrError::Ort(format!(
            "Failed to load ONNX model {}: {}",
            model_path.display(),
            last_err.unwrap_or_else(|| "unknown ORT error".to_string())
        ))))
    }

    pub fn provider(&self) -> ActiveProvider {
        self.provider
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn with_session<F, R>(&self, f: F) -> Result<R, AppError>
    where
        F: FnOnce(&mut Session) -> ort::Result<R>,
    {
        let mut guard = self.session.lock().map_err(|_| {
            AppError::Ocr(OcrError::Inference(format!(
                "ONNX session mutex poisoned for {}",
                self.model_path.display()
            )))
        })?;
        f(&mut guard).map_err(|e| {
            AppError::Ocr(OcrError::Inference(format!(
                "ONNX inference error on {}: {e}",
                self.model_path.display()
            )))
        })
    }
}

pub fn ensure_ort_environment(config: &AppConfig) -> Result<Environment, AppError> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env.clone());
    }

    let _guard = ORT_INIT_LOCK.lock().map_err(|_| {
        AppError::Ocr(OcrError::Ort(
            "ORT initialization lock was poisoned".to_string(),
        ))
    })?;

    if let Some(env) = ORT_ENV.get() {
        return Ok(env.clone());
    }

    let ort_dll = RuntimeManager::new(config.clone()).discover_onnxruntime();
    init_ort_environment_from_dll(ort_dll.as_deref(), config)
}

pub(crate) fn init_ort_environment_from_dll(
    ort_dll: Option<&Path>,
    config: &AppConfig,
) -> Result<Environment, AppError> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env.clone());
    }

    let Some(dll_path) = ort_dll else {
        return Err(AppError::Ocr(OcrError::ModelMissing(
            "onnxruntime.dll (>= 1.23) not found in configured runtime directories, PATH, or Python site-packages"
                .to_string(),
        )));
    };

    if !dll_path.is_file() {
        return Err(AppError::Ocr(OcrError::ModelMissing(format!(
            "onnxruntime.dll path does not exist: {}",
            dll_path.display()
        ))));
    }

    let search_dirs = collect_ort_dll_search_dirs(dll_path, config);
    prepend_dirs_to_process_path(&search_dirs);

    let builder = ort::init_from(dll_path).map_err(|e| {
        AppError::Ocr(OcrError::Ort(format!(
            "Failed to load {}: {e}",
            dll_path.display()
        )))
    })?;
    let env = builder
        .with_name("link_manga_translator")
        .with_telemetry(false)
        .build()
        .map_err(|e| {
            AppError::Ocr(OcrError::Ort(format!(
                "Failed to build ONNX Runtime environment: {e}"
            )))
        })?;

    let _ = ORT_ENV.set(env.clone());
    Ok(ORT_ENV.get().cloned().unwrap_or(env))
}

fn prepend_dirs_to_process_path(dirs: &[PathBuf]) {
    if dirs.is_empty() {
        return;
    }
    let current = std::env::var_os("PATH");
    let merged = merge_path_dirs(dirs, current.as_deref());
    // SAFETY: Protected by ORT_INIT_LOCK during one-time ORT DLL discovery before spawning worker threads.
    unsafe {
        std::env::set_var("PATH", merged);
    }
}

pub(crate) fn merge_path_dirs(
    prepend_dirs: &[PathBuf],
    existing_path: Option<&std::ffi::OsStr>,
) -> OsString {
    let mut seen: HashSet<String> = HashSet::new();
    let mut ordered: Vec<PathBuf> = Vec::new();

    for dir in prepend_dirs {
        let key = normalize_path_key(dir);
        if !key.is_empty() && seen.insert(key) {
            ordered.push(dir.clone());
        }
    }

    if let Some(raw) = existing_path {
        for dir in std::env::split_paths(raw) {
            let key = normalize_path_key(&dir);
            if !key.is_empty() && seen.insert(key) {
                ordered.push(dir);
            }
        }
    }

    std::env::join_paths(ordered).unwrap_or_else(|_| {
        existing_path
            .map(OsString::from)
            .unwrap_or_else(OsString::new)
    })
}

fn normalize_path_key(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let trimmed = raw.trim().trim_end_matches(['\\', '/']);
    if cfg!(windows) {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_ort_dll_returns_model_missing_error() {
        let cfg = AppConfig::from_base_dir(PathBuf::from("C:\\nonexistent_lmt_test_dir"));
        if ORT_ENV.get().is_none() {
            let err = init_ort_environment_from_dll(None, &cfg).unwrap_err();
            assert!(
                matches!(err, AppError::Ocr(OcrError::ModelMissing(_))),
                "expected ModelMissing, got {err:?}"
            );
        }

        let err2 = init_ort_environment_from_dll(
            Some(Path::new("C:\\nonexistent_lmt_test_dir\\missing_ort.dll")),
            &cfg,
        );
        if ORT_ENV.get().is_none() {
            assert!(matches!(
                err2,
                Err(AppError::Ocr(OcrError::ModelMissing(_)))
            ));
        }
    }

    #[test]
    fn merge_path_dirs_deduplicates_case_insensitively_and_preserves_priority() {
        let prepend = vec![
            PathBuf::from(r"C:\Ort\Capi"),
            PathBuf::from(r"c:\ort\capi\"),
            PathBuf::from(r"C:\Nvidia\CuDNN\bin"),
        ];
        let existing = OsString::from(r"C:\Windows\System32;C:\ort\capi;C:\Tools\bin");
        let merged = merge_path_dirs(&prepend, Some(&existing));
        let split: Vec<PathBuf> = std::env::split_paths(&merged).collect();
        assert_eq!(
            split,
            vec![
                PathBuf::from(r"C:\Ort\Capi"),
                PathBuf::from(r"C:\Nvidia\CuDNN\bin"),
                PathBuf::from(r"C:\Windows\System32"),
                PathBuf::from(r"C:\Tools\bin"),
            ]
        );
    }

    #[test]
    fn load_missing_model_returns_model_missing_without_panicking() {
        let Ok(cfg) = AppConfig::load_or_default() else {
            return;
        };
        let Ok(env) = ensure_ort_environment(&cfg) else {
            return;
        };
        let err = OrtSessionHandle::load(
            &env,
            Path::new("C:\\nonexistent_lmt_test_dir\\does_not_exist.onnx"),
            true,
            2,
        )
        .err()
        .expect("missing model should return error");
        assert!(
            matches!(err, AppError::Ocr(OcrError::ModelMissing(_))),
            "expected ModelMissing, got {err:?}"
        );
    }

    #[test]
    fn ensure_ort_environment_is_idempotent_across_calls() {
        let Ok(cfg) = AppConfig::load_or_default() else {
            return;
        };
        if RuntimeManager::new(cfg.clone())
            .discover_onnxruntime()
            .is_none()
        {
            return;
        }
        let env1 = ensure_ort_environment(&cfg).expect("first ORT init should succeed");
        let env2 = ensure_ort_environment(&cfg).expect("second ORT init should reuse singleton");
        drop((env1, env2));
    }
}
