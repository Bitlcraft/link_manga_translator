pub mod hardware;
pub mod hf;

use std::collections::HashSet;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::core::{config::AppConfig, error::RuntimeError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArtifactKind {
    OnnxRuntimeDll,
    LlamaServerExe,
    OnnxDetectorModel,
    OnnxOcrModel,
    GgufTranslationModel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InstallProfile {
    CoreRequired,
    RecommendedGpu,
    CompactLowVram,
    OptionalFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArchiveExtractKind {
    None,
    NugetDirectMlDlls,
    LlamaServerZip,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelArtifactSpec {
    pub id: String,
    pub kind: ArtifactKind,
    pub profile: InstallProfile,
    pub filename: String,
    pub relative_subdir: String,
    pub download_url: String,
    pub mirror_urls: Vec<String>,
    pub expected_bytes: u64,
    pub sha256: Option<String>,
    pub required: bool,
    pub archive_extract: ArchiveExtractKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactStatus {
    pub id: String,
    pub kind: ArtifactKind,
    pub present: bool,
    pub resolved_path: Option<PathBuf>,
    pub size_bytes: u64,
    pub source: String,
    pub required: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeInventory {
    pub base_dir: PathBuf,
    pub models_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub onnxruntime_dll: Option<PathBuf>,
    pub onnxruntime_cuda_dll: Option<PathBuf>,
    pub llama_server_exe: Option<PathBuf>,
    pub artifacts: Vec<ArtifactStatus>,
    pub all_required_ready: bool,
}

pub struct RuntimeManager {
    config: AppConfig,
}

impl RuntimeManager {
    pub fn new(config: AppConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    pub fn manifest() -> Vec<ModelArtifactSpec> {
        vec![
            ModelArtifactSpec {
                id: "comic_text_detector".to_string(),
                kind: ArtifactKind::OnnxDetectorModel,
                profile: InstallProfile::CoreRequired,
                filename: "comic-text-detector.onnx".to_string(),
                relative_subdir: "models/ocr".to_string(),
                download_url: "https://huggingface.co/mayocream/comic-text-detector-onnx/resolve/main/comic-text-detector.onnx".to_string(),
                mirror_urls: vec![
                    "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx".to_string(),
                ],
                expected_bytes: 94_669_756,
                sha256: Some("1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "baberu_vision_int4".to_string(),
                kind: ArtifactKind::OnnxOcrModel,
                profile: InstallProfile::CoreRequired,
                filename: "vision_int4.onnx".to_string(),
                relative_subdir: "models/ocr/baberu".to_string(),
                download_url: "https://huggingface.co/genshiai-daichi/baberu-ocr/resolve/main/onnx/vision_int4.onnx".to_string(),
                mirror_urls: vec![],
                expected_bytes: 52_293_486,
                sha256: Some("1967ecef502e4c1e1e7c512ea0a2e06396b39ded87a8a9cc77bd7db2e981a361".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "baberu_decoder_prefill_int8".to_string(),
                kind: ArtifactKind::OnnxOcrModel,
                profile: InstallProfile::CoreRequired,
                filename: "decoder_prefill_int8.onnx".to_string(),
                relative_subdir: "models/ocr/baberu".to_string(),
                download_url: "https://huggingface.co/genshiai-daichi/baberu-ocr/resolve/main/onnx/decoder_prefill_int8.onnx".to_string(),
                mirror_urls: vec![],
                expected_bytes: 35_133_596,
                sha256: Some("187a59cb61d3870f1f97c9eb027eb34ff19d023fba801cda113a13870be0b724".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "baberu_decoder_step_int8".to_string(),
                kind: ArtifactKind::OnnxOcrModel,
                profile: InstallProfile::CoreRequired,
                filename: "decoder_step_int8.onnx".to_string(),
                relative_subdir: "models/ocr/baberu".to_string(),
                download_url: "https://huggingface.co/genshiai-daichi/baberu-ocr/resolve/main/onnx/decoder_step_int8.onnx".to_string(),
                mirror_urls: vec![],
                expected_bytes: 34_715_466,
                sha256: Some("46640b0b3db77f0f0eef660bbe5dc9126a5e0fb49eb2786b2edba7b0371d9769".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "baberu_vocab".to_string(),
                kind: ArtifactKind::OnnxOcrModel,
                profile: InstallProfile::CoreRequired,
                filename: "vocab.json".to_string(),
                relative_subdir: "models/ocr/baberu".to_string(),
                download_url: "https://huggingface.co/genshiai-daichi/baberu-ocr/resolve/main/tokenizer/vocab.json".to_string(),
                mirror_urls: vec![],
                expected_bytes: 130_761,
                sha256: Some("681de4eb83154a397af49e2ddae4705041b12a22e16fe00860b829e889e5f47c".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "ppocr_v5_en_rec".to_string(),
                kind: ArtifactKind::OnnxOcrModel,
                profile: InstallProfile::CoreRequired,
                filename: "rec.onnx".to_string(),
                relative_subdir: "models/ocr/ppocr_v5/en".to_string(),
                download_url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx".to_string(),
                mirror_urls: vec![],
                expected_bytes: 7_830_888,
                sha256: Some("4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "ppocr_v5_en_dict".to_string(),
                kind: ArtifactKind::OnnxOcrModel,
                profile: InstallProfile::CoreRequired,
                filename: "dict.txt".to_string(),
                relative_subdir: "models/ocr/ppocr_v5/en".to_string(),
                download_url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt".to_string(),
                mirror_urls: vec![],
                expected_bytes: 1_416,
                sha256: Some("e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "ppocr_v5_ko_rec".to_string(),
                kind: ArtifactKind::OnnxOcrModel,
                profile: InstallProfile::CoreRequired,
                filename: "rec.onnx".to_string(),
                relative_subdir: "models/ocr/ppocr_v5/ko".to_string(),
                download_url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/korean/rec.onnx".to_string(),
                mirror_urls: vec![],
                expected_bytes: 13_401_252,
                sha256: Some("322f140154c820fcb83c3d24cfe42c9ec70dd1a1834163306a7338136e4f1eaa".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "ppocr_v5_ko_dict".to_string(),
                kind: ArtifactKind::OnnxOcrModel,
                profile: InstallProfile::CoreRequired,
                filename: "dict.txt".to_string(),
                relative_subdir: "models/ocr/ppocr_v5/ko".to_string(),
                download_url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/korean/dict.txt".to_string(),
                mirror_urls: vec![],
                expected_bytes: 47_451,
                sha256: Some("a88071c68c01707489baa79ebe0405b7beb5cca229f4fc94cc3ef992328802d7".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "ppocr_v5_zh_rec".to_string(),
                kind: ArtifactKind::OnnxOcrModel,
                profile: InstallProfile::CoreRequired,
                filename: "rec.onnx".to_string(),
                relative_subdir: "models/ocr/ppocr_v5/zh".to_string(),
                download_url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/chinese/rec.onnx".to_string(),
                mirror_urls: vec![],
                expected_bytes: 84_468_836,
                sha256: Some("26fa4f47060f58e25962b9af6beaee05c8182b90e026c4ecc6db165d9dfdc38a".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "ppocr_v5_zh_dict".to_string(),
                kind: ArtifactKind::OnnxOcrModel,
                profile: InstallProfile::CoreRequired,
                filename: "dict.txt".to_string(),
                relative_subdir: "models/ocr/ppocr_v5/zh".to_string(),
                download_url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/chinese/dict.txt".to_string(),
                mirror_urls: vec![],
                expected_bytes: 74_012,
                sha256: Some("d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "hy_mt3_7b_q4_k_m".to_string(),
                kind: ArtifactKind::GgufTranslationModel,
                profile: InstallProfile::RecommendedGpu,
                filename: "Hy-MT3-7B-Q4_K_M.gguf".to_string(),
                relative_subdir: "models/translate".to_string(),
                download_url: "https://huggingface.co/tencent/Hy-MT3-7B-GGUF/resolve/main/Hy-MT3-7B-Q4_K_M.gguf".to_string(),
                mirror_urls: vec![],
                expected_bytes: 5_145_531_232,
                sha256: Some("e08a5098918c6615e1a84fbe714637237bfdc832e17761bdde4bb65878eb17c9".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "hy_mt3_1_8b_q4_k_m".to_string(),
                kind: ArtifactKind::GgufTranslationModel,
                profile: InstallProfile::CompactLowVram,
                filename: "Hy-MT3-1.8B-Q4_K_M.gguf".to_string(),
                relative_subdir: "models/translate".to_string(),
                download_url: "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf".to_string(),
                mirror_urls: vec![],
                expected_bytes: 1_348_432_160,
                sha256: Some("bae6e591103654ff43ef0de7d1492f6e6df1f955505f6bb2cc52e86fc399a942".to_string()),
                required: false,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "hy_mt3_30b_a3b_q4_k_m".to_string(),
                kind: ArtifactKind::GgufTranslationModel,
                profile: InstallProfile::OptionalFallback,
                filename: "Hy-MT3-30B-A3B-Q4_K_M.gguf".to_string(),
                relative_subdir: "models/translate".to_string(),
                download_url: "https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF/resolve/main/Hy-MT3-30B-A3B-Q4_K_M.gguf".to_string(),
                mirror_urls: vec![],
                expected_bytes: 19_502_694_048,
                sha256: Some("6e301af0e6d374ff16953dd61665c53e2993ef0b439e2d5ee28f1b6f6570bfea".to_string()),
                required: false,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "qwen3_8b_q4_k_m".to_string(),
                kind: ArtifactKind::GgufTranslationModel,
                profile: InstallProfile::OptionalFallback,
                filename: "Qwen3-8B-Q4_K_M.gguf".to_string(),
                relative_subdir: "models/translate".to_string(),
                download_url: "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf".to_string(),
                mirror_urls: vec![],
                expected_bytes: 5_027_783_488,
                sha256: Some("d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785".to_string()),
                required: false,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "qwen3_4b_q4_k_m".to_string(),
                kind: ArtifactKind::GgufTranslationModel,
                profile: InstallProfile::OptionalFallback,
                filename: "Qwen3-4B-Q4_K_M.gguf".to_string(),
                relative_subdir: "models/translate".to_string(),
                download_url: "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf".to_string(),
                mirror_urls: vec![],
                expected_bytes: 2_497_280_256,
                sha256: Some("7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5".to_string()),
                required: false,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "onnxruntime_directml_nupkg".to_string(),
                kind: ArtifactKind::OnnxRuntimeDll,
                profile: InstallProfile::CoreRequired,
                filename: "onnxruntime.dll".to_string(),
                relative_subdir: "runtime/ort".to_string(),
                download_url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg".to_string(),
                mirror_urls: vec![],
                expected_bytes: 12_458_649,
                sha256: Some("57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::NugetDirectMlDlls,
            },
            ModelArtifactSpec {
                id: "llama_server_vulkan".to_string(),
                kind: ArtifactKind::LlamaServerExe,
                profile: InstallProfile::RecommendedGpu,
                filename: "llama-server.exe".to_string(),
                relative_subdir: "runtime/llama".to_string(),
                download_url: "https://github.com/ggml-org/llama.cpp/releases/download/b12651/llama-b12651-bin-win-vulkan-x64.zip".to_string(),
                mirror_urls: vec![],
                expected_bytes: 38_939_211,
                sha256: Some("e58fa9a137d8046c69334005ad6fb3e904ddc7e56f2a61ad1b844335826ef3f4".to_string()),
                required: true,
                archive_extract: ArchiveExtractKind::LlamaServerZip,
            },
            ModelArtifactSpec {
                id: "llama_server_cpu".to_string(),
                kind: ArtifactKind::LlamaServerExe,
                profile: InstallProfile::OptionalFallback,
                filename: "llama-server.exe".to_string(),
                relative_subdir: "runtime/llama".to_string(),
                download_url: "https://github.com/ggml-org/llama.cpp/releases/download/b12651/llama-b12651-bin-win-cpu-x64.zip".to_string(),
                mirror_urls: vec![],
                expected_bytes: 25_096_571,
                sha256: Some("b2d794fa7587aba29f654d717ff9b73e31caeabf50a7766692903008bbe0855d".to_string()),
                required: false,
                archive_extract: ArchiveExtractKind::LlamaServerZip,
            },
        ]
    }

    pub fn inspect(&self) -> RuntimeInventory {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let path_dirs: Vec<PathBuf> = std::env::var_os("PATH")
            .map(|v| std::env::split_paths(&v).collect())
            .unwrap_or_default();
        self.inspect_with(
            &Self::manifest(),
            &|k| std::env::var(k).ok(),
            exe_dir.as_deref(),
            &path_dirs,
        )
    }

    pub fn inspect_with(
        &self,
        manifest: &[ModelArtifactSpec],
        get_env: &dyn Fn(&str) -> Option<String>,
        exe_dir: Option<&Path>,
        path_dirs: &[PathBuf],
    ) -> RuntimeInventory {
        let ort_dll = self.discover_onnxruntime_with(get_env, exe_dir, path_dirs);
        let ort_cuda_dll = ort_dll
            .as_deref()
            .and_then(|p| p.parent())
            .map(|dir| dir.join("onnxruntime_providers_cuda.dll"))
            .filter(|p| p.is_file());
        let llama_exe = self.discover_llama_server_with(get_env, exe_dir, path_dirs);

        let mut artifacts = Vec::new();
        let mut any_gguf_present = false;

        for spec in manifest {
            let (resolved, source) = match spec.kind {
                ArtifactKind::OnnxRuntimeDll => {
                    if let Some(ref p) = ort_dll {
                        (Some(p.clone()), classify_ort_source(p, &self.config))
                    } else {
                        (None, "missing".to_string())
                    }
                }
                ArtifactKind::LlamaServerExe => {
                    if let Some(ref p) = llama_exe {
                        (Some(p.clone()), classify_llama_source(p, &self.config))
                    } else {
                        (None, "missing".to_string())
                    }
                }
                ArtifactKind::OnnxDetectorModel
                | ArtifactKind::OnnxOcrModel
                | ArtifactKind::GgufTranslationModel => {
                    if let Some((p, src)) = self.resolve_model_file(spec) {
                        if spec.kind == ArtifactKind::GgufTranslationModel {
                            any_gguf_present = true;
                        }
                        (Some(p), src)
                    } else {
                        (None, "missing".to_string())
                    }
                }
            };

            let size_bytes = resolved
                .as_deref()
                .and_then(|p| std::fs::metadata(p).ok())
                .map(|m| m.len())
                .unwrap_or(0);

            artifacts.push(ArtifactStatus {
                id: spec.id.clone(),
                kind: spec.kind,
                present: resolved.is_some(),
                resolved_path: resolved,
                size_bytes,
                source,
                required: spec.required,
            });
        }

        if !any_gguf_present {
            if let Some(ref sel) = self.config.selected_gguf_path {
                if is_non_empty_file(sel) {
                    any_gguf_present = true;
                }
            }
        }
        if !any_gguf_present {
            let translate_dir = self.config.models_dir.join("translate");
            if let Ok(entries) = std::fs::read_dir(&translate_dir) {
                any_gguf_present = entries.flatten().any(|e| {
                    let p = e.path();
                    is_non_empty_file(&p)
                        && p.extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                });
            }
        }

        let required_non_gguf_ready = artifacts.iter().all(|a| {
            !a.required
                || matches!(a.kind, ArtifactKind::GgufTranslationModel)
                || a.present
        });
        let all_required_ready =
            ort_dll.is_some() && llama_exe.is_some() && required_non_gguf_ready && any_gguf_present;

        RuntimeInventory {
            base_dir: self.config.base_dir.clone(),
            models_dir: self.config.models_dir.clone(),
            runtime_dir: self.config.runtime_dir.clone(),
            onnxruntime_dll: ort_dll,
            onnxruntime_cuda_dll: ort_cuda_dll,
            llama_server_exe: llama_exe,
            artifacts,
            all_required_ready,
        }
    }

    pub fn target_path_for(&self, spec: &ModelArtifactSpec) -> PathBuf {
        self.config
            .base_dir
            .join(&spec.relative_subdir)
            .join(&spec.filename)
    }

    fn resolve_model_file(&self, spec: &ModelArtifactSpec) -> Option<(PathBuf, String)> {
        let under_base = self
            .config
            .base_dir
            .join(&spec.relative_subdir)
            .join(&spec.filename);
        if is_non_empty_file(&under_base) {
            return Some((under_base, "base_dir".to_string()));
        }

        let rel_trimmed = spec
            .relative_subdir
            .strip_prefix("models/")
            .unwrap_or(&spec.relative_subdir);
        let under_models = self.config.models_dir.join(rel_trimmed).join(&spec.filename);
        if is_non_empty_file(&under_models) {
            return Some((under_models, "models_dir".to_string()));
        }

        let flat_in_models = self.config.models_dir.join(&spec.filename);
        if is_non_empty_file(&flat_in_models) {
            return Some((flat_in_models, "models_dir_flat".to_string()));
        }

        None
    }

    pub fn discover_onnxruntime(&self) -> Option<PathBuf> {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let path_dirs: Vec<PathBuf> = std::env::var_os("PATH")
            .map(|v| std::env::split_paths(&v).collect())
            .unwrap_or_default();
        self.discover_onnxruntime_with(
            &|k| std::env::var(k).ok(),
            exe_dir.as_deref(),
            &path_dirs,
        )
    }

    pub fn discover_onnxruntime_with(
        &self,
        get_env: &dyn Fn(&str) -> Option<String>,
        exe_dir: Option<&Path>,
        path_dirs: &[PathBuf],
    ) -> Option<PathBuf> {
        let mut candidates: Vec<PathBuf> = Vec::new();

        // 1. Explicit config override
        if let Some(ref explicit) = self.config.ort_dylib_path {
            candidates.push(explicit.clone());
        }

        // 2. <exe_dir>\onnxruntime.dll
        if let Some(dir) = exe_dir {
            candidates.push(dir.join("onnxruntime.dll"));
        }

        // 3. ORT_DYLIB_PATH env var
        if let Some(ort_env) = get_env("ORT_DYLIB_PATH")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            candidates.push(PathBuf::from(ort_env));
        }

        // 4. Managed base_dir / runtime_dir subpaths
        candidates.push(self.config.runtime_dir.join("ort").join("onnxruntime.dll"));
        candidates.push(self.config.runtime_dir.join("onnxruntime.dll"));
        candidates.push(self.config.base_dir.join("runtime").join("ort").join("onnxruntime.dll"));
        candidates.push(self.config.base_dir.join("runtime").join("onnxruntime.dll"));
        candidates.push(self.config.base_dir.join("bin").join("onnxruntime.dll"));

        // 5. Python 3.12 / 3.11 user & program site-packages
        if let Some(appdata) = non_empty_lookup(get_env, "APPDATA") {
            let ap = PathBuf::from(appdata);
            for py in ["Python312", "Python311"] {
                candidates.push(
                    ap.join("Python")
                        .join(py)
                        .join("site-packages")
                        .join("onnxruntime")
                        .join("capi")
                        .join("onnxruntime.dll"),
                );
            }
        }
        if let Some(localappdata) = non_empty_lookup(get_env, "LOCALAPPDATA") {
            let lp = PathBuf::from(localappdata);
            for py in ["Python312", "Python311"] {
                candidates.push(
                    lp.join("Programs")
                        .join("Python")
                        .join(py)
                        .join("Lib")
                        .join("site-packages")
                        .join("onnxruntime")
                        .join("capi")
                        .join("onnxruntime.dll"),
                );
            }
        }
        if let Some(pf) = non_empty_lookup(get_env, "ProgramFiles") {
            let pf_path = PathBuf::from(pf);
            for py in ["Python312", "Python311"] {
                candidates.push(
                    pf_path
                        .join(py)
                        .join("Lib")
                        .join("site-packages")
                        .join("onnxruntime")
                        .join("capi")
                        .join("onnxruntime.dll"),
                );
            }
        }

        // 6. PATH last (rejecting stale < 1.23 DLLs such as System32\onnxruntime.dll 1.17.1)
        for dir in path_dirs {
            candidates.push(dir.join("onnxruntime.dll"));
        }

        for cand in candidates {
            if is_compatible_onnxruntime_dll(&cand) {
                return Some(cand);
            }
        }
        None
    }

    pub fn discover_llama_server(&self) -> Option<PathBuf> {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let path_dirs: Vec<PathBuf> = std::env::var_os("PATH")
            .map(|v| std::env::split_paths(&v).collect())
            .unwrap_or_default();
        self.discover_llama_server_with(
            &|k| std::env::var(k).ok(),
            exe_dir.as_deref(),
            &path_dirs,
        )
    }

    pub fn discover_llama_server_with(
        &self,
        get_env: &dyn Fn(&str) -> Option<String>,
        exe_dir: Option<&Path>,
        path_dirs: &[PathBuf],
    ) -> Option<PathBuf> {
        let mut candidates: Vec<PathBuf> = Vec::new();

        // 1. Explicit config override
        if let Some(ref explicit) = self.config.llama_server_path {
            candidates.push(explicit.clone());
        }

        // 2. <exe_dir>\llama-server.exe
        if let Some(dir) = exe_dir {
            candidates.push(dir.join("llama-server.exe"));
        }

        // 3. Managed runtime_dir / base_dir subpaths
        candidates.push(self.config.runtime_dir.join("llama").join("llama-server.exe"));
        candidates.push(self.config.runtime_dir.join("llama-server.exe"));
        candidates.push(self.config.base_dir.join("runtime").join("llama").join("llama-server.exe"));
        candidates.push(self.config.base_dir.join("bin").join("llama-server.exe"));

        // 4. Unsloth preinstalled llama.cpp
        if let Some(profile) = non_empty_lookup(get_env, "USERPROFILE") {
            candidates.push(
                PathBuf::from(profile)
                    .join(".unsloth")
                    .join("llama.cpp")
                    .join("build")
                    .join("bin")
                    .join("Release")
                    .join("llama-server.exe"),
            );
        }

        // 5. PATH lookup last
        for dir in path_dirs {
            candidates.push(dir.join("llama-server.exe"));
        }

        candidates.into_iter().find(|c| is_non_empty_file(c))
    }

    pub fn verify_sha256(path: &Path, expected_hex: &str) -> Result<(), RuntimeError> {
        let mut file = std::fs::File::open(path)?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let actual = hex::encode(hasher.finalize());
        let expected_norm = expected_hex.trim().to_ascii_lowercase();
        if actual != expected_norm {
            return Err(RuntimeError::ChecksumMismatch {
                name: path
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string()),
                expected: expected_norm,
                actual,
            });
        }
        Ok(())
    }

    pub async fn ensure_all_ready(
        &self,
        mut progress_cb: impl FnMut(&str, u64, Option<u64>) + Send,
    ) -> Result<RuntimeInventory, RuntimeError> {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let path_dirs: Vec<PathBuf> = std::env::var_os("PATH")
            .map(|v| std::env::split_paths(&v).collect())
            .unwrap_or_default();
        self.ensure_all_ready_with(
            &Self::manifest(),
            &|k| std::env::var(k).ok(),
            exe_dir.as_deref(),
            &path_dirs,
            &mut progress_cb,
        )
        .await
    }

    pub async fn ensure_all_ready_with(
        &self,
        manifest: &[ModelArtifactSpec],
        get_env: &dyn Fn(&str) -> Option<String>,
        exe_dir: Option<&Path>,
        path_dirs: &[PathBuf],
        progress_cb: &mut (dyn FnMut(&str, u64, Option<u64>) + Send),
    ) -> Result<RuntimeInventory, RuntimeError> {
        let inventory = self.inspect_with(manifest, get_env, exe_dir, path_dirs);
        let status_by_id: std::collections::HashMap<String, bool> = inventory
            .artifacts
            .iter()
            .map(|a| (a.id.clone(), a.present))
            .collect();
        let mut any_gguf_present = inventory
            .artifacts
            .iter()
            .any(|a| a.kind == ArtifactKind::GgufTranslationModel && a.present);

        for spec in manifest {
            if !spec.required {
                continue;
            }
            if spec.kind == ArtifactKind::GgufTranslationModel && any_gguf_present {
                continue;
            }
            if status_by_id.get(&spec.id).copied().unwrap_or(false) {
                continue;
            }
            if spec.id == "llama_server_vulkan" {
                match self.download_artifact(spec, progress_cb).await {
                    Ok(_) => {}
                    Err(vulkan_err) => {
                        if let Some(cpu_spec) = manifest.iter().find(|s| s.id == "llama_server_cpu") {
                            tracing::warn!(
                                "Failed to download llama_server_vulkan ({vulkan_err}); falling back to llama_server_cpu"
                            );
                            self.download_artifact(cpu_spec, progress_cb).await?;
                        } else {
                            return Err(vulkan_err);
                        }
                    }
                }
            } else {
                self.download_artifact(spec, progress_cb).await?;
                if spec.kind == ArtifactKind::GgufTranslationModel {
                    any_gguf_present = true;
                }
            }
        }

        Ok(self.inspect_with(manifest, get_env, exe_dir, path_dirs))
    }

    pub async fn ensure_beginner_setup(
        &self,
        preferred_gguf_id: &str,
        mut progress_cb: impl FnMut(&str, u64, Option<u64>) + Send,
    ) -> Result<(RuntimeInventory, Option<PathBuf>), RuntimeError> {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let path_dirs: Vec<PathBuf> = std::env::var_os("PATH")
            .map(|v| std::env::split_paths(&v).collect())
            .unwrap_or_default();
        let manifest = Self::manifest();
        let get_env = |k: &str| std::env::var(k).ok();
        let inventory = self.inspect_with(&manifest, &get_env, exe_dir.as_deref(), &path_dirs);
        let status_by_id: std::collections::HashMap<String, bool> = inventory
            .artifacts
            .iter()
            .map(|a| (a.id.clone(), a.present))
            .collect();

        // 1. Ensure all required non-GGUF components (OCR models + runtimes)
        for spec in &manifest {
            if !spec.required || spec.kind == ArtifactKind::GgufTranslationModel {
                continue;
            }
            if status_by_id.get(&spec.id).copied().unwrap_or(false) {
                continue;
            }
            if spec.id == "llama_server_vulkan" {
                if let Err(vulkan_err) = self.download_artifact(spec, &mut progress_cb).await {
                    if let Some(cpu_spec) = manifest.iter().find(|s| s.id == "llama_server_cpu") {
                        tracing::warn!(
                            "Failed to download llama_server_vulkan ({vulkan_err}); falling back to llama_server_cpu"
                        );
                        self.download_artifact(cpu_spec, &mut progress_cb).await?;
                    } else {
                        return Err(vulkan_err);
                    }
                }
            } else {
                self.download_artifact(spec, &mut progress_cb).await?;
            }
        }

        // 2. Ensure the exact GGUF model chosen in Beginner Setup
        let mut chosen_path = None;
        if let Some(gguf_spec) = manifest
            .iter()
            .find(|s| s.id == preferred_gguf_id && s.kind == ArtifactKind::GgufTranslationModel)
        {
            if let Some((existing, _)) = self.resolve_model_file(gguf_spec) {
                chosen_path = Some(existing);
            } else {
                let downloaded = self.download_artifact(gguf_spec, &mut progress_cb).await?;
                chosen_path = Some(downloaded);
            }
        }

        let updated = self.inspect_with(&manifest, &get_env, exe_dir.as_deref(), &path_dirs);
        Ok((updated, chosen_path))
    }

    pub async fn download_artifact(
        &self,
        spec: &ModelArtifactSpec,
        progress_cb: &mut (dyn FnMut(&str, u64, Option<u64>) + Send),
    ) -> Result<PathBuf, RuntimeError> {
        let target_path = self.target_path_for(spec);
        let target_dir = target_path
            .parent()
            .ok_or_else(|| RuntimeError::ArchiveFailed("Invalid target directory".to_string()))?;
        std::fs::create_dir_all(target_dir)?;

        let mut urls = Vec::with_capacity(1 + spec.mirror_urls.len());
        urls.push(spec.download_url.as_str());
        for m in &spec.mirror_urls {
            urls.push(m.as_str());
        }

        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(
                self.config.request_timeout_secs.max(30),
            ))
            .read_timeout(std::time::Duration::from_secs(
                self.config.request_timeout_secs.max(120),
            ))
            .build()
            .map_err(|e| RuntimeError::DownloadFailed {
                url: spec.download_url.clone(),
                reason: e.to_string(),
            })?;

        let download_dest = match spec.archive_extract {
            ArchiveExtractKind::None => target_path.clone(),
            ArchiveExtractKind::NugetDirectMlDlls | ArchiveExtractKind::LlamaServerZip => {
                let dl_dir = self.config.cache_dir.join("downloads");
                std::fs::create_dir_all(&dl_dir)?;
                dl_dir.join(format!("{}.archive", spec.id))
            }
        };
        let part_path = PathBuf::from(format!("{}.part", download_dest.display()));

        let mut last_err: Option<RuntimeError> = None;
        for url in urls {
            match self
                .stream_and_verify(&client, spec, url, &part_path, progress_cb)
                .await
            {
                Ok(()) => {
                    if download_dest.exists() {
                        let _ = std::fs::remove_file(&download_dest);
                    }
                    std::fs::rename(&part_path, &download_dest)?;

                    match spec.archive_extract {
                        ArchiveExtractKind::None => return Ok(download_dest),
                        ArchiveExtractKind::NugetDirectMlDlls
                        | ArchiveExtractKind::LlamaServerZip => {
                            let extract_res =
                                safe_extract_zip(&download_dest, target_dir, spec.archive_extract);
                            let _ = std::fs::remove_file(&download_dest);
                            extract_res?;
                            if !is_non_empty_file(&target_path) {
                                return Err(RuntimeError::ArchiveFailed(format!(
                                    "Expected '{}' after extracting {}",
                                    target_path.display(),
                                    spec.id
                                )));
                            }
                            return Ok(target_path);
                        }
                    }
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&part_path);
                    last_err = Some(e);
                }
            }
        }

        Err(last_err.unwrap_or_else(|| RuntimeError::DownloadFailed {
            url: spec.download_url.clone(),
            reason: "No download URLs available".to_string(),
        }))
    }

    async fn stream_and_verify(
        &self,
        client: &reqwest::Client,
        spec: &ModelArtifactSpec,
        url: &str,
        part_path: &Path,
        progress_cb: &mut (dyn FnMut(&str, u64, Option<u64>) + Send),
    ) -> Result<(), RuntimeError> {
        let mut resp = client
            .get(url)
            .send()
            .await
            .map_err(|e| RuntimeError::DownloadFailed {
                url: url.to_string(),
                reason: e.to_string(),
            })?;

        if !resp.status().is_success() {
            return Err(RuntimeError::DownloadFailed {
                url: url.to_string(),
                reason: format!("HTTP {}", resp.status()),
            });
        }

        let total_hint = resp.content_length().or(if spec.expected_bytes > 0 {
            Some(spec.expected_bytes)
        } else {
            None
        });

        let mut file = tokio::fs::File::create(part_path).await?;
        let mut hasher = Sha256::new();
        let mut downloaded: u64 = 0;
        progress_cb(&spec.id, 0, total_hint);

        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| RuntimeError::DownloadFailed {
                url: url.to_string(),
                reason: e.to_string(),
            })?
        {
            hasher.update(&chunk);
            file.write_all(&chunk).await?;
            downloaded += chunk.len() as u64;
            progress_cb(&spec.id, downloaded, total_hint);
        }
        file.flush().await?;
        drop(file);

        // Strictly enforce both expected byte count and SHA256 on primary AND all mirror URLs.
        if spec.expected_bytes > 0 && downloaded != spec.expected_bytes {
            return Err(RuntimeError::SizeMismatch {
                name: spec.id.clone(),
                expected: spec.expected_bytes,
                actual: downloaded,
            });
        }

        if let Some(ref expected_sha) = spec.sha256 {
            let actual = hex::encode(hasher.finalize());
            let expected_norm = expected_sha.trim().to_ascii_lowercase();
            if actual != expected_norm {
                return Err(RuntimeError::ChecksumMismatch {
                    name: spec.id.clone(),
                    expected: expected_norm,
                    actual,
                });
            }
        }

        Ok(())
    }

    pub fn format_check_report(&self) -> String {
        let inv = self.inspect();
        serde_json::to_string_pretty(&inv).unwrap_or_else(|e| {
            format!(
                "{{\"error\": \"failed to serialize inventory: {e}\", \"all_required_ready\": false}}"
            )
        })
    }
}

pub fn collect_ort_dll_search_dirs(ort_dll: &Path, config: &AppConfig) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = HashSet::new();

    for extra in &config.extra_ort_dll_dirs {
        if extra.is_dir() && seen.insert(extra.clone()) {
            dirs.push(extra.clone());
        }
    }

    if let Some(parent) = ort_dll.parent() {
        if seen.insert(parent.to_path_buf()) {
            dirs.push(parent.to_path_buf());
        }

        // If ort_dll is inside ...\site-packages\onnxruntime\capi\onnxruntime.dll,
        // add sibling ...\site-packages\nvidia\*\bin directories (for cudnn64_9.dll, cublas64_12.dll, etc.).
        let is_capi = parent
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("capi"))
            .unwrap_or(false);
        if is_capi
            && let Some(ort_pkg_dir) = parent.parent()
            && ort_pkg_dir
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("onnxruntime"))
                .unwrap_or(false)
            && let Some(site_packages) = ort_pkg_dir.parent()
        {
            let nvidia_dir = site_packages.join("nvidia");
            if nvidia_dir.is_dir()
                && let Ok(entries) = std::fs::read_dir(&nvidia_dir)
            {
                let mut bin_dirs: Vec<PathBuf> = entries
                    .filter_map(|e| e.ok())
                    .map(|e| e.path().join("bin"))
                    .filter(|p| p.is_dir())
                    .collect();
                bin_dirs.sort();
                for bin_dir in bin_dirs {
                    if seen.insert(bin_dir.clone()) {
                        dirs.push(bin_dir);
                    }
                }
            }
        }
    }

    dirs
}

pub fn collect_llama_dll_search_dirs(llama_exe: &Path, config: &AppConfig) -> Vec<PathBuf> {
    let profile = std::env::var("USERPROFILE").ok();
    collect_llama_dll_search_dirs_with(llama_exe, config, profile.as_deref())
}

pub fn collect_llama_dll_search_dirs_with(
    llama_exe: &Path,
    config: &AppConfig,
    user_profile: Option<&str>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = HashSet::new();

    for extra in &config.extra_llama_dll_dirs {
        if extra.is_dir() && seen.insert(extra.clone()) {
            dirs.push(extra.clone());
        }
    }

    if let Some(parent) = llama_exe.parent()
        && seen.insert(parent.to_path_buf())
    {
        dirs.push(parent.to_path_buf());
    }

    if let Some(profile) = user_profile.map(str::trim).filter(|s| !s.is_empty()) {
        let torch_lib = PathBuf::from(profile)
            .join(".unsloth")
            .join("studio")
            .join("unsloth_studio")
            .join("Lib")
            .join("site-packages")
            .join("torch")
            .join("lib");
        if torch_lib.is_dir() && seen.insert(torch_lib.clone()) {
            dirs.push(torch_lib);
        }
    }

    dirs
}

/// Validate PE headers (`MZ`, `e_lfanew` -> `PE\0\0` + COFF header) and extract
/// `VS_FIXEDFILEINFO` (major, minor, build, revision) if present.
pub fn read_pe_file_version(path: &Path) -> Option<(u16, u16, u16, u16)> {
    let data = std::fs::read(path).ok()?;
    extract_vs_fixed_file_info(&data)
}

fn validate_pe_header_end(data: &[u8]) -> Option<usize> {
    // DOS header must be at least 64 bytes so e_lfanew at 0x3C..0x40 is in bounds.
    if data.len() < 0x40 {
        return None;
    }
    // DOS magic: "MZ" = 0x5A4D little-endian
    if u16::from_le_bytes([data[0], data[1]]) != 0x5A4D {
        return None;
    }
    let e_lfanew = u32::from_le_bytes(data[0x3C..0x40].try_into().ok()?) as usize;
    if e_lfanew < 0x40 {
        return None;
    }
    // Require PE\0\0 signature (4 bytes) + IMAGE_FILE_HEADER (20 bytes)
    let pe_end = e_lfanew.checked_add(24)?;
    if pe_end > data.len() {
        return None;
    }
    let pe_sig = u32::from_le_bytes(data[e_lfanew..e_lfanew + 4].try_into().ok()?);
    if pe_sig != 0x0000_4550 {
        return None;
    }
    Some(pe_end)
}

fn extract_vs_fixed_file_info(data: &[u8]) -> Option<(u16, u16, u16, u16)> {
    let pe_end = validate_pe_header_end(data)?;
    let search_slice = &data[pe_end..];
    // VS_FIXEDFILEINFO signature: 0xFEEF04BDu32 little-endian = [0xBD, 0x04, 0xEF, 0xFE]
    // followed by dwStrucVersion = 0x00010000u32 little-endian = [0x00, 0x00, 0x01, 0x00]
    const SIG: [u8; 8] = [0xBD, 0x04, 0xEF, 0xFE, 0x00, 0x00, 0x01, 0x00];
    if search_slice.len() < 52 {
        return None;
    }
    let pos = search_slice.windows(8).position(|w| w == SIG)?;
    if pos + 52 > search_slice.len() {
        return None;
    }
    let ms = u32::from_le_bytes(search_slice[pos + 8..pos + 12].try_into().ok()?);
    let ls = u32::from_le_bytes(search_slice[pos + 12..pos + 16].try_into().ok()?);
    let major = (ms >> 16) as u16;
    let minor = (ms & 0xFFFF) as u16;
    let build = (ls >> 16) as u16;
    let rev = (ls & 0xFFFF) as u16;
    Some((major, minor, build, rev))
}

pub fn is_compatible_onnxruntime_dll(path: &Path) -> bool {
    if !is_non_empty_file(path) {
        return false;
    }
    matches!(
        read_pe_file_version(path),
        Some((major, minor, _, _)) if (major, minor) >= (1, 23)
    )
}

const MAX_ZIP_ENTRY_UNCOMPRESSED_BYTES: u64 = 1024 * 1024 * 1024; // 1 GiB per entry
const MAX_ZIP_TOTAL_UNCOMPRESSED_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GiB total

pub fn safe_extract_zip(
    archive_path: &Path,
    target_dir: &Path,
    kind: ArchiveExtractKind,
) -> Result<Vec<PathBuf>, RuntimeError> {
    let file = std::fs::File::open(archive_path)?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| RuntimeError::ArchiveFailed(format!("Failed to open zip: {e}")))?;

    // Pass 1: Pre-validate ALL entries before creating or writing any file in target_dir.
    let mut planned: Vec<(usize, String)> = Vec::new();
    let mut total_uncompressed: u64 = 0;

    for idx in 0..archive.len() {
        let entry = archive
            .by_index(idx)
            .map_err(|e| RuntimeError::ArchiveFailed(format!("Zip entry error: {e}")))?;
        let raw_name = entry.name().to_string();

        // Explicit zip-slip & path-traversal check
        validate_safe_zip_entry_name(&raw_name)?;
        if entry.is_dir() {
            continue;
        }
        let enclosed = entry.enclosed_name().ok_or_else(|| {
            RuntimeError::ArchiveFailed(format!("Unsafe zip entry path rejected: '{raw_name}'"))
        })?;

        let entry_size = entry.size();
        if entry_size > MAX_ZIP_ENTRY_UNCOMPRESSED_BYTES {
            return Err(RuntimeError::ArchiveFailed(format!(
                "Zip entry '{raw_name}' exceeds max uncompressed size ({entry_size} bytes)"
            )));
        }
        total_uncompressed = total_uncompressed.checked_add(entry_size).ok_or_else(|| {
            RuntimeError::ArchiveFailed("Zip total uncompressed size overflow".to_string())
        })?;
        if total_uncompressed > MAX_ZIP_TOTAL_UNCOMPRESSED_BYTES {
            return Err(RuntimeError::ArchiveFailed(format!(
                "Zip total uncompressed size exceeds cap ({total_uncompressed} bytes)"
            )));
        }

        let target_filename: Option<String> = match kind {
            ArchiveExtractKind::None => None,
            ArchiveExtractKind::NugetDirectMlDlls => {
                let posix = raw_name.replace('\\', "/");
                if posix == "runtimes/win-x64/native/onnxruntime.dll" {
                    Some("onnxruntime.dll".to_string())
                } else if posix == "runtimes/win-x64/native/onnxruntime_providers_shared.dll" {
                    Some("onnxruntime_providers_shared.dll".to_string())
                } else {
                    None
                }
            }
            ArchiveExtractKind::LlamaServerZip => {
                let fname = enclosed
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default();
                let lower = fname.to_ascii_lowercase();
                if lower == "llama-server.exe" || lower.ends_with(".dll") {
                    Some(fname.to_string())
                } else {
                    None
                }
            }
        };

        if let Some(out_name) = target_filename {
            validate_safe_zip_entry_name(&out_name)?;
            planned.push((idx, out_name));
        }
    }

    std::fs::create_dir_all(target_dir)?;
    if planned.is_empty() {
        return Ok(Vec::new());
    }

    // Pass 2: Extract into temporary staging dir inside target_dir so any copy/rename error
    // leaves zero partial binaries behind in target_dir.
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let staging_dir = target_dir.join(format!(".extract_staging_{}_{}", std::process::id(), nanos));
    std::fs::create_dir_all(&staging_dir)?;

    let stage_result: Result<Vec<(PathBuf, PathBuf)>, RuntimeError> = (|| {
        let mut staged_pairs: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(planned.len());
        for (idx, out_name) in &planned {
            let entry = archive
                .by_index(*idx)
                .map_err(|e| RuntimeError::ArchiveFailed(format!("Zip entry error: {e}")))?;
            let staged_part = staging_dir.join(format!("{out_name}.part"));
            let staged_file = staging_dir.join(out_name);
            let mut limited = entry.take(MAX_ZIP_ENTRY_UNCOMPRESSED_BYTES + 1);
            let copy_res = (|| -> Result<u64, std::io::Error> {
                let mut out = std::fs::File::create(&staged_part)?;
                let n = std::io::copy(&mut limited, &mut out)?;
                out.flush()?;
                Ok(n)
            })();
            let copied = match copy_res {
                Ok(n) => n,
                Err(e) => {
                    let _ = std::fs::remove_file(&staged_part);
                    return Err(e.into());
                }
            };
            if copied > MAX_ZIP_ENTRY_UNCOMPRESSED_BYTES {
                let _ = std::fs::remove_file(&staged_part);
                return Err(RuntimeError::ArchiveFailed(format!(
                    "Zip entry '{out_name}' decompressed beyond max size cap"
                )));
            }
            if staged_file.exists() {
                let _ = std::fs::remove_file(&staged_file);
            }
            std::fs::rename(&staged_part, &staged_file)?;
            let dest = target_dir.join(out_name);
            if !staged_pairs.iter().any(|(_, existing)| existing == &dest) {
                staged_pairs.push((staged_file, dest));
            }
        }
        Ok(staged_pairs)
    })();

    let staged_pairs = match stage_result {
        Ok(pairs) => pairs,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&staging_dir);
            return Err(e);
        }
    };

    let mut extracted = Vec::with_capacity(staged_pairs.len());
    for (staged_file, dest) in staged_pairs {
        if dest.exists()
            && let Err(e) = std::fs::remove_file(&dest)
        {
            let _ = std::fs::remove_dir_all(&staging_dir);
            return Err(e.into());
        }
        if let Err(e) = std::fs::rename(&staged_file, &dest) {
            let _ = std::fs::remove_dir_all(&staging_dir);
            return Err(e.into());
        }
        extracted.push(dest);
    }

    let _ = std::fs::remove_dir_all(&staging_dir);
    Ok(extracted)
}

fn validate_safe_zip_entry_name(raw_name: &str) -> Result<(), RuntimeError> {
    if raw_name.is_empty()
        || raw_name.starts_with('/')
        || raw_name.starts_with('\\')
        || raw_name.contains('\0')
    {
        return Err(RuntimeError::ArchiveFailed(format!(
            "Unsafe zip entry path rejected: '{raw_name}'"
        )));
    }

    let normalized = raw_name.replace('\\', "/");
    let path = Path::new(&normalized);
    for comp in path.components() {
        match comp {
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(RuntimeError::ArchiveFailed(format!(
                    "Zip path traversal rejected: '{raw_name}'"
                )));
            }
            Component::Normal(_) | Component::CurDir => {}
        }
    }
    if normalized
        .as_bytes()
        .get(1)
        .is_some_and(|b| *b == b':')
    {
        return Err(RuntimeError::ArchiveFailed(format!(
            "Drive-prefixed zip path rejected: '{raw_name}'"
        )));
    }
    Ok(())
}

fn is_non_empty_file(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false)
}

fn non_empty_lookup(get_env: &dyn Fn(&str) -> Option<String>, key: &str) -> Option<String> {
    get_env(key)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn classify_ort_source(path: &Path, config: &AppConfig) -> String {
    if config.ort_dylib_path.as_deref() == Some(path) {
        return "config_override".to_string();
    }
    if path.starts_with(&config.runtime_dir) || path.starts_with(&config.base_dir) {
        return "managed_runtime".to_string();
    }
    let s = path.to_string_lossy().to_ascii_lowercase();
    if s.contains("site-packages") {
        return "python_site_packages".to_string();
    }
    "system_or_path".to_string()
}

fn classify_llama_source(path: &Path, config: &AppConfig) -> String {
    if config.llama_server_path.as_deref() == Some(path) {
        return "config_override".to_string();
    }
    if path.starts_with(&config.runtime_dir) || path.starts_with(&config.base_dir) {
        return "managed_runtime".to_string();
    }
    let s = path.to_string_lossy().to_ascii_lowercase();
    if s.contains(".unsloth") {
        return "unsloth_local".to_string();
    }
    "system_or_path".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use zip::write::SimpleFileOptions;

    fn make_temp_dir(label: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "lmt_rt_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn make_fake_pe_version_bytes(major: u16, minor: u16, build: u16, rev: u16) -> Vec<u8> {
        // Minimal valid DOS header (0x00..0x40) + PE\0\0 + COFF header (0x40..0x58)
        // + 52-byte VS_FIXEDFILEINFO (0x58..0x8C)
        let mut buf = vec![0u8; 256];
        // DOS MZ magic
        buf[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
        // e_lfanew = 0x40
        buf[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        // PE\0\0 signature
        buf[0x40..0x44].copy_from_slice(&0x0000_4550u32.to_le_bytes());
        // VS_FIXEDFILEINFO at offset 0x58 (after 24-byte PE + COFF header)
        let off = 0x58usize;
        buf[off..off + 4].copy_from_slice(&0xFEEF_04BDu32.to_le_bytes());
        buf[off + 4..off + 8].copy_from_slice(&0x0001_0000u32.to_le_bytes());
        let ms = ((major as u32) << 16) | (minor as u32);
        let ls = ((build as u32) << 16) | (rev as u32);
        buf[off + 8..off + 12].copy_from_slice(&ms.to_le_bytes());
        buf[off + 12..off + 16].copy_from_slice(&ls.to_le_bytes());
        buf
    }

    fn make_spoofed_non_pe_version_bytes(major: u16, minor: u16, build: u16, rev: u16) -> Vec<u8> {
        let mut buf = vec![b'X'; 128];
        buf[16..20].copy_from_slice(&0xFEEF_04BDu32.to_le_bytes());
        buf[20..24].copy_from_slice(&0x0001_0000u32.to_le_bytes());
        let ms = ((major as u32) << 16) | (minor as u32);
        let ls = ((build as u32) << 16) | (rev as u32);
        buf[24..28].copy_from_slice(&ms.to_le_bytes());
        buf[28..32].copy_from_slice(&ls.to_le_bytes());
        buf
    }

    #[test]
    fn manifest_entries_have_valid_https_urls_and_64_hex_sha256() {
        let manifest = RuntimeManager::manifest();
        assert!(manifest.len() >= 14);
        for spec in &manifest {
            assert!(
                spec.download_url.starts_with("https://"),
                "Manifest URL for {} must use https: {}",
                spec.id,
                spec.download_url
            );
            for mirror in &spec.mirror_urls {
                assert!(
                    mirror.starts_with("https://"),
                    "Mirror URL for {} must use https: {}",
                    spec.id,
                    mirror
                );
            }
            if spec.id == "llama_server_vulkan" {
                assert!(
                    spec.mirror_urls.is_empty(),
                    "llama_server_vulkan must not carry cross-variant CPU zip in mirror_urls"
                );
            }
            assert!(spec.expected_bytes > 0, "Expected non-zero bytes for {}", spec.id);
            let sha = spec.sha256.as_ref().expect("sha256 must be populated");
            assert_eq!(sha.len(), 64, "Invalid SHA256 length for {}", spec.id);
            assert!(
                sha.chars().all(|c| c.is_ascii_hexdigit()),
                "Non-hex SHA256 for {}",
                spec.id
            );
        }
    }

    #[test]
    fn verify_sha256_accepts_match_and_rejects_mismatch() {
        let dir = make_temp_dir("sha");
        let f = dir.join("sample.bin");
        std::fs::write(&f, b"hello manga translator").unwrap();

        let expected = hex::encode(Sha256::digest(b"hello manga translator"));
        RuntimeManager::verify_sha256(&f, &expected).unwrap();
        RuntimeManager::verify_sha256(&f, &expected.to_ascii_uppercase()).unwrap();

        let err = RuntimeManager::verify_sha256(&f, &"0".repeat(64)).unwrap_err();
        assert!(matches!(err, RuntimeError::ChecksumMismatch { .. }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ort_discovery_priority_and_stale_version_guard() {
        let root = make_temp_dir("ort_disc");
        let base_dir = root.join("app_data");
        let exe_dir = root.join("exe_dir");
        let path_dir = root.join("path_dir");
        let py_appdata = root.join("appdata");
        let explicit_dll = root.join("explicit").join("onnxruntime.dll");

        for d in [
            &base_dir.join("runtime").join("ort"),
            &exe_dir,
            &path_dir,
            &py_appdata
                .join("Python")
                .join("Python312")
                .join("site-packages")
                .join("onnxruntime")
                .join("capi"),
            &py_appdata
                .join("Python")
                .join("Python312")
                .join("site-packages")
                .join("nvidia")
                .join("cudnn")
                .join("bin"),
            explicit_dll.parent().unwrap(),
        ] {
            std::fs::create_dir_all(d).unwrap();
        }

        // Put stale 1.17.1 DLL in PATH
        let stale_path_dll = path_dir.join("onnxruntime.dll");
        std::fs::write(&stale_path_dll, make_fake_pe_version_bytes(1, 17, 1, 0)).unwrap();
        assert!(!is_compatible_onnxruntime_dll(&stale_path_dll));

        // Put valid 1.23.2 DLL in Python312 site-packages
        let py_dll = py_appdata
            .join("Python")
            .join("Python312")
            .join("site-packages")
            .join("onnxruntime")
            .join("capi")
            .join("onnxruntime.dll");
        std::fs::write(&py_dll, make_fake_pe_version_bytes(1, 23, 2, 0)).unwrap();
        assert!(is_compatible_onnxruntime_dll(&py_dll));

        let mut cfg = AppConfig::from_base_dir(base_dir.clone());
        let env_map = HashMap::from([("APPDATA", py_appdata.to_string_lossy().into_owned())]);
        let lookup = |k: &str| env_map.get(k).cloned();

        // Without explicit/exe/managed, finds Python312 (and skips stale 1.17.1 in PATH)
        let rm = RuntimeManager::new(cfg.clone());
        assert_eq!(
            rm.discover_onnxruntime_with(&lookup, Some(&exe_dir), std::slice::from_ref(&path_dir)),
            Some(py_dll.clone())
        );

        // Verify companion nvidia/cudnn/bin dir discovery
        let search_dirs = collect_ort_dll_search_dirs(&py_dll, &cfg);
        assert!(search_dirs.contains(&py_dll.parent().unwrap().to_path_buf()));
        assert!(search_dirs.contains(
            &py_appdata
                .join("Python")
                .join("Python312")
                .join("site-packages")
                .join("nvidia")
                .join("cudnn")
                .join("bin")
        ));

        // Managed runtime beats Python312
        let managed_dll = base_dir.join("runtime").join("ort").join("onnxruntime.dll");
        std::fs::write(&managed_dll, make_fake_pe_version_bytes(1, 24, 4, 0)).unwrap();
        assert_eq!(
            rm.discover_onnxruntime_with(&lookup, Some(&exe_dir), std::slice::from_ref(&path_dir)),
            Some(managed_dll.clone())
        );

        // <exe_dir> beats managed runtime
        let exe_dll = exe_dir.join("onnxruntime.dll");
        std::fs::write(&exe_dll, make_fake_pe_version_bytes(1, 24, 4, 0)).unwrap();
        assert_eq!(
            rm.discover_onnxruntime_with(&lookup, Some(&exe_dir), std::slice::from_ref(&path_dir)),
            Some(exe_dll)
        );

        // Explicit config override beats everything
        std::fs::write(&explicit_dll, make_fake_pe_version_bytes(1, 24, 4, 0)).unwrap();
        cfg.ort_dylib_path = Some(explicit_dll.clone());
        let rm2 = RuntimeManager::new(cfg);
        assert_eq!(
            rm2.discover_onnxruntime_with(&lookup, Some(&exe_dir), std::slice::from_ref(&path_dir)),
            Some(explicit_dll)
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn llama_discovery_priority_and_companion_torch_lib() {
        let root = make_temp_dir("llama_disc");
        let base_dir = root.join("app_data");
        let exe_dir = root.join("exe_dir");
        let path_dir = root.join("path_dir");
        let profile = root.join("user_profile");
        let unsloth_exe = profile
            .join(".unsloth")
            .join("llama.cpp")
            .join("build")
            .join("bin")
            .join("Release")
            .join("llama-server.exe");
        let torch_lib = profile
            .join(".unsloth")
            .join("studio")
            .join("unsloth_studio")
            .join("Lib")
            .join("site-packages")
            .join("torch")
            .join("lib");

        for d in [
            &base_dir.join("runtime").join("llama"),
            &exe_dir,
            &path_dir,
            unsloth_exe.parent().unwrap(),
            &torch_lib,
        ] {
            std::fs::create_dir_all(d).unwrap();
        }

        let path_exe = path_dir.join("llama-server.exe");
        std::fs::write(&path_exe, b"MZ-path").unwrap();
        std::fs::write(&unsloth_exe, b"MZ-unsloth").unwrap();

        let cfg = AppConfig::from_base_dir(base_dir.clone());
        let rm = RuntimeManager::new(cfg.clone());
        let env_map = HashMap::from([("USERPROFILE", profile.to_string_lossy().into_owned())]);
        let lookup = |k: &str| env_map.get(k).cloned();

        // Unsloth beats PATH
        assert_eq!(
            rm.discover_llama_server_with(&lookup, Some(&exe_dir), std::slice::from_ref(&path_dir)),
            Some(unsloth_exe.clone())
        );

        let llama_dirs = collect_llama_dll_search_dirs_with(
            &unsloth_exe,
            &cfg,
            Some(&profile.to_string_lossy()),
        );
        assert!(llama_dirs.contains(&torch_lib));

        // Managed runtime beats Unsloth
        let managed_exe = base_dir
            .join("runtime")
            .join("llama")
            .join("llama-server.exe");
        std::fs::write(&managed_exe, b"MZ-managed").unwrap();
        assert_eq!(
            rm.discover_llama_server_with(&lookup, Some(&exe_dir), std::slice::from_ref(&path_dir)),
            Some(managed_exe)
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn zip_extraction_extracts_nuget_dlls_and_rejects_zip_slip() {
        let root = make_temp_dir("zip_test");
        let nupkg_path = root.join("ort.nupkg");
        let out_dir = root.join("out_ort");

        {
            let file = std::fs::File::create(&nupkg_path).unwrap();
            let mut zip = zip::ZipWriter::new(file);
            let opts = SimpleFileOptions::default();
            zip.start_file("runtimes/win-x64/native/onnxruntime.dll", opts)
                .unwrap();
            zip.write_all(b"ort-dll-bytes").unwrap();
            zip.start_file(
                "runtimes/win-x64/native/onnxruntime_providers_shared.dll",
                opts,
            )
            .unwrap();
            zip.write_all(b"shared-dll-bytes").unwrap();
            zip.start_file("lib/net8.0/ignored.dll", opts).unwrap();
            zip.write_all(b"ignored").unwrap();
            zip.finish().unwrap();
        }

        let extracted =
            safe_extract_zip(&nupkg_path, &out_dir, ArchiveExtractKind::NugetDirectMlDlls).unwrap();
        assert_eq!(extracted.len(), 2);
        assert_eq!(
            std::fs::read(out_dir.join("onnxruntime.dll")).unwrap(),
            b"ort-dll-bytes"
        );
        assert_eq!(
            std::fs::read(out_dir.join("onnxruntime_providers_shared.dll")).unwrap(),
            b"shared-dll-bytes"
        );
        assert!(!out_dir.join("ignored.dll").exists());

        // Malicious zip-slip archive must be rejected
        let evil_zip = root.join("evil.zip");
        {
            let file = std::fs::File::create(&evil_zip).unwrap();
            let mut zip = zip::ZipWriter::new(file);
            let opts = SimpleFileOptions::default();
            zip.start_file("../../evil.dll", opts).unwrap();
            zip.write_all(b"pwned").unwrap();
            zip.finish().unwrap();
        }
        let err = safe_extract_zip(&evil_zip, &out_dir, ArchiveExtractKind::LlamaServerZip)
            .unwrap_err();
        assert!(matches!(err, RuntimeError::ArchiveFailed(_)));
        assert!(!root.join("evil.dll").exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn inspect_checks_models_dir_and_base_dir_without_network() {
        let root = make_temp_dir("inspect");
        let mut cfg = AppConfig::from_base_dir(root.clone());
        cfg.ort_dylib_path = Some(root.join("ort.dll"));
        cfg.llama_server_path = Some(root.join("llama-server.exe"));
        std::fs::write(root.join("ort.dll"), make_fake_pe_version_bytes(1, 23, 2, 0)).unwrap();
        std::fs::write(root.join("llama-server.exe"), b"MZ").unwrap();

        let rm = RuntimeManager::new(cfg.clone());
        let inv1 = rm.inspect();
        assert!(!inv1.all_required_ready);
        assert!(inv1.onnxruntime_dll.is_some());
        assert!(inv1.llama_server_exe.is_some());

        // Populate all required model files under models_dir / base_dir
        for spec in RuntimeManager::manifest() {
            if spec.required
                && !matches!(
                    spec.kind,
                    ArtifactKind::OnnxRuntimeDll | ArtifactKind::LlamaServerExe
                )
            {
                let p = rm.target_path_for(&spec);
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(&p, b"stub-model-bytes").unwrap();
            }
        }

        let inv2 = rm.inspect();
        assert!(inv2.all_required_ready);
        let report = rm.format_check_report().to_ascii_lowercase();
        assert!(report.contains("onnx"));
        assert!(report.contains("llama"));
        assert!(report.contains("model"));
        assert!(report.contains("ready"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn download_artifact_verifies_sha256_extracts_zip_and_rejects_corruption() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        let root = make_temp_dir("dl_mock");
        let cfg = AppConfig::from_base_dir(root.clone());
        let rm = RuntimeManager::new(cfg);

        // 1. Direct binary download (positive)
        let payload = b"onnx-model-test-payload-bytes".to_vec();
        let payload_sha = hex::encode(Sha256::digest(&payload));

        Mock::given(method("GET"))
            .and(path("/model.onnx"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(payload.clone()))
            .mount(&server)
            .await;

        let spec_ok = ModelArtifactSpec {
            id: "test_model_ok".to_string(),
            kind: ArtifactKind::OnnxDetectorModel,
            profile: InstallProfile::CoreRequired,
            filename: "test.onnx".to_string(),
            relative_subdir: "models/ocr".to_string(),
            download_url: format!("{}/model.onnx", server.uri()),
            mirror_urls: vec![],
            expected_bytes: payload.len() as u64,
            sha256: Some(payload_sha),
            required: true,
            archive_extract: ArchiveExtractKind::None,
        };

        let mut events = 0usize;
        let out_path = rm
            .download_artifact(&spec_ok, &mut |_id, _done, _tot| {
                events += 1;
            })
            .await
            .expect("valid download must succeed");
        assert!(events >= 1);
        assert_eq!(std::fs::read(&out_path).unwrap(), payload);
        assert!(
            !PathBuf::from(format!("{}.part", out_path.display())).exists(),
            "leftover .part file must not remain"
        );

        // 2. Checksum mismatch must fail and leave no target file
        let spec_bad_sha = ModelArtifactSpec {
            id: "test_model_bad_sha".to_string(),
            filename: "bad.onnx".to_string(),
            sha256: Some("f".repeat(64)),
            ..spec_ok.clone()
        };
        let err = rm
            .download_artifact(&spec_bad_sha, &mut |_, _, _| {})
            .await
            .unwrap_err();
        assert!(matches!(err, RuntimeError::ChecksumMismatch { .. }));
        assert!(!rm.target_path_for(&spec_bad_sha).exists());

        // 3. Zip download + extraction via NugetDirectMlDlls
        let mut zip_buf = std::io::Cursor::new(Vec::<u8>::new());
        {
            let mut zw = zip::ZipWriter::new(&mut zip_buf);
            let opts = SimpleFileOptions::default();
            zw.start_file("runtimes/win-x64/native/onnxruntime.dll", opts)
                .unwrap();
            zw.write_all(b"fake-ort-dll").unwrap();
            zw.finish().unwrap();
        }
        let zip_bytes = zip_buf.into_inner();
        let zip_sha = hex::encode(Sha256::digest(&zip_bytes));

        Mock::given(method("GET"))
            .and(path("/ort.nupkg"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(zip_bytes.clone()))
            .mount(&server)
            .await;

        let spec_zip = ModelArtifactSpec {
            id: "test_ort_nupkg".to_string(),
            kind: ArtifactKind::OnnxRuntimeDll,
            profile: InstallProfile::CoreRequired,
            filename: "onnxruntime.dll".to_string(),
            relative_subdir: "runtime/ort".to_string(),
            download_url: format!("{}/ort.nupkg", server.uri()),
            mirror_urls: vec![],
            expected_bytes: zip_bytes.len() as u64,
            sha256: Some(zip_sha),
            required: true,
            archive_extract: ArchiveExtractKind::NugetDirectMlDlls,
        };
        let extracted_dll = rm
            .download_artifact(&spec_zip, &mut |_, _, _| {})
            .await
            .expect("nupkg download and extract must succeed");
        assert_eq!(std::fs::read(&extracted_dll).unwrap(), b"fake-ort-dll");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn pe_version_and_ort_compatibility_rejects_corrupt_truncated_and_spoofed_dlls() {
        let root = make_temp_dir("pe_compat");

        let valid_123 = root.join("valid_123.dll");
        std::fs::write(&valid_123, make_fake_pe_version_bytes(1, 23, 25, 1021)).unwrap();
        assert_eq!(read_pe_file_version(&valid_123), Some((1, 23, 25, 1021)));
        assert!(is_compatible_onnxruntime_dll(&valid_123));

        let stale_117 = root.join("stale_117.dll");
        std::fs::write(&stale_117, make_fake_pe_version_bytes(1, 17, 2609, 1409)).unwrap();
        assert_eq!(read_pe_file_version(&stale_117), Some((1, 17, 2609, 1409)));
        assert!(!is_compatible_onnxruntime_dll(&stale_117));

        let corrupt_59b = root.join("corrupt_59b.dll");
        std::fs::write(
            &corrupt_59b,
            b"This is a 59-byte corrupt text file pretending to be ORT!XX",
        )
        .unwrap();
        assert_eq!(std::fs::metadata(&corrupt_59b).unwrap().len(), 59);
        assert_eq!(read_pe_file_version(&corrupt_59b), None);
        assert!(!is_compatible_onnxruntime_dll(&corrupt_59b));

        // Truncated 512-byte DLL: valid MZ + PE\0\0 header, truncated before VS_FIXEDFILEINFO
        let trunc_512 = root.join("trunc_512.dll");
        let mut trunc_bytes = vec![0u8; 512];
        trunc_bytes[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
        trunc_bytes[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        trunc_bytes[0x80..0x84].copy_from_slice(&0x0000_4550u32.to_le_bytes());
        std::fs::write(&trunc_512, &trunc_bytes).unwrap();
        assert_eq!(read_pe_file_version(&trunc_512), None);
        assert!(!is_compatible_onnxruntime_dll(&trunc_512));

        // Non-PE file containing raw VS_FIXEDFILEINFO signature bytes must be rejected
        let spoofed_non_pe = root.join("spoofed_non_pe.dll");
        std::fs::write(
            &spoofed_non_pe,
            make_spoofed_non_pe_version_bytes(1, 24, 0, 0),
        )
        .unwrap();
        assert_eq!(read_pe_file_version(&spoofed_non_pe), None);
        assert!(!is_compatible_onnxruntime_dll(&spoofed_non_pe));

        let empty_dll = root.join("empty.dll");
        std::fs::write(&empty_dll, b"").unwrap();
        assert!(!is_compatible_onnxruntime_dll(&empty_dll));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn safe_extract_zip_is_atomic_on_later_traversal_or_corrupt_entry() {
        let root = make_temp_dir("zip_atomic");
        let out_dir = root.join("runtime_llama");
        std::fs::create_dir_all(&out_dir).unwrap();

        // 1. Valid entry followed by traversal entry: must reject and leave ZERO files in target_dir
        let traversal_zip = root.join("partial_then_evil.zip");
        {
            let file = std::fs::File::create(&traversal_zip).unwrap();
            let mut zw = zip::ZipWriter::new(file);
            let opts = SimpleFileOptions::default();
            zw.start_file("bin/llama-server.exe", opts).unwrap();
            zw.write_all(b"good-exe").unwrap();
            zw.start_file("foo/../../evil.dll", opts).unwrap();
            zw.write_all(b"pwn").unwrap();
            zw.finish().unwrap();
        }
        let err = safe_extract_zip(&traversal_zip, &out_dir, ArchiveExtractKind::LlamaServerZip)
            .unwrap_err();
        assert!(matches!(err, RuntimeError::ArchiveFailed(_)));
        assert!(
            !out_dir.join("llama-server.exe").exists(),
            "first entry must not be left behind when later entry fails traversal check"
        );
        assert!(
            std::fs::read_dir(&out_dir).unwrap().next().is_none(),
            "target_dir must remain completely clean after rejected archive"
        );

        // 2. Valid entry followed by corrupted CRC/deflate stream: staging must clean up all partial files
        let mut corrupt_zip_buf = std::io::Cursor::new(Vec::<u8>::new());
        {
            let mut zw = zip::ZipWriter::new(&mut corrupt_zip_buf);
            let opts = SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            zw.start_file("bin/llama-server.exe", opts).unwrap();
            zw.write_all(b"good-exe").unwrap();
            zw.start_file("bin/ggml.dll", opts).unwrap();
            zw.write_all(b"MARKER_CORRUPT_CRC_DATA").unwrap();
            zw.finish().unwrap();
        }
        let mut corrupt_bytes = corrupt_zip_buf.into_inner();
        let needle = b"MARKER_CORRUPT_CRC_DATA";
        let pos = corrupt_bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("marker present in stored zip");
        corrupt_bytes[pos] ^= 0xFF;
        let corrupt_zip = root.join("corrupt_second_entry.zip");
        std::fs::write(&corrupt_zip, &corrupt_bytes).unwrap();

        let err2 = safe_extract_zip(&corrupt_zip, &out_dir, ArchiveExtractKind::LlamaServerZip)
            .unwrap_err();
        assert!(matches!(err2, RuntimeError::ArchiveFailed(_) | RuntimeError::Io(_)));
        assert!(!out_dir.join("llama-server.exe").exists());
        assert!(!out_dir.join("ggml.dll").exists());
        assert!(
            std::fs::read_dir(&out_dir).unwrap().next().is_none(),
            "no .part or staging directories may remain after corrupt extraction"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn download_artifact_mirror_fallback_enforces_sha256() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        let root = make_temp_dir("dl_mirror");
        let cfg = AppConfig::from_base_dir(root.clone());
        let rm = RuntimeManager::new(cfg);

        let good_payload = b"valid-mirror-onnx-payload-bytes".to_vec();
        let good_sha = hex::encode(Sha256::digest(&good_payload));
        let bad_payload = vec![b'Z'; good_payload.len()]; // same expected_bytes, wrong SHA256

        Mock::given(method("GET"))
            .and(path("/primary-404.onnx"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/mirror-good.onnx"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(good_payload.clone()))
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/mirror-corrupt.onnx"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(bad_payload))
            .mount(&server)
            .await;

        // (a) Primary returns 404 -> same-hash mirror succeeds with SHA256 verified
        let spec_good_mirror = ModelArtifactSpec {
            id: "mirror_ok".to_string(),
            kind: ArtifactKind::OnnxDetectorModel,
            profile: InstallProfile::CoreRequired,
            filename: "good_mirror.onnx".to_string(),
            relative_subdir: "models/ocr".to_string(),
            download_url: format!("{}/primary-404.onnx", server.uri()),
            mirror_urls: vec![format!("{}/mirror-good.onnx", server.uri())],
            expected_bytes: good_payload.len() as u64,
            sha256: Some(good_sha.clone()),
            required: true,
            archive_extract: ArchiveExtractKind::None,
        };
        let ok_path = rm
            .download_artifact(&spec_good_mirror, &mut |_, _, _| {})
            .await
            .expect("matching mirror must succeed");
        assert_eq!(std::fs::read(&ok_path).unwrap(), good_payload);

        // (b) Primary returns 404 -> corrupted mirror (same byte count, wrong SHA256) fails with ChecksumMismatch
        let spec_bad_mirror = ModelArtifactSpec {
            id: "mirror_corrupt".to_string(),
            filename: "bad_mirror.onnx".to_string(),
            mirror_urls: vec![format!("{}/mirror-corrupt.onnx", server.uri())],
            sha256: Some(good_sha),
            ..spec_good_mirror
        };
        let err = rm
            .download_artifact(&spec_bad_mirror, &mut |_, _, _| {})
            .await
            .unwrap_err();
        assert!(matches!(err, RuntimeError::ChecksumMismatch { .. }));
        assert!(!rm.target_path_for(&spec_bad_mirror).exists());
        assert!(!PathBuf::from(format!("{}.part", rm.target_path_for(&spec_bad_mirror).display())).exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn ensure_all_ready_falls_back_from_vulkan_to_cpu_and_skips_redundant_gguf() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        let root = make_temp_dir("ensure_fallback");
        let mut cfg = AppConfig::from_base_dir(root.clone());

        // Pre-install valid ORT 1.23.2 DLL via config override and pre-install compact 1.8B GGUF
        let ort_path = root.join("runtime").join("ort").join("onnxruntime.dll");
        std::fs::create_dir_all(ort_path.parent().unwrap()).unwrap();
        std::fs::write(&ort_path, make_fake_pe_version_bytes(1, 23, 2, 0)).unwrap();
        cfg.ort_dylib_path = Some(ort_path);

        let compact_gguf = root
            .join("models")
            .join("translate")
            .join("HY-MT1.5-1.8B-Q4_K_M.gguf");
        std::fs::create_dir_all(compact_gguf.parent().unwrap()).unwrap();
        std::fs::write(&compact_gguf, b"stub-1.8b-gguf").unwrap();

        let rm = RuntimeManager::new(cfg);

        // Prepare valid llama-server-cpu zip
        let mut cpu_zip_buf = std::io::Cursor::new(Vec::<u8>::new());
        {
            let mut zw = zip::ZipWriter::new(&mut cpu_zip_buf);
            let opts = SimpleFileOptions::default();
            zw.start_file("bin/llama-server.exe", opts).unwrap();
            zw.write_all(b"MZ-cpu-llama-server").unwrap();
            zw.finish().unwrap();
        }
        let cpu_zip_bytes = cpu_zip_buf.into_inner();
        let cpu_zip_sha = hex::encode(Sha256::digest(&cpu_zip_bytes));

        let det_bytes = b"detector-onnx-bytes".to_vec();
        let det_sha = hex::encode(Sha256::digest(&det_bytes));

        Mock::given(method("GET"))
            .and(path("/detector.onnx"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(det_bytes.clone()))
            .mount(&server)
            .await;

        // Vulkan fails with 404; CPU fallback succeeds
        Mock::given(method("GET"))
            .and(path("/llama-vulkan.zip"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/llama-cpu.zip"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(cpu_zip_bytes.clone()))
            .mount(&server)
            .await;

        // 7B GGUF endpoint returns 500 if ever hit — must NOT be requested because 1.8B GGUF is present
        Mock::given(method("GET"))
            .and(path("/hy-mt-7b.gguf"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&server)
            .await;

        let manifest = vec![
            ModelArtifactSpec {
                id: "comic_text_detector".to_string(),
                kind: ArtifactKind::OnnxDetectorModel,
                profile: InstallProfile::CoreRequired,
                filename: "comic-text-detector.onnx".to_string(),
                relative_subdir: "models/ocr".to_string(),
                download_url: format!("{}/detector.onnx", server.uri()),
                mirror_urls: vec![],
                expected_bytes: det_bytes.len() as u64,
                sha256: Some(det_sha),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "hy_mt_7b_q4_k_m".to_string(),
                kind: ArtifactKind::GgufTranslationModel,
                profile: InstallProfile::RecommendedGpu,
                filename: "HY-MT1.5-7B-Q4_K_M.gguf".to_string(),
                relative_subdir: "models/translate".to_string(),
                download_url: format!("{}/hy-mt-7b.gguf", server.uri()),
                mirror_urls: vec![],
                expected_bytes: 4_624_649_312,
                sha256: Some("0".repeat(64)),
                required: true,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "hy_mt_1_8b_q4_k_m".to_string(),
                kind: ArtifactKind::GgufTranslationModel,
                profile: InstallProfile::CompactLowVram,
                filename: "HY-MT1.5-1.8B-Q4_K_M.gguf".to_string(),
                relative_subdir: "models/translate".to_string(),
                download_url: format!("{}/hy-mt-1.8b.gguf", server.uri()),
                mirror_urls: vec![],
                expected_bytes: 1_133_080_512,
                sha256: Some("0".repeat(64)),
                required: false,
                archive_extract: ArchiveExtractKind::None,
            },
            ModelArtifactSpec {
                id: "llama_server_vulkan".to_string(),
                kind: ArtifactKind::LlamaServerExe,
                profile: InstallProfile::RecommendedGpu,
                filename: "llama-server.exe".to_string(),
                relative_subdir: "runtime/llama".to_string(),
                download_url: format!("{}/llama-vulkan.zip", server.uri()),
                mirror_urls: vec![],
                expected_bytes: 38_939_211,
                sha256: Some("0".repeat(64)),
                required: true,
                archive_extract: ArchiveExtractKind::LlamaServerZip,
            },
            ModelArtifactSpec {
                id: "llama_server_cpu".to_string(),
                kind: ArtifactKind::LlamaServerExe,
                profile: InstallProfile::OptionalFallback,
                filename: "llama-server.exe".to_string(),
                relative_subdir: "runtime/llama".to_string(),
                download_url: format!("{}/llama-cpu.zip", server.uri()),
                mirror_urls: vec![],
                expected_bytes: cpu_zip_bytes.len() as u64,
                sha256: Some(cpu_zip_sha),
                required: false,
                archive_extract: ArchiveExtractKind::LlamaServerZip,
            },
        ];

        let inv = rm
            .ensure_all_ready_with(&manifest, &|_| None, None, &[], &mut |_, _, _| {})
            .await
            .expect("ensure_all_ready_with must succeed via cpu fallback and skip 7b gguf");

        assert!(inv.all_required_ready);
        let expected_llama = root.join("runtime").join("llama").join("llama-server.exe");
        assert_eq!(inv.llama_server_exe, Some(expected_llama.clone()));
        assert_eq!(std::fs::read(&expected_llama).unwrap(), b"MZ-cpu-llama-server");
        assert!(!root.join("models").join("translate").join("HY-MT1.5-7B-Q4_K_M.gguf").exists());
        assert_eq!(
            std::fs::read(root.join("models").join("ocr").join("comic-text-detector.onnx")).unwrap(),
            det_bytes
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
