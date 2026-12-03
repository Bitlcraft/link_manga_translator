use std::path::{Path, PathBuf};
use serde::{Deserialize, Serialize};
use crate::core::error::AppError;
use crate::core::types::AuthConfig;

fn non_empty_env_with(get_env: &dyn Fn(&str) -> Option<String>, key: &str) -> Option<String> {
    get_env(key)
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct XEndpointConfig {
    pub syndication_base: String,
    pub api_base: String,
    pub fxtwitter_base: String,
    pub vxtwitter_base: String,
    pub web_base: String,
}

impl XEndpointConfig {
    pub fn from_env() -> Self {
        Self::from_env_lookup(&|k| std::env::var(k).ok())
    }

    pub fn from_env_lookup(get_env: &dyn Fn(&str) -> Option<String>) -> Self {
        Self {
            syndication_base: non_empty_env_with(get_env, "LMT_X_SYNDICATION_BASE")
                .unwrap_or_else(|| "https://cdn.syndication.twimg.com".to_string()),
            api_base: non_empty_env_with(get_env, "LMT_X_API_BASE")
                .unwrap_or_else(|| "https://x.com/i/api".to_string()),
            fxtwitter_base: non_empty_env_with(get_env, "LMT_X_FXTWITTER_BASE")
                .unwrap_or_else(|| "https://api.fxtwitter.com".to_string()),
            vxtwitter_base: non_empty_env_with(get_env, "LMT_X_VXTWITTER_BASE")
                .unwrap_or_else(|| "https://api.vxtwitter.com".to_string()),
            web_base: non_empty_env_with(get_env, "LMT_X_WEB_BASE")
                .unwrap_or_else(|| "https://x.com".to_string()),
        }
    }
}

impl Default for XEndpointConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ZoomAnchorMode {
    #[default]
    Cursor,
    Center,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum AcceleratorBackend {
    #[default]
    Auto,
    Cuda,
    Vulkan,
    Metal,
    Cpu,
}

impl AcceleratorBackend {
    pub fn label_ru(self) -> &'static str {
        match self {
            Self::Auto => "Авто (по видеокарте)",
            Self::Cuda => "NVIDIA CUDA",
            Self::Vulkan => "Vulkan (AMD / Intel / Универсальный)",
            Self::Metal => "Apple Metal (macOS)",
            Self::Cpu => "Только CPU",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum TargetLanguage {
    #[default]
    Russian,
    English,
    Ukrainian,
    German,
    French,
    Spanish,
    Polish,
    Portuguese,
    Italian,
    Turkish,
}

impl TargetLanguage {
    pub const ALL: &'static [TargetLanguage] = &[
        Self::Russian,
        Self::English,
        Self::Ukrainian,
        Self::German,
        Self::French,
        Self::Spanish,
        Self::Polish,
        Self::Portuguese,
        Self::Italian,
        Self::Turkish,
    ];

    pub fn code(self) -> &'static str {
        match self {
            Self::Russian => "ru",
            Self::English => "en",
            Self::Ukrainian => "ua",
            Self::German => "de",
            Self::French => "fr",
            Self::Spanish => "es",
            Self::Polish => "pl",
            Self::Portuguese => "pt",
            Self::Italian => "it",
            Self::Turkish => "tr",
        }
    }

    pub fn prompt_name(self) -> &'static str {
        match self {
            Self::Russian => "Russian",
            Self::English => "English",
            Self::Ukrainian => "Ukrainian",
            Self::German => "German",
            Self::French => "French",
            Self::Spanish => "Spanish",
            Self::Polish => "Polish",
            Self::Portuguese => "Portuguese",
            Self::Italian => "Italian",
            Self::Turkish => "Turkish",
        }
    }

    pub fn label_native(self) -> &'static str {
        match self {
            Self::Russian => "Русский (RU)",
            Self::English => "English (EN)",
            Self::Ukrainian => "Українська (UA)",
            Self::German => "Deutsch (DE)",
            Self::French => "Français (FR)",
            Self::Spanish => "Español (ES)",
            Self::Polish => "Polski (PL)",
            Self::Portuguese => "Português (PT)",
            Self::Italian => "Italiano (IT)",
            Self::Turkish => "Türkçe (TR)",
        }
    }

    pub fn label_ru(self) -> &'static str {
        self.label_native()
    }

    pub fn uses_cyrillic(self) -> bool {
        matches!(self, Self::Russian | Self::Ukrainian)
    }
}

fn default_font_scale() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AppConfig {
    pub base_dir: PathBuf,
    pub models_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub config_path: PathBuf,
    pub ort_dylib_path: Option<PathBuf>,
    pub llama_server_path: Option<PathBuf>,
    pub extra_ort_dll_dirs: Vec<PathBuf>,
    pub extra_llama_dll_dirs: Vec<PathBuf>,
    pub x_endpoints: XEndpointConfig,
    pub prefer_gpu: bool,
    pub llama_port: u16,
    pub llama_ctx_size: u32,
    pub llama_gpu_layers: i32,
    pub max_concurrent_downloads: usize,
    pub request_timeout_secs: u64,
    #[serde(default)]
    pub auth: AuthConfig,
    #[serde(default)]
    pub selected_gguf_path: Option<PathBuf>,
    #[serde(default)]
    pub zoom_anchor: ZoomAnchorMode,
    #[serde(default = "default_font_scale")]
    pub font_scale: f32,
    #[serde(default)]
    pub accelerator_backend: AcceleratorBackend,
    #[serde(default)]
    pub target_language: TargetLanguage,
    #[serde(default)]
    pub recent_urls: Vec<String>,
}

impl AppConfig {
    pub fn from_base_dir(base_dir: PathBuf) -> Self {
        Self::from_base_dir_with_x(base_dir, XEndpointConfig::default())
    }

    pub fn from_base_dir_with_x(base_dir: PathBuf, x_endpoints: XEndpointConfig) -> Self {
        Self {
            models_dir: base_dir.join("models"),
            runtime_dir: base_dir.join("runtime"),
            cache_dir: base_dir.join("cache"),
            config_path: base_dir.join("config.json"),
            base_dir,
            ort_dylib_path: None,
            llama_server_path: None,
            extra_ort_dll_dirs: Vec::new(),
            extra_llama_dll_dirs: Vec::new(),
            x_endpoints,
            prefer_gpu: true,
            llama_port: 0,
            llama_ctx_size: 4096,
            llama_gpu_layers: -1,
            max_concurrent_downloads: 4,
            request_timeout_secs: 30,
            auth: AuthConfig::default(),
            selected_gguf_path: None,
            zoom_anchor: ZoomAnchorMode::Cursor,
            font_scale: default_font_scale(),
            accelerator_backend: AcceleratorBackend::Auto,
            target_language: TargetLanguage::Russian,
            recent_urls: Vec::new(),
        }
    }

    pub fn record_recent_url(&mut self, url: &str) {
        let trimmed = url.trim();
        if trimmed.is_empty() {
            return;
        }
        self.recent_urls.retain(|u| u != trimmed);
        self.recent_urls.insert(0, trimmed.to_string());
        self.recent_urls.truncate(15);
    }

    pub fn portable_data_dir_pointer_path() -> Option<PathBuf> {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("data_dir.txt")))
    }

    pub fn default_portable_base_dir() -> Option<PathBuf> {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))?;
        let pointer = exe_dir.join("data_dir.txt");
        if pointer.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&pointer) {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    return Some(PathBuf::from(trimmed));
                }
            }
        }
        Some(exe_dir)
    }

    pub fn set_custom_data_dir(&mut self, new_base_dir: PathBuf) -> Result<(), AppError> {
        std::fs::create_dir_all(&new_base_dir)?;
        self.base_dir = new_base_dir.clone();
        self.models_dir = new_base_dir.join("models");
        self.runtime_dir = new_base_dir.join("runtime");
        self.cache_dir = new_base_dir.join("cache");
        self.config_path = new_base_dir.join("config.json");
        if let Some(pointer) = Self::portable_data_dir_pointer_path() {
            let _ = std::fs::write(&pointer, new_base_dir.to_string_lossy().as_ref());
        }
        self.save()
    }

    pub fn from_env() -> Result<Self, AppError> {
        let get_env = |k: &str| std::env::var(k).ok();
        if non_empty_env_with(&get_env, "LMT_MODELS_DIR").is_some()
            || non_empty_env_with(&get_env, "LMT_CACHE_DIR").is_some()
        {
            return Self::from_env_lookup(&get_env);
        }
        if let Some(portable_dir) = Self::default_portable_base_dir() {
            let x_endpoints = XEndpointConfig::from_env_lookup(&get_env);
            let mut cfg = Self::from_base_dir_with_x(portable_dir, x_endpoints);
            if let Some(ort_path) = non_empty_env_with(&get_env, "ORT_DYLIB_PATH") {
                cfg.ort_dylib_path = Some(PathBuf::from(ort_path));
            }
            return Ok(cfg);
        }
        Self::from_env_lookup(&get_env)
    }

    pub fn from_env_lookup(get_env: &dyn Fn(&str) -> Option<String>) -> Result<Self, AppError> {
        let base_dir = non_empty_env_with(get_env, "LMT_MODELS_DIR")
            .map(PathBuf::from)
            .or_else(|| non_empty_env_with(get_env, "LMT_CACHE_DIR").map(PathBuf::from))
            .or_else(|| {
                non_empty_env_with(get_env, "LOCALAPPDATA")
                    .map(|p| PathBuf::from(p).join("link_manga_translator"))
            })
            .ok_or_else(|| {
                AppError::Config(
                    "Unable to determine data directory: LMT_MODELS_DIR, LMT_CACHE_DIR, and LOCALAPPDATA are all unset"
                        .to_string(),
                )
            })?;

        let x_endpoints = XEndpointConfig::from_env_lookup(get_env);
        let mut cfg = Self::from_base_dir_with_x(base_dir, x_endpoints);
        if let Some(ort_path) = non_empty_env_with(get_env, "ORT_DYLIB_PATH") {
            cfg.ort_dylib_path = Some(PathBuf::from(ort_path));
        }
        Ok(cfg)
    }

    pub fn load_or_default() -> Result<Self, AppError> {
        let default_cfg = Self::from_env()?;
        let get_env = |k: &str| std::env::var(k).ok();
        if default_cfg.config_path.is_file() {
            let mut loaded = Self::load_from_file(&default_cfg.config_path)?;
            loaded.x_endpoints = XEndpointConfig::from_env_lookup(&get_env);
            if let Some(ort_path) = non_empty_env_with(&get_env, "ORT_DYLIB_PATH") {
                loaded.ort_dylib_path = Some(PathBuf::from(ort_path));
            }
            // Pin directory layout to resolved portable/env directory so moving the folder works seamlessly
            loaded.base_dir = default_cfg.base_dir;
            loaded.models_dir = default_cfg.models_dir;
            loaded.runtime_dir = default_cfg.runtime_dir;
            loaded.cache_dir = default_cfg.cache_dir;
            loaded.config_path = default_cfg.config_path;
            Ok(loaded)
        } else {
            // Create config.json right next to the app on first launch so settings are visible & portable
            let _ = default_cfg.save();
            Ok(default_cfg)
        }
    }

    pub fn load_or_default_with(get_env: &dyn Fn(&str) -> Option<String>) -> Result<Self, AppError> {
        let default_cfg = Self::from_env_lookup(get_env)?;
        if default_cfg.config_path.is_file() {
            let mut loaded = Self::load_from_file(&default_cfg.config_path)?;
            // Preserve live env X endpoint overrides when explicitly set
            loaded.x_endpoints = XEndpointConfig::from_env_lookup(get_env);
            // Apply live ORT_DYLIB_PATH override when non-empty in env
            if let Some(ort_path) = non_empty_env_with(get_env, "ORT_DYLIB_PATH") {
                loaded.ort_dylib_path = Some(PathBuf::from(ort_path));
            }
            // Pin directory layout under LMT_MODELS_DIR when explicitly set in env
            if non_empty_env_with(get_env, "LMT_MODELS_DIR").is_some() {
                loaded.base_dir = default_cfg.base_dir;
                loaded.models_dir = default_cfg.models_dir;
                loaded.runtime_dir = default_cfg.runtime_dir;
                loaded.cache_dir = default_cfg.cache_dir;
                loaded.config_path = default_cfg.config_path;
            }
            Ok(loaded)
        } else {
            Ok(default_cfg)
        }
    }

    pub fn load_from_file(path: &Path) -> Result<Self, AppError> {
        let raw = std::fs::read_to_string(path)?;
        let clean = raw.trim_start_matches('\u{feff}');
        serde_json::from_str::<Self>(clean)
            .map_err(|e| AppError::Config(format!("Failed to parse {}: {e}", path.display())))
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), AppError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| AppError::Config(format!("Failed to serialize config: {e}")))?;
        std::fs::write(path, json)?;
        Ok(())
    }

    pub fn save(&self) -> Result<(), AppError> {
        self.save_to_file(&self.config_path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn lookup_from_map(map: HashMap<&'static str, &'static str>) -> impl Fn(&str) -> Option<String> {
        move |k| map.get(k).map(|v| (*v).to_string())
    }

    #[test]
    fn base_dir_prefers_lmt_models_dir_then_cache_dir_then_localappdata() {
        let env1 = lookup_from_map(HashMap::from([
            ("LMT_MODELS_DIR", r"C:\custom\models_root"),
            ("LMT_CACHE_DIR", r"C:\custom\cache_root"),
            ("LOCALAPPDATA", r"C:\Users\demo\AppData\Local"),
        ]));
        let cfg1 = AppConfig::from_env_lookup(&env1).unwrap();
        assert_eq!(cfg1.base_dir, PathBuf::from(r"C:\custom\models_root"));
        assert_eq!(cfg1.models_dir, PathBuf::from(r"C:\custom\models_root\models"));
        assert_eq!(cfg1.runtime_dir, PathBuf::from(r"C:\custom\models_root\runtime"));
        assert_eq!(cfg1.cache_dir, PathBuf::from(r"C:\custom\models_root\cache"));
        assert_eq!(cfg1.config_path, PathBuf::from(r"C:\custom\models_root\config.json"));

        // Empty LMT_MODELS_DIR must be treated as unset -> fallback to LMT_CACHE_DIR
        let env2 = lookup_from_map(HashMap::from([
            ("LMT_MODELS_DIR", "   "),
            ("LMT_CACHE_DIR", r"C:\custom\cache_root"),
            ("LOCALAPPDATA", r"C:\Users\demo\AppData\Local"),
        ]));
        let cfg2 = AppConfig::from_env_lookup(&env2).unwrap();
        assert_eq!(cfg2.base_dir, PathBuf::from(r"C:\custom\cache_root"));

        // Empty LMT_MODELS_DIR and LMT_CACHE_DIR -> fallback to %LOCALAPPDATA%\link_manga_translator
        let env3 = lookup_from_map(HashMap::from([
            ("LMT_MODELS_DIR", ""),
            ("LOCALAPPDATA", r"C:\Users\demo\AppData\Local"),
        ]));
        let cfg3 = AppConfig::from_env_lookup(&env3).unwrap();
        assert_eq!(
            cfg3.base_dir,
            PathBuf::from(r"C:\Users\demo\AppData\Local\link_manga_translator")
        );

        // All unset -> clear Config error
        let env4 = lookup_from_map(HashMap::new());
        assert!(matches!(AppConfig::from_env_lookup(&env4), Err(AppError::Config(_))));
    }

    #[test]
    fn x_endpoint_config_env_overrides_and_empty_string_handling() {
        let env = lookup_from_map(HashMap::from([
            ("LMT_X_SYNDICATION_BASE", "http://127.0.0.1:8081/x/syndication"),
            ("LMT_X_API_BASE", ""),
            ("LMT_X_FXTWITTER_BASE", "http://127.0.0.1:8081/fx"),
            ("LMT_X_VXTWITTER_BASE", "   "),
            ("LMT_X_WEB_BASE", "http://127.0.0.1:8081/web"),
        ]));
        let x = XEndpointConfig::from_env_lookup(&env);
        assert_eq!(x.syndication_base, "http://127.0.0.1:8081/x/syndication");
        assert_eq!(x.api_base, "https://x.com/i/api");
        assert_eq!(x.fxtwitter_base, "http://127.0.0.1:8081/fx");
        assert_eq!(x.vxtwitter_base, "https://api.vxtwitter.com");
        assert_eq!(x.web_base, "http://127.0.0.1:8081/web");
    }

    #[test]
    fn config_json_roundtrip_and_zero_paid_api_fields() {
        let temp_root = std::env::temp_dir().join(format!(
            "lmt_cfg_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut cfg = AppConfig::from_base_dir(temp_root.clone());
        cfg.llama_port = 18123;
        cfg.prefer_gpu = false;
        cfg.extra_ort_dll_dirs.push(PathBuf::from(r"C:\ort_extra"));
        cfg.save().unwrap();

        let reloaded = AppConfig::load_from_file(&cfg.config_path).unwrap();
        assert_eq!(reloaded, cfg);

        let serialized = std::fs::read_to_string(&cfg.config_path).unwrap().to_lowercase();
        for forbidden in ["api_key", "openai", "anthropic", "deepl", "gemini"] {
            assert!(!serialized.contains(forbidden), "unexpected field {forbidden}");
        }

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn load_or_default_pins_lmt_models_dir_and_applies_ort_dylib_path() {
        let temp_root = std::env::temp_dir().join(format!(
            "lmt_cfg_pin_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut stale_cfg = AppConfig::from_base_dir(PathBuf::from(r"D:\stale\moved_root"));
        stale_cfg.prefer_gpu = false;
        stale_cfg.llama_port = 19001;
        stale_cfg.ort_dylib_path = Some(PathBuf::from(r"D:\stale\saved_ort.dll"));
        // Persist the stale config.json inside temp_root (simulating copied/moved config under LMT_MODELS_DIR)
        let config_in_pinned_dir = temp_root.join("config.json");
        stale_cfg.save_to_file(&config_in_pinned_dir).unwrap();

        let temp_str: &'static str = Box::leak(temp_root.to_string_lossy().into_owned().into_boxed_str());
        let env_pinned = lookup_from_map(HashMap::from([
            ("LMT_MODELS_DIR", temp_str),
            ("ORT_DYLIB_PATH", r"C:\env\override\onnxruntime.dll"),
            ("LMT_X_WEB_BASE", "http://127.0.0.1:18888"),
        ]));
        let loaded = AppConfig::load_or_default_with(&env_pinned).unwrap();
        assert_eq!(loaded.base_dir, temp_root);
        assert_eq!(loaded.models_dir, temp_root.join("models"));
        assert_eq!(loaded.runtime_dir, temp_root.join("runtime"));
        assert_eq!(loaded.cache_dir, temp_root.join("cache"));
        assert_eq!(loaded.config_path, config_in_pinned_dir);
        assert_eq!(
            loaded.ort_dylib_path,
            Some(PathBuf::from(r"C:\env\override\onnxruntime.dll"))
        );
        assert_eq!(loaded.x_endpoints.web_base, "http://127.0.0.1:18888");
        assert!(!loaded.prefer_gpu);
        assert_eq!(loaded.llama_port, 19001);

        // Empty ORT_DYLIB_PATH must not erase saved ort_dylib_path, and unset LMT_MODELS_DIR leaves config.json paths intact
        let env_cache_only = lookup_from_map(HashMap::from([
            ("LMT_CACHE_DIR", temp_str),
            ("ORT_DYLIB_PATH", "   "),
        ]));
        let loaded_unpinned = AppConfig::load_or_default_with(&env_cache_only).unwrap();
        assert_eq!(loaded_unpinned.base_dir, PathBuf::from(r"D:\stale\moved_root"));
        assert_eq!(
            loaded_unpinned.ort_dylib_path,
            Some(PathBuf::from(r"D:\stale\saved_ort.dll"))
        );

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn config_backward_compat_defaults_auth_and_selected_gguf_path() {
        let temp_root = std::env::temp_dir().join(format!(
            "lmt_cfg_compat_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut cfg = AppConfig::from_base_dir(temp_root.clone());
        cfg.auth.x_auth_token = Some("tok123".to_string());
        cfg.selected_gguf_path = Some(temp_root.join("models").join("translate").join("model.gguf"));
        cfg.save().unwrap();

        let reloaded = AppConfig::load_from_file(&cfg.config_path).unwrap();
        assert_eq!(reloaded.auth.x_auth_token.as_deref(), Some("tok123"));
        assert_eq!(reloaded.selected_gguf_path, cfg.selected_gguf_path);

        // Verify legacy JSON lacking `auth` and `selected_gguf_path` still deserializes
        let mut val = serde_json::to_value(&cfg).unwrap();
        val.as_object_mut().unwrap().remove("auth");
        val.as_object_mut().unwrap().remove("selected_gguf_path");
        let legacy: AppConfig = serde_json::from_value(val).unwrap();
        assert_eq!(legacy.auth, AuthConfig::default());
        assert_eq!(legacy.selected_gguf_path, None);

        let _ = std::fs::remove_dir_all(&temp_root);
    }
}
