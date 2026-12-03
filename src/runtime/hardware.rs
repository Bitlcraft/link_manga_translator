use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::core::config::AcceleratorBackend;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Unknown,
}

impl GpuVendor {
    pub fn label_ru(self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD Radeon",
            Self::Intel => "Intel",
            Self::Apple => "Apple Silicon",
            Self::Unknown => "Не определена / CPU",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub gpu_name: String,
    pub gpu_vendor: GpuVendor,
    pub vram_mb: Option<u64>,
    pub ram_mb: Option<u64>,
    pub cuda_detected: bool,
    pub vulkan_detected: bool,
    pub metal_detected: bool,
    pub directml_detected: bool,
    pub recommended_backend: AcceleratorBackend,
    pub recommended_gguf_id: String,
    pub summary_ru: String,
}

#[derive(Debug, Clone)]
pub struct RecommendedModelCard {
    pub id: &'static str,
    pub title: &'static str,
    pub filename: &'static str,
    pub download_url: &'static str,
    pub size_gb: f32,
    pub min_vram_mb: u64,
    pub min_ram_mb: u64,
    pub quality_label: &'static str,
    pub description_ru: &'static str,
}

pub fn recommended_translation_models() -> Vec<RecommendedModelCard> {
    vec![
        RecommendedModelCard {
            id: "hy_mt3_7b_q4_k_m",
            title: "Tencent Hy-MT3 7B (Q4_K_M)",
            filename: "Hy-MT3-7B-Q4_K_M.gguf",
            download_url: "https://huggingface.co/tencent/Hy-MT3-7B-GGUF/resolve/main/Hy-MT3-7B-Q4_K_M.gguf",
            size_gb: 4.79,
            min_vram_mb: 6000,
            min_ram_mb: 12000,
            quality_label: "Актуальный флагман 7B (спец. переводчик)",
            description_ru: "Новейший специализированный переводчик от Tencent (102 языка). Лучший баланс скорости и качества перевода манги (JA/EN/KO/ZH) для GPU от 6-8 ГБ VRAM.",
        },
        RecommendedModelCard {
            id: "hy_mt3_1_8b_q4_k_m",
            title: "Tencent Hy-MT3 1.8B (Q4_K_M)",
            filename: "Hy-MT3-1.8B-Q4_K_M.gguf",
            download_url: "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf",
            size_gb: 1.26,
            min_vram_mb: 2048,
            min_ram_mb: 6000,
            quality_label: "Сверхбыстрая и компактная",
            description_ru: "Компактная версия Hy-MT3 нового поколения. Отлично работает на слабых видеокартах (2-4 ГБ VRAM), встроенной графике и на CPU.",
        },
        RecommendedModelCard {
            id: "qwen3_4b_q4_k_m",
            title: "Qwen3 4B (Q4_K_M)",
            filename: "Qwen3-4B-Q4_K_M.gguf",
            download_url: "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
            size_gb: 2.33,
            min_vram_mb: 4096,
            min_ram_mb: 8000,
            quality_label: "Средняя универсальная (4 ГБ VRAM)",
            description_ru: "Современная лёгкая модель Qwen3. Хорошо чувствует диалоги и шутки, оптимальна для видеокарт на 4 ГБ VRAM.",
        },
        RecommendedModelCard {
            id: "qwen3_8b_q4_k_m",
            title: "Qwen3 8B (Q4_K_M)",
            filename: "Qwen3-8B-Q4_K_M.gguf",
            download_url: "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
            size_gb: 4.68,
            min_vram_mb: 6000,
            min_ram_mb: 12000,
            quality_label: "Универсальная LLM (сильный контекст)",
            description_ru: "Актуальная универсальная модель Qwen3 8B с отличным пониманием сленга, отсылок и художественного стиля в комиксах. Для GPU 6-8+ ГБ VRAM.",
        },
        RecommendedModelCard {
            id: "hy_mt3_30b_a3b_q4_k_m",
            title: "Tencent Hy-MT3 30B-A3B MoE (Q4_K_M)",
            filename: "Hy-MT3-30B-A3B-Q4_K_M.gguf",
            download_url: "https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF/resolve/main/Hy-MT3-30B-A3B-Q4_K_M.gguf",
            size_gb: 18.16,
            min_vram_mb: 20000,
            min_ram_mb: 32000,
            quality_label: "Топовое качество (MoE 30B / 3B активных)",
            description_ru: "Флагманская MoE-модель перевода Hy-MT3: максимальное качество на уровне крупных облачных моделей при высокой скорости. Для GPU 20-24 ГБ VRAM или Mac 32+ ГБ.",
        },
    ]
}

impl RecommendedModelCard {
    pub fn compatibility_for(&self, hw: &HardwareProfile) -> (&'static str, bool) {
        if let Some(vram) = hw.vram_mb {
            if vram >= self.min_vram_mb {
                if hw.recommended_gguf_id == self.id {
                    return ("Оптимально подходит для вашего ПК (рекомендуется)", true);
                }
                return ("Отлично подойдёт для вашей видеокарты", true);
            }
            if hw.ram_mb.unwrap_or(0) >= self.min_ram_mb {
                return ("Подойдёт (частично на CPU/RAM, чуть медленнее)", true);
            }
            return ("Не рекомендуется: мало видеопамяти (VRAM)", false);
        }
        if hw.gpu_vendor == GpuVendor::Apple {
            let ram = hw.ram_mb.unwrap_or(8192);
            if ram >= self.min_ram_mb {
                if hw.recommended_gguf_id == self.id {
                    return ("Оптимально подходит для Apple Silicon (Metal)", true);
                }
                return ("Подойдёт для Apple Silicon", true);
            }
            return ("Может быть тяжеловато для объёма памяти Mac", false);
        }
        if hw.ram_mb.unwrap_or(0) >= self.min_ram_mb {
            if hw.recommended_gguf_id == self.id {
                return ("Подходит для вашего ПК (рекомендуется)", true);
            }
            return ("Подойдёт (работа на CPU)", true);
        }
        ("Тяжёлая модель для вашего ПК", false)
    }
}

fn run_silent_command(program: &str, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() { None } else { Some(text) }
}

fn classify_vendor(name: &str) -> GpuVendor {
    let lower = name.to_ascii_lowercase();
    if lower.contains("nvidia") || lower.contains("geforce") || lower.contains("rtx") || lower.contains("gtx") || lower.contains("quadro") {
        GpuVendor::Nvidia
    } else if lower.contains("amd") || lower.contains("radeon") || lower.contains("rx ") {
        GpuVendor::Amd
    } else if lower.contains("apple") || lower.contains("m1") || lower.contains("m2") || lower.contains("m3") || lower.contains("m4") {
        GpuVendor::Apple
    } else if lower.contains("intel") || lower.contains("arc") || lower.contains("iris") || lower.contains("uhd") {
        GpuVendor::Intel
    } else {
        GpuVendor::Unknown
    }
}

pub fn detect_hardware() -> HardwareProfile {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();

    let mut gpu_name = "Не определена".to_string();
    let mut gpu_vendor = GpuVendor::Unknown;
    let mut vram_mb: Option<u64> = None;
    let mut ram_mb: Option<u64> = None;
    let mut cuda_detected = false;
    #[allow(unused_assignments, unused_mut)]
    let mut vulkan_detected = false;
    #[allow(unused_assignments, unused_mut)]
    let mut metal_detected = false;
    #[allow(unused_assignments, unused_mut)]
    let mut directml_detected = false;

    // 1. Try nvidia-smi first (works on Windows and Linux with NVIDIA drivers)
    if let Some(out) = run_silent_command(
        "nvidia-smi",
        &["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
    ) {
        if let Some(first_line) = out.lines().next() {
            let parts: Vec<&str> = first_line.split(',').map(|s| s.trim()).collect();
            if let Some(name) = parts.first().filter(|s| !s.is_empty()) {
                gpu_name = (*name).to_string();
                gpu_vendor = GpuVendor::Nvidia;
                cuda_detected = true;
            }
            if let Some(mem_str) = parts.get(1) {
                if let Ok(mb) = mem_str.parse::<u64>() {
                    vram_mb = Some(mb);
                }
            }
        }
    }

    // 2. OS-specific GPU & RAM detection
    #[cfg(target_os = "windows")]
    {
        vulkan_detected = Path::new(r"C:\Windows\System32\vulkan-1.dll").is_file();
        directml_detected = Path::new(r"C:\Windows\System32\DirectML.dll").is_file();

        if gpu_vendor == GpuVendor::Unknown {
            if let Some(out) = run_silent_command(
                "powershell",
                &[
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Csv -NoTypeInformation",
                ],
            ) {
                let mut best: Option<(String, GpuVendor, Option<u64>)> = None;
                for line in out.lines().skip(1) {
                    let cols: Vec<String> = line
                        .split(',')
                        .map(|c| c.trim().trim_matches('"').to_string())
                        .collect();
                    if let Some(name) = cols.first().filter(|s| !s.is_empty()) {
                        let vendor = classify_vendor(name);
                        let mb = cols
                            .get(1)
                            .and_then(|s| s.parse::<u64>().ok())
                            .map(|b| b / (1024 * 1024))
                            .filter(|mb| *mb > 0);
                        let priority = |v: GpuVendor| match v {
                            GpuVendor::Nvidia => 4,
                            GpuVendor::Amd => 3,
                            GpuVendor::Intel => 2,
                            GpuVendor::Apple => 4,
                            GpuVendor::Unknown => 1,
                        };
                        if best.as_ref().is_none_or(|(_, bv, _)| priority(vendor) > priority(*bv)) {
                            best = Some((name.clone(), vendor, mb));
                        }
                    }
                }
                if let Some((name, vendor, mb)) = best {
                    gpu_name = name;
                    gpu_vendor = vendor;
                    vram_mb = mb;
                }
            }
        }

        if let Some(out) = run_silent_command(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ],
        ) {
            if let Ok(bytes) = out.trim().parse::<u64>() {
                ram_mb = Some(bytes / (1024 * 1024));
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        metal_detected = true;
        if arch == "aarch64" {
            gpu_vendor = GpuVendor::Apple;
            gpu_name = "Apple Silicon (Metal)".to_string();
        }
        if let Some(out) = run_silent_command("sysctl", &["-n", "hw.memsize"]) {
            if let Ok(bytes) = out.trim().parse::<u64>() {
                ram_mb = Some(bytes / (1024 * 1024));
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        vulkan_detected = Path::new("/usr/lib/libvulkan.so.1").exists()
            || Path::new("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").exists();
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                        ram_mb = Some(kb / 1024);
                    }
                    break;
                }
            }
        }
    }

    let recommended_backend = match gpu_vendor {
        GpuVendor::Nvidia if cuda_detected => AcceleratorBackend::Cuda,
        GpuVendor::Nvidia | GpuVendor::Amd | GpuVendor::Intel if vulkan_detected => {
            AcceleratorBackend::Vulkan
        }
        GpuVendor::Apple if metal_detected => AcceleratorBackend::Metal,
        _ => AcceleratorBackend::Cpu,
    };

    let recommended_gguf_id = if vram_mb.unwrap_or(0) >= 6000
        || (gpu_vendor == GpuVendor::Apple && ram_mb.unwrap_or(0) >= 16000)
    {
        "hy_mt3_7b_q4_k_m".to_string()
    } else if vram_mb.unwrap_or(0) >= 4000 {
        "qwen3_4b_q4_k_m".to_string()
    } else {
        "hy_mt3_1_8b_q4_k_m".to_string()
    };

    let vram_str = vram_mb
        .map(|mb| format!("{:.1} ГБ VRAM", mb as f64 / 1024.0))
        .unwrap_or_else(|| "VRAM не определена".to_string());
    let ram_str = ram_mb
        .map(|mb| format!("{:.1} ГБ ОЗУ", mb as f64 / 1024.0))
        .unwrap_or_else(|| "ОЗУ не определена".to_string());

    let summary_ru = format!(
        "GPU: {} ({}) • {} • Рекомендуемый движок: {}",
        gpu_name,
        vram_str,
        ram_str,
        recommended_backend.label_ru()
    );

    HardwareProfile {
        os,
        arch,
        gpu_name,
        gpu_vendor,
        vram_mb,
        ram_mb,
        cuda_detected,
        vulkan_detected,
        metal_detected,
        directml_detected,
        recommended_backend,
        recommended_gguf_id,
        summary_ru,
    }
}

/// Opens a native OS folder picker dialog (Windows PowerShell WinForms, macOS osascript, Linux zenity).
pub fn pick_folder_dialog(initial_dir: Option<&Path>) -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        let init_js = initial_dir
            .map(|p| p.display().to_string().replace('\'', "''"))
            .unwrap_or_default();
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; \
             $d = New-Object System.Windows.Forms.FolderBrowserDialog; \
             $d.Description = 'Выберите папку для хранения моделей и данных'; \
             if ('{init_js}' -ne '' -and (Test-Path '{init_js}')) {{ $d.SelectedPath = '{init_js}' }}; \
             if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ Write-Output $d.SelectedPath }}"
        );
        return run_silent_command("powershell", &["-NoProfile", "-STA", "-Command", &script])
            .map(PathBuf::from);
    }
    #[cfg(target_os = "macos")]
    {
        let _ = initial_dir;
        return run_silent_command(
            "osascript",
            &["-e", "POSIX path of (choose folder with prompt \"Выберите папку для моделей\")"],
        )
        .map(PathBuf::from);
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        let _ = initial_dir;
        return run_silent_command("zenity", &["--file-selection", "--directory"])
            .map(PathBuf::from);
    }
}

/// Opens a native OS file picker dialog for selecting a local .gguf model file.
pub fn pick_gguf_file_dialog(initial_dir: Option<&Path>) -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        let init_js = initial_dir
            .map(|p| p.display().to_string().replace('\'', "''"))
            .unwrap_or_default();
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; \
             $d = New-Object System.Windows.Forms.OpenFileDialog; \
             $d.Title = 'Выберите локальную GGUF модель перевода'; \
             $d.Filter = 'GGUF Models (*.gguf)|*.gguf|All Files (*.*)|*.*'; \
             if ('{init_js}' -ne '' -and (Test-Path '{init_js}')) {{ $d.InitialDirectory = '{init_js}' }}; \
             if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ Write-Output $d.FileName }}"
        );
        return run_silent_command("powershell", &["-NoProfile", "-STA", "-Command", &script])
            .map(PathBuf::from);
    }
    #[cfg(target_os = "macos")]
    {
        let _ = initial_dir;
        return run_silent_command(
            "osascript",
            &["-e", "POSIX path of (choose file with prompt \"Выберите GGUF модель\")"],
        )
        .map(PathBuf::from);
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        let _ = initial_dir;
        return run_silent_command(
            "zenity",
            &["--file-selection", "--file-filter=GGUF models | *.gguf"],
        )
        .map(PathBuf::from);
    }
}
