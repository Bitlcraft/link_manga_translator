use std::path::PathBuf;

use egui_extras::{Column, TableBuilder};

use crate::core::config::{AcceleratorBackend, AppConfig, ZoomAnchorMode};
use crate::runtime::{
    ArtifactKind, RuntimeInventory, RuntimeManager,
    hardware::{
        HardwareProfile, detect_hardware, pick_folder_dialog, pick_gguf_file_dialog,
        recommended_translation_models,
    },
    hf::{HfGgufFile, HfModelHit},
};
use crate::ui::auth_panel::{self, AuthPanelState};

const HF_LOGO_PNG: &[u8] = include_bytes!("../../assets/icons/hf_logo.png");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelsTab {
    #[default]
    Beginner,
    HuggingFace,
    CustomAndStatus,
    Auth,
    Uninstall,
}

#[derive(Clone)]
pub struct ModelsPanelState {
    pub active_tab: ModelsTab,
    pub inventory: RuntimeInventory,
    pub hardware: HardwareProfile,
    pub setup_running: bool,
    pub download_progress: Option<(String, u64, Option<u64>)>,
    pub available_ggufs: Vec<PathBuf>,
    pub feedback: Option<String>,
    pub custom_data_dir_input: String,
    // Hugging Face search state
    pub hf_query: String,
    pub hf_searching: bool,
    pub hf_results: Vec<HfModelHit>,
    pub hf_selected_repo: Option<String>,
    pub hf_loading_files: bool,
    pub hf_files: Vec<HfGgufFile>,
    hf_icon_tex: Option<egui::TextureHandle>,
    // Uninstall / cleanup confirmation & disk usage
    pub confirm_delete_models: bool,
    pub confirm_full_reset: bool,
    pub disk_models_bytes: u64,
    pub disk_runtime_bytes: u64,
    pub disk_cache_bytes: u64,
}

impl ModelsPanelState {
    pub fn from_config(config: &AppConfig) -> Self {
        let inventory = RuntimeManager::new(config.clone()).inspect();
        let available_ggufs = discover_available_ggufs(config, &inventory);
        let hardware = detect_hardware();
        Self {
            active_tab: ModelsTab::Beginner,
            inventory,
            hardware,
            setup_running: false,
            download_progress: None,
            available_ggufs,
            feedback: None,
            custom_data_dir_input: config.base_dir.display().to_string(),
            hf_query: "HY-MT GGUF".to_string(),
            hf_searching: false,
            hf_results: Vec::new(),
            hf_selected_repo: None,
            hf_loading_files: false,
            hf_files: Vec::new(),
            hf_icon_tex: None,
            confirm_delete_models: false,
            confirm_full_reset: false,
            disk_models_bytes: dir_size_bytes(&config.models_dir),
            disk_runtime_bytes: dir_size_bytes(&config.runtime_dir),
            disk_cache_bytes: dir_size_bytes(&config.cache_dir),
        }
    }

    fn get_or_load_hf_icon(&mut self, ctx: &egui::Context) -> Option<egui::TextureId> {
        if let Some(ref tex) = self.hf_icon_tex {
            return Some(tex.id());
        }
        let dyn_img = image::load_from_memory(HF_LOGO_PNG).ok()?;
        let rgba = dyn_img.to_rgba8();
        let size = [rgba.width() as usize, rgba.height() as usize];
        let color_image = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
        let handle = ctx.load_texture("lmt_hf_logo_icon", color_image, egui::TextureOptions::LINEAR);
        let id = handle.id();
        self.hf_icon_tex = Some(handle);
        Some(id)
    }

    pub fn refresh(&mut self, config: &AppConfig) {
        self.inventory = RuntimeManager::new(config.clone()).inspect();
        self.available_ggufs = discover_available_ggufs(config, &self.inventory);
        self.custom_data_dir_input = config.base_dir.display().to_string();
        self.disk_models_bytes = dir_size_bytes(&config.models_dir);
        self.disk_runtime_bytes = dir_size_bytes(&config.runtime_dir);
        self.disk_cache_bytes = dir_size_bytes(&config.cache_dir);
    }

    pub fn refresh_hardware(&mut self) {
        self.hardware = detect_hardware();
    }
}

pub fn discover_available_ggufs(
    config: &AppConfig,
    inventory: &RuntimeInventory,
) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = Vec::new();
    if let Some(ref sel) = config.selected_gguf_path {
        if sel.is_file() {
            found.push(sel.clone());
        }
    }
    for art in &inventory.artifacts {
        if art.kind == ArtifactKind::GgufTranslationModel {
            if let Some(ref path) = art.resolved_path {
                if !found.contains(path) {
                    found.push(path.clone());
                }
            }
        }
    }

    let translate_dir = config.models_dir.join("translate");
    if let Ok(entries) = std::fs::read_dir(&translate_dir) {
        let mut extra = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && !found.contains(&p)
            {
                extra.push(p);
            }
        }
        extra.sort();
        found.extend(extra);
    }

    found
}

fn artifact_kind_label(kind: ArtifactKind) -> &'static str {
    match kind {
        ArtifactKind::OnnxRuntimeDll => "ONNX Runtime",
        ArtifactKind::LlamaServerExe => "llama-server",
        ArtifactKind::OnnxDetectorModel => "OCR Detector",
        ArtifactKind::OnnxOcrModel => "OCR Recognizer",
        ArtifactKind::GgufTranslationModel => "GGUF Translator",
    }
}

fn format_bytes(bytes: u64) -> String {
    if bytes == 0 {
        return "—".to_string();
    }
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * MB;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GiB", b / GB)
    } else if b >= MB {
        format!("{:.1} MiB", b / MB)
    } else {
        format!("{:.1} KiB", b / 1024.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelsPanelAction {
    None,
    StartSetup,
    StartBeginnerSetup { gguf_id: String },
    SearchHuggingFace { query: String },
    ListHfFiles { repo_id: String },
    DownloadHfGguf { url: String, filename: String },
    DataDirChanged(PathBuf),
    ConfigChanged,
    DeleteCache,
    DeleteRuntime,
    DeleteAllModels,
    DeleteSingleFile(PathBuf),
    FullResetToFirstLaunch,
}

pub fn show(
    ui: &mut egui::Ui,
    state: &mut ModelsPanelState,
    auth_state: &mut AuthPanelState,
    config: &mut AppConfig,
    llama_status_label: &str,
) -> ModelsPanelAction {
    // Tab bar
    let hf_tex_id = state.get_or_load_hf_icon(ui.ctx());
    ui.horizontal_wrapped(|ui| {
        if ui
            .selectable_label(
                state.active_tab == ModelsTab::Beginner,
                "★ Для новичков (Автоустановка)",
            )
            .clicked()
        {
            state.active_tab = ModelsTab::Beginner;
            ui.ctx().request_repaint();
        }
        let hf_selected = state.active_tab == ModelsTab::HuggingFace;
        let hf_clicked = if let Some(tex_id) = hf_tex_id {
            let img = egui::Image::new(egui::load::SizedTexture::new(tex_id, egui::vec2(15.0, 15.0)))
                .tint(ui.visuals().text_color());
            ui.add(
                egui::Button::image_and_text(img, "Hugging Face (GGUF)")
                    .selected(hf_selected)
                    .frame(hf_selected),
            )
            .clicked()
        } else {
            ui.selectable_label(hf_selected, "Hugging Face (GGUF)").clicked()
        };
        if hf_clicked {
            state.active_tab = ModelsTab::HuggingFace;
            ui.ctx().request_repaint();
        }
        if ui
            .selectable_label(
                state.active_tab == ModelsTab::CustomAndStatus,
                "⚙ Модели и статус",
            )
            .clicked()
        {
            state.active_tab = ModelsTab::CustomAndStatus;
            state.refresh(config);
            ui.ctx().request_repaint();
        }
        if ui
            .selectable_label(
                state.active_tab == ModelsTab::Auth,
                "Cookies / Авторизация",
            )
            .clicked()
        {
            state.active_tab = ModelsTab::Auth;
            ui.ctx().request_repaint();
        }
        if ui
            .selectable_label(
                state.active_tab == ModelsTab::Uninstall,
                "Удаление и сброс",
            )
            .clicked()
        {
            state.active_tab = ModelsTab::Uninstall;
            state.confirm_delete_models = false;
            state.confirm_full_reset = false;
            state.refresh(config);
            ui.ctx().request_repaint();
        }
    });

    ui.separator();

    // Download progress bar (visible across all tabs)
    if let Some((ref id, done, total)) = state.download_progress {
        let frac = total
            .filter(|t| *t > 0)
            .map(|t| (done as f32 / t as f32).clamp(0.0, 1.0))
            .unwrap_or(0.0);
        let text = match total {
            Some(t) => format!("Загрузка {id}: {} / {}", format_bytes(done), format_bytes(t)),
            None => format!("Загрузка {id}: {}", format_bytes(done)),
        };
        ui.add(egui::ProgressBar::new(frac).text(text).show_percentage());
        ui.add_space(4.0);
    }

    if let Some(ref fb) = state.feedback {
        ui.colored_label(egui::Color32::from_rgb(130, 215, 255), fb);
        ui.add_space(4.0);
    }

    match state.active_tab {
        ModelsTab::Beginner => show_beginner_tab(ui, state, config),
        ModelsTab::HuggingFace => show_hf_tab(ui, state),
        ModelsTab::CustomAndStatus => show_custom_status_tab(ui, state, config, llama_status_label),
        ModelsTab::Auth => {
            egui::ScrollArea::vertical()
                .id_salt("settings_auth_scroll")
                .show(ui, |ui| {
                    auth_panel::show(ui, auth_state, config);
                });
            ModelsPanelAction::None
        }
        ModelsTab::Uninstall => show_uninstall_tab(ui, state, config),
    }
}

fn show_beginner_tab(
    ui: &mut egui::Ui,
    state: &mut ModelsPanelState,
    config: &mut AppConfig,
) -> ModelsPanelAction {
    let mut action = ModelsPanelAction::None;

    // 1. Hardware detection card
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.strong("1. Ваше железо и движок ускорения ИИ");
            if ui.button("Проверить ПК заново").clicked() {
                state.refresh_hardware();
                state.feedback = Some(format!("Определено: {}", state.hardware.summary_ru));
            }
        });
        ui.label(&state.hardware.summary_ru);
        ui.horizontal_wrapped(|ui| {
            ui.label(format!(
                "NVIDIA CUDA: {}",
                if state.hardware.cuda_detected { "✔ найден" } else { "—" }
            ));
            ui.separator();
            ui.label(format!(
                "Vulkan (AMD/Intel): {}",
                if state.hardware.vulkan_detected { "✔ найден" } else { "—" }
            ));
            ui.separator();
            ui.label(format!(
                "DirectML (Windows): {}",
                if state.hardware.directml_detected { "✔ найден" } else { "—" }
            ));
            ui.separator();
            ui.label(format!(
                "Apple Metal: {}",
                if state.hardware.metal_detected { "✔ найден" } else { "—" }
            ));
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label("Движок ускорения:");
            let mut backend_changed = false;
            egui::ComboBox::from_id_salt("beginner_accel_backend")
                .selected_text(config.accelerator_backend.label_ru())
                .show_ui(ui, |ui| {
                    for b in [
                        AcceleratorBackend::Auto,
                        AcceleratorBackend::Cuda,
                        AcceleratorBackend::Vulkan,
                        AcceleratorBackend::Metal,
                        AcceleratorBackend::Cpu,
                    ] {
                        if ui
                            .selectable_value(&mut config.accelerator_backend, b, b.label_ru())
                            .changed()
                        {
                            backend_changed = true;
                        }
                    }
                });
            if backend_changed {
                config.prefer_gpu = config.accelerator_backend != AcceleratorBackend::Cpu;
                let _ = config.save();
                action = ModelsPanelAction::ConfigChanged;
            }
        });
    });

    ui.add_space(6.0);

    // 2. Storage folder card (portable next to app + custom picker)
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.strong("2. Папка хранения моделей и данных (по умолчанию рядом с программой)");
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut state.custom_data_dir_input)
                    .desired_width(420.0),
            );
            if ui.button("Выбрать папку...").clicked() {
                if let Some(chosen) = pick_folder_dialog(Some(&config.base_dir)) {
                    state.custom_data_dir_input = chosen.display().to_string();
                    action = ModelsPanelAction::DataDirChanged(chosen);
                }
            }
            if ui.button("Применить путь").clicked() {
                let p = PathBuf::from(state.custom_data_dir_input.trim());
                if !p.as_os_str().is_empty() {
                    action = ModelsPanelAction::DataDirChanged(p);
                }
            }
        });
    });

    ui.add_space(6.0);

    // 3. Recommended models cards for beginners
    ui.strong("3. Выберите модель перевода (автоустановка скачает OCR + выбранную модель):");
    ui.add_space(4.0);

    egui::ScrollArea::vertical()
        .id_salt("beginner_models_scroll")
        .max_height(260.0)
        .show(ui, |ui| {
            for card in recommended_translation_models() {
                let (compat_text, fits) = card.compatibility_for(&state.hardware);
                let is_installed = state
                    .inventory
                    .artifacts
                    .iter()
                    .any(|a| a.id == card.id && a.present);
                let is_recommended = state.hardware.recommended_gguf_id == card.id;

                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong(card.title);
                        ui.label(format!("({:.2} ГБ • {})", card.size_gb, card.quality_label));
                        if is_recommended {
                            ui.colored_label(
                                egui::Color32::from_rgb(100, 230, 130),
                                "★ РЕКОМЕНДУЕТСЯ",
                            );
                        }
                        if is_installed {
                            ui.colored_label(
                                egui::Color32::from_rgb(130, 210, 255),
                                "[Уже установлена]",
                            );
                        }
                    });
                    ui.label(card.description_ru);
                    ui.horizontal(|ui| {
                        let compat_color = if fits {
                            egui::Color32::from_rgb(120, 225, 140)
                        } else {
                            egui::Color32::from_rgb(245, 165, 95)
                        };
                        ui.colored_label(compat_color, compat_text);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let btn_label = if is_installed {
                                "Выбрать эту модель"
                            } else {
                                "Установить и выбрать"
                            };
                            if ui
                                .add_enabled(!state.setup_running, egui::Button::new(btn_label))
                                .clicked()
                            {
                                action = ModelsPanelAction::StartBeginnerSetup {
                                    gguf_id: card.id.to_string(),
                                };
                            }
                        });
                    });
                });
                ui.add_space(4.0);
            }
        });

    action
}

fn show_hf_tab(ui: &mut egui::Ui, state: &mut ModelsPanelState) -> ModelsPanelAction {
    let mut action = ModelsPanelAction::None;

    ui.label("Поиск и загрузка любых GGUF-моделей напрямую с Hugging Face:");
    ui.horizontal(|ui| {
        let resp = ui.add(
            egui::TextEdit::singleline(&mut state.hf_query)
                .desired_width(360.0)
                .hint_text("Например: HY-MT, Qwen2.5, Sakura, или repo_id (tencent/HY-MT1.5-7B-GGUF)"),
        );
        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if (ui.add_enabled(!state.hf_searching, egui::Button::new("Найти на Hugging Face")).clicked()
            || enter)
            && !state.hf_searching
        {
            action = ModelsPanelAction::SearchHuggingFace {
                query: state.hf_query.clone(),
            };
        }
        if state.hf_query.contains('/')
            && ui
                .add_enabled(!state.hf_loading_files, egui::Button::new("Открыть репозиторий"))
                .clicked()
        {
            action = ModelsPanelAction::ListHfFiles {
                repo_id: state.hf_query.trim().to_string(),
            };
        }
    });

    if state.hf_searching {
        ui.label("Поиск моделей на Hugging Face...");
    }

    ui.add_space(4.0);
    ui.columns(2, |cols| {
        cols[0].strong("Найденные репозитории (GGUF):");
        egui::ScrollArea::vertical()
            .id_salt("hf_repos_scroll")
            .max_height(280.0)
            .show(&mut cols[0], |ui| {
                if state.hf_results.is_empty() {
                    ui.weak("Нажмите «Найти на Hugging Face», чтобы загрузить список моделей.");
                }
                for hit in &state.hf_results {
                    let selected = state.hf_selected_repo.as_deref() == Some(&hit.repo_id);
                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(selected, &hit.repo_id)
                            .clicked()
                        {
                            state.hf_selected_repo = Some(hit.repo_id.clone());
                            action = ModelsPanelAction::ListHfFiles {
                                repo_id: hit.repo_id.clone(),
                            };
                        }
                        ui.weak(format!("↓{} ♥{}", hit.downloads, hit.likes));
                    });
                }
            });

        cols[1].strong("Файлы .gguf в репозитории:");
        if state.hf_loading_files {
            cols[1].label("Загрузка списка файлов...");
        }
        egui::ScrollArea::vertical()
            .id_salt("hf_files_scroll")
            .max_height(280.0)
            .show(&mut cols[1], |ui| {
                if state.hf_files.is_empty() && !state.hf_loading_files {
                    ui.weak("Выберите репозиторий слева, чтобы увидеть доступные .gguf квантования.");
                }
                for file in &state.hf_files {
                    ui.horizontal(|ui| {
                        let size_str = file
                            .size_bytes
                            .map(format_bytes)
                            .unwrap_or_else(|| "—".to_string());
                        if ui
                            .add_enabled(!state.setup_running, egui::Button::new("Скачать"))
                            .clicked()
                        {
                            action = ModelsPanelAction::DownloadHfGguf {
                                url: file.download_url.clone(),
                                filename: file.filename.clone(),
                            };
                        }
                        ui.label(format!("{} ({})", file.filename, size_str));
                    });
                }
            });
    });

    action
}

fn draw_help_badge(ui: &mut egui::Ui, tooltip: &str) {
    let size = egui::vec2(15.0, 15.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter();
    let stroke_color = if resp.hovered() {
        egui::Color32::from_rgb(130, 210, 255)
    } else {
        ui.visuals().weak_text_color()
    };
    painter.circle_stroke(rect.center(), 7.0, egui::Stroke::new(1.1_f32, stroke_color));
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        "?",
        egui::FontId::proportional(10.5),
        stroke_color,
    );
    resp.on_hover_text(tooltip);
}

fn show_custom_status_tab(
    ui: &mut egui::Ui,
    state: &mut ModelsPanelState,
    config: &mut AppConfig,
    llama_status_label: &str,
) -> ModelsPanelAction {
    let mut action = ModelsPanelAction::None;

    ui.horizontal_wrapped(|ui| {
        ui.label(format!("Базовая папка: {}", config.base_dir.display()));
        ui.separator();
        ui.label(format!(
            "ONNX Runtime: {}",
            state
                .inventory
                .onnxruntime_dll
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "не найден".to_string())
        ));
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(format!(
            "llama-server: {}",
            state
                .inventory
                .llama_server_exe
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "не найден".to_string())
        ));
        ui.separator();
        ui.label(format!("Сервер перевода: {llama_status_label}"));
    });

    ui.add_space(6.0);
    ui.horizontal_wrapped(|ui| {
        if ui.button("Обновить статус").clicked() {
            state.refresh(config);
            state.feedback = Some(format!(
                "Проверка завершена: обязательные компоненты {}",
                if state.inventory.all_required_ready {
                    "готовы"
                } else {
                    "требуют установки"
                }
            ));
        }

        if ui
            .add_enabled(
                !state.setup_running,
                egui::Button::new("Докачать обязательные компоненты"),
            )
            .clicked()
        {
            action = ModelsPanelAction::StartSetup;
        }

        if ui.button("Выбрать свой .gguf файл с диска...").clicked() {
            if let Some(chosen) = pick_gguf_file_dialog(Some(&config.models_dir.join("translate"))) {
                config.selected_gguf_path = Some(chosen.clone());
                let _ = config.save();
                state.refresh(config);
                state.feedback = Some(format!("Выбрана своя модель: {}", chosen.display()));
                action = ModelsPanelAction::ConfigChanged;
            }
        }
    });

    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        let mut changed = false;
        if ui.checkbox(&mut config.prefer_gpu, "Использовать GPU").changed() {
            changed = true;
        }

        ui.separator();
        ui.label("Ctx:");
        draw_help_badge(
            ui,
            "Размер контекстного окна (в токенах) локальной модели перевода.\n\
             Чем больше значение (напр. 4096–8192), тем больше реплик со страницы модель\n\
             видит одновременно, но тем больше тратится видеопамяти (VRAM).\n\
             Для большинства страниц манги оптимально 4096.",
        );
        if ui
            .add(
                egui::DragValue::new(&mut config.llama_ctx_size)
                    .range(2048..=32768)
                    .speed(256),
            )
            .changed()
        {
            changed = true;
        }

        ui.separator();
        ui.label("Активная GGUF:");
        let current_label = config
            .selected_gguf_path
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Авто (по приоритету)".to_string());

        egui::ComboBox::from_id_salt("active_gguf_combo")
            .selected_text(current_label)
            .show_ui(ui, |ui| {
                if ui
                    .selectable_value(&mut config.selected_gguf_path, None, "Авто (по приоритету)")
                    .changed()
                {
                    changed = true;
                }
                for path in &state.available_ggufs {
                    let name = path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| path.display().to_string());
                    if ui
                        .selectable_value(
                            &mut config.selected_gguf_path,
                            Some(path.clone()),
                            name,
                        )
                        .changed()
                    {
                        changed = true;
                    }
                }
            });

        ui.separator();
        ui.label("Зум:");
        egui::ComboBox::from_id_salt("zoom_anchor_combo")
            .selected_text(match config.zoom_anchor {
                ZoomAnchorMode::Cursor => "К курсору",
                ZoomAnchorMode::Center => "К центру",
            })
            .show_ui(ui, |ui| {
                if ui
                    .selectable_value(&mut config.zoom_anchor, ZoomAnchorMode::Cursor, "К курсору")
                    .changed()
                {
                    changed = true;
                }
                if ui
                    .selectable_value(&mut config.zoom_anchor, ZoomAnchorMode::Center, "К центру")
                    .changed()
                {
                    changed = true;
                }
            });

        if changed {
            let _ = config.save();
            action = ModelsPanelAction::ConfigChanged;
        }

        if ui.button("Сохранить настройки").clicked() {
            match config.save() {
                Ok(()) => {
                    state.feedback = Some(format!(
                        "Настройки сохранены в {}",
                        config.config_path.display()
                    ));
                }
                Err(e) => {
                    state.feedback = Some(format!("Ошибка сохранения: {e}"));
                }
            }
        }
    });

    ui.add_space(4.0);
    ui.weak("Примечание: статус «На диске» означает, что файл найден программой. В видеопамять (VRAM) модели загружаются автоматически только на время перевода и выгружаются после.");
    ui.add_space(4.0);

    // Determine which GGUF path is actually active right now
    let active_gguf_path: Option<PathBuf> = config
        .selected_gguf_path
        .as_ref()
        .filter(|p| p.is_file())
        .cloned()
        .or_else(|| {
            state
                .inventory
                .artifacts
                .iter()
                .find(|a| a.kind == ArtifactKind::GgufTranslationModel && a.present)
                .and_then(|a| a.resolved_path.clone())
        });
    let server_loaded_in_vram = llama_status_label.contains("активен");

    // Check if user selected a custom GGUF that is NOT one of the built-in manifest artifacts
    let custom_active_gguf: Option<(String, u64, PathBuf)> = active_gguf_path.as_ref().and_then(|p| {
        let in_manifest = state
            .inventory
            .artifacts
            .iter()
            .any(|a| a.resolved_path.as_ref() == Some(p));
        if in_manifest {
            None
        } else {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| p.display().to_string());
            let size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            Some((name, size, p.clone()))
        }
    });

    egui::ScrollArea::vertical()
        .id_salt("models_inventory_scroll")
        .max_height(220.0)
        .show(ui, |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .resizable(true)
                .column(Column::initial(175.0).at_least(120.0))
                .column(Column::initial(110.0).at_least(80.0))
                .column(Column::initial(130.0).at_least(95.0))
                .column(Column::initial(80.0).at_least(60.0))
                .column(Column::remainder().at_least(160.0))
                .header(22.0, |mut header| {
                    header.col(|ui| { ui.strong("Компонент"); });
                    header.col(|ui| { ui.strong("Тип"); });
                    header.col(|ui| { ui.strong("Статус"); });
                    header.col(|ui| { ui.strong("Размер"); });
                    header.col(|ui| { ui.strong("Путь (наведите для полного)"); });
                })
                .body(|mut body| {
                    if let Some((ref name, size, ref path)) = custom_active_gguf {
                        body.row(24.0, |mut row| {
                            row.col(|ui| {
                                ui.add(egui::Label::new(egui::RichText::new(name).strong()).truncate())
                                    .on_hover_text(name);
                            });
                            row.col(|ui| { ui.label("Своя GGUF"); });
                            row.col(|ui| {
                                let (lbl, tip) = if server_loaded_in_vram {
                                    ("★ В памяти (VRAM)", "Выбранная модель сейчас загружена в память сервера перевода.")
                                } else {
                                    ("★ Активна (на диске)", "Выбрана вами для перевода. Будет загружена в VRAM при запуске перевода.")
                                };
                                ui.colored_label(egui::Color32::from_rgb(90, 225, 255), lbl)
                                    .on_hover_text(tip);
                            });
                            row.col(|ui| { ui.label(format_bytes(size)); });
                            row.col(|ui| {
                                let full = path.display().to_string();
                                ui.add(egui::Label::new(&full).truncate()).on_hover_text(&full);
                            });
                        });
                    }

                    for art in &state.inventory.artifacts {
                        let is_active_gguf = art.kind == ArtifactKind::GgufTranslationModel
                            && art.present
                            && art.resolved_path.as_ref() == active_gguf_path.as_ref();
                        body.row(24.0, |mut row| {
                            row.col(|ui| {
                                ui.add(egui::Label::new(&art.id).truncate()).on_hover_text(&art.id);
                            });
                            row.col(|ui| { ui.label(artifact_kind_label(art.kind)); });
                            row.col(|ui| {
                                if is_active_gguf {
                                    let (lbl, tip) = if server_loaded_in_vram {
                                        ("★ В памяти (VRAM)", "Активная модель перевода, сейчас загружена в память.")
                                    } else {
                                        ("★ Активна (на диске)", "Выбранная модель перевода. Загружается в VRAM во время перевода.")
                                    };
                                    ui.colored_label(egui::Color32::from_rgb(90, 225, 255), lbl)
                                        .on_hover_text(tip);
                                } else if art.present {
                                    let tip = if art.kind == ArtifactKind::GgufTranslationModel {
                                        "Файл найден на диске, но сейчас выбрана другая GGUF-модель."
                                    } else {
                                        "Файл найден на диске и готов к использованию."
                                    };
                                    ui.colored_label(
                                        egui::Color32::from_rgb(100, 215, 120),
                                        "На диске",
                                    )
                                    .on_hover_text(tip);
                                } else if art.required {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(240, 110, 110),
                                        "Не скачана",
                                    );
                                } else {
                                    ui.weak("Не скачана (опц.)");
                                }
                            });
                            row.col(|ui| { ui.label(format_bytes(art.size_bytes)); });
                            row.col(|ui| {
                                let full = art
                                    .resolved_path
                                    .as_ref()
                                    .map(|p| p.display().to_string())
                                    .unwrap_or_else(|| art.source.clone());
                                ui.add(egui::Label::new(&full).truncate()).on_hover_text(&full);
                            });
                        });
                    }
                });
        });

    action
}

fn dir_size_bytes(path: &std::path::Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        total = total.saturating_add(dir_size_bytes(&entry.path()));
    }
    total
}

fn show_uninstall_tab(
    ui: &mut egui::Ui,
    state: &mut ModelsPanelState,
    config: &AppConfig,
) -> ModelsPanelAction {
    let mut action = ModelsPanelAction::None;

    egui::ScrollArea::vertical()
        .id_salt("uninstall_scroll")
        .show(ui, |ui| {
            ui.heading("Удаление скачанных компонентов и сброс");
            ui.add_space(4.0);

            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.strong("Как программа хранит файлы и NVIDIA CUDA");
                ui.label(
                    "• Программа полностью портативна: конфиг (config.json), модели (models/), локальные рантаймы (runtime/) и кэш (cache/) хранятся в одной папке рядом с программой (или в выбранной вами папке).",
                );
                ui.label(
                    "• Программа НЕ устанавливает системный NVIDIA CUDA Toolkit в Windows, не трогает реестр и системные драйверы. Все скачанные CUDA / Vulkan / ONNX DLL и llama-server лежат только в папке runtime/ и удаляются бесследно кнопками ниже (или удалением самой папки программы).",
                );
                ui.weak(
                    "Если вы ранее устанавливали системный NVIDIA CUDA Toolkit вручную отдельно, удалить его можно через «Параметры Windows → Приложения».",
                );
            });

            ui.add_space(8.0);
            let total = state.disk_models_bytes
                + state.disk_runtime_bytes
                + state.disk_cache_bytes;
            ui.label(format!(
                "Папка данных: {}   |   Всего занято: {}",
                config.base_dir.display(),
                format_bytes(total)
            ));
            ui.add_space(6.0);

            // Cache cleanup
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.strong(format!("Кэш (cache/): {}", format_bytes(state.disk_cache_bytes)));
                    if ui
                        .add_enabled(
                            !state.setup_running && state.disk_cache_bytes > 0,
                            egui::Button::new("Очистить кэш"),
                        )
                        .clicked()
                    {
                        action = ModelsPanelAction::DeleteCache;
                    }
                });
                ui.weak("Временные файлы скачивания и экспорта по умолчанию.");
            });

            ui.add_space(6.0);

            // Runtime cleanup (CUDA / Vulkan / ONNX / llama-server)
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.strong(format!(
                        "Локальные рантаймы (runtime/): {}",
                        format_bytes(state.disk_runtime_bytes)
                    ));
                    if ui
                        .add_enabled(
                            !state.setup_running && state.disk_runtime_bytes > 0,
                            egui::Button::new("Удалить рантаймы (CUDA / Vulkan / ONNX / llama-server)"),
                        )
                        .clicked()
                    {
                        action = ModelsPanelAction::DeleteRuntime;
                    }
                });
                ui.weak(
                    "Остановит локальный llama-server и удалит все скачанные программой DLL/EXE из runtime/. При следующем запуске можно заново выбрать CUDA, Vulkan или CPU.",
                );
            });

            ui.add_space(6.0);

            // Individual GGUF models + bulk models deletion
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.strong(format!(
                        "Скачанные модели (models/): {}",
                        format_bytes(state.disk_models_bytes)
                    ));
                    if !state.confirm_delete_models {
                        if ui
                            .add_enabled(
                                !state.setup_running && state.disk_models_bytes > 0,
                                egui::Button::new("Удалить все модели"),
                            )
                            .clicked()
                        {
                            state.confirm_delete_models = true;
                        }
                    } else {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 140, 120),
                            "Точно удалить все OCR и GGUF модели?",
                        );
                        if ui.button("Да, удалить models/").clicked() {
                            state.confirm_delete_models = false;
                            action = ModelsPanelAction::DeleteAllModels;
                        }
                        if ui.button("Отмена").clicked() {
                            state.confirm_delete_models = false;
                        }
                    }
                });

                let local_ggufs: Vec<PathBuf> = state
                    .available_ggufs
                    .iter()
                    .filter(|p| p.starts_with(&config.models_dir))
                    .cloned()
                    .collect();
                if !local_ggufs.is_empty() {
                    ui.add_space(4.0);
                    ui.weak("Отдельные GGUF-модели в models/translate/:");
                    for gguf in local_ggufs {
                        let sz = std::fs::metadata(&gguf).map(|m| m.len()).unwrap_or(0);
                        let name = gguf
                            .file_name()
                            .map(|s| s.to_string_lossy().to_string())
                            .unwrap_or_else(|| gguf.display().to_string());
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(!state.setup_running, egui::Button::new("Удалить"))
                                .clicked()
                            {
                                action = ModelsPanelAction::DeleteSingleFile(gguf.clone());
                            }
                            ui.label(format!("{name} ({})", format_bytes(sz)));
                        });
                    }
                }
            });

            ui.add_space(8.0);

            // Full reset to first launch
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.strong("Полный сброс (как при первом запуске)");
                ui.weak(
                    "Остановит сервер, удалит models/, runtime/, cache/ и пересоздаст чистый config.json рядом с программой. Удобно для полной очистки или проверки первого запуска.",
                );
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if !state.confirm_full_reset {
                        if ui
                            .add_enabled(
                                !state.setup_running,
                                egui::Button::new("Сбросить всё до первого запуска"),
                            )
                            .clicked()
                        {
                            state.confirm_full_reset = true;
                        }
                    } else {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 110, 110),
                            "Удалить models/, runtime/, cache/ и сбросить config.json?",
                        );
                        if ui.button("Подтвердить полный сброс").clicked() {
                            state.confirm_full_reset = false;
                            action = ModelsPanelAction::FullResetToFirstLaunch;
                        }
                        if ui.button("Отмена").clicked() {
                            state.confirm_full_reset = false;
                        }
                    }
                });
            });
        });

    action
}
