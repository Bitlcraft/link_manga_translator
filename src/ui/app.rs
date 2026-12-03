use std::path::PathBuf;
use std::sync::{Arc, mpsc};

use crate::core::{
    config::{AppConfig, TargetLanguage},
    types::{AuthConfig, DetectedLanguage},
};
use crate::pipeline::{
    CancellationToken, HeadlessRunResult, PipelineEvent, PipelineEventSink, PipelinePage,
    build_translator_for_run, run_local_images_from_config, run_url_from_config,
    shutdown_translator, write_headless_outputs,
};
use crate::runtime::{
    RuntimeInventory, RuntimeManager,
    hf::{HfGgufFile, HfModelHit, download_gguf_to_dir, list_hf_repo_gguf_files, search_hf_gguf_models},
};
use crate::translate::RussianTranslator;
use crate::ui::{
    auth_panel::AuthPanelState,
    inspector::{self, InspectorAction, InspectorState},
    models_panel::{self, ModelsPanelAction, ModelsPanelState},
    viewer::{self, UiPage, ViewMode, ViewerAction, ViewerState},
};

pub enum UiEvent {
    Pipeline(PipelineEvent),
    SetupProgress {
        id: String,
        done: u64,
        total: Option<u64>,
    },
    SetupFinished(Result<(RuntimeInventory, Option<PathBuf>), String>),
    HfSearchFinished(Result<Vec<HfModelHit>, String>),
    HfFilesFinished(Result<(String, Vec<HfGgufFile>), String>),
    HfDownloadFinished(Result<PathBuf, String>),
    SingleBubbleTranslated {
        generation: u64,
        page_index: usize,
        bubble_idx: usize,
        bubble_id: usize,
        result: Result<String, String>,
    },
}

pub struct MangaTranslatorApp {
    ctx: egui::Context,
    pub config: AppConfig,
    rt: Arc<tokio::runtime::Runtime>,
    pub url_input: String,
    pub lang_hint: DetectedLanguage,
    pub export_dir_input: String,
    pub auth_state: AuthPanelState,
    pub models_state: ModelsPanelState,
    pub viewer_state: ViewerState,
    pub inspector_state: InspectorState,
    pub pages: Vec<UiPage>,
    last_canonical_url: String,
    last_provider: String,
    last_title: Option<String>,
    last_warnings: Vec<String>,
    active_cancel: Option<CancellationToken>,
    job_generation: u64,
    job_stage: String,
    job_current: usize,
    job_total: usize,
    tx: mpsc::Sender<UiEvent>,
    rx: mpsc::Receiver<UiEvent>,
    shared_translator: Arc<tokio::sync::Mutex<Option<Arc<dyn RussianTranslator>>>>,
    llama_status_label: String,
    pub show_auth_drawer: bool,
    pub show_models_drawer: bool,
    pub show_inspector: bool,
    pub show_shortcuts_help: bool,
    pub show_warnings_window: bool,
    pub error_banner: Option<String>,
    pub status_line: String,
}

impl MangaTranslatorApp {
    pub fn new(ctx: egui::Context, config: AppConfig) -> Self {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("Failed to initialize Tokio runtime for GUI");
        let (tx, rx) = mpsc::channel();
        let auth_state = AuthPanelState::from_auth_config(&config.auth);
        let models_state = ModelsPanelState::from_config(&config);
        let export_dir_input = config.cache_dir.join("export").display().to_string();
        let status_line = if models_state.inventory.all_required_ready {
            "Локальные модели и рантаймы готовы к работе.".to_string()
        } else {
            "Проверьте статус моделей в «Модели и рантайм» или запустите установку.".to_string()
        };

        let mut viewer_state = ViewerState::default();
        viewer_state.zoom_anchor = config.zoom_anchor;
        viewer_state.font_scale = config.font_scale.clamp(0.7, 2.2);
        let auto_open_models = !models_state.inventory.all_required_ready;

        Self {
            ctx,
            config,
            rt: Arc::new(rt),
            url_input: String::new(),
            lang_hint: DetectedLanguage::Auto,
            export_dir_input,
            auth_state,
            models_state,
            viewer_state,
            inspector_state: InspectorState::default(),
            pages: Vec::new(),
            last_canonical_url: String::new(),
            last_provider: String::new(),
            last_title: None,
            last_warnings: Vec::new(),
            active_cancel: None,
            job_generation: 0,
            job_stage: String::new(),
            job_current: 0,
            job_total: 0,
            tx,
            rx,
            shared_translator: Arc::new(tokio::sync::Mutex::new(None)),
            llama_status_label: "остановлен (запуск по требованию)".to_string(),
            show_auth_drawer: false,
            show_models_drawer: auto_open_models,
            show_inspector: true,
            show_shortcuts_help: false,
            show_warnings_window: false,
            error_banner: None,
            status_line,
        }
    }

    pub fn current_auth_config(&self) -> AuthConfig {
        self.auth_state.to_auth_config()
    }

    pub fn start_url_job(&mut self) {
        if self.active_cancel.is_some() {
            return;
        }
        let url = self.url_input.trim().to_string();
        if url.is_empty() {
            self.error_banner = Some("Введите URL манги/комикса или поста X/Twitter.".to_string());
            return;
        }

        self.config.record_recent_url(&url);
        let _ = self.config.save();

        self.error_banner = None;
        self.job_generation = self.job_generation.wrapping_add(1);
        self.pages.clear();
        self.viewer_state.clear_textures();
        self.inspector_state.selected_bubble_id = None;
        self.inspector_state.dirty_pages.clear();
        self.inspector_state.pending_retranslate.clear();
        self.last_warnings.clear();
        self.job_stage = "Запуск...".to_string();
        self.job_current = 0;
        self.job_total = 0;

        let cancel = CancellationToken::new();
        self.active_cancel = Some(cancel.clone());

        let auth = self.auth_state.to_auth_config();
        let config = self.config.clone();
        let lang_hint = self.lang_hint.clone();
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();

        self.rt.spawn(async move {
            let tx_sink = tx.clone();
            let ctx_sink = ctx.clone();
            let sink = PipelineEventSink::from_fn_with_notify(
                move |ev| {
                    let _ = tx_sink.send(UiEvent::Pipeline(ev));
                },
                move || {
                    ctx_sink.request_repaint();
                },
            );

            let _ = run_url_from_config(&config, &url, &auth, lang_hint, &cancel, &sink).await;
            ctx.request_repaint();
        });
    }

    pub fn start_local_images_job(&mut self, paths: Vec<PathBuf>) {
        if self.active_cancel.is_some() || paths.is_empty() {
            return;
        }
        self.error_banner = None;
        self.job_generation = self.job_generation.wrapping_add(1);
        self.pages.clear();
        self.viewer_state.clear_textures();
        self.inspector_state.selected_bubble_id = None;
        self.inspector_state.dirty_pages.clear();
        self.inspector_state.pending_retranslate.clear();
        self.last_warnings.clear();
        self.job_stage = "Загрузка локальных изображений...".to_string();
        self.job_current = 0;
        self.job_total = 0;

        let cancel = CancellationToken::new();
        self.active_cancel = Some(cancel.clone());

        let config = self.config.clone();
        let lang_hint = self.lang_hint.clone();
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();

        self.rt.spawn(async move {
            let tx_sink = tx.clone();
            let ctx_sink = ctx.clone();
            let sink = PipelineEventSink::from_fn_with_notify(
                move |ev| {
                    let _ = tx_sink.send(UiEvent::Pipeline(ev));
                },
                move || {
                    ctx_sink.request_repaint();
                },
            );

            let _ = run_local_images_from_config(&config, &paths, lang_hint, &cancel, &sink).await;
            ctx.request_repaint();
        });
    }

    pub fn cancel_active_job(&mut self) {
        if let Some(ref cancel) = self.active_cancel {
            cancel.cancel();
            self.status_line = "Отмена текущей задачи...".to_string();
        }
    }

    fn start_models_setup(&mut self) {
        if self.models_state.setup_running {
            return;
        }
        self.models_state.setup_running = true;
        self.models_state.download_progress = None;
        self.models_state.feedback = Some("Загрузка и проверка локальных моделей...".to_string());
        self.error_banner = None;

        let config = self.config.clone();
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        let handle = self.rt.handle().clone();

        std::thread::spawn(move || {
            let rm = RuntimeManager::new(config);
            let tx_prog = tx.clone();
            let ctx_prog = ctx.clone();
            let res = handle
                .block_on(rm.ensure_all_ready(move |id, done, total| {
                    let _ = tx_prog.send(UiEvent::SetupProgress {
                        id: id.to_string(),
                        done,
                        total,
                    });
                    ctx_prog.request_repaint();
                }))
                .map(|inv| (inv, None))
                .map_err(|e| e.to_string());
            let _ = tx.send(UiEvent::SetupFinished(res));
            ctx.request_repaint();
        });
    }

    fn start_beginner_setup(&mut self, gguf_id: String) {
        if self.models_state.setup_running {
            return;
        }
        self.models_state.setup_running = true;
        self.models_state.download_progress = None;
        self.models_state.feedback = Some(format!(
            "Установка компонентов и модели {gguf_id}..."
        ));
        self.error_banner = None;

        let config = self.config.clone();
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        let handle = self.rt.handle().clone();

        std::thread::spawn(move || {
            let rm = RuntimeManager::new(config);
            let tx_prog = tx.clone();
            let ctx_prog = ctx.clone();
            let res = handle
                .block_on(rm.ensure_beginner_setup(&gguf_id, move |id, done, total| {
                    let _ = tx_prog.send(UiEvent::SetupProgress {
                        id: id.to_string(),
                        done,
                        total,
                    });
                    ctx_prog.request_repaint();
                }))
                .map_err(|e| e.to_string());
            let _ = tx.send(UiEvent::SetupFinished(res));
            ctx.request_repaint();
        });
    }

    fn start_hf_search(&mut self, query: String) {
        self.models_state.hf_searching = true;
        self.models_state.feedback = Some(format!("Поиск «{query}» на Hugging Face..."));
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        self.rt.spawn(async move {
            let res = search_hf_gguf_models(&query)
                .await
                .map_err(|e| e.to_string());
            let _ = tx.send(UiEvent::HfSearchFinished(res));
            ctx.request_repaint();
        });
    }

    fn start_hf_list_files(&mut self, repo_id: String) {
        self.models_state.hf_loading_files = true;
        self.models_state.hf_files.clear();
        self.models_state.hf_selected_repo = Some(repo_id.clone());
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        self.rt.spawn(async move {
            let res = list_hf_repo_gguf_files(&repo_id)
                .await
                .map(|files| (repo_id, files))
                .map_err(|e| e.to_string());
            let _ = tx.send(UiEvent::HfFilesFinished(res));
            ctx.request_repaint();
        });
    }

    fn start_hf_download(&mut self, url: String, filename: String) {
        if self.models_state.setup_running {
            return;
        }
        self.models_state.setup_running = true;
        self.models_state.download_progress = Some((filename.clone(), 0, None));
        self.models_state.feedback = Some(format!("Скачивание {filename} с Hugging Face..."));

        let translate_dir = self.config.models_dir.join("translate");
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        self.rt.spawn(async move {
            let tx_prog = tx.clone();
            let ctx_prog = ctx.clone();
            let res = download_gguf_to_dir(&url, &filename, &translate_dir, move |id, done, total| {
                let _ = tx_prog.send(UiEvent::SetupProgress {
                    id: id.to_string(),
                    done,
                    total,
                });
                ctx_prog.request_repaint();
            })
            .await
            .map_err(|e| e.to_string());
            let _ = tx.send(UiEvent::HfDownloadFinished(res));
            ctx.request_repaint();
        });
    }

    fn rerender_all_pages_for_font_scale(&mut self) {
        let scale = self.config.font_scale;
        for entry in &mut self.pages {
            if crate::pipeline::rerender_page_with_scale(&mut entry.page, &entry.ocr, scale).is_ok() {
                entry.revision = entry.revision.saturating_add(1);
            }
        }
    }

    fn reset_shared_translator(&mut self) {
        let holder = Arc::clone(&self.shared_translator);
        self.rt.spawn(async move {
            let taken = {
                let mut guard = holder.lock().await;
                guard.take()
            };
            if let Some(tr) = taken {
                shutdown_translator(tr).await;
            }
        });
        self.llama_status_label = "остановлен (перезапустится при переводе)".to_string();
    }

    fn start_single_retranslate(
        &mut self,
        page_index: usize,
        bubble_idx: usize,
        bubble_id: usize,
    ) {
        let Some(entry) = self.pages.iter().find(|p| p.page.page_index == page_index) else {
            return;
        };
        let Some(bubble) = entry.page.bubbles.get(bubble_idx) else {
            return;
        };
        let source_text = bubble.source_text.clone();
        let lang = bubble.detected_language.clone();

        self.inspector_state
            .pending_retranslate
            .insert((page_index, bubble_id));
        self.llama_status_label = "активен (127.0.0.1)".to_string();

        let holder = Arc::clone(&self.shared_translator);
        let config = self.config.clone();
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        let generation = self.job_generation;

        self.rt.spawn(async move {
            let translator_res: Result<Arc<dyn RussianTranslator>, String> = {
                let mut guard = holder.lock().await;
                if let Some(ref existing) = *guard {
                    Ok(Arc::clone(existing))
                } else {
                    match build_translator_for_run(&config, &CancellationToken::new()) {
                        Ok(tr) => {
                            *guard = Some(Arc::clone(&tr));
                            Ok(tr)
                        }
                        Err(e) => Err(e.to_string()),
                    }
                }
            };

            let result = match translator_res {
                Ok(tr) => tr
                    .translate_single(&source_text, lang)
                    .await
                    .map_err(|e| e.to_string()),
                Err(e) => Err(e),
            };

            let _ = tx.send(UiEvent::SingleBubbleTranslated {
                generation,
                page_index,
                bubble_idx,
                bubble_id,
                result,
            });
            ctx.request_repaint();
        });
    }

    pub fn export_current_pages(&mut self) {
        if self.pages.is_empty() {
            self.error_banner = Some("Нет переведённых страниц для экспорта.".to_string());
            return;
        }
        let out_dir = PathBuf::from(self.export_dir_input.trim());
        let mut run_res = HeadlessRunResult {
            canonical_url: if self.last_canonical_url.is_empty() {
                self.url_input.trim().to_string()
            } else {
                self.last_canonical_url.clone()
            },
            provider: if self.last_provider.is_empty() {
                "gui".to_string()
            } else {
                self.last_provider.clone()
            },
            title: self.last_title.clone(),
            warnings: self.last_warnings.clone(),
            pages: self
                .pages
                .iter()
                .map(|u| PipelinePage {
                    page: u.page.clone(),
                    ocr: u.ocr.clone(),
                })
                .collect(),
        };

        match write_headless_outputs(&mut run_res, &out_dir) {
            Ok(()) => {
                for (dst, src) in self.pages.iter_mut().zip(run_res.pages.into_iter()) {
                    dst.page.rendered_png_path = src.page.rendered_png_path;
                }
                self.status_line = format!(
                    "Экспортировано {} стр. и result.json в {}",
                    self.pages.len(),
                    out_dir.display()
                );
                self.error_banner = None;
            }
            Err(e) => {
                self.error_banner = Some(format!("Ошибка экспорта: {e}"));
            }
        }
    }

    pub fn export_current_page(&mut self) {
        let Some(entry) = self.pages.get(self.viewer_state.current_page) else {
            self.error_banner = Some("Нет активной страницы для экспорта.".to_string());
            return;
        };
        let out_dir = PathBuf::from(self.export_dir_input.trim());
        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            self.error_banner = Some(format!("Не удалось создать папку экспорта: {e}"));
            return;
        }
        let png_bytes = entry
            .page
            .rendered_png
            .as_deref()
            .unwrap_or(&entry.page.original_image.bytes);
        let file_path = out_dir.join(format!("page_{:03}.png", entry.page.page_index + 1));
        match std::fs::write(&file_path, png_bytes) {
            Ok(()) => {
                self.status_line = format!("Страница сохранена: {}", file_path.display());
                self.error_banner = None;
            }
            Err(e) => {
                self.error_banner = Some(format!("Ошибка сохранения страницы: {e}"));
            }
        }
    }

    pub fn open_export_folder(&mut self) {
        let out_dir = PathBuf::from(self.export_dir_input.trim());
        let _ = std::fs::create_dir_all(&out_dir);
        #[cfg(target_os = "windows")]
        let res = std::process::Command::new("explorer").arg(&out_dir).spawn();
        #[cfg(target_os = "macos")]
        let res = std::process::Command::new("open").arg(&out_dir).spawn();
        #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
        let res = std::process::Command::new("xdg-open").arg(&out_dir).spawn();
        if let Err(e) = res {
            self.error_banner = Some(format!("Не удалось открыть папку: {e}"));
        }
    }

    fn stop_shared_translator_sync(&mut self) {
        let holder = Arc::clone(&self.shared_translator);
        self.rt.block_on(async move {
            let taken = {
                let mut guard = holder.lock().await;
                guard.take()
            };
            if let Some(tr) = taken {
                shutdown_translator(tr).await;
            }
        });
        self.llama_status_label = "остановлен (запуск по требованию)".to_string();
    }

    fn poll_events(&mut self) {
        while let Ok(event) = self.rx.try_recv() {
            match event {
                UiEvent::Pipeline(ev) => match ev {
                    PipelineEvent::StageStarted(stage) => {
                        self.job_stage = stage.clone();
                        self.status_line = stage;
                    }
                    PipelineEvent::PageProgress {
                        current,
                        total,
                        message,
                    } => {
                        self.job_current = current;
                        self.job_total = total;
                        self.status_line = message;
                    }
                    PipelineEvent::PageReady(pipeline_page) => {
                        let page_idx = pipeline_page.page.page_index;
                        let ui_page = UiPage {
                            page: pipeline_page.page,
                            ocr: pipeline_page.ocr,
                            revision: 1,
                        };
                        if let Some(pos) =
                            self.pages.iter().position(|p| p.page.page_index == page_idx)
                        {
                            self.pages[pos] = ui_page;
                        } else {
                            self.pages.push(ui_page);
                        }
                    }
                    PipelineEvent::Warning(w) => {
                        self.last_warnings.push(w);
                    }
                    PipelineEvent::Completed(res) => {
                        self.active_cancel = None;
                        self.last_canonical_url = res.canonical_url;
                        self.last_provider = res.provider;
                        self.last_title = res.title;
                        self.last_warnings = res.warnings;
                        self.pages = res
                            .pages
                            .into_iter()
                            .map(|p| UiPage {
                                page: p.page,
                                ocr: p.ocr,
                                revision: 1,
                            })
                            .collect();
                        if (self.viewer_state.font_scale - 1.0).abs() > 0.01 {
                            self.rerender_all_pages_for_font_scale();
                        }
                        self.status_line = format!(
                            "Готово: переведено {} стр. (источник: {})",
                            self.pages.len(),
                            self.last_provider
                        );
                    }
                    PipelineEvent::Cancelled => {
                        self.active_cancel = None;
                        self.status_line = "Обработка отменена пользователем.".to_string();
                    }
                    PipelineEvent::Failed(err) => {
                        self.active_cancel = None;
                        self.error_banner = Some(err.clone());
                        self.status_line = format!("Ошибка: {err}");
                    }
                },
                UiEvent::SetupProgress { id, done, total } => {
                    self.models_state.download_progress = Some((id, done, total));
                }
                UiEvent::SetupFinished(res) => {
                    self.models_state.setup_running = false;
                    self.models_state.download_progress = None;
                    match res {
                        Ok((inv, chosen_gguf)) => {
                            if let Some(gguf_path) = chosen_gguf {
                                self.config.selected_gguf_path = Some(gguf_path);
                                let _ = self.config.save();
                                self.reset_shared_translator();
                            }
                            self.models_state.inventory = inv;
                            self.models_state.available_ggufs =
                                models_panel::discover_available_ggufs(
                                    &self.config,
                                    &self.models_state.inventory,
                                );
                            self.models_state.feedback = Some(
                                "Все обязательные модели и рантаймы готовы.".to_string(),
                            );
                            self.status_line =
                                "Локальные модели и рантаймы готовы к работе.".to_string();
                        }
                        Err(e) => {
                            self.models_state.feedback =
                                Some(format!("Ошибка установки моделей: {e}"));
                            self.error_banner = Some(format!("Ошибка установки моделей: {e}"));
                        }
                    }
                }
                UiEvent::HfSearchFinished(res) => {
                    self.models_state.hf_searching = false;
                    match res {
                        Ok(hits) => {
                            let count = hits.len();
                            self.models_state.hf_results = hits;
                            self.models_state.feedback = Some(format!(
                                "Найдено репозиториев на Hugging Face: {count}"
                            ));
                        }
                        Err(e) => {
                            self.models_state.feedback =
                                Some(format!("Ошибка поиска Hugging Face: {e}"));
                        }
                    }
                }
                UiEvent::HfFilesFinished(res) => {
                    self.models_state.hf_loading_files = false;
                    match res {
                        Ok((repo, files)) => {
                            let count = files.len();
                            self.models_state.hf_files = files;
                            self.models_state.feedback = Some(format!(
                                "В репозитории {repo} найдено .gguf файлов: {count}"
                            ));
                        }
                        Err(e) => {
                            self.models_state.feedback =
                                Some(format!("Ошибка загрузки списка файлов: {e}"));
                        }
                    }
                }
                UiEvent::HfDownloadFinished(res) => {
                    self.models_state.setup_running = false;
                    self.models_state.download_progress = None;
                    match res {
                        Ok(path) => {
                            self.config.selected_gguf_path = Some(path.clone());
                            let _ = self.config.save();
                            self.models_state.refresh(&self.config);
                            self.reset_shared_translator();
                            self.models_state.feedback = Some(format!(
                                "Модель загружена и активирована: {}",
                                path.display()
                            ));
                        }
                        Err(e) => {
                            self.models_state.feedback =
                                Some(format!("Ошибка скачивания с Hugging Face: {e}"));
                            self.error_banner =
                                Some(format!("Ошибка скачивания с Hugging Face: {e}"));
                        }
                    }
                }
                UiEvent::SingleBubbleTranslated {
                    generation,
                    page_index,
                    bubble_idx,
                    bubble_id,
                    result,
                } => {
                    if generation != self.job_generation {
                        continue;
                    }
                    self.inspector_state
                        .pending_retranslate
                        .remove(&(page_index, bubble_id));
                    match result {
                        Ok(new_ru) => {
                            if let Some(entry) = self
                                .pages
                                .iter_mut()
                                .find(|p| p.page.page_index == page_index)
                            {
                                if let Some(b) = entry.page.bubbles.get_mut(bubble_idx) {
                                    b.translated_ru = new_ru;
                                    match crate::pipeline::rerender_page_with_scale(
                                        &mut entry.page,
                                        &entry.ocr,
                                        self.config.font_scale,
                                    ) {
                                        Ok(()) => {
                                            entry.revision = entry.revision.saturating_add(1);
                                            self.status_line = format!(
                                                "Бабл #{} переведён заново.",
                                                bubble_idx + 1
                                            );
                                        }
                                        Err(e) => {
                                            self.error_banner =
                                                Some(format!("Ошибка перерисовки: {e}"));
                                        }
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            self.error_banner =
                                Some(format!("Ошибка повторного перевода: {e}"));
                        }
                    }
                }
            }
        }
    }

    fn handle_keyboard_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            self.viewer_state.peek_original = false;
            return;
        }
        let total = self.pages.len();
        ctx.input(|i| {
            self.viewer_state.peek_original = i.key_down(egui::Key::Space);
            if i.key_pressed(egui::Key::ArrowLeft) {
                self.viewer_state.prev_page();
            }
            if i.key_pressed(egui::Key::ArrowRight) {
                self.viewer_state.next_page(total);
            }
            if i.key_pressed(egui::Key::Home) && total > 0 {
                self.viewer_state.current_page = 0;
                self.viewer_state.pan_offset = egui::Vec2::ZERO;
            }
            if i.key_pressed(egui::Key::End) && total > 0 {
                self.viewer_state.current_page = total - 1;
                self.viewer_state.pan_offset = egui::Vec2::ZERO;
            }
            if i.key_pressed(egui::Key::Num1) && !i.modifiers.ctrl {
                self.viewer_state.mode = ViewMode::Overlay;
            }
            if i.key_pressed(egui::Key::Num2) && !i.modifiers.ctrl {
                self.viewer_state.mode = ViewMode::SideBySide;
            }
            if i.key_pressed(egui::Key::Num3) && !i.modifiers.ctrl {
                self.viewer_state.mode = ViewMode::OriginalCallouts;
            }
            if i.key_pressed(egui::Key::I) && !i.modifiers.ctrl {
                self.show_inspector = !self.show_inspector;
            }
            if i.key_pressed(egui::Key::F1) {
                self.show_shortcuts_help = !self.show_shortcuts_help;
            }
            if i.modifiers.ctrl
                && (i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals))
            {
                self.viewer_state.zoom_in();
            }
            if i.modifiers.ctrl && i.key_pressed(egui::Key::Minus) {
                self.viewer_state.zoom_out();
            }
            if i.modifiers.ctrl && i.key_pressed(egui::Key::Num0) {
                self.viewer_state.reset_fit();
            }
        });
    }
}

impl eframe::App for MangaTranslatorApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_events();
        if let Some(err) =
            inspector::flush_dirty_rerenders(ctx, &mut self.inspector_state, &mut self.pages)
        {
            self.error_banner = Some(err);
        }
        self.handle_keyboard_shortcuts(ctx);

        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.heading("Link Manga Translator");
                ui.separator();
                ui.label("URL:");
                let url_resp = ui.add(
                    egui::TextEdit::singleline(&mut self.url_input)
                        .desired_width(270.0)
                        .hint_text("https://x.com/... / pixiv.net/... / ссылка на комикс"),
                );
                let enter_pressed =
                    url_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));

                ui.menu_button("История ▼", |ui| {
                    if self.config.recent_urls.is_empty() {
                        ui.weak("История ссылок пуста");
                    } else {
                        let urls = self.config.recent_urls.clone();
                        for u in urls {
                            let short = if u.chars().count() > 54 {
                                format!("{}...", u.chars().take(54).collect::<String>())
                            } else {
                                u.clone()
                            };
                            if ui.button(short).on_hover_text(&u).clicked() {
                                self.url_input = u;
                                ui.close_menu();
                            }
                        }
                        ui.separator();
                        if ui.button("Очистить историю").clicked() {
                            self.config.recent_urls.clear();
                            let _ = self.config.save();
                            ui.close_menu();
                        }
                    }
                });

                egui::ComboBox::from_id_salt("source_lang_combo")
                    .selected_text(match self.lang_hint {
                        DetectedLanguage::Auto => "Auto",
                        DetectedLanguage::Japanese => "日本語 (JA)",
                        DetectedLanguage::English => "English (EN)",
                        DetectedLanguage::Korean => "한국어 (KO)",
                        DetectedLanguage::Chinese => "中文 (ZH)",
                        _ => self.lang_hint.code(),
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.lang_hint, DetectedLanguage::Auto, "Auto");
                        ui.selectable_value(
                            &mut self.lang_hint,
                            DetectedLanguage::Japanese,
                            "日本語 (JA)",
                        );
                        ui.selectable_value(
                            &mut self.lang_hint,
                            DetectedLanguage::English,
                            "English (EN)",
                        );
                        ui.selectable_value(
                            &mut self.lang_hint,
                            DetectedLanguage::Korean,
                            "한국어 (KO)",
                        );
                        ui.selectable_value(
                            &mut self.lang_hint,
                            DetectedLanguage::Chinese,
                            "中文 (ZH)",
                        );
                    });

                ui.label("→");
                let mut target_changed = false;
                egui::ComboBox::from_id_salt("target_lang_combo")
                    .selected_text(self.config.target_language.label_native())
                    .show_ui(ui, |ui| {
                        for &lang in TargetLanguage::ALL {
                            if ui
                                .selectable_value(
                                    &mut self.config.target_language,
                                    lang,
                                    lang.label_native(),
                                )
                                .changed()
                            {
                                target_changed = true;
                            }
                        }
                    });
                if target_changed {
                    let _ = self.config.save();
                    self.reset_shared_translator();
                }

                if self.active_cancel.is_some() {
                    if ui.button("Отмена").clicked() {
                        self.cancel_active_job();
                    }
                } else if ui.button("Перевести").clicked() || enter_pressed {
                    self.start_url_job();
                }

                ui.separator();

                if ui
                    .selectable_label(self.show_models_drawer, "⚙ Настройки")
                    .clicked()
                {
                    self.show_models_drawer = !self.show_models_drawer;
                    if self.show_models_drawer {
                        self.models_state.refresh(&self.config);
                    }
                    ctx.request_repaint();
                }
                if ui
                    .selectable_label(self.show_inspector, "Инспектор")
                    .on_hover_text("Показать/скрыть панель текста (клавиша I)")
                    .clicked()
                {
                    self.show_inspector = !self.show_inspector;
                }
                if ui
                    .selectable_label(self.show_shortcuts_help, "?")
                    .on_hover_text("Горячие клавиши (F1)")
                    .clicked()
                {
                    self.show_shortcuts_help = !self.show_shortcuts_help;
                }
            });

            ui.horizontal_wrapped(|ui| {
                ui.label("Папка экспорта:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.export_dir_input).desired_width(220.0),
                );
                if ui
                    .add_enabled(!self.pages.is_empty(), egui::Button::new("Экспорт стр."))
                    .on_hover_text("Сохранить только текущую страницу в PNG")
                    .clicked()
                {
                    self.export_current_page();
                }
                if ui
                    .add_enabled(!self.pages.is_empty(), egui::Button::new("Экспорт все"))
                    .on_hover_text("Сохранить все страницы в PNG + result.json")
                    .clicked()
                {
                    self.export_current_pages();
                }
                if ui.button("Открыть папку").clicked() {
                    self.open_export_folder();
                }
                if !self.last_warnings.is_empty() {
                    let w_label = format!("⚠ {}", self.last_warnings.len());
                    if ui
                        .button(egui::RichText::new(w_label).color(egui::Color32::from_rgb(255, 200, 90)))
                        .on_hover_text("Показать предупреждения обработки")
                        .clicked()
                    {
                        self.show_warnings_window = !self.show_warnings_window;
                    }
                }
                ui.separator();
                ui.label(&self.status_line);
            });

            if self.active_cancel.is_some() {
                let frac = if self.job_total > 0 {
                    (self.job_current as f32 / self.job_total as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let label = if self.job_total > 0 {
                    format!("{} ({}/{})", self.job_stage, self.job_current, self.job_total)
                } else {
                    self.job_stage.clone()
                };
                ui.add(egui::ProgressBar::new(frac).text(label));
            }

            if let Some(err) = self.error_banner.clone() {
                ui.horizontal(|ui| {
                    ui.colored_label(egui::Color32::from_rgb(255, 110, 110), err);
                    if ui.button("Закрыть").clicked() {
                        self.error_banner = None;
                    }
                });
            }

            ui.add_space(4.0);
        });

        // Unified Settings window ("Настройки"): Beginner Setup, Hugging Face, Models & Status, Cookies / Auth
        if self.show_models_drawer {
            let mut open = self.show_models_drawer;
            let mut panel_action = ModelsPanelAction::None;
            let screen = ctx.screen_rect();
            let win_w = (screen.width() - 40.0).clamp(640.0, 860.0);
            let win_h = (screen.height() - 40.0).clamp(440.0, 600.0);
            egui::Window::new("⚙ Настройки — Модели, рантайм и авторизация")
                .open(&mut open)
                .default_width(win_w)
                .default_height(win_h)
                .max_width(screen.width() - 16.0)
                .max_height(screen.height() - 16.0)
                .resizable(true)
                .collapsible(false)
                .show(ctx, |ui| {
                    panel_action = models_panel::show(
                        ui,
                        &mut self.models_state,
                        &mut self.auth_state,
                        &mut self.config,
                        &self.llama_status_label,
                    );
                });
            self.show_models_drawer = open;
            match panel_action {
                ModelsPanelAction::StartSetup => self.start_models_setup(),
                ModelsPanelAction::StartBeginnerSetup { gguf_id } => {
                    self.start_beginner_setup(gguf_id);
                }
                ModelsPanelAction::SearchHuggingFace { query } => {
                    self.start_hf_search(query);
                }
                ModelsPanelAction::ListHfFiles { repo_id } => {
                    self.start_hf_list_files(repo_id);
                }
                ModelsPanelAction::DownloadHfGguf { url, filename } => {
                    self.start_hf_download(url, filename);
                }
                ModelsPanelAction::DataDirChanged(new_dir) => {
                    match self.config.set_custom_data_dir(new_dir) {
                        Ok(()) => {
                            self.export_dir_input =
                                self.config.cache_dir.join("export").display().to_string();
                            self.models_state.refresh(&self.config);
                            self.reset_shared_translator();
                            self.models_state.feedback = Some(format!(
                                "Папка данных изменена на {}",
                                self.config.base_dir.display()
                            ));
                        }
                        Err(e) => {
                            self.models_state.feedback =
                                Some(format!("Ошибка смены папки: {e}"));
                        }
                    }
                }
                ModelsPanelAction::ConfigChanged => {
                    self.viewer_state.zoom_anchor = self.config.zoom_anchor;
                    self.reset_shared_translator();
                }
                ModelsPanelAction::DeleteCache => {
                    match std::fs::remove_dir_all(&self.config.cache_dir) {
                        Ok(()) => {
                            self.models_state.feedback =
                                Some("Кэш (cache/) успешно очищен.".to_string());
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                            self.models_state.feedback = Some("Папка cache/ уже пуста.".to_string());
                        }
                        Err(e) => {
                            self.models_state.feedback =
                                Some(format!("Ошибка очистки cache/: {e}"));
                        }
                    }
                    self.models_state.refresh(&self.config);
                }
                ModelsPanelAction::DeleteRuntime => {
                    self.stop_shared_translator_sync();
                    match std::fs::remove_dir_all(&self.config.runtime_dir) {
                        Ok(()) => {
                            self.config.ort_dylib_path = None;
                            self.config.llama_server_path = None;
                            let _ = self.config.save();
                            self.models_state.feedback = Some(
                                "Локальные рантаймы (runtime/) удалены. Можно заново выбрать ускорение во вкладке «Для новичков»."
                                    .to_string(),
                            );
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                            self.models_state.feedback =
                                Some("Папка runtime/ уже пуста.".to_string());
                        }
                        Err(e) => {
                            self.models_state.feedback =
                                Some(format!("Ошибка удаления runtime/: {e}"));
                        }
                    }
                    self.models_state.refresh(&self.config);
                }
                ModelsPanelAction::DeleteAllModels => {
                    self.stop_shared_translator_sync();
                    match std::fs::remove_dir_all(&self.config.models_dir) {
                        Ok(()) => {
                            self.config.selected_gguf_path = None;
                            let _ = self.config.save();
                            self.models_state.feedback =
                                Some("Все скачанные модели (models/) удалены.".to_string());
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                            self.models_state.feedback =
                                Some("Папка models/ уже пуста.".to_string());
                        }
                        Err(e) => {
                            self.models_state.feedback =
                                Some(format!("Ошибка удаления models/: {e}"));
                        }
                    }
                    self.models_state.refresh(&self.config);
                }
                ModelsPanelAction::DeleteSingleFile(path) => {
                    self.stop_shared_translator_sync();
                    match std::fs::remove_file(&path) {
                        Ok(()) => {
                            if self.config.selected_gguf_path.as_ref() == Some(&path) {
                                self.config.selected_gguf_path = None;
                                let _ = self.config.save();
                            }
                            self.models_state.feedback =
                                Some(format!("Файл удалён: {}", path.display()));
                        }
                        Err(e) => {
                            self.models_state.feedback =
                                Some(format!("Не удалось удалить файл: {e}"));
                        }
                    }
                    self.models_state.refresh(&self.config);
                }
                ModelsPanelAction::FullResetToFirstLaunch => {
                    self.stop_shared_translator_sync();
                    let _ = std::fs::remove_dir_all(&self.config.models_dir);
                    let _ = std::fs::remove_dir_all(&self.config.runtime_dir);
                    let _ = std::fs::remove_dir_all(&self.config.cache_dir);
                    let _ = std::fs::remove_file(&self.config.config_path);
                    let fresh = AppConfig::from_base_dir(self.config.base_dir.clone());
                    let _ = fresh.save();
                    self.config = fresh;
                    self.auth_state = AuthPanelState::from_auth_config(&self.config.auth);
                    self.viewer_state.zoom_anchor = self.config.zoom_anchor;
                    self.viewer_state.font_scale = self.config.font_scale;
                    self.export_dir_input =
                        self.config.cache_dir.join("export").display().to_string();
                    self.models_state.refresh(&self.config);
                    self.models_state.active_tab = super::models_panel::ModelsTab::Beginner;
                    self.models_state.feedback = Some(
                        "Выполнен полный сброс: models/, runtime/, cache/ удалены, создан чистый config.json."
                            .to_string(),
                    );
                }
                ModelsPanelAction::None => {}
            }
        }

        if self.show_shortcuts_help {
            let mut open = self.show_shortcuts_help;
            egui::Window::new("Горячие клавиши")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.label("← / →  — Предыдущая / следующая страница");
                    ui.label("Home / End  — Первая / последняя страница");
                    ui.label("Удерживать Space  — Показать оригинал (в режиме Overlay)");
                    ui.label("1 / 2 / 3  — Режимы: Overlay / Рядом / Оригинал + баблы");
                    ui.label("Колёсико мыши / Ctrl + / −  — Масштаб");
                    ui.label("Ctrl + 0 / Двойной клик  — По размеру окна");
                    ui.label("I  — Показать / скрыть панель инспектора");
                    ui.label("F1  — Эта справка");
                    ui.separator();
                    ui.weak("Совет: перетащите файлы изображений или папку прямо в окно, чтобы перевести их локально.");
                });
            self.show_shortcuts_help = open;
        }

        if self.show_warnings_window {
            let mut open = self.show_warnings_window;
            let mut close_now = false;
            egui::Window::new("Предупреждения обработки")
                .open(&mut open)
                .default_width(480.0)
                .collapsible(false)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                        for (idx, w) in self.last_warnings.iter().enumerate() {
                            ui.label(format!("{}. {w}", idx + 1));
                        }
                    });
                    ui.separator();
                    if ui.button("Очистить").clicked() {
                        self.last_warnings.clear();
                        close_now = true;
                    }
                });
            self.show_warnings_window = open && !close_now;
        }

        if self.show_inspector {
            let max_inspector_w = (ctx.screen_rect().width() * 0.42).max(240.0);
            egui::SidePanel::right("inspector_panel")
                .default_width(320.0)
                .min_width(220.0)
                .max_width(max_inspector_w)
                .resizable(true)
                .show(ctx, |ui| {
                    let active_idx = self.viewer_state.current_page;
                    let page_opt = self.pages.get_mut(active_idx);
                    let (action, rerender_err) =
                        inspector::show(ui, &mut self.inspector_state, page_opt);
                    if let Some(err) = rerender_err {
                        self.error_banner = Some(err);
                    }
                    match action {
                        InspectorAction::RetranslateBubble {
                            page_index,
                            bubble_idx,
                            bubble_id,
                        } => {
                            self.start_single_retranslate(page_index, bubble_idx, bubble_id);
                        }
                        InspectorAction::None => {}
                    }
                });
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            match viewer::show(
                ui,
                ctx,
                &mut self.viewer_state,
                &self.pages,
                &mut self.inspector_state.selected_bubble_id,
            ) {
                ViewerAction::ZoomAnchorChanged(mode) => {
                    self.config.zoom_anchor = mode;
                    let _ = self.config.save();
                }
                ViewerAction::FontScaleChanged(scale) => {
                    self.config.font_scale = scale;
                    let _ = self.config.save();
                    self.rerender_all_pages_for_font_scale();
                }
                ViewerAction::None => {}
            }
        });

        // Drag-and-drop local images or folders directly into the GUI
        let (hovered_files, dropped_files) =
            ctx.input(|i| (i.raw.hovered_files.clone(), i.raw.dropped_files.clone()));
        if !hovered_files.is_empty() {
            let screen = ctx.screen_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("drop_files_overlay"),
            ));
            painter.rect_filled(screen, 0.0, egui::Color32::from_black_alpha(170));
            painter.text(
                screen.center(),
                egui::Align2::CENTER_CENTER,
                "Отпустите файлы изображений или папку с мангой для локального перевода",
                egui::FontId::proportional(20.0),
                egui::Color32::from_rgb(130, 225, 255),
            );
        }
        if !dropped_files.is_empty() {
            let paths: Vec<PathBuf> = dropped_files
                .into_iter()
                .filter_map(|f| f.path)
                .collect();
            if !paths.is_empty() {
                self.start_local_images_job(paths);
            }
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Some(ref cancel) = self.active_cancel {
            cancel.cancel();
        }
        let holder = Arc::clone(&self.shared_translator);
        self.rt.block_on(async move {
            let taken = {
                let mut guard = holder.lock().await;
                guard.take()
            };
            if let Some(tr) = taken {
                shutdown_translator(tr).await;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::{
        BoundingBox, ExtractedImage, OcrBubble, OcrPageResult, ReadingDirection, TranslatedBubble,
        TranslatedPage,
    };
    use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
    use std::io::Cursor;

    #[test]
    fn app_initializes_without_window_and_syncs_auth_config() {
        let root = std::env::temp_dir().join(format!("lmt_app_state_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut cfg = AppConfig::from_base_dir(root.clone());
        cfg.auth.x_auth_token = Some("saved_tok".to_string());

        let mut app = MangaTranslatorApp::new(egui::Context::default(), cfg);
        assert_eq!(app.current_auth_config().x_auth_token.as_deref(), Some("saved_tok"));
        app.auth_state.x_ct0 = "saved_ct0".to_string();
        assert_eq!(app.current_auth_config().x_ct0.as_deref(), Some("saved_ct0"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stale_single_bubble_translated_event_is_ignored_after_job_generation_change() {
        let root = std::env::temp_dir().join(format!("lmt_app_gen_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cfg = AppConfig::from_base_dir(root.clone());
        let mut app = MangaTranslatorApp::new(egui::Context::default(), cfg);

        let img = RgbaImage::from_pixel(64, 48, Rgba([255, 255, 255, 255]));
        let mut png = Vec::new();
        DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();

        app.pages.push(UiPage {
            page: TranslatedPage {
                page_index: 0,
                original_image: ExtractedImage {
                    index: 0,
                    source_url: "local".to_string(),
                    bytes: png,
                    mime_type: "image/png".to_string(),
                    width: 64,
                    height: 48,
                },
                dominant_language: DetectedLanguage::Japanese,
                bubbles: vec![TranslatedBubble {
                    id: 0,
                    bbox: BoundingBox {
                        x: 8.0,
                        y: 8.0,
                        width: 48.0,
                        height: 32.0,
                    },
                    source_text: "テスト".to_string(),
                    detected_language: DetectedLanguage::Japanese,
                    translated_ru: "Исходный".to_string(),
                }],
                rendered_png: None,
                rendered_png_path: None,
            },
            ocr: OcrPageResult {
                page_index: 0,
                dominant_language: DetectedLanguage::Japanese,
                reading_direction: ReadingDirection::MangaRtl,
                bubbles: vec![OcrBubble {
                    id: 0,
                    bbox: BoundingBox {
                        x: 8.0,
                        y: 8.0,
                        width: 48.0,
                        height: 32.0,
                    },
                    is_vertical: true,
                    raw_text: "テスト".to_string(),
                    detected_language: DetectedLanguage::Japanese,
                    confidence: 0.99,
                    line_boxes: vec![],
                }],
                text_mask: None,
                mask_width: 64,
                mask_height: 48,
            },
            revision: 1,
        });

        app.job_generation = 2;
        app.inspector_state.pending_retranslate.insert((0, 0));

        // Stale event from generation 1 must be completely ignored
        app.tx
            .send(UiEvent::SingleBubbleTranslated {
                generation: 1,
                page_index: 0,
                bubble_idx: 0,
                bubble_id: 0,
                result: Ok("Устаревший перевод".to_string()),
            })
            .unwrap();
        app.poll_events();

        assert_eq!(app.pages[0].page.bubbles[0].translated_ru, "Исходный");
        assert_eq!(app.pages[0].revision, 1);
        assert!(app.inspector_state.pending_retranslate.contains(&(0, 0)));
        assert!(app.error_banner.is_none());

        // Matching event from generation 2 must apply
        app.tx
            .send(UiEvent::SingleBubbleTranslated {
                generation: 2,
                page_index: 0,
                bubble_idx: 0,
                bubble_id: 0,
                result: Ok("Актуальный перевод".to_string()),
            })
            .unwrap();
        app.poll_events();

        assert_eq!(
            app.pages[0].page.bubbles[0].translated_ru,
            "Актуальный перевод"
        );
        assert_eq!(app.pages[0].revision, 2);
        assert!(!app.inspector_state.pending_retranslate.contains(&(0, 0)));

        let _ = std::fs::remove_dir_all(&root);
    }
}
