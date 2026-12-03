use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::core::types::ReadingDirection;
use crate::pipeline::rerender_page;
use crate::ui::viewer::UiPage;

#[derive(Debug, Default)]
pub struct InspectorState {
    pub selected_bubble_id: Option<usize>,
    pub pending_retranslate: HashSet<(usize, usize)>,
    pub dirty_pages: HashMap<usize, Instant>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InspectorAction {
    None,
    RetranslateBubble {
        page_index: usize,
        bubble_idx: usize,
        bubble_id: usize,
    },
}

pub fn flush_dirty_rerenders(
    ctx: &egui::Context,
    state: &mut InspectorState,
    pages: &mut [UiPage],
) -> Option<String> {
    if state.dirty_pages.is_empty() {
        return None;
    }

    let now = Instant::now();
    let debounce = Duration::from_millis(150);
    let ready_indices: Vec<usize> = state
        .dirty_pages
        .iter()
        .filter_map(|(&idx, &ts)| {
            if now.saturating_duration_since(ts) >= debounce {
                Some(idx)
            } else {
                None
            }
        })
        .collect();

    if ready_indices.is_empty() {
        ctx.request_repaint_after(Duration::from_millis(50));
        return None;
    }

    let mut err_msg = None;
    for idx in ready_indices {
        if let Some(entry) = pages.iter_mut().find(|p| p.page.page_index == idx) {
            match rerender_page(&mut entry.page, &entry.ocr) {
                Ok(()) => {
                    entry.revision = entry.revision.saturating_add(1);
                }
                Err(e) => {
                    err_msg = Some(format!("Ошибка перерисовки страницы {}: {e}", idx + 1));
                }
            }
        }
        state.dirty_pages.remove(&idx);
    }
    err_msg
}

pub fn show(
    ui: &mut egui::Ui,
    state: &mut InspectorState,
    page: Option<&mut UiPage>,
) -> (InspectorAction, Option<String>) {
    let mut action = InspectorAction::None;

    ui.heading("Инспектор текста");
    let Some(entry) = page else {
        ui.label("Нет активной страницы.");
        return (action, None);
    };

    let page_index = entry.page.page_index;
    let direction_label = match entry.ocr.reading_direction {
        ReadingDirection::MangaRtl => "Справа налево (Manga RTL)",
        ReadingDirection::ComicLtr => "Слева направо (Comic LTR)",
    };

    ui.label(format!("Язык страницы: {}", entry.page.dominant_language));
    ui.label(format!("Порядок чтения: {direction_label}"));
    ui.label(format!("Обнаружено баблов: {}", entry.page.bubbles.len()));
    ui.separator();

    if entry.page.bubbles.is_empty() {
        ui.label("На этой странице текст не обнаружен.");
        return (action, None);
    }

    let mut immediate_rerender = false;

    egui::ScrollArea::vertical()
        .id_salt(("inspector_bubbles", page_index))
        .show(ui, |ui| {
            for (b_idx, bubble) in entry.page.bubbles.iter_mut().enumerate() {
                let is_vertical = entry
                    .ocr
                    .bubbles
                    .iter()
                    .find(|ob| ob.id == bubble.id)
                    .or_else(|| entry.ocr.bubbles.get(b_idx))
                    .map(|ob| ob.is_vertical)
                    .unwrap_or(false);

                let is_selected = state.selected_bubble_id == Some(bubble.id);
                let frame = egui::Frame::group(ui.style()).stroke(if is_selected {
                    egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(70, 190, 255))
                } else {
                    ui.visuals().widgets.noninteractive.bg_stroke
                });

                frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(is_selected, format!("#{}", b_idx + 1))
                            .clicked()
                        {
                            state.selected_bubble_id = Some(bubble.id);
                        }
                        ui.label(format!("Язык: {}", bubble.detected_language));
                        ui.label(if is_vertical { "Верт." } else { "Гориз." });
                    });

                    ui.label(
                        egui::RichText::new(&bubble.source_text)
                            .small()
                            .color(egui::Color32::LIGHT_GRAY),
                    );

                    let te_resp = ui.add(
                        egui::TextEdit::multiline(&mut bubble.translated_ru)
                            .id_source(("bubble_ru_edit", page_index, bubble.id))
                            .desired_width(f32::INFINITY)
                            .desired_rows(2),
                    );
                    if te_resp.gained_focus() {
                        state.selected_bubble_id = Some(bubble.id);
                    }
                    if te_resp.changed() {
                        state.dirty_pages.insert(page_index, Instant::now());
                    }
                    if te_resp.lost_focus() && state.dirty_pages.contains_key(&page_index) {
                        immediate_rerender = true;
                    }

                    ui.horizontal(|ui| {
                        let is_pending =
                            state.pending_retranslate.contains(&(page_index, bubble.id));
                        let re_btn = ui.add_enabled(
                            !is_pending,
                            egui::Button::new(if is_pending {
                                "Перевод..."
                            } else {
                                "Перевести заново"
                            }),
                        );
                        if re_btn.clicked() {
                            action = InspectorAction::RetranslateBubble {
                                page_index,
                                bubble_idx: b_idx,
                                bubble_id: bubble.id,
                            };
                        }

                        if ui.button("Копировать").clicked() {
                            ui.ctx().copy_text(bubble.translated_ru.clone());
                        }

                        if ui.button("Применить").clicked() {
                            immediate_rerender = true;
                        }
                    });
                });
                ui.add_space(4.0);
            }
        });

    let mut rerender_err = None;
    if immediate_rerender {
        match rerender_page(&mut entry.page, &entry.ocr) {
            Ok(()) => {
                entry.revision = entry.revision.saturating_add(1);
            }
            Err(e) => {
                rerender_err = Some(format!(
                    "Ошибка перерисовки страницы {}: {e}",
                    page_index + 1
                ));
            }
        }
        state.dirty_pages.remove(&page_index);
    }

    (action, rerender_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::{
        BoundingBox, DetectedLanguage, ExtractedImage, OcrBubble, OcrPageResult, TranslatedBubble,
        TranslatedPage,
    };
    use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
    use std::io::Cursor;

    fn make_test_ui_page(page_index: usize, png: Vec<u8>, revision: u64) -> UiPage {
        UiPage {
            page: TranslatedPage {
                page_index,
                original_image: ExtractedImage {
                    index: page_index,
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
                    translated_ru: "Привет".to_string(),
                }],
                rendered_png: None,
                rendered_png_path: None,
            },
            ocr: OcrPageResult {
                page_index,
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
            revision,
        }
    }

    #[test]
    fn flush_dirty_rerenders_updates_rendered_png_and_revision() {
        let img = RgbaImage::from_pixel(64, 48, Rgba([255, 255, 255, 255]));
        let mut png = Vec::new();
        DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();

        let mut pages = vec![make_test_ui_page(0, png, 0)];

        let mut state = InspectorState::default();
        state
            .dirty_pages
            .insert(0, Instant::now() - Duration::from_secs(1));
        let ctx = egui::Context::default();
        let err = flush_dirty_rerenders(&ctx, &mut state, &mut pages);
        assert!(err.is_none());
        assert_eq!(pages[0].revision, 1);
        assert!(pages[0].page.rendered_png.is_some());
    }

    #[test]
    fn flush_dirty_rerenders_matches_page_index_when_slice_index_differs() {
        let img = RgbaImage::from_pixel(64, 48, Rgba([255, 255, 255, 255]));
        let mut png = Vec::new();
        DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();

        // Simulate pages[0] having page_index == 1 (slice_idx = 0 != page_index = 1)
        let mut pages = vec![make_test_ui_page(1, png, 1)];
        let mut state = InspectorState::default();
        state
            .dirty_pages
            .insert(1, Instant::now() - Duration::from_secs(1));

        let ctx = egui::Context::default();
        let err = flush_dirty_rerenders(&ctx, &mut state, &mut pages);
        assert!(err.is_none());
        assert_eq!(pages[0].revision, 2);
        assert!(pages[0].page.rendered_png.is_some());
        assert!(!state.dirty_pages.contains_key(&1));
    }

    fn find_text_center(shapes: &[egui::epaint::ClippedShape], needle: &str) -> Option<egui::Pos2> {
        fn search_shape(shape: &egui::epaint::Shape, needle: &str) -> Option<egui::Pos2> {
            match shape {
                egui::epaint::Shape::Text(t) if t.galley.text() == needle => {
                    Some(t.pos + t.galley.size() * 0.5)
                }
                egui::epaint::Shape::Vec(children) => {
                    children.iter().find_map(|c| search_shape(c, needle))
                }
                _ => None,
            }
        }
        shapes
            .iter()
            .find_map(|cs| search_shape(&cs.shape, needle))
    }

    #[test]
    fn show_immediate_rerender_propagates_error_and_clears_dirty_pages() {
        let mut page = make_test_ui_page(2, b"corrupt-image-bytes".to_vec(), 3);
        let mut state = InspectorState::default();
        state.dirty_pages.insert(2, Instant::now());

        let ctx = egui::Context::default();
        let base_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 800.0),
            )),
            ..Default::default()
        };

        // Frame 1: lay out widgets and locate the "Применить" button center
        let out1 = ctx.run(base_input.clone(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let (_action, err) = show(ui, &mut state, Some(&mut page));
                assert!(err.is_none());
            });
        });
        let apply_pos = find_text_center(&out1.shapes, "Применить")
            .expect("expected 'Применить' button in inspector output");

        // Frame 2: move pointer over "Применить", press and release primary button
        let mut click_input = base_input;
        click_input.events = vec![
            egui::Event::PointerMoved(apply_pos),
            egui::Event::PointerButton {
                pos: apply_pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::PointerButton {
                pos: apply_pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ];
        let mut found_err = None;
        let _ = ctx.run(click_input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let (_action, err) = show(ui, &mut state, Some(&mut page));
                found_err = err;
            });
        });

        assert!(
            found_err.is_some(),
            "expected immediate rerender error to be returned"
        );
        assert_eq!(page.revision, 3);
        assert!(!state.dirty_pages.contains_key(&2));
    }
}
