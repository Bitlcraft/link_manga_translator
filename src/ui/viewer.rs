use std::collections::HashMap;

use crate::core::config::ZoomAnchorMode;
use crate::core::types::{OcrPageResult, TranslatedPage};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ViewerAction {
    None,
    ZoomAnchorChanged(ZoomAnchorMode),
    FontScaleChanged(f32),
}

#[derive(Debug, Clone)]
pub struct UiPage {
    pub page: TranslatedPage,
    pub ocr: OcrPageResult,
    pub revision: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewMode {
    Overlay,
    SideBySide,
    OriginalCallouts,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureKind {
    Original,
    Translated,
}

struct CachedTexture {
    revision: u64,
    size: [usize; 2],
    handle: egui::TextureHandle,
}

pub struct ViewerState {
    pub mode: ViewMode,
    pub current_page: usize,
    pub zoom: f32,
    pub fit_mode: bool,
    pub pan_offset: egui::Vec2,
    pub zoom_anchor: ZoomAnchorMode,
    pub font_scale: f32,
    pub peek_original: bool,
    textures: HashMap<(usize, TextureKind), CachedTexture>,
}

impl Default for ViewerState {
    fn default() -> Self {
        Self {
            mode: ViewMode::Overlay,
            current_page: 0,
            zoom: 1.0,
            fit_mode: true,
            pan_offset: egui::Vec2::ZERO,
            zoom_anchor: ZoomAnchorMode::Cursor,
            font_scale: 1.0,
            peek_original: false,
            textures: HashMap::new(),
        }
    }
}

impl ViewerState {
    pub fn clear_textures(&mut self) {
        self.textures.clear();
        self.current_page = 0;
        self.pan_offset = egui::Vec2::ZERO;
        self.fit_mode = true;
    }

    pub fn prev_page(&mut self) {
        if self.current_page > 0 {
            self.current_page -= 1;
            self.pan_offset = egui::Vec2::ZERO;
        }
    }

    pub fn next_page(&mut self, total: usize) {
        if total > 0 && self.current_page + 1 < total {
            self.current_page += 1;
            self.pan_offset = egui::Vec2::ZERO;
        }
    }

    pub fn zoom_in(&mut self) {
        self.fit_mode = false;
        self.zoom = (self.zoom * 1.2).clamp(0.1, 8.0);
    }

    pub fn zoom_out(&mut self) {
        self.fit_mode = false;
        self.zoom = (self.zoom / 1.2).clamp(0.1, 8.0);
    }

    pub fn set_100_percent(&mut self) {
        self.fit_mode = false;
        self.zoom = 1.0;
        self.pan_offset = egui::Vec2::ZERO;
    }

    pub fn reset_fit(&mut self) {
        self.fit_mode = true;
        self.pan_offset = egui::Vec2::ZERO;
    }

    fn get_or_load_texture(
        &mut self,
        ctx: &egui::Context,
        page_index: usize,
        kind: TextureKind,
        revision: u64,
        bytes: &[u8],
    ) -> Option<(egui::TextureId, [usize; 2])> {
        let key = (page_index, kind);
        if let Some(cached) = self.textures.get(&key) {
            if cached.revision == revision {
                return Some((cached.handle.id(), cached.size));
            }
        }

        let dyn_img = image::load_from_memory(bytes).ok()?;
        let rgba = dyn_img.to_rgba8();
        let size = [rgba.width() as usize, rgba.height() as usize];
        let color_image = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
        let name = format!("lmt_page_{page_index}_{kind:?}_{revision}");
        let handle = ctx.load_texture(name, color_image, egui::TextureOptions::LINEAR);
        let tex_id = handle.id();
        self.textures.insert(
            key,
            CachedTexture {
                revision,
                size,
                handle,
            },
        );
        Some((tex_id, size))
    }
}

pub fn show(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    state: &mut ViewerState,
    pages: &[UiPage],
    selected_bubble_id: &mut Option<usize>,
) -> ViewerAction {
    let mut action = ViewerAction::None;

    if pages.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.label(
                "Введите ссылку на мангу/комикс (X/Twitter, Pixiv и др.) и нажмите «Перевести»\n\
                 или просто перетащите локальные изображения / папку с мангой прямо в это окно.",
            );
        });
        return action;
    }

    if state.current_page >= pages.len() {
        state.current_page = pages.len().saturating_sub(1);
    }

    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut state.mode, ViewMode::Overlay, "Перевод (Overlay)");
        ui.selectable_value(&mut state.mode, ViewMode::SideBySide, "Рядом (Side-by-Side)");
        ui.selectable_value(
            &mut state.mode,
            ViewMode::OriginalCallouts,
            "Оригинал + баблы",
        );

        ui.separator();

        if ui
            .add_enabled(state.current_page > 0, egui::Button::new("◀"))
            .clicked()
        {
            state.prev_page();
        }
        ui.label(format!(
            "Страница {} / {}",
            state.current_page + 1,
            pages.len()
        ));
        if ui
            .add_enabled(state.current_page + 1 < pages.len(), egui::Button::new("▶"))
            .clicked()
        {
            state.next_page(pages.len());
        }

        ui.separator();

        if ui
            .selectable_label(state.fit_mode, "По размеру")
            .clicked()
        {
            state.reset_fit();
        }
        if ui.button("100%").clicked() {
            state.set_100_percent();
        }
        if ui.button("−").clicked() {
            state.zoom_out();
        }
        if ui.button("+").clicked() {
            state.zoom_in();
        }
        ui.label(format!("{:.0}%", state.zoom * 100.0));

        ui.separator();

        let anchor_label = match state.zoom_anchor {
            ZoomAnchorMode::Cursor => "Зум: к курсору",
            ZoomAnchorMode::Center => "Зум: к центру",
        };
        if ui
            .button(anchor_label)
            .on_hover_text("Переключить режим приближения колёсиком мыши: к курсору или к центру")
            .clicked()
        {
            state.zoom_anchor = match state.zoom_anchor {
                ZoomAnchorMode::Cursor => ZoomAnchorMode::Center,
                ZoomAnchorMode::Center => ZoomAnchorMode::Cursor,
            };
            action = ViewerAction::ZoomAnchorChanged(state.zoom_anchor);
        }

        ui.separator();
        ui.label("Шрифт:");
        let scale_resp = ui.add(
            egui::Slider::new(&mut state.font_scale, 0.7..=2.2)
                .step_by(0.1)
                .fixed_decimals(1)
                .suffix("x"),
        );
        if scale_resp.changed() {
            action = ViewerAction::FontScaleChanged(state.font_scale);
        }
    });

    if pages.len() > 1 {
        egui::ScrollArea::horizontal()
            .id_salt("viewer_page_strip")
            .max_height(28.0)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (idx, p) in pages.iter().enumerate() {
                        let label = format!("Стр. {} ({})", idx + 1, p.page.bubbles.len());
                        if ui
                            .selectable_label(state.current_page == idx, label)
                            .clicked()
                        {
                            state.current_page = idx;
                            state.pan_offset = egui::Vec2::ZERO;
                        }
                    }
                });
            });
    }

    ui.separator();

    let current = &pages[state.current_page];
    let page_index = current.page.page_index;
    let revision = current.revision;
    let orig_bytes = &current.page.original_image.bytes;
    let trans_bytes = current
        .page
        .rendered_png
        .as_deref()
        .unwrap_or(orig_bytes);

    let orig_tex = if matches!(
        state.mode,
        ViewMode::SideBySide | ViewMode::OriginalCallouts
    ) || state.peek_original
        || current.page.rendered_png.is_none()
    {
        state.get_or_load_texture(ctx, page_index, TextureKind::Original, 0, orig_bytes)
    } else {
        None
    };

    let trans_tex = if matches!(state.mode, ViewMode::Overlay | ViewMode::SideBySide) {
        state.get_or_load_texture(
            ctx,
            page_index,
            TextureKind::Translated,
            revision,
            trans_bytes,
        )
    } else {
        None
    };

    let available = ui.available_size();
    let (rect, response) = ui.allocate_exact_size(
        egui::vec2(available.x.max(100.0), available.y.max(100.0)),
        egui::Sense::click_and_drag(),
    );

    if response.dragged() {
        state.pan_offset += response.drag_delta();
    }
    if response.double_clicked() {
        state.reset_fit();
    }
    if response.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            let old_zoom = state.zoom.max(0.01);
            let factor = (1.0 + scroll_y * 0.0015).clamp(0.7, 1.4);
            let new_zoom = (old_zoom * factor).clamp(0.1, 8.0);
            let ratio = new_zoom / old_zoom;
            state.fit_mode = false;
            if state.zoom_anchor == ZoomAnchorMode::Cursor {
                if let Some(pointer_pos) = ui.input(|i| i.pointer.hover_pos()) {
                    let anchor_center = match state.mode {
                        ViewMode::SideBySide => {
                            let gap = 6.0;
                            let half_w = ((rect.width() - gap) * 0.5).max(40.0);
                            let left_rect =
                                egui::Rect::from_min_size(rect.min, egui::vec2(half_w, rect.height()));
                            let right_rect = egui::Rect::from_min_size(
                                egui::pos2(rect.min.x + half_w + gap, rect.min.y),
                                egui::vec2(half_w, rect.height()),
                            );
                            if pointer_pos.x <= left_rect.max.x {
                                left_rect.center()
                            } else {
                                right_rect.center()
                            }
                        }
                        ViewMode::Overlay | ViewMode::OriginalCallouts => rect.center(),
                    };
                    let p = pointer_pos - anchor_center;
                    state.pan_offset = state.pan_offset * ratio + p * (1.0 - ratio);
                }
            }
            state.zoom = new_zoom;
        }
    }

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, egui::Color32::from_gray(24));

    let draw_scaled_image = |viewport: egui::Rect,
                             tex: Option<(egui::TextureId, [usize; 2])>,
                             scale: f32,
                             pan: egui::Vec2|
     -> Option<egui::Rect> {
        let (tex_id, [w, h]) = tex?;
        let draw_size = egui::vec2(w as f32 * scale, h as f32 * scale);
        let center = viewport.center() + pan;
        let img_rect = egui::Rect::from_center_size(center, draw_size);
        painter.image(
            tex_id,
            img_rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );
        Some(img_rect)
    };

    match state.mode {
        ViewMode::Overlay => {
            let tex = if state.peek_original {
                orig_tex.or(trans_tex)
            } else {
                trans_tex.or(orig_tex)
            };
            if let Some((_, [w, h])) = tex {
                if state.fit_mode && w > 0 && h > 0 {
                    let sx = (rect.width() - 16.0) / w as f32;
                    let sy = (rect.height() - 16.0) / h as f32;
                    state.zoom = sx.min(sy).clamp(0.1, 4.0);
                }
                let _ = draw_scaled_image(rect, tex, state.zoom, state.pan_offset);
                if state.peek_original {
                    let badge_rect = egui::Rect::from_min_size(
                        rect.left_top() + egui::vec2(10.0, 10.0),
                        egui::vec2(130.0, 24.0),
                    );
                    painter.rect_filled(badge_rect, 4.0, egui::Color32::from_black_alpha(190));
                    painter.text(
                        badge_rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Оригинал (Space)",
                        egui::FontId::proportional(13.0),
                        egui::Color32::from_rgb(255, 220, 90),
                    );
                }
            }
        }
        ViewMode::SideBySide => {
            let gap = 6.0;
            let half_w = ((rect.width() - gap) * 0.5).max(40.0);
            let left_rect = egui::Rect::from_min_size(rect.min, egui::vec2(half_w, rect.height()));
            let right_rect = egui::Rect::from_min_size(
                egui::pos2(rect.min.x + half_w + gap, rect.min.y),
                egui::vec2(half_w, rect.height()),
            );

            if let Some((_, [w, h])) = orig_tex.or(trans_tex) {
                if state.fit_mode && w > 0 && h > 0 {
                    let sx = (half_w - 12.0) / w as f32;
                    let sy = (rect.height() - 12.0) / h as f32;
                    state.zoom = sx.min(sy).clamp(0.1, 4.0);
                }
            }

            let left_painter = ui.painter_at(left_rect);
            if let Some((tex_id, [w, h])) = orig_tex {
                let draw_size = egui::vec2(w as f32 * state.zoom, h as f32 * state.zoom);
                let img_rect =
                    egui::Rect::from_center_size(left_rect.center() + state.pan_offset, draw_size);
                left_painter.image(
                    tex_id,
                    img_rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
            }
            left_painter.text(
                left_rect.left_top() + egui::vec2(8.0, 8.0),
                egui::Align2::LEFT_TOP,
                "Оригинал",
                egui::FontId::proportional(13.0),
                egui::Color32::WHITE,
            );

            let right_painter = ui.painter_at(right_rect);
            if let Some((tex_id, [w, h])) = trans_tex.or(orig_tex) {
                let draw_size = egui::vec2(w as f32 * state.zoom, h as f32 * state.zoom);
                let img_rect = egui::Rect::from_center_size(
                    right_rect.center() + state.pan_offset,
                    draw_size,
                );
                right_painter.image(
                    tex_id,
                    img_rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
            }
            right_painter.text(
                right_rect.left_top() + egui::vec2(8.0, 8.0),
                egui::Align2::LEFT_TOP,
                "Перевод",
                egui::FontId::proportional(13.0),
                egui::Color32::WHITE,
            );
        }
        ViewMode::OriginalCallouts => {
            if let Some((_, [w, h])) = orig_tex {
                if state.fit_mode && w > 0 && h > 0 {
                    let sx = (rect.width() - 16.0) / w as f32;
                    let sy = (rect.height() - 16.0) / h as f32;
                    state.zoom = sx.min(sy).clamp(0.1, 4.0);
                }
                if let Some(img_rect) =
                    draw_scaled_image(rect, orig_tex, state.zoom, state.pan_offset)
                {
                    let click_pos = if response.clicked() {
                        response.interact_pointer_pos()
                    } else {
                        None
                    };
                    for (idx, bubble) in current.page.bubbles.iter().enumerate() {
                        let b_rect = egui::Rect::from_min_size(
                            img_rect.min
                                + egui::vec2(
                                    bubble.bbox.x * state.zoom,
                                    bubble.bbox.y * state.zoom,
                                ),
                            egui::vec2(
                                bubble.bbox.width * state.zoom,
                                bubble.bbox.height * state.zoom,
                            ),
                        );
                        if let Some(pos) = click_pos {
                            if b_rect.contains(pos) {
                                *selected_bubble_id = Some(bubble.id);
                            }
                        }
                        let is_sel = *selected_bubble_id == Some(bubble.id);
                        let color = if is_sel {
                            egui::Color32::from_rgb(70, 190, 255)
                        } else {
                            egui::Color32::from_rgb(255, 210, 60)
                        };
                        painter.rect_stroke(
                            b_rect,
                            2.0,
                            egui::Stroke::new(if is_sel { 2.5_f32 } else { 1.5_f32 }, color),
                            egui::StrokeKind::Outside,
                        );
                        let badge_pos = b_rect.left_top() + egui::vec2(10.0, 10.0);
                        painter.circle_filled(badge_pos, 9.0, color);
                        painter.text(
                            badge_pos,
                            egui::Align2::CENTER_CENTER,
                            format!("{}", idx + 1),
                            egui::FontId::proportional(11.0),
                            egui::Color32::BLACK,
                        );
                    }
                }
            }
        }
    }

    action
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewer_state_navigation_and_zoom_bounds() {
        let mut state = ViewerState::default();
        assert!(state.fit_mode);
        state.next_page(3);
        assert_eq!(state.current_page, 1);
        state.next_page(3);
        assert_eq!(state.current_page, 2);
        state.next_page(3);
        assert_eq!(state.current_page, 2);
        state.prev_page();
        assert_eq!(state.current_page, 1);

        for _ in 0..30 {
            state.zoom_in();
        }
        assert!(state.zoom <= 8.0);
        assert!(!state.fit_mode);
        for _ in 0..50 {
            state.zoom_out();
        }
        assert!(state.zoom >= 0.1);

        state.reset_fit();
        assert!(state.fit_mode);
    }
}
