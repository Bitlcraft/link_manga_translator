pub mod app;
pub mod auth_panel;
pub mod inspector;
pub mod models_panel;
pub mod viewer;

use std::sync::Arc;

use crate::core::{config::AppConfig, error::AppError};

pub const NOTO_SANS_REGULAR_TTF: &[u8] = include_bytes!("../../assets/fonts/NotoSans-Regular.ttf");

pub fn build_egui_fonts() -> egui::FontDefinitions {
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "noto_sans_regular".to_owned(),
        Arc::new(egui::FontData::from_static(NOTO_SANS_REGULAR_TTF)),
    );
    fonts
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default()
        .insert(0, "noto_sans_regular".to_owned());
    fonts
        .families
        .entry(egui::FontFamily::Monospace)
        .or_default()
        .push("noto_sans_regular".to_owned());

    // Best-effort append of Windows CJK fonts after NotoSans so source text in Inspector renders cleanly.
    let cjk_candidates = [
        ("win_yugoth", r"C:\Windows\Fonts\YuGothR.ttc"),
        ("win_malgun", r"C:\Windows\Fonts\malgun.ttf"),
        ("win_msyh", r"C:\Windows\Fonts\msyh.ttc"),
    ];
    for (name, path) in cjk_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert(name.to_owned(), Arc::new(egui::FontData::from_owned(bytes)));
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .push(name.to_owned());
        }
    }

    fonts
}

pub fn launch_gui(config: AppConfig) -> Result<(), AppError> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Link Manga Translator")
            .with_inner_size([1320.0, 840.0])
            .with_min_inner_size([1160.0, 740.0])
            .with_visible(true),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };

    eframe::run_native(
        "Link Manga Translator",
        options,
        Box::new(move |cc| {
            cc.egui_ctx.set_fonts(build_egui_fonts());
            egui_extras::install_image_loaders(&cc.egui_ctx);
            Ok(Box::new(app::MangaTranslatorApp::new(
                cc.egui_ctx.clone(),
                config,
            )))
        }),
    )
    .map_err(|e| AppError::Config(format!("Failed to launch GUI: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_egui_fonts_registers_embedded_noto_sans() {
        let fonts = build_egui_fonts();
        assert!(fonts.font_data.contains_key("noto_sans_regular"));
        assert_eq!(
            fonts.families[&egui::FontFamily::Proportional]
                .first()
                .map(String::as_str),
            Some("noto_sans_regular")
        );
    }
}
