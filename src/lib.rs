pub mod core;
pub mod extract;
pub mod ocr;
pub mod pipeline;
pub mod render;
pub mod runtime;
pub mod translate;
pub mod ui;

pub const NOTO_SANS_REGULAR_TTF: &[u8] = include_bytes!("../assets/fonts/NotoSans-Regular.ttf");
