use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::core::{config::AppConfig, types::AuthConfig};
use crate::extract::auth::{load_netscape_cookies_file, parse_netscape_cookies_txt};

#[derive(Debug, Clone, Default)]
pub struct AuthPanelState {
    pub raw_cookie_header: String,
    pub netscape_cookies_txt: String,
    pub x_auth_token: String,
    pub x_ct0: String,
    pub authorization_header: String,
    pub user_agent: String,
    pub referer_override: String,
    pub cookies_file_path: String,
    pub feedback: Option<String>,
}

impl AuthPanelState {
    pub fn from_auth_config(auth: &AuthConfig) -> Self {
        Self {
            raw_cookie_header: auth.raw_cookie_header.clone().unwrap_or_default(),
            netscape_cookies_txt: auth.netscape_cookies_txt.clone().unwrap_or_default(),
            x_auth_token: auth.x_auth_token.clone().unwrap_or_default(),
            x_ct0: auth.x_ct0.clone().unwrap_or_default(),
            authorization_header: auth.authorization_header.clone().unwrap_or_default(),
            user_agent: auth.user_agent.clone().unwrap_or_default(),
            referer_override: auth.referer_override.clone().unwrap_or_default(),
            cookies_file_path: String::new(),
            feedback: None,
        }
    }

    pub fn to_auth_config(&self) -> AuthConfig {
        fn opt(s: &str) -> Option<String> {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        AuthConfig {
            raw_cookie_header: opt(&self.raw_cookie_header),
            netscape_cookies_txt: opt(&self.netscape_cookies_txt),
            x_auth_token: opt(&self.x_auth_token),
            x_ct0: opt(&self.x_ct0),
            authorization_header: opt(&self.authorization_header),
            user_agent: opt(&self.user_agent),
            referer_override: opt(&self.referer_override),
        }
    }

    pub fn clear(&mut self) {
        self.raw_cookie_header.clear();
        self.netscape_cookies_txt.clear();
        self.x_auth_token.clear();
        self.x_ct0.clear();
        self.authorization_header.clear();
        self.user_agent.clear();
        self.referer_override.clear();
        self.cookies_file_path.clear();
        self.feedback = Some("Поля авторизации очищены.".to_string());
    }

    pub fn load_cookies_from_path(&mut self, path: &Path) {
        match load_netscape_cookies_file(path) {
            Ok(raw) => {
                let now_unix = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0);
                let (cookies, warnings) = parse_netscape_cookies_txt(&raw, now_unix);
                self.netscape_cookies_txt = raw;
                if warnings.is_empty() {
                    self.feedback = Some(format!(
                        "Загружено cookies: {} из {}",
                        cookies.len(),
                        path.display()
                    ));
                } else {
                    self.feedback = Some(format!(
                        "Загружено cookies: {} (предупреждений: {}: {})",
                        cookies.len(),
                        warnings.len(),
                        warnings[0]
                    ));
                }
            }
            Err(err) => {
                self.feedback = Some(format!("Ошибка чтения файла cookies: {err}"));
            }
        }
    }
}

pub fn show(ui: &mut egui::Ui, state: &mut AuthPanelState, config: &mut AppConfig) {
    ui.heading("Cookies и авторизация (необязательно)");
    ui.label("По умолчанию запросы выполняются анонимно. Заполните нужные поля для закрытых постов X/Twitter или сайтов с авторизацией.");
    ui.add_space(4.0);

    egui::Grid::new("auth_fields_grid")
        .num_columns(2)
        .spacing([8.0, 6.0])
        .show(ui, |ui| {
            ui.label("Cookie header:");
            ui.add(
                egui::TextEdit::singleline(&mut state.raw_cookie_header)
                    .desired_width(f32::INFINITY)
                    .hint_text("auth_token=...; ct0=..."),
            );
            ui.end_row();

            ui.label("X auth_token:");
            ui.add(
                egui::TextEdit::singleline(&mut state.x_auth_token)
                    .desired_width(f32::INFINITY)
                    .password(true),
            );
            ui.end_row();

            ui.label("X ct0 (CSRF):");
            ui.add(
                egui::TextEdit::singleline(&mut state.x_ct0)
                    .desired_width(f32::INFINITY),
            );
            ui.end_row();

            ui.label("Authorization header:");
            ui.add(
                egui::TextEdit::singleline(&mut state.authorization_header)
                    .desired_width(f32::INFINITY)
                    .password(true),
            );
            ui.end_row();

            ui.label("User-Agent:");
            ui.add(
                egui::TextEdit::singleline(&mut state.user_agent)
                    .desired_width(f32::INFINITY)
                    .hint_text("По умолчанию Chrome Desktop UA"),
            );
            ui.end_row();

            ui.label("Referer override:");
            ui.add(
                egui::TextEdit::singleline(&mut state.referer_override)
                    .desired_width(f32::INFINITY),
            );
            ui.end_row();

            ui.label("Путь к cookies.txt:");
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut state.cookies_file_path)
                        .desired_width(360.0)
                        .hint_text("C:\\path\\to\\cookies.txt"),
                );
                if ui.button("Загрузить cookies.txt").clicked() {
                    let path_str = state.cookies_file_path.trim().to_string();
                    if path_str.is_empty() {
                        state.feedback = Some("Укажите путь к файлу cookies.txt.".to_string());
                    } else {
                        state.load_cookies_from_path(Path::new(&path_str));
                    }
                }
            });
            ui.end_row();
        });

    ui.add_space(4.0);
    ui.label("Содержимое Netscape cookies.txt:");
    egui::ScrollArea::vertical()
        .id_salt("netscape_cookies_scroll")
        .max_height(88.0)
        .show(ui, |ui| {
            ui.add(
                egui::TextEdit::multiline(&mut state.netscape_cookies_txt)
                    .desired_width(f32::INFINITY)
                    .desired_rows(3)
                    .hint_text("# Netscape HTTP Cookie File"),
            );
        });

    ui.add_space(6.0);
    ui.horizontal(|ui| {
        if ui.button("Сохранить").clicked() {
            config.auth = state.to_auth_config();
            match config.save() {
                Ok(()) => {
                    state.feedback = Some(format!(
                        "Настройки авторизации сохранены в {}",
                        config.config_path.display()
                    ));
                }
                Err(e) => {
                    state.feedback = Some(format!("Ошибка сохранения config.json: {e}"));
                }
            }
        }
        if ui.button("Очистить").clicked() {
            state.clear();
            config.auth = AuthConfig::default();
        }
        if ui.button("Перезагрузить").clicked() {
            let reloaded = if config.config_path.is_file() {
                AppConfig::load_from_file(&config.config_path)
            } else {
                AppConfig::load_or_default()
            };
            match reloaded {
                Ok(cfg) => {
                    config.auth = cfg.auth.clone();
                    *state = AuthPanelState::from_auth_config(&cfg.auth);
                    state.feedback = Some("Настройки авторизации перезагружены.".to_string());
                }
                Err(e) => {
                    state.feedback = Some(format!("Ошибка перезагрузки config.json: {e}"));
                }
            }
        }
    });

    if let Some(ref msg) = state.feedback {
        ui.add_space(4.0);
        ui.label(msg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auth_panel_state_roundtrips_all_seven_fields() {
        let auth = AuthConfig {
            raw_cookie_header: Some("a=1; b=2".to_string()),
            netscape_cookies_txt: Some(".x.com\tTRUE\t/\tTRUE\t0\tauth_token\txxx".to_string()),
            x_auth_token: Some("tok".to_string()),
            x_ct0: Some("csrf".to_string()),
            authorization_header: Some("Bearer abc".to_string()),
            user_agent: Some("CustomUA/1.0".to_string()),
            referer_override: Some("https://example.invalid/".to_string()),
        };

        let mut state = AuthPanelState::from_auth_config(&auth);
        assert_eq!(state.to_auth_config(), auth);

        state.x_ct0 = "   ".to_string();
        assert_eq!(state.to_auth_config().x_ct0, None);

        state.clear();
        assert_eq!(state.to_auth_config(), AuthConfig::default());
    }
}
