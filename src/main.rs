use std::path::PathBuf;
use std::process::ExitCode;

use link_manga_translator::core::{AppConfig, AuthConfig, DetectedLanguage, XEndpointConfig};
use link_manga_translator::extract::auth::load_netscape_cookies_file;
use link_manga_translator::pipeline::{
    CancellationToken, PipelineEvent, PipelineEventSink, run_local_images_from_config,
    run_url_from_config, write_headless_outputs,
};
use link_manga_translator::runtime::RuntimeManager;
use link_manga_translator::ui;

fn print_help() {
    println!(
        "\
link_manga_translator - Local offline manga/comic downloader & Russian translator

USAGE:
    link_manga_translator [OPTIONS]

OPTIONS:
    -h, --help                 Print this help information
    --config <PATH>            Load AppConfig from a custom config.json path
    --check-models             Inspect local ONNX Runtime, llama-server, and open-weight model status (no download)
    --setup-models             Download and verify required local open-weight models and runtimes
    --headless                 Run headless pipeline on a URL (requires --url or positional <URL>, and --out-dir)
    --headless-images <PATHS>  Run strictly offline OCR + translation + render on local image paths/dirs (requires --out-dir)
    --url <URL>                Target comic/manga/X URL for --headless
    --cookies-file <PATH>      Optional Netscape cookies.txt file path
    --cookie-header <STR>      Optional raw Cookie header string
    --raw-cookie <STR>         Alias for --cookie-header
    --x-auth-token <STR>       Optional X/Twitter auth_token cookie value
    --x-ct0 <STR>              Optional X/Twitter ct0 CSRF token value
    --auth-header <STR>        Optional HTTP Authorization header value
    --user-agent <STR>         Optional custom User-Agent header
    --referer <STR>            Optional Referer header override
    --lang <LANG>              Source language hint: auto|ja|en|ko|zh (default: auto)
    --target-lang <LANG>       Target language (must be 'ru' / 'russian', default: ru)
    --out-dir <DIR>            Output directory for rendered PNGs and result.json"
    );
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct CliAuthArgs {
    cookies_file: Option<PathBuf>,
    cookie_header: Option<String>,
    x_auth_token: Option<String>,
    x_ct0: Option<String>,
    auth_header: Option<String>,
    user_agent: Option<String>,
    referer: Option<String>,
}

impl CliAuthArgs {
    fn into_auth_config(self) -> Result<AuthConfig, String> {
        let netscape_cookies_txt = match self.cookies_file {
            Some(path) => {
                let text = load_netscape_cookies_file(&path).map_err(|e| e.to_string())?;
                Some(text)
            }
            None => None,
        };
        Ok(AuthConfig {
            raw_cookie_header: self.cookie_header.filter(|s| !s.trim().is_empty()),
            netscape_cookies_txt,
            x_auth_token: self.x_auth_token.filter(|s| !s.trim().is_empty()),
            x_ct0: self.x_ct0.filter(|s| !s.trim().is_empty()),
            authorization_header: self.auth_header.filter(|s| !s.trim().is_empty()),
            user_agent: self.user_agent.filter(|s| !s.trim().is_empty()),
            referer_override: self.referer.filter(|s| !s.trim().is_empty()),
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CliCommand {
    Help,
    Gui {
        config_path: Option<PathBuf>,
    },
    CheckModels {
        config_path: Option<PathBuf>,
    },
    SetupModels {
        config_path: Option<PathBuf>,
    },
    HeadlessUrl {
        config_path: Option<PathBuf>,
        url: String,
        auth: CliAuthArgs,
        lang: DetectedLanguage,
        out_dir: PathBuf,
    },
    HeadlessImages {
        config_path: Option<PathBuf>,
        images: Vec<PathBuf>,
        lang: DetectedLanguage,
        out_dir: PathBuf,
    },
}

fn parse_target_lang(raw: &str) -> Result<(), String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ru" | "rus" | "russian" => Ok(()),
        other if other.is_empty() => Err("--target-lang cannot be empty".to_string()),
        other => Err(format!(
            "Unsupported --target-lang '{other}': only Russian ('ru') is supported"
        )),
    }
}

fn parse_cli_args(args: &[String]) -> Result<CliCommand, String> {
    let mut help = false;
    let mut check_models = false;
    let mut setup_models = false;
    let mut headless = false;
    let mut headless_images = false;
    let mut config_path: Option<PathBuf> = None;
    let mut url: Option<String> = None;
    let mut auth = CliAuthArgs::default();
    let mut lang = DetectedLanguage::Auto;
    let mut out_dir: Option<PathBuf> = None;
    let mut images: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                help = true;
                i += 1;
            }
            "--config" => {
                i += 1;
                let v = args.get(i).ok_or("--config requires a path")?;
                config_path = Some(PathBuf::from(v));
                i += 1;
            }
            "--check-models" => {
                check_models = true;
                i += 1;
            }
            "--setup-models" => {
                setup_models = true;
                i += 1;
            }
            "--headless" => {
                headless = true;
                i += 1;
                if let Some(next) = args.get(i) {
                    if !next.starts_with("--") && next != "-h" {
                        if url.is_some() {
                            return Err("Duplicate URL provided for --headless".to_string());
                        }
                        url = Some(next.clone());
                        i += 1;
                    }
                }
            }
            "--headless-images" => {
                headless_images = true;
                i += 1;
                while i < args.len() && !args[i].starts_with("--") && args[i] != "-h" {
                    images.push(PathBuf::from(&args[i]));
                    i += 1;
                }
            }
            "--url" => {
                i += 1;
                let v = args.get(i).ok_or("--url requires a value")?;
                if url.is_some() {
                    return Err("Duplicate --url provided".to_string());
                }
                url = Some(v.clone());
                i += 1;
            }
            "--cookies-file" => {
                i += 1;
                let v = args.get(i).ok_or("--cookies-file requires a value")?;
                auth.cookies_file = Some(PathBuf::from(v));
                i += 1;
            }
            "--cookie-header" | "--raw-cookie" => {
                i += 1;
                let v = args.get(i).ok_or("--cookie-header requires a value")?;
                auth.cookie_header = Some(v.clone());
                i += 1;
            }
            "--x-auth-token" => {
                i += 1;
                let v = args.get(i).ok_or("--x-auth-token requires a value")?;
                auth.x_auth_token = Some(v.clone());
                i += 1;
            }
            "--x-ct0" => {
                i += 1;
                let v = args.get(i).ok_or("--x-ct0 requires a value")?;
                auth.x_ct0 = Some(v.clone());
                i += 1;
            }
            "--auth-header" => {
                i += 1;
                let v = args.get(i).ok_or("--auth-header requires a value")?;
                auth.auth_header = Some(v.clone());
                i += 1;
            }
            "--user-agent" => {
                i += 1;
                let v = args.get(i).ok_or("--user-agent requires a value")?;
                auth.user_agent = Some(v.clone());
                i += 1;
            }
            "--referer" => {
                i += 1;
                let v = args.get(i).ok_or("--referer requires a value")?;
                auth.referer = Some(v.clone());
                i += 1;
            }
            "--lang" => {
                i += 1;
                let v = args.get(i).ok_or("--lang requires a value")?;
                lang = DetectedLanguage::from_cli_str(v)?;
                i += 1;
            }
            "--target-lang" => {
                i += 1;
                let v = args.get(i).ok_or("--target-lang requires a value")?;
                parse_target_lang(v)?;
                i += 1;
            }
            "--out-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--out-dir requires a value")?;
                out_dir = Some(PathBuf::from(v));
                i += 1;
            }
            other => {
                return Err(format!("Unknown argument '{other}' (try --help)"));
            }
        }
    }

    if help {
        return Ok(CliCommand::Help);
    }

    let mode_count = [check_models, setup_models, headless, headless_images]
        .into_iter()
        .filter(|b| *b)
        .count();
    if mode_count > 1 {
        return Err(
            "Cannot combine --check-models, --setup-models, --headless, and --headless-images"
                .to_string(),
        );
    }

    if check_models {
        return Ok(CliCommand::CheckModels { config_path });
    }
    if setup_models {
        return Ok(CliCommand::SetupModels { config_path });
    }

    if headless {
        let out_dir = out_dir.ok_or("--out-dir is required in headless mode")?;
        let url = url.ok_or("--url is required with --headless")?;
        return Ok(CliCommand::HeadlessUrl {
            config_path,
            url,
            auth,
            lang,
            out_dir,
        });
    }

    if headless_images {
        let out_dir = out_dir.ok_or("--out-dir is required in headless mode")?;
        if images.is_empty() {
            return Err("--headless-images requires at least one image path".to_string());
        }
        return Ok(CliCommand::HeadlessImages {
            config_path,
            images,
            lang,
            out_dir,
        });
    }

    Ok(CliCommand::Gui { config_path })
}

fn load_config(config_path: Option<PathBuf>) -> Result<AppConfig, String> {
    match config_path {
        Some(path) => {
            let mut cfg = AppConfig::load_from_file(&path).map_err(|e| e.to_string())?;
            cfg.x_endpoints = XEndpointConfig::from_env();
            Ok(cfg)
        }
        None => AppConfig::load_or_default().map_err(|e| e.to_string()),
    }
}

fn make_stderr_sink() -> PipelineEventSink {
    PipelineEventSink::from_fn(|ev| match ev {
        PipelineEvent::StageStarted(stage) => eprintln!("[pipeline] {stage}"),
        PipelineEvent::PageProgress {
            current,
            total,
            message,
        } => eprintln!("[pipeline] ({current}/{total}) {message}"),
        PipelineEvent::Warning(w) => eprintln!("[pipeline][warn] {w}"),
        PipelineEvent::Cancelled => eprintln!("[pipeline] Cancelled"),
        PipelineEvent::Failed(err) => eprintln!("[pipeline][error] {err}"),
        PipelineEvent::PageReady(_) | PipelineEvent::Completed(_) => {}
    })
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = match parse_cli_args(&args) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("Invalid arguments: {msg}");
            return ExitCode::FAILURE;
        }
    };

    match cmd {
        CliCommand::Help => {
            print_help();
            ExitCode::SUCCESS
        }
        CliCommand::CheckModels { config_path } => {
            let config = match load_config(config_path.clone()) {
                Ok(c) => c,
                Err(_) if config_path.is_none() => {
                    AppConfig::from_base_dir(std::env::temp_dir().join("lmt_missing_models_check"))
                }
                Err(e) => {
                    eprintln!("Configuration error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let rm = RuntimeManager::new(config);
            println!("{}", rm.format_check_report());
            ExitCode::SUCCESS
        }
        CliCommand::SetupModels { config_path } => {
            let config = match load_config(config_path) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("Configuration error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let rm = RuntimeManager::new(config);
            let rt = match tokio::runtime::Runtime::new() {
                Ok(rt) => rt,
                Err(e) => {
                    eprintln!("Failed to initialize tokio runtime: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let res = rt.block_on(rm.ensure_all_ready(|id, done, total| {
                if let Some(t) = total {
                    eprintln!("[setup-models] {id}: {done}/{t} bytes");
                } else {
                    eprintln!("[setup-models] {id}: {done} bytes");
                }
            }));
            match res {
                Ok(inv) => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&inv).unwrap_or_else(|_| "{}".to_string())
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Model setup failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        CliCommand::Gui { config_path } => {
            let config = match load_config(config_path) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("Configuration error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            match ui::launch_gui(config) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("GUI error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        CliCommand::HeadlessUrl {
            config_path,
            url,
            auth,
            lang,
            out_dir,
        } => {
            let config = match load_config(config_path) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("Configuration error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            // Build AuthConfig strictly from CLI flags (never inherit GUI-saved config.auth).
            let auth_cfg = match auth.into_auth_config() {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("Authentication argument error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let rt = match tokio::runtime::Runtime::new() {
                Ok(rt) => rt,
                Err(e) => {
                    eprintln!("Failed to initialize tokio runtime: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let cancel = CancellationToken::new();
            let sink = make_stderr_sink();
            let res = rt.block_on(run_url_from_config(
                &config, &url, &auth_cfg, lang, &cancel, &sink,
            ));
            match res {
                Ok(mut run_res) => match write_headless_outputs(&mut run_res, &out_dir) {
                    Ok(()) => {
                        println!(
                            "Processed {} page(s) from {} -> {}",
                            run_res.pages.len(),
                            run_res.provider,
                            out_dir.join("result.json").display()
                        );
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("Failed to write headless outputs: {e}");
                        ExitCode::FAILURE
                    }
                },
                Err(e) => {
                    eprintln!("Headless URL pipeline failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        CliCommand::HeadlessImages {
            config_path,
            images,
            lang,
            out_dir,
        } => {
            let config = match load_config(config_path) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("Configuration error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let rt = match tokio::runtime::Runtime::new() {
                Ok(rt) => rt,
                Err(e) => {
                    eprintln!("Failed to initialize tokio runtime: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let cancel = CancellationToken::new();
            let sink = make_stderr_sink();
            let res = rt.block_on(run_local_images_from_config(
                &config, &images, lang, &cancel, &sink,
            ));
            match res {
                Ok(mut run_res) => match write_headless_outputs(&mut run_res, &out_dir) {
                    Ok(()) => {
                        println!(
                            "Processed {} local image(s) -> {}",
                            run_res.pages.len(),
                            out_dir.join("result.json").display()
                        );
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("Failed to write headless outputs: {e}");
                        ExitCode::FAILURE
                    }
                },
                Err(e) => {
                    eprintln!("Headless images pipeline failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_args(slice: &[&str]) -> Vec<String> {
        slice.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn parse_cli_args_validates_all_modes_and_rejects_bad_flags() {
        assert_eq!(parse_cli_args(&[]).unwrap(), CliCommand::Gui { config_path: None });
        assert_eq!(
            parse_cli_args(&vec_args(&["--help"])).unwrap(),
            CliCommand::Help
        );
        assert_eq!(
            parse_cli_args(&vec_args(&["--config", "cfg.json", "--check-models"])).unwrap(),
            CliCommand::CheckModels {
                config_path: Some(PathBuf::from("cfg.json"))
            }
        );

        let url_cmd = parse_cli_args(&vec_args(&[
            "--headless",
            "--url",
            "https://x.com/test/status/1",
            "--lang",
            "ja",
            "--target-lang",
            "ru",
            "--cookie-header",
            "a=1",
            "--out-dir",
            "out",
        ]))
        .unwrap();
        assert!(matches!(
            url_cmd,
            CliCommand::HeadlessUrl {
                lang: DetectedLanguage::Japanese,
                ..
            }
        ));

        // Positional URL after --headless is also accepted
        let pos_cmd = parse_cli_args(&vec_args(&[
            "--headless",
            "https://x.com/test/status/2",
            "--out-dir",
            "out",
        ]))
        .unwrap();
        assert!(matches!(pos_cmd, CliCommand::HeadlessUrl { .. }));

        let imgs_cmd = parse_cli_args(&vec_args(&[
            "--headless-images",
            "a.png",
            "b.png",
            "--lang",
            "auto",
            "--out-dir",
            "out",
        ]))
        .unwrap();
        match imgs_cmd {
            CliCommand::HeadlessImages { images, lang, .. } => {
                assert_eq!(images.len(), 2);
                assert_eq!(lang, DetectedLanguage::Auto);
            }
            other => panic!("expected HeadlessImages, got {other:?}"),
        }

        // Unknown flags and missing required flags fail even alongside --check-models
        assert!(parse_cli_args(&vec_args(&["--check-models", "--bogus"])).is_err());
        assert!(parse_cli_args(&vec_args(&["--headless", "--url", "https://x.com/1"])).is_err());
        assert!(parse_cli_args(&vec_args(&["--headless", "--out-dir", "out"])).is_err());
        assert!(
            parse_cli_args(&vec_args(&[
                "--headless",
                "--url",
                "https://x.com/1",
                "--target-lang",
                "en",
                "--out-dir",
                "out"
            ]))
            .is_err()
        );
    }
}
