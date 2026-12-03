use std::path::PathBuf;

use serde::Deserialize;
use tokio::io::AsyncWriteExt;

use crate::core::error::{AppError, RuntimeError};

#[derive(Debug, Clone)]
pub struct HfModelHit {
    pub repo_id: String,
    pub downloads: u64,
    pub likes: u64,
}

#[derive(Debug, Clone)]
pub struct HfGgufFile {
    pub repo_id: String,
    pub filename: String,
    pub size_bytes: Option<u64>,
    pub download_url: String,
}

#[derive(Debug, Deserialize)]
struct HfApiModelItem {
    id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
}

#[derive(Debug, Deserialize)]
struct HfApiTreeItem {
    #[serde(rename = "type")]
    kind: Option<String>,
    path: String,
    size: Option<u64>,
}

fn build_hf_client() -> Result<reqwest::Client, AppError> {
    reqwest::Client::builder()
        .user_agent("link-manga-translator/0.1")
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| RuntimeError::DownloadFailed {
            url: "https://huggingface.co".to_string(),
            reason: format!("HTTP client error: {e}"),
        }.into())
}

pub async fn search_hf_gguf_models(query: &str) -> Result<Vec<HfModelHit>, AppError> {
    let q = query.trim();
    let search_param = if q.is_empty() { "HY-MT GGUF" } else { q };
    let client = build_hf_client()?;
    let resp = client
        .get("https://huggingface.co/api/models")
        .query(&[
            ("search", search_param),
            ("filter", "gguf"),
            ("sort", "downloads"),
            ("direction", "-1"),
            ("limit", "15"),
        ])
        .send()
        .await
        .map_err(|e| RuntimeError::DownloadFailed {
            url: "https://huggingface.co/api/models".to_string(),
            reason: e.to_string(),
        })?;

    if !resp.status().is_success() {
        return Err(RuntimeError::DownloadFailed {
            url: "https://huggingface.co/api/models".to_string(),
            reason: format!("HTTP {}", resp.status()),
        }
        .into());
    }

    let items: Vec<HfApiModelItem> = resp.json().await.map_err(|e| RuntimeError::DownloadFailed {
        url: "https://huggingface.co/api/models".to_string(),
        reason: format!("JSON parse error: {e}"),
    })?;

    Ok(items
        .into_iter()
        .map(|i| HfModelHit {
            repo_id: i.id,
            downloads: i.downloads,
            likes: i.likes,
        })
        .collect())
}

pub async fn list_hf_repo_gguf_files(repo_id: &str) -> Result<Vec<HfGgufFile>, AppError> {
    let repo = repo_id.trim().trim_matches('/');
    let url = format!("https://huggingface.co/api/models/{repo}/tree/main");
    let client = build_hf_client()?;
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| RuntimeError::DownloadFailed {
            url: url.clone(),
            reason: e.to_string(),
        })?;

    if !resp.status().is_success() {
        return Err(RuntimeError::DownloadFailed {
            url,
            reason: format!("HTTP {}", resp.status()),
        }
        .into());
    }

    let items: Vec<HfApiTreeItem> = resp.json().await.map_err(|e| RuntimeError::DownloadFailed {
        url,
        reason: format!("JSON parse error: {e}"),
    })?;

    let mut files: Vec<HfGgufFile> = items
        .into_iter()
        .filter(|item| {
            item.kind.as_deref() != Some("directory")
                && item.path.to_ascii_lowercase().ends_with(".gguf")
        })
        .map(|item| {
            let download_url = format!(
                "https://huggingface.co/{repo}/resolve/main/{}",
                item.path
            );
            HfGgufFile {
                repo_id: repo.to_string(),
                filename: item.path,
                size_bytes: item.size,
                download_url,
            }
        })
        .collect();

    files.sort_by(|a, b| a.filename.cmp(&b.filename));
    Ok(files)
}

pub async fn download_gguf_to_dir<F>(
    download_url: &str,
    filename: &str,
    translate_dir: &std::path::Path,
    mut on_progress: F,
) -> Result<PathBuf, AppError>
where
    F: FnMut(&str, u64, Option<u64>) + Send,
{
    tokio::fs::create_dir_all(translate_dir).await?;
    let safe_name = std::path::Path::new(filename)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("custom_model.gguf");
    let final_path = translate_dir.join(safe_name);
    let part_path = translate_dir.join(format!("{safe_name}.part"));

    let client = reqwest::Client::builder()
        .user_agent("link-manga-translator/0.1")
        .build()
        .map_err(|e| RuntimeError::DownloadFailed {
            url: download_url.to_string(),
            reason: e.to_string(),
        })?;

    let mut resp = client
        .get(download_url)
        .send()
        .await
        .map_err(|e| RuntimeError::DownloadFailed {
            url: download_url.to_string(),
            reason: e.to_string(),
        })?;

    if !resp.status().is_success() {
        return Err(RuntimeError::DownloadFailed {
            url: download_url.to_string(),
            reason: format!("HTTP {}", resp.status()),
        }
        .into());
    }

    let total = resp.content_length();
    let mut file = tokio::fs::File::create(&part_path).await?;
    let mut downloaded: u64 = 0;

    while let Some(chunk) = resp.chunk().await.map_err(|e| RuntimeError::DownloadFailed {
        url: download_url.to_string(),
        reason: e.to_string(),
    })? {
        file.write_all(&chunk).await?;
        downloaded = downloaded.saturating_add(chunk.len() as u64);
        on_progress(safe_name, downloaded, total);
    }
    file.flush().await?;
    drop(file);

    if final_path.exists() {
        let _ = tokio::fs::remove_file(&final_path).await;
    }
    tokio::fs::rename(&part_path, &final_path).await?;
    Ok(final_path)
}
