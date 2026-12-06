//! Fetching models and voices from the Hugging Face Hub, once, into the app's data folder. Every
//! file is pinned to a commit; the large ones are also checked against their SHA-256.

use crate::storage::ModelSize;
use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// A file of a Hugging Face repository at a fixed commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfFile {
    pub repo: String,
    pub revision: String,
    pub path: String,
}

impl HfFile {
    /// `hf://<owner>/<repo>/<path>@<revision>`, as the Pocket TTS configs write them.
    pub fn parse(hf_path: &str) -> Result<Self> {
        let rest = hf_path
            .strip_prefix("hf://")
            .with_context(|| format!("{hf_path:?} is not a hf:// path"))?;
        let (rest, revision) = rest
            .split_once('@')
            .with_context(|| format!("{hf_path:?} is not pinned to a revision"))?;
        let mut parts = rest.splitn(3, '/');
        let (Some(owner), Some(name), Some(path)) = (parts.next(), parts.next(), parts.next())
        else {
            bail!("{hf_path:?} should look like hf://<owner>/<repo>/<file>@<revision>")
        };
        Ok(Self {
            repo: format!("{owner}/{name}"),
            revision: revision.to_string(),
            path: path.to_string(),
        })
    }

    pub fn url(&self) -> String {
        format!(
            "{}/{}/resolve/{}/{}",
            endpoint(),
            self.repo,
            self.revision,
            self.path
        )
    }

    pub fn file_name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or(&self.path)
    }
}

/// The Hub refused the download: the repository is gated and the token is missing, or its
/// account has not accepted the terms.
#[derive(Debug)]
pub struct AccessDenied {
    pub status: u16,
    pub repo: String,
}

impl std::fmt::Display for AccessDenied {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Hugging Face refused access to {} (HTTP {})",
            self.repo, self.status
        )
    }
}

impl std::error::Error for AccessDenied {}

/// `HF_ENDPOINT` points at a mirror of the Hub, as with the Hugging Face tools.
fn endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|e| !e.trim().is_empty())
        .map(|e| e.trim_end_matches('/').to_string())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
}

/// Downloads `file` to `target`, unless it is there already. `expected` is the size and SHA-256
/// to check, when known. `token` is sent to the Hub (never to the CDN it redirects to).
/// `progress` gets the bytes done and the total.
pub fn fetch(
    file: &HfFile,
    target: &Path,
    expected: Option<(u64, &str)>,
    token: Option<&str>,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<PathBuf> {
    if let Ok(meta) = target.metadata()
        && meta.is_file()
        && expected.is_none_or(|(size, _)| meta.len() == size)
    {
        return Ok(target.to_path_buf());
    }
    download(&file.url(), target, expected, token, progress).map_err(|e| {
        match e.downcast_ref::<ureq::Error>() {
            Some(ureq::Error::StatusCode(status @ (401 | 403))) => AccessDenied {
                status: *status,
                repo: file.repo.clone(),
            }
            .into(),
            _ => e,
        }
    })
}

/// Downloads `url` to `target`, through a `.part` file next to it, checking the result against
/// `expected` (size and SHA-256) when given, or else the length the server announced. `token`
/// goes in an `Authorization` header, which is not sent on to where the server redirects.
pub fn download(
    url: &str,
    target: &Path,
    expected: Option<(u64, &str)>,
    token: Option<&str>,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<PathBuf> {
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("cannot create {}", parent.display()))?;
    }
    log::info!("Downloading {url}");
    let mut request = ureq::get(url).header("User-Agent", USER_AGENT);
    if let Some(token) = token {
        request = request.header("Authorization", &format!("Bearer {token}"));
    }
    let response = request
        .call()
        .with_context(|| format!("cannot download {url}"))?;
    let length: Option<u64> = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok());
    let total = expected.map(|(size, _)| size).or(length).unwrap_or(0);
    let mut reader = response
        .into_body()
        .into_with_config()
        .limit(u64::MAX)
        .reader();
    let mut partial = target.as_os_str().to_owned();
    partial.push(".part");
    let partial = PathBuf::from(partial);
    let mut out = std::fs::File::create(&partial)
        .with_context(|| format!("cannot create {}", partial.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 16];
    let mut done = 0u64;
    let mut last_report = 0u64;
    let result = (|| -> Result<()> {
        loop {
            let n = reader.read(&mut buffer).context("download interrupted")?;
            if n == 0 {
                break;
            }
            out.write_all(&buffer[..n])?;
            hasher.update(&buffer[..n]);
            done += n as u64;
            if done - last_report > 1 << 20 {
                last_report = done;
                progress(done, total);
            }
        }
        out.flush()?;
        Ok(())
    })();
    drop(out);
    if let Err(e) = result {
        let _ = std::fs::remove_file(&partial);
        return Err(e);
    }
    progress(done, total.max(done));
    let digest: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let complete = match expected {
        Some((size, sha256)) => done == size && digest.eq_ignore_ascii_case(sha256),
        None => length.is_none_or(|length| done == length),
    };
    if !complete {
        let _ = std::fs::remove_file(&partial);
        bail!(
            "the download of {} is corrupt or incomplete, please try again",
            target
                .file_name()
                .map(|n| n.to_string_lossy())
                .unwrap_or_default()
        )
    }
    std::fs::rename(&partial, target)
        .with_context(|| format!("cannot write {}", target.display()))?;
    Ok(target.to_path_buf())
}

pub const USER_AGENT: &str = concat!("velvet-voice-ui/", env!("CARGO_PKG_VERSION"));

/// The commit of `YatharthS/VelvetVoice` the bundle format was checked against.
const VELVET_REVISION: &str = "6f00ac82c9e6035f69c069e7031ad3013116f39a";

/// The local path of a VelvetVoice bundle, downloading it first if needed.
pub fn ensure_model(
    models_dir: &Path,
    size: ModelSize,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<PathBuf> {
    let (path, expected) = match size {
        ModelSize::Small => (
            "tts_backbone/velvet_small.pt",
            (
                278_377_469,
                "3c78da91e0905255b636d37ebad48955c543c8d163fd673e9404294e344c209c",
            ),
        ),
        ModelSize::Mini => (
            "tts_backbone/velvet_mini.pt",
            (
                150_653_038,
                "53ac0b243cb1f638daf0e6d94bd60a1629af282eeb9c593175186dc12c85f73e",
            ),
        ),
    };
    let file = HfFile {
        repo: "YatharthS/VelvetVoice".to_string(),
        revision: VELVET_REVISION.to_string(),
        path: path.to_string(),
    };
    let target = models_dir.join(file.file_name());
    fetch(&file, &target, Some(expected), None, progress)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_paths_split_into_repo_file_and_revision() {
        assert_eq!(
            HfFile::parse("hf://kyutai/pocket-tts/languages/french/model.safetensors@abc").unwrap(),
            HfFile {
                repo: "kyutai/pocket-tts".to_string(),
                revision: "abc".to_string(),
                path: "languages/french/model.safetensors".to_string(),
            }
        );
        assert!(HfFile::parse("hf://user/repo/file").is_err());
        assert!(HfFile::parse("hf://user/repo@abc").is_err());
        assert!(HfFile::parse("https://example.com/file@abc").is_err());
    }
}
