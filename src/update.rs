//! Updating the app to its newest release on GitHub. Nothing is fetched until the user asks:
//! "Check for updates" reads the latest release, and "Update" downloads this platform's program
//! from it, checks it against the release's SHA-256 file and puts it in place of this one.

use crate::download;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// Where the releases are published.
pub const REPOSITORY: &str = "bertyhell/velvet-voice-ui";

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn releases_page() -> String {
    format!("https://github.com/{REPOSITORY}/releases/latest")
}

/// The name of this platform's program in a release, as the release workflow uploads it:
/// `velvet-voice-linux-x86_64`, `velvet-voice-windows-x86_64.exe`, `velvet-voice-macos-aarch64`…
pub fn asset_name() -> String {
    format!(
        "velvet-voice-{}-{}{}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::env::consts::EXE_SUFFIX
    )
}

/// A newer release, with a program for this platform.
#[derive(Debug, Clone)]
pub struct Release {
    /// Without the `v` of the tag.
    pub version: String,
    url: String,
    pub size: u64,
    checksum_url: String,
}

pub enum Check {
    /// This is the newest release, or none is published.
    Latest,
    Available(Release),
    /// A newer release, without a program for this platform (yet).
    NoBuild {
        version: String,
    },
}

#[derive(Deserialize)]
struct GitHubRelease {
    tag_name: String,
    assets: Vec<GitHubAsset>,
}

#[derive(Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
    size: u64,
}

/// Asks GitHub for the latest release (drafts and pre-releases are never "latest").
pub fn check() -> Result<Check> {
    let url = format!("https://api.github.com/repos/{REPOSITORY}/releases/latest");
    log::info!("Checking {url}");
    let response = ureq::get(&url)
        .header("User-Agent", download::USER_AGENT)
        .header("Accept", "application/vnd.github+json")
        .call();
    let body = match response {
        Ok(response) => response.into_body().read_to_string()?,
        // No release published yet.
        Err(ureq::Error::StatusCode(404)) => return Ok(Check::Latest),
        Err(e) => return Err(e).context("cannot reach GitHub"),
    };
    let release: GitHubRelease =
        serde_json::from_str(&body).context("GitHub sent a release this app cannot read")?;
    let version = release.tag_name.trim().trim_start_matches('v').to_string();
    if !is_newer(&version, VERSION) {
        return Ok(Check::Latest);
    }
    let name = asset_name();
    let checksum_name = format!("{name}.sha256");
    let asset = release.assets.iter().find(|a| a.name == name);
    let checksum = release.assets.iter().find(|a| a.name == checksum_name);
    let (Some(asset), Some(checksum)) = (asset, checksum) else {
        return Ok(Check::NoBuild { version });
    };
    Ok(Check::Available(Release {
        version,
        url: asset.browser_download_url.clone(),
        size: asset.size,
        checksum_url: checksum.browser_download_url.clone(),
    }))
}

/// Whether `candidate` is a later version than `current`, both like `1.2.3`; anything after a
/// `-` or `+` is ignored, and a version that does not parse is never newer.
fn is_newer(candidate: &str, current: &str) -> bool {
    fn parse(version: &str) -> Option<Vec<u64>> {
        let core = version.trim().trim_start_matches('v');
        let core = core.split(['-', '+']).next()?;
        core.split('.').map(|part| part.parse().ok()).collect()
    }
    let (Some(mut candidate), Some(mut current)) = (parse(candidate), parse(current)) else {
        return false;
    };
    let len = candidate.len().max(current.len());
    candidate.resize(len, 0);
    current.resize(len, 0);
    candidate > current
}

/// Downloads `release` and puts it in place of the running program. Returns the path to start
/// the new version from. `progress` gets the bytes done and the total.
pub fn install(release: &Release, progress: &mut dyn FnMut(u64, u64)) -> Result<PathBuf> {
    // Before the swap: Linux reports the running program as deleted after it.
    let exe = std::env::current_exe().context("cannot find this program")?;
    let exe = exe.canonicalize().unwrap_or(exe);

    let checksum = ureq::get(&release.checksum_url)
        .header("User-Agent", download::USER_AGENT)
        .call()
        .context("cannot download the checksum of the update")?
        .into_body()
        .read_to_string()?;
    let sha256 = checksum.split_whitespace().next().unwrap_or_default();
    if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("the checksum file of the update is not a SHA-256")
    }

    let dir = std::env::temp_dir().join(format!("velvet-voice-update-{}", std::process::id()));
    let new = dir.join(asset_name());
    let result = download::download(
        &release.url,
        &new,
        Some((release.size, sha256)),
        None,
        progress,
    )
    .and_then(|new| {
        self_replace::self_replace(&new).map_err(|e| {
            let mut message = format!("cannot replace {}: {e}", exe.display());
            if e.kind() == std::io::ErrorKind::PermissionDenied {
                message.push_str(". Download the new version from the releases page instead");
            }
            anyhow::anyhow!(message)
        })
    });
    let _ = std::fs::remove_dir_all(&dir);
    result?;
    log::info!("Updated {} to version {}", exe.display(), release.version);
    Ok(exe)
}

/// Starts the program at `exe`: the new version, after `install`.
pub fn start(exe: &Path) -> Result<()> {
    std::process::Command::new(exe)
        .spawn()
        .with_context(|| format!("cannot start {}", exe.display()))?;
    Ok(())
}

/// Opens the latest release in the browser.
pub fn open_releases_page() -> Result<()> {
    let url = releases_page();
    #[cfg(target_os = "windows")]
    let mut command = std::process::Command::new("explorer");
    #[cfg(target_os = "macos")]
    let mut command = std::process::Command::new("open");
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let mut command = std::process::Command::new("xdg-open");
    command
        .arg(&url)
        .spawn()
        .with_context(|| format!("cannot open {url}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare_by_number() {
        assert!(is_newer("0.2.0", "0.1.0"));
        assert!(is_newer("v0.1.10", "0.1.9"));
        assert!(is_newer("1.0", "0.9.9"));
        assert!(is_newer("1.0.1", "1.0"));
        assert!(!is_newer("0.1.0", "0.1.0"));
        assert!(!is_newer("1.0", "1.0.0"));
        assert!(!is_newer("0.1.0", "0.2.0"));
        assert!(!is_newer("0.2.0-beta.1", "0.2.0"));
        assert!(!is_newer("latest", "0.1.0"));
    }

    #[test]
    fn asset_names_match_the_release_workflow() {
        let name = asset_name();
        assert!(name.starts_with("velvet-voice-"));
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            assert_eq!(name, "velvet-voice-linux-x86_64");
        }
        if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
            assert_eq!(name, "velvet-voice-windows-x86_64.exe");
        }
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            assert_eq!(name, "velvet-voice-macos-aarch64");
        }
    }
}
