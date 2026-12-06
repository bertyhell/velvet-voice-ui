//! Updating the app to its newest release on GitHub. Nothing is fetched until the user asks:
//! "Check for updates" reads the latest release, and "Update" downloads this platform's package
//! from it, checks it against the release's `SHA256SUMS` and puts it in place of this copy:
//!
//! - Windows: `VelvetVoice-windows-x64.exe` replaces the running program.
//! - Linux: the program in `VelvetVoice-linux-x86_64.tar.gz` replaces the running one. A copy
//!   installed from the `.deb` package lives in a system folder, and is updated from the download
//!   page instead.
//! - macOS: the app in `VelvetVoice-macos.dmg` replaces the running `VelvetVoice.app`.

use crate::download;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Where the releases are published.
pub const REPOSITORY: &str = "bertyhell/velvet-voice-ui";

/// The download page, on GitHub Pages (`docs/index.html`).
pub const DOWNLOAD_PAGE: &str = "https://bertyhell.github.io/velvet-voice-ui/";

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The checksums of every file of a release, as `sha256sum` writes them.
const CHECKSUMS: &str = "SHA256SUMS";

/// The release file this platform updates from, as the release workflow names it.
pub fn asset_name() -> Option<&'static str> {
    if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        Some("VelvetVoice-windows-x64.exe")
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        Some("VelvetVoice-linux-x86_64.tar.gz")
    } else if cfg!(target_os = "macos") {
        // One universal app for Apple silicon and Intel.
        Some("VelvetVoice-macos.dmg")
    } else {
        None
    }
}

/// A newer release, with a package for this platform.
#[derive(Debug, Clone)]
pub struct Release {
    /// Without the `v` of the tag.
    pub version: String,
    url: String,
    pub size: u64,
    checksums_url: String,
}

pub enum Check {
    /// This is the newest release, or none is published.
    Latest,
    Available(Release),
    /// A newer release, without a package for this platform (yet).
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
    let find = |name: &str| release.assets.iter().find(|a| a.name == name);
    let (Some(asset), Some(checksums)) = (asset_name().and_then(find), find(CHECKSUMS)) else {
        return Ok(Check::NoBuild { version });
    };
    Ok(Check::Available(Release {
        version,
        url: asset.browser_download_url.clone(),
        size: asset.size,
        checksums_url: checksums.browser_download_url.clone(),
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

/// The SHA-256 of `name` in a `sha256sum` listing (`<hash>  <name>`, or `<hash> *<name>`).
fn checksum_of<'a>(listing: &'a str, name: &str) -> Option<&'a str> {
    listing.lines().find_map(|line| {
        let (hash, file) = line.trim().split_once(char::is_whitespace)?;
        let file = file.trim_start().trim_start_matches('*');
        (file == name && hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
            .then_some(hash)
    })
}

/// What an update replaces: the running program, or on macOS the app bundle it runs from.
fn install_target() -> Result<PathBuf> {
    // Before any swap: Linux reports the running program as deleted after it.
    let exe = std::env::current_exe().context("cannot find this program")?;
    let exe = exe.canonicalize().unwrap_or(exe);
    Ok(app_bundle(&exe).unwrap_or(exe))
}

/// `…/VelvetVoice.app` when `exe` is `…/VelvetVoice.app/Contents/MacOS/velvet-voice`.
fn app_bundle(exe: &Path) -> Option<PathBuf> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let bundle = exe.parent()?.parent()?.parent()?;
    (bundle.extension()? == "app").then(|| bundle.to_path_buf())
}

/// Whether this copy can replace itself: the folder it is in must be writable. A copy installed
/// from the `.deb` package, or by an administrator, is not.
pub fn can_install() -> bool {
    let Some(folder) = install_target()
        .ok()
        .and_then(|target| target.parent().map(Path::to_path_buf))
    else {
        return false;
    };
    let probe = folder.join(format!(".velvet-voice-write-test-{}", std::process::id()));
    match std::fs::File::create(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Downloads `release` and puts it in place of this copy. Returns what to start the new version
/// from: the program, or on macOS the app bundle. `progress` gets the bytes done and the total.
pub fn install(release: &Release, progress: &mut dyn FnMut(u64, u64)) -> Result<PathBuf> {
    let name = asset_name().context("there are no updates for this platform")?;
    let target = install_target()?;

    let listing = ureq::get(&release.checksums_url)
        .header("User-Agent", download::USER_AGENT)
        .call()
        .context("cannot download the checksums of the update")?
        .into_body()
        .read_to_string()?;
    let sha256 = checksum_of(&listing, name)
        .with_context(|| format!("the release has no checksum for {name}"))?;

    let dir = std::env::temp_dir().join(format!("velvet-voice-update-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let result = download::download(
        &release.url,
        &dir.join(name),
        Some((release.size, sha256)),
        None,
        progress,
    )
    .and_then(|package| put_in_place(&package, &dir, &target));
    let _ = std::fs::remove_dir_all(&dir);
    result.map_err(|e| {
        let denied = e.chain().any(|cause| {
            cause
                .downcast_ref::<std::io::Error>()
                .is_some_and(|io| io.kind() == std::io::ErrorKind::PermissionDenied)
        });
        if denied {
            e.context(
                "no permission to replace this copy: get the new version from the download page",
            )
        } else {
            e
        }
    })?;
    log::info!(
        "Updated {} to version {}",
        target.display(),
        release.version
    );
    Ok(target)
}

/// Replaces `target` with what `package` holds. `dir` is a scratch folder.
fn put_in_place(package: &Path, dir: &Path, target: &Path) -> Result<()> {
    if cfg!(target_os = "windows") {
        replace_program(package)
    } else if cfg!(target_os = "macos") {
        install_from_disk_image(package, dir, target)
    } else {
        // The archive holds `velvet-voice/velvet-voice`.
        run(Command::new("tar")
            .arg("-xzf")
            .arg(package)
            .arg("-C")
            .arg(dir)
            .arg("velvet-voice/velvet-voice"))
        .context("cannot unpack the update")?;
        replace_program(&dir.join("velvet-voice").join("velvet-voice"))
    }
}

fn replace_program(new: &Path) -> Result<()> {
    self_replace::self_replace(new).context("cannot replace this program")
}

/// Mounts the disk image, copies its `VelvetVoice.app` next to the running bundle, and swaps the
/// two. Without a bundle (a program built with cargo), only the program is replaced.
fn install_from_disk_image(image: &Path, dir: &Path, target: &Path) -> Result<()> {
    let mount = dir.join("mount");
    std::fs::create_dir_all(&mount)?;
    run(Command::new("hdiutil")
        .args([
            "attach",
            "-nobrowse",
            "-noautoopen",
            "-readonly",
            "-mountpoint",
        ])
        .arg(&mount)
        .arg(image))
    .context("cannot open the disk image of the update")?;
    let result = (|| -> Result<()> {
        let app = mount.join("VelvetVoice.app");
        if !app.is_dir() {
            bail!("the disk image of the update has no VelvetVoice.app")
        }
        if target.extension().is_some_and(|e| e == "app") {
            replace_bundle(&app, target)
        } else {
            let program = dir.join("velvet-voice");
            std::fs::copy(app.join("Contents/MacOS/velvet-voice"), &program)?;
            replace_program(&program)
        }
    })();
    let _ = run(Command::new("hdiutil")
        .arg("detach")
        .arg(&mount)
        .arg("-quiet"));
    result
}

/// Copies `new` next to `bundle` (on the same disk, so the swap is two renames) and swaps them.
/// The running process keeps the files it has open.
fn replace_bundle(new: &Path, bundle: &Path) -> Result<()> {
    let folder = bundle.parent().context("the app is not in a folder")?;
    let pid = std::process::id();
    let staged = folder.join(format!(".VelvetVoice-update-{pid}.app"));
    let old = folder.join(format!(".VelvetVoice-old-{pid}.app"));
    let _ = std::fs::remove_dir_all(&staged);
    run(Command::new("ditto").arg(new).arg(&staged))
        .with_context(|| format!("cannot copy the update to {}", folder.display()))?;
    if let Err(e) = std::fs::rename(bundle, &old) {
        let _ = std::fs::remove_dir_all(&staged);
        return Err(e).with_context(|| format!("cannot move {}", bundle.display()));
    }
    if let Err(e) = std::fs::rename(&staged, bundle) {
        let _ = std::fs::rename(&old, bundle);
        let _ = std::fs::remove_dir_all(&staged);
        return Err(e).with_context(|| format!("cannot write {}", bundle.display()));
    }
    let _ = std::fs::remove_dir_all(&old);
    Ok(())
}

fn run(command: &mut Command) -> Result<()> {
    let output = command
        .output()
        .with_context(|| format!("cannot run {:?}", command.get_program()))?;
    if !output.status.success() {
        bail!(
            "{:?} failed: {}",
            command.get_program(),
            String::from_utf8_lossy(&output.stderr).trim()
        )
    }
    Ok(())
}

/// Starts the new version: the program at `path`, or the app bundle on macOS.
pub fn start(path: &Path) -> Result<()> {
    let mut command = if path.extension().is_some_and(|e| e == "app") {
        let mut open = Command::new("open");
        open.arg("-n").arg(path);
        open
    } else {
        Command::new(path)
    };
    command
        .spawn()
        .with_context(|| format!("cannot start {}", path.display()))?;
    Ok(())
}

/// Opens the download page in the browser.
pub fn open_download_page() -> Result<()> {
    #[cfg(target_os = "windows")]
    let mut command = Command::new("explorer");
    #[cfg(target_os = "macos")]
    let mut command = Command::new("open");
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let mut command = Command::new("xdg-open");
    command
        .arg(DOWNLOAD_PAGE)
        .spawn()
        .with_context(|| format!("cannot open {DOWNLOAD_PAGE}"))?;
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
    fn checksums_are_found_by_file_name() {
        let a = "a".repeat(64);
        let b = "B".repeat(64);
        let listing = format!(
            "{a}  VelvetVoice-linux-x86_64.tar.gz\n{b} *VelvetVoice-windows-x64.exe\nxyz  VelvetVoice-macos.dmg\n"
        );
        assert_eq!(
            checksum_of(&listing, "VelvetVoice-linux-x86_64.tar.gz"),
            Some(a.as_str())
        );
        assert_eq!(
            checksum_of(&listing, "VelvetVoice-windows-x64.exe"),
            Some(b.as_str())
        );
        assert_eq!(checksum_of(&listing, "VelvetVoice-macos.dmg"), None);
        assert_eq!(checksum_of(&listing, "VelvetVoice-linux-x86_64"), None);
    }

    #[test]
    fn asset_names_match_the_release_workflow() {
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            assert_eq!(asset_name(), Some("VelvetVoice-linux-x86_64.tar.gz"));
        }
        if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
            assert_eq!(asset_name(), Some("VelvetVoice-windows-x64.exe"));
        }
        if cfg!(target_os = "macos") {
            assert_eq!(asset_name(), Some("VelvetVoice-macos.dmg"));
        }
    }
}
