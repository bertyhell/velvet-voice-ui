//! What the app keeps on disk: the settings, the downloaded models and the trained voices, in the
//! platform's usual places (XDG folders on Linux, `AppData` on Windows, `Library` on macOS).

use crate::catalog::{Language, ModelChoice};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ModelSize {
    /// `velvet_small.pt`: the 18M model, the better one.
    #[default]
    Small,
    /// `velvet_mini.pt`: the 7M model, for slow machines.
    Mini,
}

impl ModelSize {
    pub const ALL: [ModelSize; 2] = [ModelSize::Small, ModelSize::Mini];

    pub fn label(self) -> &'static str {
        match self {
            Self::Small => "Small (18M, best quality)",
            Self::Mini => "Mini (7M, fastest)",
        }
    }

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|s| *s == self).unwrap()
    }

    pub fn from_index(index: i32) -> Self {
        Self::ALL
            .get(index.max(0) as usize)
            .copied()
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// The voice last picked in English: `preset:<name>` or `custom:<id>`.
    pub last_voice: Option<String>,
    /// The voice last picked in the other languages, by language code.
    pub voices: BTreeMap<String, String>,
    pub language: Language,
    /// The VelvetVoice model, for English.
    pub model: ModelSize,
    /// The 24-layer models of Kyutai, for the other languages.
    pub large: bool,
    /// Enhance to 48 kHz.
    pub hd: bool,
    pub last_text: Option<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            last_voice: None,
            voices: BTreeMap::new(),
            language: Language::English,
            model: ModelSize::Small,
            large: false,
            hd: true,
            last_text: None,
        }
    }
}

impl Settings {
    pub fn voice(&self, language: Language) -> Option<&str> {
        match language {
            Language::English => self.last_voice.as_deref(),
            _ => self.voices.get(language.code()).map(String::as_str),
        }
    }

    pub fn set_voice(&mut self, language: Language, id: Option<String>) {
        match (language, id) {
            (Language::English, id) => self.last_voice = id,
            (_, Some(id)) => {
                self.voices.insert(language.code().to_string(), id);
            }
            (_, None) => {
                self.voices.remove(language.code());
            }
        }
    }

    /// The model of the current language.
    pub fn model_choice(&self) -> ModelChoice {
        match self.language {
            Language::English => ModelChoice::Velvet(self.model),
            language => ModelChoice::Kyutai {
                language,
                large: self.large,
            },
        }
    }

    /// The index of `model_choice` in the language's model list.
    pub fn model_index(&self) -> usize {
        match self.language {
            Language::English => self.model.index(),
            _ => usize::from(self.large),
        }
    }

    /// Picks the model at `index` of the current language's model list.
    pub fn set_model_index(&mut self, index: i32) {
        match self.language {
            Language::English => self.model = ModelSize::from_index(index),
            _ => self.large = index == 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Paths {
    pub models: PathBuf,
    pub voices: PathBuf,
    pub settings: PathBuf,
}

impl Paths {
    pub fn new() -> Result<Self> {
        let dirs = directories::ProjectDirs::from("", "", "VelvetVoice UI")
            .context("cannot locate the home directory")?;
        Ok(Self {
            // Local, not roaming, on Windows: the models are hundreds of megabytes.
            models: dirs.data_local_dir().join("models"),
            voices: dirs.data_dir().join("voices"),
            settings: dirs.config_dir().join("settings.json"),
        })
    }

    /// The files of one of Kyutai's models: weights, tokenizer and preset voices.
    pub fn kyutai(&self, name: &str) -> PathBuf {
        self.models.join("kyutai").join(name)
    }

    pub fn lavasr(&self) -> PathBuf {
        self.models.join("lavasr")
    }
}

/// Writes through a temporary file, so a crash never leaves half a file.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("cannot create {}", parent.display()))?;
    }
    let partial = path.with_extension("tmp");
    std::fs::write(&partial, bytes)
        .with_context(|| format!("cannot write {}", partial.display()))?;
    std::fs::rename(&partial, path).with_context(|| format!("cannot write {}", path.display()))
}

impl Settings {
    pub fn load(paths: &Paths) -> Self {
        std::fs::read(&paths.settings)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, paths: &Paths) -> Result<()> {
        write_atomic(&paths.settings, &serde_json::to_vec_pretty(self)?)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceMeta {
    pub name: String,
    /// Seconds since the Unix epoch.
    pub created: u64,
    /// The file the voice was trained from, for display.
    pub source_file: String,
    /// Seconds of reference audio kept.
    pub seconds: f32,
}

/// A voice trained from a recording: `voices/<id>/` holds `meta.json`, the prepared reference
/// (`reference.wav`, 24 kHz mono) and the voice state of each model size it was used with
/// (`state-<model>.safetensors`).
#[derive(Debug, Clone)]
pub struct CustomVoice {
    pub id: String,
    pub meta: VoiceMeta,
    pub dir: PathBuf,
}

impl CustomVoice {
    pub fn reference_path(&self) -> PathBuf {
        self.dir.join("reference.wav")
    }

    pub fn state_path(&self, model_name: &str) -> PathBuf {
        self.dir.join(format!("state-{model_name}.safetensors"))
    }
}

pub fn list_custom_voices(paths: &Paths) -> Vec<CustomVoice> {
    let Ok(entries) = std::fs::read_dir(&paths.voices) else {
        return Vec::new();
    };
    let mut voices: Vec<CustomVoice> = entries
        .filter_map(|entry| {
            let dir = entry.ok()?.path();
            let meta: VoiceMeta =
                serde_json::from_slice(&std::fs::read(dir.join("meta.json")).ok()?).ok()?;
            if !dir.join("reference.wav").is_file() {
                return None;
            }
            Some(CustomVoice {
                id: dir.file_name()?.to_str()?.to_string(),
                meta,
                dir,
            })
        })
        .collect();
    voices.sort_by_key(|v| v.meta.name.to_lowercase());
    voices
}

pub fn find_custom_voice(paths: &Paths, id: &str) -> Option<CustomVoice> {
    list_custom_voices(paths).into_iter().find(|v| v.id == id)
}

/// A folder name for a voice called `name`, unique among the existing ones.
fn new_voice_id(paths: &Paths, name: &str) -> String {
    let mut slug: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    slug = slug.trim_matches('-').to_string();
    while slug.contains("--") {
        slug = slug.replace("--", "-");
    }
    if slug.is_empty() {
        slug = "voice".to_string();
    }
    slug.truncate(40);
    let mut id = slug.clone();
    let mut n = 2;
    while paths.voices.join(&id).exists() {
        id = format!("{slug}-{n}");
        n += 1;
    }
    id
}

/// Stores a new voice: its metadata and prepared reference. The caller adds the state.
pub fn create_custom_voice(
    paths: &Paths,
    name: &str,
    source_file: &str,
    reference: &[f32],
    sample_rate: u32,
) -> Result<CustomVoice> {
    let id = new_voice_id(paths, name);
    let dir = paths.voices.join(&id);
    std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let meta = VoiceMeta {
        name: name.trim().to_string(),
        created: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        source_file: source_file.to_string(),
        seconds: reference.len() as f32 / sample_rate as f32,
    };
    let voice = CustomVoice { id, meta, dir };
    crate::engine::audio::write_wav(&voice.reference_path(), reference, sample_rate)?;
    write_atomic(
        &voice.dir.join("meta.json"),
        &serde_json::to_vec_pretty(&voice.meta)?,
    )?;
    Ok(voice)
}

pub fn delete_custom_voice(paths: &Paths, id: &str) -> Result<()> {
    // Only ever a direct child of the voices folder.
    if id.is_empty() || id.contains(['/', '\\']) || id == "." || id == ".." {
        anyhow::bail!("invalid voice id {id:?}")
    }
    let dir = paths.voices.join(id);
    std::fs::remove_dir_all(&dir).with_context(|| format!("cannot delete {}", dir.display()))
}

fn read_token(path: &Path) -> Option<String> {
    let token = std::fs::read_to_string(path).ok()?;
    let token = token.trim();
    (!token.is_empty()).then(|| token.to_string())
}

/// The file `hf auth login` writes: `$HF_TOKEN_PATH`, else `token` in `$HF_HOME`, which defaults
/// to `~/.cache/huggingface` on every platform.
fn hugging_face_login_file() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("HF_TOKEN_PATH") {
        return Some(PathBuf::from(path));
    }
    let home = match std::env::var_os("HF_HOME") {
        Some(home) => PathBuf::from(home),
        None => {
            let cache = match std::env::var_os("XDG_CACHE_HOME") {
                Some(cache) => PathBuf::from(cache),
                None => directories::BaseDirs::new()?.home_dir().join(".cache"),
            };
            cache.join("huggingface")
        }
    };
    Some(home.join("token"))
}

/// The Hugging Face token to download Kyutai's gated voice cloning weights with: `HF_TOKEN`,
/// else the login of the Hugging Face tools on this computer (`hf auth login`).
pub fn find_token() -> Option<String> {
    for name in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Some(value) = std::env::var(name)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
        {
            return Some(value);
        }
    }
    read_token(&hugging_face_login_file()?)
}

/// Whether a trained voice has a state for a model, or only its reference so far.
pub fn has_state(voice: &CustomVoice, model_name: &str) -> bool {
    voice.state_path(model_name).is_file()
}
