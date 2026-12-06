//! Loading the model of a language, getting its voices, and training voices: what the window's
//! engine thread and the command line share.

use crate::catalog::{self, KYUTAI_TERMS_URL, KyutaiModel, Language, ModelChoice};
use crate::download::{self, AccessDenied};
use crate::engine::bundle::LavaWeights;
use crate::engine::model::VoiceState;
use crate::engine::{self, DEFAULT_FLOW_GAIN, Engine};
use crate::storage::{self, CustomVoice, ModelSize, Paths};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// Whether the loaded model can clone voices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cloning {
    Available,
    /// One of Kyutai's models, without a Hugging Face token: preset voices only.
    NeedsToken,
    /// Hugging Face refused the token for the gated weights: its account has not accepted
    /// Kyutai's terms, or it is not valid.
    TokenRefused,
}

impl Cloning {
    /// Why voices cannot be trained or used with the model of `language`.
    pub fn explanation(self, language: Language) -> Option<String> {
        match self {
            Self::Available => None,
            Self::NeedsToken => Some(format!(
                "Trained voices in {} need Kyutai's voice cloning weights: accept the terms at \
                 {KYUTAI_TERMS_URL} with your Hugging Face account, then set HF_TOKEN or log in \
                 with `hf auth login`.",
                language.name()
            )),
            Self::TokenRefused => Some(format!(
                "Hugging Face refused the token for Kyutai's voice cloning weights: accept the \
                 terms at {KYUTAI_TERMS_URL} with the token's account, or check the token."
            )),
        }
    }
}

/// Status text and the fraction done, when known.
pub type Report<'a> = &'a mut dyn FnMut(String, Option<f32>);

fn download_status(what: &str, done: u64, total: u64) -> (String, Option<f32>) {
    if total == 0 {
        (
            format!("Downloading {what}… {:.0} MB", done as f64 / 1e6),
            None,
        )
    } else {
        (
            format!(
                "Downloading {what}… {:.0} / {:.0} MB",
                done as f64 / 1e6,
                total as f64 / 1e6
            ),
            Some(done as f32 / total as f32),
        )
    }
}

pub struct Loaded {
    pub engine: Engine,
    pub choice: ModelChoice,
    pub cloning: Cloning,
    kyutai: Option<KyutaiModel>,
}

/// Loads a model, downloading what it needs first. `token` is a Hugging Face token, for the
/// voice cloning weights of Kyutai's models.
pub fn load(
    paths: &Paths,
    choice: ModelChoice,
    token: Option<&str>,
    report: Report,
) -> Result<Loaded> {
    match choice {
        ModelChoice::Velvet(size) => {
            let what = format!(
                "the VelvetVoice {} model",
                match size {
                    ModelSize::Small => "small",
                    ModelSize::Mini => "mini",
                }
            );
            let path = download::ensure_model(&paths.models, size, &mut |done, total| {
                let (text, progress) = download_status(&what, done, total);
                report(text, progress)
            })?;
            report("Loading the model…".to_string(), None);
            let engine = Engine::load_velvet(&path, DEFAULT_FLOW_GAIN)
                .with_context(|| format!("cannot load {}", path.display()))?;
            let cloning = if engine.supports_voice_cloning() {
                Cloning::Available
            } else {
                Cloning::NeedsToken
            };
            Ok(Loaded {
                engine,
                choice,
                cloning,
                kyutai: None,
            })
        }
        ModelChoice::Kyutai { language, large } => load_kyutai(
            paths,
            choice,
            KyutaiModel::new(language, large)?,
            token,
            report,
        ),
    }
}

fn load_kyutai(
    paths: &Paths,
    choice: ModelChoice,
    model: KyutaiModel,
    token: Option<&str>,
    report: Report,
) -> Result<Loaded> {
    let dir = paths.kyutai(&model.name);
    let what = choice.display_name();
    let tokenizer = download::fetch(
        &model.tokenizer()?,
        &dir.join("tokenizer.json"),
        None,
        None,
        &mut |_, _| {},
    )?;

    // The weights with voice cloning replace the open ones once downloaded.
    let cloning_path = dir.join("model-cloning.safetensors");
    let open_path = dir.join("model.safetensors");
    let mut refused = false;
    let fetch_open = |report: Report| -> Result<PathBuf> {
        let (file, expected) = model.open_weights()?;
        download::fetch(&file, &open_path, expected, None, &mut |done, total| {
            let (text, progress) = download_status(&what, done, total);
            report(text, progress)
        })
    };
    let weights = if cloning_path.is_file() {
        cloning_path
    } else if let Some(token) = token {
        let with_cloning = format!("{what} with voice cloning");
        match download::fetch(
            &model.cloning_weights()?,
            &cloning_path,
            None,
            Some(token),
            &mut |done, total| {
                let (text, progress) = download_status(&with_cloning, done, total);
                report(text, progress)
            },
        ) {
            Ok(path) => {
                let _ = std::fs::remove_file(&open_path);
                path
            }
            Err(e) if e.downcast_ref::<AccessDenied>().is_some() => {
                log::warn!("{e:#}");
                refused = true;
                fetch_open(report)?
            }
            Err(e) => return Err(e),
        }
    } else {
        fetch_open(report)?
    };

    let lava = match fetch_lavasr(paths, report) {
        Ok(lava) => Some(lava),
        Err(e) => {
            log::warn!("no 48 kHz enhancer: {e:#}");
            None
        }
    };

    report("Loading the model…".to_string(), None);
    let language = choice.language();
    let mut voices: Vec<String> = catalog::PRESET_VOICES
        .iter()
        .map(|v| v.to_string())
        .collect();
    // The native speaker first.
    if let Some(i) = voices.iter().position(|v| v == language.default_voice()) {
        let native = voices.remove(i);
        voices.insert(0, native);
    }
    let engine = Engine::load_kyutai(
        &model.name,
        model.config.clone(),
        &weights,
        &tokenizer,
        voices,
        lava.as_ref(),
    )
    .with_context(|| format!("cannot load {}", weights.display()))?;
    let cloning = if engine.supports_voice_cloning() {
        Cloning::Available
    } else if refused {
        Cloning::TokenRefused
    } else {
        Cloning::NeedsToken
    };
    Ok(Loaded {
        engine,
        choice,
        cloning,
        kyutai: Some(model),
    })
}

fn fetch_lavasr(paths: &Paths, report: Report) -> Result<LavaWeights> {
    let dir = paths.lavasr();
    let [(config, _), (weights, expected)] = catalog::lavasr_files();
    let config = download::fetch(
        &config,
        &dir.join(config.file_name()),
        None,
        None,
        &mut |_, _| {},
    )?;
    let weights = download::fetch(
        &weights,
        &dir.join(weights.file_name()),
        expected,
        None,
        &mut |done, total| {
            let (text, progress) = download_status("the 48 kHz enhancer", done, total);
            report(text, progress)
        },
    )?;
    LavaWeights::read(&config, &weights)
}

impl Loaded {
    pub fn language(&self) -> Language {
        self.choice.language()
    }

    /// The state of a voice: `preset:<name>` or `custom:<id>`. Kyutai's preset voices are
    /// downloaded on first use.
    pub fn voice_state(&self, paths: &Paths, id: &str, report: Report) -> Result<VoiceState> {
        if let Some(name) = id.strip_prefix("preset:") {
            let Some(model) = &self.kyutai else {
                return self.engine.preset_voice(name);
            };
            if !catalog::PRESET_VOICES.contains(&name) {
                bail!("unknown voice {name:?}")
            }
            let target = paths
                .kyutai(&model.name)
                .join("voices")
                .join(format!("{name}.safetensors"));
            let what = format!("the voice {}", preset_label(name));
            let path = download::fetch(&model.voice(name), &target, None, None, &mut |d, t| {
                let (text, progress) = download_status(&what, d, t);
                report(text, progress)
            })?;
            self.engine.load_voice_state(&path)
        } else if let Some(custom) = id.strip_prefix("custom:") {
            let voice = storage::find_custom_voice(paths, custom)
                .with_context(|| format!("the voice {custom:?} does not exist anymore"))?;
            self.custom_voice_state(&voice)
        } else {
            bail!("unknown voice {id:?}")
        }
    }

    /// The state of a trained voice for this model, built from its reference the first time.
    pub fn custom_voice_state(&self, voice: &CustomVoice) -> Result<VoiceState> {
        let state_path = voice.state_path(&self.engine.model_name);
        if state_path.is_file() {
            match self.engine.load_voice_state(&state_path) {
                Ok(state) => return Ok(state),
                Err(e) => log::warn!("rebuilding the voice state: {e:#}"),
            }
        }
        if let Some(why) = self.cloning.explanation(self.language()) {
            bail!("{why}")
        }
        let state = build_from_reference(&self.engine, &voice.reference_path())?;
        if let Err(e) = state.export(&state_path) {
            log::warn!("cannot cache the voice state: {e:#}");
        }
        Ok(state)
    }

    /// Trains a voice from a recording: the prepared reference is always kept, and the state
    /// for this model built when it can clone voices.
    pub fn train(
        &self,
        paths: &Paths,
        name: &str,
        file: &Path,
    ) -> Result<(CustomVoice, Option<VoiceState>)> {
        let (audio, sample_rate) = engine::audio::audio_read(file)?;
        let reference = self.engine.prepare_reference(audio, sample_rate)?;
        let state = if self.cloning == Cloning::Available {
            Some(self.engine.voice_from_prepared(&reference)?)
        } else {
            None
        };
        let source = file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let voice = storage::create_custom_voice(
            paths,
            name,
            &source,
            &reference,
            self.engine.native_sample_rate(),
        )?;
        if let Some(state) = &state
            && let Err(e) = state.export(&voice.state_path(&self.engine.model_name))
        {
            let _ = storage::delete_custom_voice(paths, &voice.id);
            return Err(e);
        }
        Ok((voice, state))
    }
}

fn build_from_reference(engine: &Engine, path: &Path) -> Result<VoiceState> {
    let (audio, sample_rate) = engine::audio::audio_read(path)?;
    if sample_rate == engine.native_sample_rate() {
        engine.voice_from_prepared(&audio)
    } else {
        engine.clone_voice(audio, sample_rate)
    }
}

/// `bill_boerst` as "Bill Boerst".
pub fn preset_label(name: &str) -> String {
    name.split('_')
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().chain(chars).collect(),
                None => String::new(),
            }
        })
        .collect::<Vec<String>>()
        .join(" ")
}
