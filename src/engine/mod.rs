//! Text-to-speech without Python: the pocket-tts models (VelvetVoice's bundles and Kyutai's
//! language models) run on xn-ptts, the LavaSR enhancer in plain Rust.

pub mod audio;
pub mod bundle;
pub mod config;
pub mod lavasr;
pub mod model;
pub mod rng;
pub mod text;
pub mod tokenizer;
pub mod torch_pt;
pub mod weights;

use anyhow::{Context, Result};
use bundle::{Bundle, BundleVoice};
use model::{TtsModel, VoiceState};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

pub const DEFAULT_EOS_THRESHOLD: f32 = -4.0;
/// VelvetVoice's default conditioning gain (`VelvetVoice(flow_gain=1.1)`).
pub const DEFAULT_FLOW_GAIN: f32 = 1.1;
/// The seed of the first text chunk, as in `VelvetTTS.generate`.
const BASE_SEED: u64 = 101;

/// Generated speech.
pub struct Speech {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Speech {
    pub fn seconds(&self) -> f32 {
        self.samples.len() as f32 / self.sample_rate as f32
    }
}

/// Where the preset voices of a model come from.
enum Presets {
    /// The states a VelvetVoice bundle carries.
    Bundled(Vec<(String, BundleVoice)>),
    /// Kyutai's voices, which are downloaded as they are used.
    Downloaded(Vec<String>),
}

/// A loaded model: a VelvetVoice bundle, or one of Kyutai's language models.
pub struct Engine {
    model: TtsModel,
    enhancer: Option<lavasr::LavaSr>,
    presets: Presets,
    /// Which model a voice state is specific to: `7m` or `18m` for VelvetVoice, `kyutai-<name>`
    /// for Kyutai's.
    pub model_name: String,
}

fn load_enhancer(weights: &bundle::LavaWeights) -> Option<lavasr::LavaSr> {
    match lavasr::LavaSr::load(weights) {
        Ok(enhancer) => Some(enhancer),
        Err(e) => {
            log::warn!("the 48 kHz enhancer cannot be loaded: {e:#}");
            None
        }
    }
}

impl Engine {
    /// A VelvetVoice bundle.
    pub fn load_velvet(path: &Path, flow_gain: f32) -> Result<Self> {
        let bundle = Bundle::read(path)?;
        let model = TtsModel::load_bundle(&bundle, flow_gain)?;
        let enhancer = bundle.lava.as_ref().and_then(load_enhancer);
        Ok(Self {
            model,
            enhancer,
            presets: Presets::Bundled(bundle.voices),
            model_name: bundle.model,
        })
    }

    /// One of Kyutai's models: its config, weights and tokenizer file, the names of its preset
    /// voices, and the enhancer to use with it.
    pub fn load_kyutai(
        name: &str,
        config: serde_json::Value,
        weights: &Path,
        tokenizer: &Path,
        voices: Vec<String>,
        enhancer: Option<&bundle::LavaWeights>,
    ) -> Result<Self> {
        let tokenizer = std::fs::read(tokenizer)
            .with_context(|| format!("cannot read {}", tokenizer.display()))?;
        let model = TtsModel::load_safetensors(config, weights, &tokenizer)?;
        Ok(Self {
            model,
            enhancer: enhancer.and_then(load_enhancer),
            presets: Presets::Downloaded(voices),
            model_name: format!("kyutai-{name}"),
        })
    }

    /// The names of the preset voices.
    pub fn preset_names(&self) -> Vec<String> {
        match &self.presets {
            Presets::Bundled(voices) => voices.iter().map(|(name, _)| name.clone()).collect(),
            Presets::Downloaded(names) => names.clone(),
        }
    }

    pub fn has_enhancer(&self) -> bool {
        self.enhancer.is_some()
    }

    pub fn supports_voice_cloning(&self) -> bool {
        self.model.supports_voice_cloning()
    }

    /// The state of a voice the bundle carries.
    pub fn preset_voice(&self, name: &str) -> Result<VoiceState> {
        let Presets::Bundled(voices) = &self.presets else {
            anyhow::bail!("the voices of this model are downloaded")
        };
        let (_, voice) = voices
            .iter()
            .find(|(n, _)| n == name)
            .with_context(|| format!("unknown voice {name:?}"))?;
        self.model.voice_from_bundle(voice)
    }

    pub fn load_voice_state(&self, path: &Path) -> Result<VoiceState> {
        self.model.import_state(path)
    }

    /// Builds a voice from a reference recording (mono, any sample rate).
    pub fn clone_voice(&self, audio: Vec<f32>, sample_rate: u32) -> Result<VoiceState> {
        audio::check_reference(&audio, sample_rate)?;
        self.model.clone_voice(audio, sample_rate)
    }

    /// The reference as the encoder takes it, at the model's sample rate: what is kept with a
    /// trained voice, to rebuild it for another model size.
    pub fn prepare_reference(&self, audio: Vec<f32>, sample_rate: u32) -> Result<Vec<f32>> {
        audio::check_reference(&audio, sample_rate)?;
        self.model.prepare_reference(audio, sample_rate)
    }

    pub fn voice_from_prepared(&self, audio: &[f32]) -> Result<VoiceState> {
        self.model.state_for_audio(audio)
    }

    pub fn native_sample_rate(&self) -> u32 {
        self.model.sample_rate() as u32
    }

    /// Speaks `text` with `voice`. `hd` enhances to 48 kHz when the enhancer is loaded.
    /// `progress` gets the fraction done; setting `stop` ends early with what was generated.
    pub fn synthesize(
        &self,
        voice: &VoiceState,
        text: &str,
        hd: bool,
        stop: &AtomicBool,
        progress: &mut dyn FnMut(f32),
    ) -> Result<Speech> {
        let chunks = self.model.split_text(text)?;
        let native = self.model.sample_rate();
        let enhancer = if hd { self.enhancer.as_ref() } else { None };
        let sample_rate = if enhancer.is_some() {
            lavasr::OUTPUT_SAMPLE_RATE
        } else {
            native
        };
        let mut samples = Vec::new();
        let total = chunks.len().max(1);
        for (number, chunk) in chunks.iter().enumerate() {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let mut audio = Vec::new();
            self.model.generate_chunk(
                voice,
                chunk,
                BASE_SEED + number as u64,
                stop,
                &mut |pcm: &[f32]| {
                    audio.extend_from_slice(pcm);
                    Ok(())
                },
            )?;
            let audio = match enhancer {
                Some(enhancer) if !audio.is_empty() => enhancer.enhance(&audio, native)?,
                _ => audio,
            };
            samples.extend_from_slice(&audio);
            progress((number + 1) as f32 / total as f32);
        }
        Ok(Speech {
            samples,
            sample_rate: sample_rate as u32,
        })
    }
}
