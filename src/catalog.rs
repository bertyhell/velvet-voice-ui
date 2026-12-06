//! The languages and models the app offers: VelvetVoice for English, and Kyutai's Pocket TTS
//! models, which VelvetVoice is built on, for the other languages.

use crate::download::HfFile;
use crate::storage::ModelSize;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    #[default]
    English,
    French,
    German,
    Spanish,
    Italian,
    Portuguese,
    Dutch,
}

impl Language {
    pub const ALL: [Language; 7] = [
        Language::English,
        Language::French,
        Language::German,
        Language::Spanish,
        Language::Italian,
        Language::Portuguese,
        Language::Dutch,
    ];

    /// The name Kyutai's configs and voice folders use.
    pub fn code(self) -> &'static str {
        match self {
            Self::English => "english",
            Self::French => "french",
            Self::German => "german",
            Self::Spanish => "spanish",
            Self::Italian => "italian",
            Self::Portuguese => "portuguese",
            Self::Dutch => "dutch",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::English => "English",
            Self::French => "French",
            Self::German => "German",
            Self::Spanish => "Spanish",
            Self::Italian => "Italian",
            Self::Portuguese => "Portuguese",
            Self::Dutch => "Dutch",
        }
    }

    /// For the language list: the English name and the language's own.
    pub fn label(self) -> &'static str {
        match self {
            Self::English => "English",
            Self::French => "French · Français",
            Self::German => "German · Deutsch",
            Self::Spanish => "Spanish · Español",
            Self::Italian => "Italian · Italiano",
            Self::Portuguese => "Portuguese · Português",
            Self::Dutch => "Dutch · Nederlands",
        }
    }

    /// A language from its name or ISO 639-1 code, for the command line.
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim().to_lowercase();
        Self::ALL
            .into_iter()
            .find(|l| l.code() == text || l.iso() == text)
    }

    /// The ISO 639-1 code.
    pub fn iso(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::French => "fr",
            Self::German => "de",
            Self::Spanish => "es",
            Self::Italian => "it",
            Self::Portuguese => "pt",
            Self::Dutch => "nl",
        }
    }

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|l| *l == self).unwrap()
    }

    pub fn from_index(index: i32) -> Self {
        Self::ALL
            .get(index.max(0) as usize)
            .copied()
            .unwrap_or_default()
    }

    /// The preset voice recorded by a native speaker, as Pocket TTS picks it.
    pub fn default_voice(self) -> &'static str {
        match self {
            Self::English => "alba",
            Self::French => "estelle",
            Self::German => "juergen",
            Self::Spanish => "lola",
            Self::Italian => "giovanni",
            Self::Portuguese => "rafael",
            Self::Dutch => "daan",
        }
    }

    /// What the text box starts with, from Pocket TTS's defaults.
    pub fn sample_text(self) -> &'static str {
        match self {
            Self::English => {
                "Hello! This is VelvetVoice, a tiny text to speech model running entirely on your computer."
            }
            Self::French => {
                "Bonjour le monde. Je suis le TTS de poche de Kyutai. Je suis assez rapide pour fonctionner sur de petits CPU. J'espère que vous m'aimerez."
            }
            Self::German => {
                "Hallo Welt. Ich bin Pocket TTS von Kyutai. Ich bin schnell genug, um auch auf kleinen CPUs zu laufen. Ich hoffe, ich gefalle dir."
            }
            Self::Spanish => {
                "Hola mundo. Soy el Pocket TTS de Kyutai. Soy lo suficientemente rápido para funcionar en pequeñas CPU. Espero que te guste."
            }
            Self::Italian => {
                "Ciao mondo. Sono il Pocket TTS di Kyutai. Sono abbastanza veloce da funzionare su piccole CPU. Spero che ti piacerò."
            }
            Self::Portuguese => {
                "Olá mundo. Eu sou o Pocket TTS da Kyutai. Sou rápido o suficiente para rodar em CPUs pequenas. Espero que você goste de mim."
            }
            Self::Dutch => {
                "Hallo wereld. Ik ben Pocket TTS van Kyutai. Ik ben snel genoeg om op kleine CPU's te draaien. Ik hoop dat je me leuk vindt."
            }
        }
    }

    /// The labels of the model list for this language.
    pub fn model_labels(self) -> Vec<&'static str> {
        match self {
            Self::English => ModelSize::ALL.iter().map(|m| m.label()).collect(),
            _ => vec!["Standard · 219 MB", "High quality · 672 MB, slower"],
        }
    }
}

/// A model to load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelChoice {
    /// A VelvetVoice bundle, English.
    Velvet(ModelSize),
    /// Kyutai's Pocket TTS model for a language other than English; `large` is the 24-layer one.
    Kyutai { language: Language, large: bool },
}

impl ModelChoice {
    pub fn language(self) -> Language {
        match self {
            Self::Velvet(_) => Language::English,
            Self::Kyutai { language, .. } => language,
        }
    }

    /// For the status bar.
    pub fn display_name(self) -> String {
        match self {
            Self::Velvet(ModelSize::Small) => "VelvetVoice small (18M)".to_string(),
            Self::Velvet(ModelSize::Mini) => "VelvetVoice mini (7M)".to_string(),
            Self::Kyutai { language, large } => format!(
                "Kyutai Pocket TTS {}{}",
                language.name(),
                if large { ", 24 layers" } else { "" }
            ),
        }
    }
}

/// Kyutai's models for one language and size, as `pocket_tts/config/<name>.yaml` describes them.
pub struct KyutaiModel {
    /// `french` or `french_24l`: the config's name, and the folder of its files and voices.
    pub name: String,
    pub config: serde_json::Value,
}

/// The configs of `pocket_tts/config` (kyutai-labs/pocket-tts, MIT), converted to JSON.
fn configs() -> &'static serde_json::Map<String, serde_json::Value> {
    static CONFIGS: OnceLock<serde_json::Map<String, serde_json::Value>> = OnceLock::new();
    CONFIGS.get_or_init(|| {
        serde_json::from_str(include_str!("../assets/kyutai_configs.json"))
            .expect("the embedded Kyutai configs are valid JSON")
    })
}

/// Size and SHA-256 of the open weights at the revisions the configs pin.
fn open_weights_checksum(name: &str) -> Option<(u64, &'static str)> {
    const SMALL: u64 = 219_029_196;
    const LARGE: u64 = 672_178_676;
    Some(match name {
        "french" => (
            SMALL,
            "56366cfed6c25bfcd3bf4c61e66e06efaf52e78a5d06e1dcade1c588495bc699",
        ),
        "french_24l" => (
            LARGE,
            "f1d2ac7f063b54b08f8fef5a6c10cd38bc10c3768adaab8c56ab7f7d411ac6e4",
        ),
        "german" => (
            SMALL,
            "9fe42605604832349e3f495177bde56b77ae8fee73b2ed4b63236092ccde7621",
        ),
        "german_24l" => (
            LARGE,
            "78d0155b017a6d1222989af521c60d7df5b4a179fa70ef65ce0379b5a1a59312",
        ),
        "spanish" => (
            SMALL,
            "c4988ff376692f2ab1e85b17350755b08f16e49c0b5f0de8b271efa9abd71de7",
        ),
        "spanish_24l" => (
            LARGE,
            "0e9dcb4dbd3da8a2bd3570e9bd3aeb4f3588164fe357fb19980472457863818f",
        ),
        "italian" => (
            SMALL,
            "16365c43eaabee9b222cd414d6a48f0976b4800a21fe5d55253f645eff7eeb1f",
        ),
        "italian_24l" => (
            LARGE,
            "6a751f14c46c6d623d5bfc105cd816c1b96d37dd4566553032d940187bfd2944",
        ),
        "portuguese" => (
            SMALL,
            "28e20f32515ba8bd0eaec69671f11f8921414fcdc375aa072fa09f46cc1057c5",
        ),
        "portuguese_24l" => (
            LARGE,
            "ce7911fe914d055e55dcb8dcc973f735d9f51d09fe6fec4fe35d80ac2c9d9670",
        ),
        "dutch" => (
            SMALL,
            "59b5c3249ab05e8b5fcb0a296e9b0cb0c0a20da5e1fd28c04bb90b2175612aeb",
        ),
        "dutch_24l" => (
            LARGE,
            "c1b01fcf28b0a20411db2516ec17f26638444ee078cd9759818417debd473828",
        ),
        _ => return None,
    })
}

/// The commit of `kyutai/pocket-tts-without-voice-cloning` with the preset voices of every
/// language, as `get_predefined_voice` in `pocket_tts/utils/utils.py` pins it.
const VOICES_REVISION: &str = "0fc18535ef60b43603130f82832a2b6dbbe6b04b";

/// The voices of Pocket TTS, the same for every language.
pub const PRESET_VOICES: [&str; 27] = [
    "alba",
    "anna",
    "azelma",
    "bill_boerst",
    "caro_davy",
    "charles",
    "cosette",
    "daan",
    "eponine",
    "estelle",
    "eve",
    "fantine",
    "george",
    "giovanni",
    "jane",
    "javert",
    "jean",
    "juergen",
    "lola",
    "marius",
    "mary",
    "michael",
    "paul",
    "peter_yearsley",
    "rafael",
    "stuart_bell",
    "vera",
];

/// The page where the terms for the voice cloning weights are accepted.
pub const KYUTAI_TERMS_URL: &str = "https://huggingface.co/kyutai/pocket-tts";

impl KyutaiModel {
    pub fn new(language: Language, large: bool) -> Result<Self> {
        let name = format!("{}{}", language.code(), if large { "_24l" } else { "" });
        let config = configs()
            .get(&name)
            .with_context(|| format!("no Kyutai model for {}", language.name()))?
            .clone();
        Ok(Self { name, config })
    }

    fn hf_path(&self, pointer: &[&str]) -> Result<HfFile> {
        let mut value = &self.config;
        for key in pointer {
            value = value
                .get(key)
                .with_context(|| format!("the {} config has no {key}", self.name))?;
        }
        HfFile::parse(value.as_str().context("a hf:// path")?)
    }

    /// The weights anyone can download: Mimi's encoder is zeroed, so they cannot clone voices.
    pub fn open_weights(&self) -> Result<(HfFile, Option<(u64, &'static str)>)> {
        Ok((
            self.hf_path(&["weights_path_without_voice_cloning"])?,
            open_weights_checksum(&self.name),
        ))
    }

    /// The weights with voice cloning, in a gated repository: they need a Hugging Face token of
    /// an account that accepted Kyutai's terms.
    pub fn cloning_weights(&self) -> Result<HfFile> {
        self.hf_path(&["weights_path"])
    }

    pub fn tokenizer(&self) -> Result<HfFile> {
        self.hf_path(&["flow_lm", "lookup_table", "tokenizer_path"])
    }

    pub fn voice(&self, name: &str) -> HfFile {
        HfFile {
            repo: "kyutai/pocket-tts-without-voice-cloning".to_string(),
            revision: VOICES_REVISION.to_string(),
            path: format!("languages/{}/embeddings/{name}.safetensors", self.name),
        }
    }
}

/// The LavaSR enhancer, which the VelvetVoice bundles carry, for the Kyutai models.
pub fn lavasr_files() -> [(HfFile, Option<(u64, &'static str)>); 2] {
    let file = |path: &str| HfFile {
        repo: "YatharthS/LavaSR".to_string(),
        revision: "b98dc8be472da45ab7b6346ad7997e1dfeb5911d".to_string(),
        path: format!("enhancer_v2/{path}"),
    };
    [
        (file("config.yaml"), None),
        (
            file("pytorch_model.bin"),
            Some((
                56_316_591,
                "d100db961b2c125d77a52a12215c689e44cd9926a72f117513395b7e25e6de12",
            )),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_language_has_both_kyutai_models() {
        for language in Language::ALL {
            if language == Language::English {
                continue;
            }
            for large in [false, true] {
                let model = KyutaiModel::new(language, large).unwrap();
                let config = crate::engine::config::Config::from_json(model.config.clone())
                    .unwrap_or_else(|e| panic!("{}: {e:#}", model.name));
                assert_eq!(
                    config.flow_lm.transformer.num_layers,
                    if large { 24 } else { 6 }
                );
                assert!(model.open_weights().unwrap().1.is_some(), "{}", model.name);
                assert!(model.cloning_weights().is_ok());
                assert!(model.tokenizer().unwrap().path.ends_with("tokenizer.json"));
            }
        }
    }

    #[test]
    fn languages_parse_from_names_and_codes() {
        assert_eq!(Language::parse("fr"), Some(Language::French));
        assert_eq!(Language::parse("German"), Some(Language::German));
        assert_eq!(Language::parse("es"), Some(Language::Spanish));
        assert_eq!(Language::parse("nl"), Some(Language::Dutch));
        assert_eq!(Language::parse("pt"), Some(Language::Portuguese));
        assert_eq!(Language::parse("klingon"), None);
    }
}
