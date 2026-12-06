//! A small command line next to the window, for scripts and headless machines. It shares the
//! models, trained voices and settings of the app.

use crate::catalog::{Language, ModelChoice};
use crate::engine;
use crate::models::{self, Cloning, Loaded};
use crate::storage::{self, ModelSize, Paths, Settings};
use anyhow::{Context, Result, bail};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

const HELP: &str = "\
VelvetVoice: text to speech on your computer.

Run without arguments to open the window. Command line:

  velvet-voice say --text TEXT [--voice VOICE] [--out FILE.wav] [MODEL] [--no-hd]
      Speaks TEXT into a WAV file (default: speech.wav). VOICE is a preset (alba, estelle,
      ...), the name of a trained voice, or an audio file to clone on the fly.
  velvet-voice train --name NAME --file SAMPLE [MODEL]
      Trains a voice from a recording (MP3, WAV, FLAC, OGG, M4A) and saves it.
  velvet-voice voices [MODEL]
      Lists the preset and trained voices.
  velvet-voice --help

MODEL options (default: the language and model last used in the window):
  --language LANG              english, french, german, spanish, italian, portuguese or dutch
                               (or en, fr, de, es, it, pt, nl)
  --model small|mini           the VelvetVoice model, for English
  --quality standard|high      Kyutai's 6- or 24-layer model, for the other languages

Trained voices in languages other than English need Kyutai's voice cloning weights: accept
the terms at https://huggingface.co/kyutai/pocket-tts, then set HF_TOKEN or log in with
`hf auth login`.
";

struct Args {
    command: String,
    options: Vec<(String, Option<String>)>,
}

impl Args {
    fn parse(args: &[String]) -> Result<Self> {
        let mut iter = args.iter().peekable();
        let command = iter.next().cloned().unwrap_or_default();
        let mut options = Vec::new();
        while let Some(arg) = iter.next() {
            let Some(name) = arg.strip_prefix("--") else {
                bail!("unexpected argument {arg:?}, see --help")
            };
            let value = match iter.peek() {
                Some(v) if !v.starts_with("--") => iter.next().cloned(),
                _ => None,
            };
            options.push((name.to_string(), value));
        }
        Ok(Self { command, options })
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.options
            .iter()
            .find(|(n, _)| n == name)
            .and_then(|(_, v)| v.as_deref())
    }

    fn flag(&self, name: &str) -> bool {
        self.options.iter().any(|(n, _)| n == name)
    }

    fn model(&self, default: ModelSize) -> Result<ModelSize> {
        match self.get("model") {
            None => Ok(default),
            Some("small") => Ok(ModelSize::Small),
            Some("mini") => Ok(ModelSize::Mini),
            Some(other) => bail!("unknown model {other:?}: use small or mini"),
        }
    }
}

#[cfg(windows)]
fn attach_console() {
    // The release build has no console of its own: print to the one it was started from.
    unsafe {
        windows_sys::Win32::System::Console::AttachConsole(
            windows_sys::Win32::System::Console::ATTACH_PARENT_PROCESS,
        );
    }
}

#[cfg(not(windows))]
fn attach_console() {}

fn model_choice(args: &Args, settings: &Settings) -> Result<ModelChoice> {
    let language = match args.get("language") {
        Some(name) => Language::parse(name).with_context(|| {
            format!("unknown language {name:?}: use english, french, german, spanish, italian, portuguese or dutch")
        })?,
        None => settings.language,
    };
    Ok(match language {
        Language::English => ModelChoice::Velvet(args.model(settings.model)?),
        language => ModelChoice::Kyutai {
            language,
            large: match args.get("quality") {
                None => settings.large,
                Some("standard") => false,
                Some("high") => true,
                Some(other) => bail!("unknown quality {other:?}: use standard or high"),
            },
        },
    })
}

fn load(paths: &Paths, choice: ModelChoice) -> Result<Loaded> {
    let token = storage::find_token();
    let mut last = String::new();
    let loaded = models::load(paths, choice, token.as_deref(), &mut |text, _| {
        if text != last {
            eprint!("\r{text:<72}");
            last = text;
        }
    });
    if !last.is_empty() {
        eprintln!();
    }
    let loaded = loaded?;
    if let Some(why) = loaded.cloning.explanation(loaded.language()) {
        log::debug!("{why}");
    }
    Ok(loaded)
}

pub fn run(args: &[String]) -> Result<()> {
    attach_console();
    let args = Args::parse(args)?;
    let paths = Paths::new()?;
    let settings = Settings::load(&paths);
    match args.command.as_str() {
        "say" => {
            let text = args.get("text").context("--text is required")?;
            let loaded = load(&paths, model_choice(&args, &settings)?)?;
            let language = loaded.language();
            let voice = match args.get("voice") {
                Some(voice) => voice.to_string(),
                None => settings
                    .voice(language)
                    .and_then(|id| id.strip_prefix("preset:"))
                    .unwrap_or(language.default_voice())
                    .to_string(),
            };
            let report = &mut |text: String, _| eprintln!("{text}");
            let state = if loaded.engine.preset_names().contains(&voice) {
                loaded.voice_state(&paths, &format!("preset:{voice}"), report)?
            } else if let Some(custom) = storage::list_custom_voices(&paths)
                .into_iter()
                .find(|v| v.meta.name.eq_ignore_ascii_case(&voice) || v.id == voice)
            {
                loaded.custom_voice_state(&custom)?
            } else if PathBuf::from(&voice).is_file() {
                if let Some(why) = loaded.cloning.explanation(language) {
                    bail!("{why}")
                }
                let (audio, sr) = engine::audio::audio_read(&PathBuf::from(&voice))?;
                loaded.engine.clone_voice(audio, sr)?
            } else {
                bail!("unknown voice {voice:?}, see `velvet-voice voices`")
            };
            let start = std::time::Instant::now();
            let speech = loaded.engine.synthesize(
                &state,
                text,
                !args.flag("no-hd"),
                &AtomicBool::new(false),
                &mut |_| {},
            )?;
            let out = PathBuf::from(args.get("out").unwrap_or("speech.wav"));
            engine::audio::write_wav(&out, &speech.samples, speech.sample_rate)?;
            eprintln!(
                "Wrote {} ({:.1} s at {} Hz, generated in {:.1} s)",
                out.display(),
                speech.seconds(),
                speech.sample_rate,
                start.elapsed().as_secs_f32()
            );
        }
        "train" => {
            let name = args.get("name").context("--name is required")?;
            let file = PathBuf::from(args.get("file").context("--file is required")?);
            let loaded = load(&paths, model_choice(&args, &settings)?)?;
            let (voice, state) = loaded.train(&paths, name, &file)?;
            eprintln!(
                "Trained \"{}\" ({:.0} s sample).",
                voice.meta.name, voice.meta.seconds
            );
            if state.is_none()
                && let Some(why) = loaded.cloning.explanation(loaded.language())
            {
                eprintln!("It works in English now. {why}");
            }
        }
        "voices" => {
            let loaded = load(&paths, model_choice(&args, &settings)?)?;
            println!(
                "{}: {}",
                loaded.choice.display_name(),
                loaded.engine.preset_names().join(", ")
            );
            let custom = storage::list_custom_voices(&paths);
            if custom.is_empty() {
                println!("Trained: none");
            }
            for voice in custom {
                let usable = loaded.cloning == Cloning::Available
                    || storage::has_state(&voice, &loaded.engine.model_name);
                println!(
                    "Trained: {} (from {}){}",
                    voice.meta.name,
                    voice.meta.source_file,
                    if usable {
                        ""
                    } else {
                        ", needs the voice cloning weights"
                    }
                );
            }
        }
        "--help" | "-h" | "help" => print!("{HELP}"),
        other => bail!("unknown command {other:?}\n\n{HELP}"),
    }
    Ok(())
}
