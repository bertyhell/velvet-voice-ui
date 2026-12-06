//! The model runs on a thread of its own, so the window stays responsive: the UI sends it
//! commands and gets events back.

use crate::catalog::ModelChoice;
use crate::engine::Speech;
use crate::engine::model::VoiceState;
use crate::models::{self, Cloning, Loaded};
use crate::storage::Paths;
use anyhow::{Context, Result};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::time::Instant;

pub enum Command {
    /// Loads a model; `token` is the Hugging Face token for Kyutai's voice cloning weights.
    Load {
        choice: ModelChoice,
        token: Option<String>,
    },
    Generate {
        text: String,
        voice: String,
        hd: bool,
    },
}

pub enum Event {
    /// Loading or downloading the model; `progress` in 0..1 when known.
    Loading {
        text: String,
        progress: Option<f32>,
    },
    ModelReady {
        choice: ModelChoice,
        presets: Vec<String>,
        hd_available: bool,
        cloning: Cloning,
    },
    ModelFailed(String),
    /// A status update while generating, such as a voice being downloaded.
    Note(String),
    GenerateProgress(f32),
    Generated {
        speech: Speech,
        seconds_taken: f32,
        stopped: bool,
    },
    GenerateFailed(String),
}

pub struct Worker {
    tx: Sender<Command>,
    cancel: Arc<AtomicBool>,
}

impl Worker {
    pub fn spawn(paths: Paths, on_event: impl Fn(Event) + Send + 'static) -> Self {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        std::thread::Builder::new()
            .name("engine".into())
            .spawn(move || {
                let mut state = State {
                    paths,
                    loaded: None,
                    token_used: None,
                    voice: None,
                };
                while let Ok(command) = rx.recv() {
                    state.handle(command, &stop, &on_event);
                }
            })
            .expect("cannot start the engine thread");
        Self { tx, cancel }
    }

    pub fn send(&self, command: Command) {
        if matches!(command, Command::Generate { .. }) {
            self.cancel.store(false, Ordering::Relaxed);
        }
        let _ = self.tx.send(command);
    }

    /// Ends the running generation early.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

struct State {
    paths: Paths,
    loaded: Option<Loaded>,
    /// The token the loaded model was loaded with.
    token_used: Option<String>,
    /// The voice of the last generation, by id.
    voice: Option<(String, VoiceState)>,
}

fn message(e: &anyhow::Error) -> String {
    format!("{e:#}")
}

impl State {
    fn handle(&mut self, command: Command, stop: &AtomicBool, on_event: &dyn Fn(Event)) {
        match command {
            Command::Load { choice, token } => match self.load(choice, token, on_event) {
                Ok(()) => {
                    let loaded = self.loaded.as_ref().unwrap();
                    on_event(Event::ModelReady {
                        choice,
                        presets: loaded.engine.preset_names(),
                        hd_available: loaded.engine.has_enhancer(),
                        cloning: loaded.cloning,
                    })
                }
                Err(e) => {
                    log::error!("{e:#}");
                    on_event(Event::ModelFailed(message(&e)))
                }
            },
            Command::Generate { text, voice, hd } => {
                let start = Instant::now();
                match self.generate(&text, &voice, hd, stop, on_event) {
                    Ok(speech) => on_event(Event::Generated {
                        speech,
                        seconds_taken: start.elapsed().as_secs_f32(),
                        stopped: stop.load(Ordering::Relaxed),
                    }),
                    Err(e) => {
                        log::error!("{e:#}");
                        on_event(Event::GenerateFailed(message(&e)))
                    }
                }
            }
        }
    }

    fn load(
        &mut self,
        choice: ModelChoice,
        token: Option<String>,
        on_event: &dyn Fn(Event),
    ) -> Result<()> {
        if let Some(loaded) = &self.loaded
            && loaded.choice == choice
            && (loaded.cloning == Cloning::Available || token == self.token_used)
        {
            return Ok(());
        }
        // Free the memory of the previous model before loading the next one.
        self.loaded = None;
        self.voice = None;
        self.token_used = None;
        let mut last = (String::new(), -1.0f32);
        let start = Instant::now();
        let loaded = models::load(
            &self.paths,
            choice,
            token.as_deref(),
            &mut |text, progress| {
                // Not every megabyte: when the text or the progress moved enough.
                let p = progress.unwrap_or(-1.0);
                let moved = p < 0.0 || last.1 < 0.0 || (p - last.1).abs() >= 0.005 || p >= 1.0;
                if text != last.0 && moved {
                    last = (text.clone(), p);
                    on_event(Event::Loading { text, progress });
                }
            },
        )?;
        log::info!(
            "Loaded {} in {} ms",
            choice.display_name(),
            start.elapsed().as_millis()
        );
        self.loaded = Some(loaded);
        self.token_used = token;
        Ok(())
    }

    fn loaded(&self) -> Result<&Loaded> {
        self.loaded.as_ref().context("the model is not loaded yet")
    }

    fn generate(
        &mut self,
        text: &str,
        voice: &str,
        hd: bool,
        stop: &AtomicBool,
        on_event: &dyn Fn(Event),
    ) -> Result<Speech> {
        if !self.voice.as_ref().is_some_and(|(v, _)| v == voice) {
            let state = self
                .loaded()?
                .voice_state(&self.paths, voice, &mut |text, _| {
                    on_event(Event::Note(text))
                })?;
            self.voice = Some((voice.to_string(), state));
        }
        on_event(Event::Note("Generating speech…".to_string()));
        let loaded = self.loaded()?;
        let (_, state) = self.voice.as_ref().unwrap();
        loaded.engine.synthesize(state, text, hd, stop, &mut |p| {
            on_event(Event::GenerateProgress(p))
        })
    }
}
