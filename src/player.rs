//! Audio playback on a thread of its own, which owns the output stream: some platforms do not let
//! it move between threads.

use std::num::NonZero;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::Duration;

enum Command {
    Play(Vec<f32>, u32),
    Stop,
}

pub struct Player {
    tx: Sender<Command>,
}

impl Player {
    /// `on_state` is called on the player thread with `true` when playback starts and `false` when
    /// it ends, and with an error message when there is no audio output.
    pub fn spawn(on_state: impl Fn(Result<bool, String>) + Send + 'static) -> Self {
        let (tx, rx) = channel();
        std::thread::Builder::new()
            .name("audio".into())
            .spawn(move || run(rx, on_state))
            .expect("cannot start the audio thread");
        Self { tx }
    }

    pub fn play(&self, samples: Vec<f32>, sample_rate: u32) {
        let _ = self.tx.send(Command::Play(samples, sample_rate));
    }

    pub fn stop(&self) {
        let _ = self.tx.send(Command::Stop);
    }
}

fn run(rx: Receiver<Command>, on_state: impl Fn(Result<bool, String>)) {
    // The output is opened on first use, so a machine without audio still runs the app.
    let mut output: Option<(rodio::MixerDeviceSink, rodio::Player)> = None;
    let mut playing = false;
    loop {
        let command = if playing {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(command) => Some(command),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => return,
            }
        } else {
            match rx.recv() {
                Ok(command) => Some(command),
                Err(_) => return,
            }
        };
        match command {
            Some(Command::Play(samples, sample_rate)) => {
                if output.is_none() {
                    match rodio::DeviceSinkBuilder::open_default_sink() {
                        Ok(mut sink) => {
                            sink.log_on_drop(false);
                            let player = rodio::Player::connect_new(sink.mixer());
                            output = Some((sink, player));
                        }
                        Err(e) => {
                            on_state(Err(format!("No audio output available: {e}")));
                            continue;
                        }
                    }
                }
                let (_, player) = output.as_ref().unwrap();
                player.clear();
                let (Some(channels), Some(rate)) = (NonZero::new(1), NonZero::new(sample_rate))
                else {
                    continue;
                };
                player.append(rodio::buffer::SamplesBuffer::new(channels, rate, samples));
                player.play();
                playing = true;
                on_state(Ok(true));
            }
            Some(Command::Stop) => {
                if let Some((_, player)) = &output {
                    player.clear();
                }
                if playing {
                    playing = false;
                    on_state(Ok(false));
                }
            }
            None => {
                if output.as_ref().is_none_or(|(_, player)| player.empty()) {
                    playing = false;
                    on_state(Ok(false));
                }
            }
        }
    }
}
