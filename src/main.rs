// No console window next to the app on Windows, in release builds.
#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

mod catalog;
mod cli;
mod download;
mod engine;
mod models;
mod player;
mod storage;
mod update;
mod worker;

use catalog::Language;
use models::{Cloning, preset_label};
use player::Player;
use slint::{ComponentHandle, ModelRc, SharedString, VecModel};
use std::cell::RefCell;
use std::path::PathBuf;
use storage::{Paths, Settings};
use worker::{Command, Event, Worker};

slint::include_modules!();

/// The state of the window, on the UI thread.
struct App {
    ui: slint::Weak<AppWindow>,
    paths: Paths,
    settings: Settings,
    /// The voice ids of the voice list, in order.
    voice_ids: Vec<String>,
    presets: Vec<String>,
    model_ready: bool,
    /// Whether the loaded model can use trained voices.
    cloning: Cloning,
    speech: Option<engine::Speech>,
    worker: Worker,
    player: Player,
    /// The newer release found by "Check for updates".
    release: Option<update::Release>,
    /// The program to start after an update is installed.
    updated: Option<PathBuf>,
}

thread_local! {
    static APP: RefCell<Option<App>> = const { RefCell::new(None) };
}

/// Runs `f` with the app state. A call made while the state is already in use (a UI callback
/// fired from inside another one) runs on the next turn of the event loop instead.
fn with_app(f: impl FnOnce(&mut App, &AppWindow) + 'static) {
    APP.with(|cell| {
        let Ok(mut app) = cell.try_borrow_mut() else {
            slint::Timer::single_shot(std::time::Duration::ZERO, move || with_app(f));
            return;
        };
        let Some(app) = app.as_mut() else { return };
        let Some(ui) = app.ui.upgrade() else { return };
        f(app, &ui);
    });
}

impl App {
    fn save_settings(&self) {
        if let Err(e) = self.settings.save(&self.paths) {
            log::warn!("cannot save the settings: {e:#}");
        }
    }

    fn language(&self) -> Language {
        self.settings.language
    }

    fn default_voice(&self) -> String {
        format!("preset:{}", self.language().default_voice())
    }

    fn selected_voice(&self) -> String {
        self.settings
            .voice(self.language())
            .map(str::to_string)
            .unwrap_or_else(|| self.default_voice())
    }

    /// Rebuilds the voice list (trained voices first, when the model can use them, then the
    /// presets), selecting the last voice used in this language.
    fn refresh_voices(&mut self, ui: &AppWindow) {
        let custom = storage::list_custom_voices(&self.paths);
        let mut ids = Vec::new();
        let mut names: Vec<SharedString> = Vec::new();
        if self.cloning == Cloning::Available {
            for voice in &custom {
                ids.push(format!("custom:{}", voice.id));
                names.push(format!("★ {}", voice.meta.name).into());
            }
        }
        for preset in &self.presets {
            ids.push(format!("preset:{preset}"));
            names.push(preset_label(preset).into());
        }
        let mut selected = self.selected_voice();
        if self.model_ready && !ids.contains(&selected) {
            let fallback = self.default_voice();
            selected = if ids.contains(&fallback) {
                fallback
            } else {
                ids.first().cloned().unwrap_or_default()
            };
            let language = self.language();
            self.settings.set_voice(language, Some(selected.clone()));
            self.save_settings();
        }
        let index = ids.iter().position(|id| *id == selected).unwrap_or(0);
        self.voice_ids = ids;
        ui.set_voice_names(ModelRc::new(VecModel::from(names)));
        ui.set_voice_index(index as i32);
    }

    fn select_voice(&mut self, ui: &AppWindow, id: String) {
        let language = self.language();
        self.settings.set_voice(language, Some(id));
        self.save_settings();
        self.refresh_voices(ui);
    }

    /// The model list of the current language.
    fn show_language(&self, ui: &AppWindow) {
        let language = self.language();
        let labels: Vec<SharedString> = language
            .model_labels()
            .into_iter()
            .map(SharedString::from)
            .collect();
        ui.set_model_names(ModelRc::new(VecModel::from(labels)));
        ui.set_model_index(self.settings.model_index() as i32);
        ui.set_language_index(language.index() as i32);
    }

    fn load_model(&mut self, ui: &AppWindow) {
        self.model_ready = false;
        ui.set_model_ready(false);
        ui.set_status_error(false);
        ui.set_status_busy(true);
        ui.set_status_progress(-1.0);
        ui.set_status_text("Loading the model…".into());
        self.worker.send(Command::Load {
            choice: self.settings.model_choice(),
            token: storage::find_token(),
        });
    }

    fn handle(&mut self, ui: &AppWindow, event: Event) {
        match event {
            Event::Loading { text, progress } => {
                ui.set_status_busy(true);
                ui.set_status_error(false);
                ui.set_status_progress(progress.unwrap_or(-1.0));
                ui.set_status_text(text.into());
            }
            Event::ModelReady {
                choice,
                presets,
                hd_available,
                cloning,
            } => {
                self.model_ready = true;
                self.presets = presets;
                self.cloning = cloning;
                ui.set_model_ready(true);
                ui.set_hd_available(hd_available);
                ui.set_status_busy(false);
                ui.set_status_error(false);
                ui.set_status_text(
                    format!(
                        "Ready · {} · runs locally on this computer",
                        choice.display_name()
                    )
                    .into(),
                );
                if let Some(why) = cloning.explanation(choice.language()) {
                    log::info!("{why}");
                }
                self.refresh_voices(ui);
            }
            Event::ModelFailed(message) => {
                ui.set_status_busy(false);
                ui.set_status_error(true);
                ui.set_status_text(
                    format!("Could not load the model: {message}. Pick a model to retry.").into(),
                );
            }
            Event::Note(text) => ui.set_status_text(text.into()),
            Event::GenerateProgress(progress) => {
                ui.set_generate_progress(progress);
            }
            Event::Generated {
                speech,
                seconds_taken,
                stopped,
            } => {
                ui.set_generating(false);
                if speech.samples.is_empty() {
                    ui.set_status_text("Stopped.".into());
                    return;
                }
                ui.set_has_audio(true);
                ui.set_audio_info(
                    format!(
                        "{:.1} s · {} kHz",
                        speech.seconds(),
                        speech.sample_rate / 1000
                    )
                    .into(),
                );
                ui.set_status_error(false);
                ui.set_status_text(
                    if stopped {
                        format!("Stopped after {:.1} s of audio.", speech.seconds())
                    } else {
                        format!(
                            "Generated {:.1} s of audio in {:.1} s ({:.0}× faster than real time).",
                            speech.seconds(),
                            seconds_taken,
                            speech.seconds() / seconds_taken.max(1e-3)
                        )
                    }
                    .into(),
                );
                self.player.play(speech.samples.clone(), speech.sample_rate);
                self.speech = Some(speech);
            }
            Event::GenerateFailed(message) => {
                ui.set_generating(false);
                ui.set_status_error(true);
                ui.set_status_text(format!("Generation failed: {message}").into());
            }
        }
    }

    fn update_checked(&mut self, ui: &AppWindow, result: anyhow::Result<update::Check>) {
        match result {
            Ok(update::Check::Latest) => {
                ui.set_update_state(UpdateState::Latest);
                ui.set_update_message("You have the newest version.".into());
            }
            Ok(update::Check::Available(release)) => {
                let manual = !update::can_install();
                ui.set_update_state(UpdateState::Available);
                ui.set_update_version(release.version.clone().into());
                ui.set_update_manual(manual);
                ui.set_update_message(
                    if manual {
                        format!(
                            "Version {} is out. This copy is in a folder the app cannot write to \
                             (installed with the .deb package, or by an administrator): get the new \
                             version from the download page.",
                            release.version
                        )
                    } else {
                        format!(
                            "Version {} is out: a {:.0} MB download that replaces this copy.",
                            release.version,
                            release.size as f64 / 1e6
                        )
                    }
                    .into(),
                );
                self.release = Some(release);
            }
            Ok(update::Check::NoBuild { version }) => update_failed(
                ui,
                format!(
                    "Version {version} is out, but has no {} to update to yet.",
                    update::asset_name().unwrap_or("package for this computer")
                ),
            ),
            Err(e) => {
                log::warn!("{e:#}");
                update_failed(ui, format!("Could not check for updates: {e:#}"));
            }
        }
    }
}

fn update_failed(ui: &AppWindow, message: String) {
    ui.set_update_state(UpdateState::Failed);
    ui.set_update_message(message.into());
}

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("warn,velvet_voice=info"),
    )
    .init();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    xn::set_num_threads(threads.clamp(1, 8));

    let args: Vec<String> = std::env::args().skip(1).collect();
    if !args.is_empty() {
        return cli::run(&args);
    }

    let paths = Paths::new()?;
    let settings = Settings::load(&paths);
    let ui = AppWindow::new()?;
    // Matches the desktop file on Linux, so the window gets its icon and name there.
    slint::set_xdg_app_id("velvet-voice")?;

    let language_names: Vec<SharedString> =
        Language::ALL.iter().map(|l| l.label().into()).collect();
    ui.set_language_names(ModelRc::new(VecModel::from(language_names)));
    ui.set_hd(settings.hd);
    ui.set_version(update::VERSION.into());
    ui.set_text(
        settings
            .last_text
            .clone()
            .unwrap_or_else(|| settings.language.sample_text().to_string())
            .into(),
    );

    let weak = ui.as_weak();
    let worker = Worker::spawn(paths.clone(), move |event| {
        let _ = slint::invoke_from_event_loop(move || {
            with_app(move |app, ui| app.handle(ui, event));
        });
    });
    let player = Player::spawn(move |state| {
        let _ = slint::invoke_from_event_loop(move || {
            with_app(move |_, ui| match state {
                Ok(playing) => ui.set_playing(playing),
                Err(message) => {
                    ui.set_playing(false);
                    ui.set_status_error(true);
                    ui.set_status_text(message.into());
                }
            });
        });
    });

    APP.with(|app| {
        *app.borrow_mut() = Some(App {
            ui: weak,
            paths,
            settings,
            voice_ids: Vec::new(),
            presets: Vec::new(),
            model_ready: false,
            cloning: Cloning::Available,
            speech: None,
            worker,
            player,
            release: None,
            updated: None,
        })
    });

    ui.on_language_selected(|index| {
        with_app(move |app, ui| {
            let previous = app.language();
            let language = Language::from_index(index);
            if language == previous && app.model_ready {
                return;
            }
            // The sample text follows the language, unless it was edited.
            let text = ui.get_text();
            if text.trim().is_empty() || text == previous.sample_text() {
                ui.set_text(language.sample_text().into());
                app.settings.last_text = None;
            }
            app.settings.language = language;
            app.save_settings();
            app.show_language(ui);
            app.load_model(ui);
        })
    });

    ui.on_model_selected(|index| {
        with_app(move |app, ui| {
            app.settings.set_model_index(index);
            app.save_settings();
            app.load_model(ui);
        })
    });

    ui.on_voice_selected(|index| {
        with_app(move |app, ui| {
            if let Some(id) = app.voice_ids.get(index.max(0) as usize).cloned() {
                app.select_voice(ui, id);
            }
        })
    });

    ui.on_hd_toggled(|hd| {
        with_app(move |app, _| {
            app.settings.hd = hd;
            app.save_settings();
        })
    });

    ui.on_generate(|| {
        with_app(move |app, ui| {
            let text = ui.get_text().to_string();
            if text.trim().is_empty() || !app.model_ready {
                return;
            }
            app.settings.last_text = Some(text.clone());
            app.save_settings();
            app.player.stop();
            ui.set_generating(true);
            ui.set_generate_progress(0.0);
            ui.set_status_error(false);
            ui.set_status_text("Generating speech…".into());
            app.worker.send(Command::Generate {
                text,
                voice: app.selected_voice(),
                hd: ui.get_hd() && ui.get_hd_available(),
            });
        })
    });

    ui.on_stop_generation(|| with_app(move |app, _| app.worker.cancel()));

    ui.on_toggle_playback(|| {
        with_app(move |app, ui| {
            if ui.get_playing() {
                app.player.stop();
            } else if let Some(speech) = &app.speech {
                app.player.play(speech.samples.clone(), speech.sample_rate);
            }
        })
    });

    ui.on_save_audio(|| {
        let _ = slint::spawn_local(async move {
            let Some(file) = rfd::AsyncFileDialog::new()
                .set_title("Save speech")
                .add_filter("WAV audio", &["wav"])
                .set_file_name("velvetvoice.wav")
                .save_file()
                .await
            else {
                return;
            };
            let mut path = file.path().to_path_buf();
            if path.extension().is_none() {
                path.set_extension("wav");
            }
            with_app(move |app, ui| {
                let Some(speech) = &app.speech else { return };
                match engine::audio::write_wav(&path, &speech.samples, speech.sample_rate) {
                    Ok(()) => {
                        ui.set_status_error(false);
                        ui.set_status_text(format!("Saved {}", path.display()).into());
                    }
                    Err(e) => {
                        ui.set_status_error(true);
                        ui.set_status_text(format!("Could not save: {e:#}").into());
                    }
                }
            });
        });
    });

    ui.on_check_update(|| {
        with_app(move |app, ui| {
            app.release = None;
            ui.set_update_state(UpdateState::Checking);
            ui.set_update_message("".into());
            std::thread::spawn(|| {
                let result = update::check();
                let _ = slint::invoke_from_event_loop(move || {
                    with_app(move |app, ui| app.update_checked(ui, result));
                });
            });
        })
    });

    ui.on_install_update(|| {
        with_app(move |app, ui| {
            let Some(release) = app.release.clone() else {
                return;
            };
            ui.set_update_state(UpdateState::Downloading);
            ui.set_update_progress(-1.0);
            ui.set_update_message(format!("Downloading version {}…", release.version).into());
            std::thread::spawn(move || {
                let result = update::install(&release, &mut |done, total| {
                    let version = release.version.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        with_app(move |_, ui| {
                            ui.set_update_progress(if total > 0 {
                                done as f32 / total as f32
                            } else {
                                -1.0
                            });
                            ui.set_update_message(
                                format!(
                                    "Downloading version {version}… {:.0} / {:.0} MB",
                                    done as f64 / 1e6,
                                    total as f64 / 1e6
                                )
                                .into(),
                            );
                        })
                    });
                });
                let version = release.version;
                let _ = slint::invoke_from_event_loop(move || {
                    with_app(move |app, ui| match result {
                        Ok(exe) => {
                            app.updated = Some(exe);
                            ui.set_update_state(UpdateState::Ready);
                            ui.set_update_message(
                                format!("Version {version} is installed. Restart to use it.")
                                    .into(),
                            );
                        }
                        Err(e) => {
                            log::error!("{e:#}");
                            update_failed(ui, format!("The update failed: {e:#}"));
                        }
                    })
                });
            });
        })
    });

    ui.on_restart_app(|| {
        with_app(move |app, ui| {
            let Some(exe) = &app.updated else { return };
            match update::start(exe) {
                Ok(()) => {
                    let _ = slint::quit_event_loop();
                }
                Err(e) => update_failed(ui, format!("{e:#}. Start the app again yourself.")),
            }
        })
    });

    ui.on_open_download_page(|| {
        if let Err(e) = update::open_download_page() {
            log::warn!("{e:#}");
            with_app(move |_, ui| {
                ui.set_update_message(
                    format!("Cannot open a browser: go to {}", update::DOWNLOAD_PAGE).into(),
                )
            });
        }
    });

    with_app(move |app, ui| {
        app.show_language(ui);
        app.refresh_voices(ui);
        app.load_model(ui);
    });

    ui.run()?;
    APP.with(|app| app.borrow_mut().take());
    Ok(())
}
