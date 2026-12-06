# VelvetVoice UI

A small desktop app for **text to speech** with the
[VelvetVoice](https://huggingface.co/YatharthS/VelvetVoice) model, written in Rust and
[Slint](https://slint.dev). Type some text, pick a voice and press **Generate speech**. From the
command line you can also clone a voice of your own from a short recording.

**[Download VelvetVoice for Windows, macOS or Linux](https://bertyhell.github.io/velvet-voice-ui/)**

![The VelvetVoice UI window](docs/screenshot.png)

It speaks **English, French, German, Spanish, Italian, Portuguese and Dutch**. English uses
VelvetVoice; the other languages use [Kyutai's Pocket TTS](https://github.com/kyutai-labs/pocket-tts)
models, which VelvetVoice is built on.

It is one self-contained program. There is no Python, PyTorch or ONNX runtime to install: the models
(pocket-tts flow LM, Mimi codec and the LavaSR 48 kHz enhancer) run in plain Rust on the CPU.

## Examples

Made with `velvet-voice say`, HD 48 kHz on, the default model of each language and its native
voice:

| Language | Voice | Model | Listen |
| --- | --- | --- | --- |
| English | Alba | VelvetVoice Small | [english.wav](docs/examples/english.wav) |
| Dutch | Daan | Kyutai Standard | [dutch.wav](docs/examples/dutch.wav) |
| French | Estelle | Kyutai Standard | [french.wav](docs/examples/french.wav) |
| German | Juergen | Kyutai Standard | [german.wav](docs/examples/german.wav) |
| Spanish | Lola | Kyutai Standard | [spanish.wav](docs/examples/spanish.wav) |
| Italian | Giovanni | Kyutai Standard | [italian.wav](docs/examples/italian.wav) |
| Portuguese | Rafael | Kyutai Standard | [portuguese.wav](docs/examples/portuguese.wav) |

The English example says "Hello! This voice was made by VelvetVoice, entirely on my own computer.
No cloud, no Python, just one small program." The others say the same in their language, without
the name.

Like all audio made with these models, the examples need CC-BY-4.0 credit when you reuse them:
VelvetVoice by YatharthS for English, Pocket TTS by Kyutai for the other languages.

## Download

The [download page](https://bertyhell.github.io/velvet-voice-ui/) picks the right file for your
computer. Every [release](https://github.com/bertyhell/velvet-voice-ui/releases/latest) has:

| Platform | File | Install |
| --- | --- | --- |
| Windows 10 and 11, 64-bit | `VelvetVoice-windows-x64.exe` | None: it is the program. Keep it anywhere and run it. |
| macOS 11 or later, Apple silicon and Intel | `VelvetVoice-macos.dmg` | Open it and drag VelvetVoice to Applications. |
| Ubuntu, Debian, Mint, 64-bit | `VelvetVoice-linux-amd64.deb` | Open it with the software installer, or `sudo apt install ./VelvetVoice-linux-amd64.deb`. |
| Any Linux, 64-bit | `VelvetVoice-linux-x86_64.tar.gz` | Unpack it and run `velvet-voice`. The desktop file and icon are next to it. |

`SHA256SUMS` lists the checksum of each file.

- **macOS**: the app is not notarized. The first time, macOS says it cannot check it: open System
  Settings → Privacy & Security and choose **Open Anyway**.
- **Windows**: SmartScreen may warn about an unrecognized app. Choose **More info**, then **Run
  anyway**.

To update, open the **(i)** at the right of the tab bar and press **Check for updates** (see
[Updates](#updates)).

## Features

- **Generate**
  - Pick a **language**, then type text and pick one of the 27 preset voices or one of your
    trained voices.
  - Choose the model: for English *Small* (18M, best quality) or *Mini* (7M, fastest); for the
    other languages *Standard* or *High quality* (24 layers, slower).
  - Optional **HD 48 kHz** output through the LavaSR enhancer.
  - Play the result, stop it, or save it as a WAV file.
  - Generation is faster than real time on an ordinary laptop: about 15× for VelvetVoice small,
    about 8× for the standard models of the other languages and 3 to 4× for the high quality ones
    (with HD on).
- **Voice training** on the command line, with
  `velvet-voice train --name NAME --file SAMPLE`.
  - The recording can be MP3, WAV, FLAC, OGG Vorbis or M4A/AAC. 5 to 30 seconds of clear speech
    from one person works best. Anything longer than 30 seconds is cut, and at least 2 seconds are
    needed.
  - The new voice appears in the window's voice list, marked ★, in every language whose model can
    clone voices (see [Languages](#languages)).
- **About**: the **(i)** at the right of the tab bar shows the version, the models' CC-BY
  attribution and the Slint credit. It also checks for a new release and installs it.
- **Remembers you**
  - Trained voices are stored on disk.
  - The language, the last voice of each language, the model, the HD setting and the last text come
    back the next time you start the app.

### About "training"

VelvetVoice clones voices **zero-shot**: no weights are changed. `train` encodes your
recording with the Mimi codec and runs it through the model as a voice prompt. The result (the
model's attention cache after hearing your voice) is saved, so using the voice later costs nothing
extra. It takes a second or two, not hours.

The saved state belongs to one model. The prepared 24 kHz reference is kept next to it, so when you
switch to another model or language the voice is rebuilt for it automatically. A voice trained from
an English recording can speak French, and the other way around.

Only clone voices you have the right to use.

## Languages

| Language | Model | Voice training |
| --- | --- | --- |
| English | VelvetVoice (YatharthS) | always |
| French, German, Spanish, Italian, Portuguese, Dutch | Kyutai Pocket TTS, one model per language | with Kyutai's voice cloning weights |

The 27 preset voices exist in every language. Each language starts with its native speaker
(Estelle in French, Juergen in German, Lola in Spanish, Giovanni in Italian, Rafael in Portuguese,
Daan in Dutch); the others speak the language with their own voice.

Kyutai publishes its models in two versions. The open one, which the app downloads by default,
has the voice encoder removed: the preset voices work, trained voices do not. The version with
voice cloning is gated behind Kyutai's terms on Hugging Face. To use trained voices in these
languages:

1. Sign in on Hugging Face and accept the terms at <https://huggingface.co/kyutai/pocket-tts>.
2. Create an access token with Read access at <https://huggingface.co/settings/tokens>.
3. Set `HF_TOKEN` to it before you start the app, or log in with `hf auth login`: the app finds
   the token of the Hugging Face tools.

The app then downloads the model with voice cloning in place of the open one. The token is sent
only to huggingface.co (or the `HF_ENDPOINT` mirror you set), never to the download servers it
redirects to, and only to fetch Kyutai's gated weights.

A voice trained while such a language is picked without the cloning weights is still saved: it
works in English straight away, and in the other languages once the cloning weights are there.

## First run

Each model is downloaded once from the Hugging Face Hub, the first time it is used, pinned to a
fixed revision. The models are checked against a SHA-256 checksum.

| Model | Size |
| --- | --- |
| VelvetVoice Small (English, default) | 278 MB |
| VelvetVoice Mini (English) | 151 MB |
| Kyutai Standard, per language | 219 MB |
| Kyutai High quality, per language | 672 MB, needs about 2 GB of memory |
| LavaSR enhancer, for HD in the languages other than English | 56 MB, once |
| Kyutai preset voice, when first used | 6 to 8 MB each |

After that the app works offline. To download through a mirror, set `HF_ENDPOINT` as with the
Hugging Face tools.

The bundle is a PyTorch file. The app reads it with its own small unpickler, which only accepts
plain data and tensors: it never runs code from the file.

## Where things are stored

| | Linux | Windows | macOS |
| --- | --- | --- | --- |
| Models | `~/.local/share/velvetvoiceui/models` | `%LOCALAPPDATA%\VelvetVoice UI\data\models` | `~/Library/Application Support/VelvetVoice-UI/models` |
| Trained voices | `~/.local/share/velvetvoiceui/voices` | `%APPDATA%\VelvetVoice UI\data\voices` | `~/Library/Application Support/VelvetVoice-UI/voices` |
| Settings | `~/.config/velvetvoiceui/settings.json` | `%APPDATA%\VelvetVoice UI\config\settings.json` | `~/Library/Application Support/VelvetVoice-UI/settings.json` |

The models folder holds the VelvetVoice bundles, `kyutai/<language>/` (weights, tokenizer and the
preset voices used so far) and `lavasr/`. Delete any of them to free space: they are downloaded
again when needed.

On Linux, `XDG_DATA_HOME` and `XDG_CONFIG_HOME` are respected.

Each trained voice is a folder `voices/<id>/` containing:

- `meta.json`: the name, the source file and the length.
- `reference.wav`: the prepared 24 kHz mono reference.
- `state-<model>.safetensors`: the voice state for each model it was used with (`18m`, `7m`,
  `kyutai-french`, …).

## Updates

The app never looks for updates by itself. In the **(i)** popup, **Check for updates** asks GitHub
for the latest release of this repository. When it is newer, the button becomes **Update to version
x.y.z**:

1. The app downloads the file for your platform from the release: the `.exe` on Windows, the
   `.tar.gz` on Linux, the `.dmg` on macOS.
2. It checks the file against the release's `SHA256SUMS`.
3. It puts the new version in place of this copy. On macOS it swaps the whole `VelvetVoice.app`.
4. **Restart now** starts the new version.

Models, voices and settings are kept. The update needs write access to the folder the app is in.
A copy installed from the `.deb` package, or by an administrator, cannot replace itself. The
button then reads **Download version x.y.z** and opens the download page.

## Building

You need [Rust](https://rustup.rs) 1.96 or newer. You also need **CMake** and a
**C++ compiler**, because the SentencePiece tokenizer is compiled from source and linked
statically. The rest depends on the platform.

### Linux

Debian / Ubuntu:

```bash
sudo apt install build-essential cmake pkg-config libasound2-dev libfontconfig1-dev libxkbcommon-dev
```

Fedora:

```bash
sudo dnf install gcc-c++ cmake pkgconf-pkg-config alsa-lib-devel fontconfig-devel libxkbcommon-devel
```

The app runs on both X11 and Wayland. The file dialogs use the XDG desktop portal, which every
mainstream desktop provides.

### Windows

Install the **Visual Studio Build Tools** with the "Desktop development with C++" workload. Keep
"C++ CMake tools for Windows" ticked in it, or install [CMake](https://cmake.org/download/)
separately. Then build from a normal terminal. The release build is a windowed program with no
console window. When it is started from a terminal with arguments, the command line still prints
there.

### macOS

```bash
xcode-select --install
brew install cmake
```

For faster matrix products on macOS, build with Apple's Accelerate framework:

```bash
cargo build --release --features accelerate
```

### Build and run

```bash
cargo run --release
```

The binary is `target/release/velvet-voice` (`velvet-voice.exe` on Windows). It only needs the
platform's usual system libraries, so you can copy it anywhere.

For a little more speed on the machine you build on (the binary then won't run on older CPUs):

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

Debug builds work too. Dependencies, the model among them, are always compiled with
optimizations, so only HD enhancement is noticeably slower.

## Command line

The same binary has a small command line for scripts. It uses the same models, voices and settings
as the window:

```text
velvet-voice say --text TEXT [--voice VOICE] [--out FILE.wav] [MODEL] [--no-hd]
velvet-voice train --name NAME --file SAMPLE [MODEL]
velvet-voice voices [MODEL]
velvet-voice --help

MODEL: [--language LANG] [--model small|mini] [--quality standard|high]
```

`--language` takes `english`, `french`, `german`, `spanish`, `italian`, `portuguese` or `dutch`, or
their two-letter codes. `--model` picks the VelvetVoice model for English, `--quality` Kyutai's
model for the other languages. Without them, the language and model last used in the window apply.

`--voice` takes a preset (`alba`, `estelle`, `jean`, …), the name of a trained voice, or an audio
file to clone on the fly.

```bash
velvet-voice say --language fr --text "Bonjour tout le monde." --out bonjour.wav
```

Set `RUST_LOG=velvet_voice=debug` for more logging.

## How it works

| Part | Where |
| --- | --- |
| Window, About popup, status bar | `ui/app.slint` |
| UI state and callbacks | `src/main.rs` |
| Languages, models and their pinned files | `src/catalog.rs`, `assets/kyutai_configs.json` |
| Loading a model, getting voices, training | `src/models.rs` |
| Model thread for the window | `src/worker.rs` |
| Audio playback thread (rodio) | `src/player.rs` |
| Hub download with checksum and optional token | `src/download.rs` |
| Checking for and installing a new release | `src/update.rs` |
| Desktop file, macOS `Info.plist`, Windows icon | `packaging/` |
| Download page (GitHub Pages) | `docs/index.html` |
| Continuous integration and releases | `.github/workflows/` |
| Settings, trained voices, finding the Hugging Face token | `src/storage.rs` |
| Safe reader for the `.pt` bundle | `src/engine/torch_pt.rs`, `src/engine/bundle.rs` |
| pocket-tts flow LM and Mimi, through the [`ptts`](https://github.com/gabrieldemarmiesse/xn-ptts) crate | `src/engine/model.rs` |
| Text splitting and tokenizer, adapted from pocket-tts | `src/engine/text.rs`, `src/engine/tokenizer.rs` |
| LavaSR (Vocos) 24 → 48 kHz enhancer, plain Rust | `src/engine/lavasr.rs` |

Run the tests with `cargo test --release`.

## Releasing

GitHub Actions builds every push on Linux, Windows and macOS (`.github/workflows/ci.yml`). To
publish a release:

1. Set the new `version` in `Cargo.toml` and run `cargo build`, which updates `Cargo.lock`.
2. Commit the change.
3. Tag the commit and push the tag:

   ```bash
   git tag v0.2.0
   git push origin v0.2.0
   ```

`.github/workflows/release.yml` then builds the four files of the [Download](#download) table and
publishes them, with `SHA256SUMS`, as the release of that tag. The tag must match the version in
`Cargo.toml`. The file names stay the same from release to release. The download page then links
to the new version, and the installed apps offer the update.

To build the Debian package yourself, install [cargo-deb](https://github.com/kornelski/cargo-deb)
and run `cargo deb`.

The download page is `docs/index.html`. `.github/workflows/pages.yml` publishes the `docs` folder
to GitHub Pages whenever it changes on `main`.

## Limitations

- The text normalizer of the Python package (numbers to words and the like) is not included. Write
  numbers and abbreviations the way they should be spoken, in every language.
- Voices are trained on the command line only. Training in the languages other than English needs
  Kyutai's gated weights (see [Languages](#languages)).
- The GGUF models and the "describe a voice in words" voice designer of VelvetVoice are not
  supported. Only the `.pt` backbone bundles are.
- Generation runs on the CPU.

## Licenses

The code of this app is Apache-2.0. The VelvetVoice and Kyutai model weights are **CC-BY-4.0**:
credit VelvetVoice / YatharthS (English) or Kyutai (the other languages) when you publish audio made
with them. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the projects this builds on.
