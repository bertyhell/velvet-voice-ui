# Third-party notices

VelvetVoice UI builds on the following projects. Thank you to their authors.

## Model

- **VelvetVoice** by YatharthS (ysharma3501),
  <https://huggingface.co/YatharthS/VelvetVoice>, <https://github.com/ysharma3501/VelvetVoice>.
  - The model weights, which are downloaded on first run and not part of this repository, are
    licensed under **CC-BY-4.0** (<https://creativecommons.org/licenses/by/4.0/>). Using them
    requires attribution.
  - The VelvetVoice code is licensed under Apache-2.0. The bundle reader, the LavaSR enhancer and
    the frequency merge in `src/engine/bundle.rs` and `src/engine/lavasr.rs` follow
    `velvet_tts/bundle.py` and `velvet_tts/enhance.py`.
- **Kyutai Pocket TTS models** for French, German, Spanish, Italian, Portuguese and Dutch, by
  Kyutai, <https://huggingface.co/kyutai/pocket-tts-without-voice-cloning> and (gated, with voice
  cloning) <https://huggingface.co/kyutai/pocket-tts>. The weights and preset voices are downloaded
  when a language is first used, are not part of this repository, and are licensed under
  **CC-BY-4.0**. The voice cloning weights also require accepting Kyutai's terms on Hugging Face.
  The licenses of the recordings behind each preset voice are listed at
  <https://huggingface.co/kyutai/tts-voices>.
- **LavaSR** by ysharma3501, <https://github.com/ysharma3501/LavaSR>, Apache-2.0 (code, and the
  weights at <https://huggingface.co/YatharthS/LavaSR>, which the app downloads for HD in the
  languages other than English). The enhancer head and frequency merge in `src/engine/lavasr.rs`
  are ported from it.
- **Vocos** by Charactr Inc., <https://github.com/gemelo-ai/vocos>, MIT. LavaSR is a Vocos model,
  and the backbone, the ISTFT head and the mel features in `src/engine/lavasr.rs` are ported from
  it.
- **Pocket TTS** by Kyutai, <https://github.com/kyutai-labs/pocket-tts>, MIT. VelvetVoice is a
  pocket-tts model. The files below are adapted from its Rust implementation (`rust/`), under the
  MIT license reproduced at the end of this file:
  - `src/engine/config.rs`
  - `src/engine/model.rs`
  - `src/engine/text.rs`
  - `src/engine/tokenizer.rs`
  - `src/engine/rng.rs`
  - `src/engine/audio.rs`
  - `src/engine/weights.rs`
  - `assets/kyutai_configs.json`: the language configs of `pocket_tts/config/*.yaml`, converted to
    JSON, and the text samples and default voices of each language in `src/catalog.rs`

## Rust crates

- **xn** by Laurent Mazare, <https://github.com/LaurentMazare/xn>, MIT OR Apache-2.0.
- **ptts** (xn-ptts) by Gradium, <https://github.com/gradium-ai/xn-ptts>, MIT OR Apache-2.0,
  used through the fork at <https://github.com/gabrieldemarmiesse/xn-ptts> that adds the small
  pocket-tts models.
- **Slint**, <https://slint.dev>, available under GPL-3.0-only, the Slint Royalty-free License
  2.0 or the Slint Software License 3.0. The royalty-free license asks for a Slint attribution,
  which the app shows in its About popup (the `AboutSlint` widget).
- **SentencePiece** by Google (Apache-2.0), compiled in statically through the `sentencepiece`
  crate (MIT OR Apache-2.0).
- **tokenizers** by Hugging Face, <https://github.com/huggingface/tokenizers>, Apache-2.0, for
  the `tokenizer.json` files of Kyutai's language models.
- The other dependencies listed in `Cargo.lock` (rodio, cpal, symphonia, rfd, ureq, serde,
  safetensors, realfft, matrixmultiply and others) are MIT and/or Apache-2.0, except symphonia,
  which is MPL-2.0. A tool such as `cargo-license` or `cargo-about` lists every dependency with its
  license.

## The MIT license of Pocket TTS

```text
Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```
