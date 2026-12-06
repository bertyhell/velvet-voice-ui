// Adapted from kyutai-labs/pocket-tts (rust/src/model.rs), MIT license. See THIRD_PARTY_NOTICES.md.
//
// `TTSModel` of pocket-tts on the streaming primitives of xn-ptts, loaded from a VelvetVoice
// bundle or from Kyutai's safetensors: conditioning on a voice (a preset state, a saved state or reference audio), and
// generating audio chunk by chunk while a second thread decodes it.

use super::bundle::{Bundle, BundleVoice};
use super::config::{Config, FlowType};
use super::rng::NoiseRng;
use super::text::{TextOptions, prepare_text_prompt, split_into_best_sentences};
use super::tokenizer::{SharedTokenizer, Tokenizer};
use super::weights::SafetensorsFile;
use anyhow::{Context, Result, bail};
use ptts::flow_lm::{FlowLMState, StepInput};
use ptts::transformer::{LayerAttentionState, StreamingMHAState, StreamingTransformerState};
use ptts::tts_model::{MimiEnc, TTSModel, TTSState};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::TryRecvError;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use xn::{Tensor, WithDTypeF};

/// The model runs on the CPU in f32.
type Q = xn::Unquantized<f32, xn::CpuDevice>;
type B = xn::CpuDevice;
type T = f32;

const TOKENS_PER_SECOND_ESTIMATE: f64 = 3.0;
const GEN_SECONDS_PADDING: f64 = 2.0;
/// EOS is ignored on the first frames: before speech starts, the EOS logit of some voices can
/// cross the threshold, and a short text then ends before the word is spoken.
const MIN_FRAMES_BEFORE_EOS: usize = 6;
pub const MAX_TOKEN_PER_CHUNK: usize = 50;
/// A voice prompt longer than this is cut: the prompt fills the attention cache that every
/// generated frame attends to, so long ones slow generation for little gain.
pub const MAX_REFERENCE_SECONDS: usize = 30;

/// The flow LM state after a voice prompt, which every generation starts from.
pub struct VoiceState {
    transformer_state: StreamingTransformerState<T, B>,
}

impl VoiceState {
    /// Positions the prompt fills.
    pub fn len(&self) -> usize {
        match self.transformer_state.layer_states.first() {
            Some(LayerAttentionState::FlowLm(state)) => state.current_end,
            _ => 0,
        }
    }

    /// Writes the state as the Python package's `export_model_state` does: per attention layer,
    /// `{module}/cache` of shape `[2, batch, time, kv_heads, dim]` and `{module}/offset`.
    pub fn export(&self, path: &Path) -> Result<()> {
        let mut tensors: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        for (i, layer) in self.transformer_state.layer_states.iter().enumerate() {
            let LayerAttentionState::FlowLm(state) = layer else {
                bail!("layer {i} has no flow LM attention state")
            };
            let (b, _, h, d) = state.k_cache.dims4()?;
            let t = state.current_end;
            let mut bytes = Vec::with_capacity(2 * b * t * h * d * 4);
            for cache in [&state.k_cache, &state.v_cache] {
                let values = cache.narrow(1, 0..t)?.contiguous()?.to_vec()?;
                bytes.extend(values.iter().flat_map(|v| v.to_f32().to_le_bytes()));
            }
            let module = format!("transformer.layers.{i}.self_attn");
            tensors.push((
                format!("{module}/cache"),
                safetensors::Dtype::F32,
                vec![2, b, t, h, d],
                bytes,
            ));
            let offset: Vec<u8> = (0..b).flat_map(|_| (t as i64).to_le_bytes()).collect();
            tensors.push((
                format!("{module}/offset"),
                safetensors::Dtype::I64,
                vec![b],
                offset,
            ));
        }
        let views = tensors
            .iter()
            .map(|(name, dtype, shape, bytes)| {
                Ok((
                    name.clone(),
                    safetensors::tensor::TensorView::new(*dtype, shape.clone(), bytes)?,
                ))
            })
            .collect::<Result<Vec<_>, safetensors::SafeTensorError>>()?;
        let partial = path.with_extension("partial");
        safetensors::tensor::serialize_to_file(views, None, &partial)
            .with_context(|| format!("cannot write {}", partial.display()))?;
        std::fs::rename(&partial, path)
            .with_context(|| format!("cannot write {}", path.display()))?;
        Ok(())
    }
}

pub struct TtsModel {
    pub config: Config,
    model: TTSModel<Q>,
    encoder: Option<MimiEnc<Q>>,
    tokenizer: Arc<Tokenizer>,
    text_options: TextOptions,
    temperature: f32,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl TtsModel {
    /// Builds the model of a VelvetVoice bundle, with `flow_gain` on the flow head's
    /// conditioning.
    pub fn load_bundle(bundle: &Bundle, flow_gain: f32) -> Result<Self> {
        let config = Config::from_json(bundle.config.clone())?;
        let tokenizer = Tokenizer::from_bytes(
            &bundle.tokenizer_kind,
            &bundle.tokenizer,
            config.flow_lm.lookup_table.n_bins,
        )?;
        let bytes = bundle.weights_safetensors(flow_gain)?;
        let vb =
            xn::nn::VB::from_bytes_with_key_map(vec![bytes], xn::CPU, super::weights::remap_key)
                .context("cannot load the model weights")?
                .root();
        Self::build(config, tokenizer, &vb, true)
    }

    /// Builds a Pocket TTS model from its config (a `pocket_tts/config` YAML as JSON), its
    /// safetensors weights and its tokenizer file.
    pub fn load_safetensors(
        config: serde_json::Value,
        weights: &Path,
        tokenizer: &[u8],
    ) -> Result<Self> {
        let kind = config
            .pointer("/flow_lm/lookup_table/tokenizer")
            .and_then(|k| k.as_str())
            .unwrap_or("sentencepiece")
            .to_string();
        let config = Config::from_json(config)?;
        let tokenizer =
            Tokenizer::from_bytes(&kind, tokenizer, config.flow_lm.lookup_table.n_bins)?;
        // The weights "without voice cloning" keep Mimi's encoder, zeroed.
        const FIRST_ENCODER_CONV: &str = "mimi.encoder.model.0.conv.weight";
        let file = SafetensorsFile::open(weights)?;
        let encoder_usable = file.tensors.contains_key(FIRST_ENCODER_CONV)
            && file
                .read_f32(FIRST_ENCODER_CONV)?
                .0
                .iter()
                .any(|v| *v != 0.0);
        drop(file);
        let vb = xn::nn::VB::load_with_key_map(&[weights], xn::CPU, super::weights::remap_key)
            .with_context(|| format!("cannot load the weights in {}", weights.display()))?
            .root();
        Self::build(config, tokenizer, &vb, encoder_usable)
    }

    fn build(
        config: Config,
        tokenizer: Tokenizer,
        vb: &xn::nn::Path<B>,
        encoder_usable: bool,
    ) -> Result<Self> {
        let tokenizer = Arc::new(tokenizer);
        // The drifting and pointwise heads map the noise in one step; one LSD step is what
        // Pocket TTS defaults to.
        let decode_steps = match config.flow_type() {
            FlowType::Drifting | FlowType::Pointwise => 1,
            FlowType::Lsd | FlowType::FlowMatching => 1,
        };
        let ptts_config = config.to_ptts(decode_steps, config.default_eos_threshold)?;
        let model = TTSModel::<Q>::load(
            vb,
            Box::new(SharedTokenizer(tokenizer.clone())),
            &ptts_config,
            &HashMap::new(),
        )?;
        let has_encoder = encoder_usable
            && vb.contains("mimi.encoder.model.0.conv.weight")
            && vb.contains(ptts::loader::SPEAKER_PROJ_WEIGHT);
        let encoder = if has_encoder {
            Some(MimiEnc::<Q>::load(vb, &ptts_config)?)
        } else {
            None
        };

        let transformer = &config.flow_lm.transformer;
        Ok(Self {
            num_layers: transformer.num_layers,
            num_kv_heads: transformer.num_kv_heads(),
            head_dim: transformer.head_dim(),
            text_options: TextOptions::from_config(&config),
            temperature: config.default_temperature,
            config,
            model,
            encoder,
            tokenizer,
        })
    }

    pub fn sample_rate(&self) -> usize {
        self.config.mimi.sample_rate
    }

    pub fn supports_voice_cloning(&self) -> bool {
        self.encoder.is_some()
    }

    /// Clones a voice from mono audio at any sample rate: the reference is encoded by Mimi and
    /// prompted into the flow LM, whose state is the voice.
    pub fn clone_voice(&self, audio: Vec<f32>, sample_rate: u32) -> Result<VoiceState> {
        let audio = self.prepare_reference(audio, sample_rate)?;
        self.state_for_audio(&audio)
    }

    /// The reference as the encoder takes it: at most `MAX_REFERENCE_SECONDS`, at the model's
    /// sample rate, ending on a short pause.
    pub fn prepare_reference(&self, mut audio: Vec<f32>, sample_rate: u32) -> Result<Vec<f32>> {
        let max_samples = MAX_REFERENCE_SECONDS * sample_rate as usize;
        if audio.len() > max_samples {
            audio.truncate(max_samples);
        }
        let audio = ptts::audio::resample(audio, sample_rate as usize, self.sample_rate())?;
        Ok(super::audio::end_on_pause(&audio, self.sample_rate()))
    }

    /// Encodes mono audio at the model's sample rate and prompts the flow LM with it.
    pub fn state_for_audio(&self, audio: &[f32]) -> Result<VoiceState> {
        let encoder = self
            .encoder
            .as_ref()
            .context("this model has no voice-cloning encoder")?;
        let start = Instant::now();
        let data = audio.iter().map(|&v| T::from_f32(v)).collect();
        let audio = Tensor::from_vec(data, (1, 1, audio.len()), self.model.device())?;
        let conditioning = encoder.encode_audio(&audio)?;
        log::info!(
            "Encoding audio prompt took {} ms",
            start.elapsed().as_millis()
        );

        let frames = conditioning.dim(1usize)?;
        let mut state = self
            .model
            .init_flow_lm_state(1, self.model.voice_prompt_len(frames))?;
        self.model.prompt_audio(&mut state, &conditioning)?;
        Ok(VoiceState {
            transformer_state: state.flow_lm_state.transformer_state,
        })
    }

    /// The state of a preset voice of the bundle.
    pub fn voice_from_bundle(&self, voice: &BundleVoice) -> Result<VoiceState> {
        let mut layer_states = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            let module = format!("transformer.layers.{i}.self_attn");
            let (_, layer) = voice
                .layers
                .iter()
                .find(|(name, _)| *name == module)
                .with_context(|| format!("the voice has no state for {module}"))?;
            let shape = &layer.cache.shape;
            let [2, b, capacity, h, d] = shape[..] else {
                bail!("{module} cache has shape {shape:?}, expected [2, batch, time, heads, dim]")
            };
            layer_states.push(self.layer_state(
                &layer.cache.data,
                b,
                capacity,
                h,
                d,
                layer.used,
            )?);
        }
        Ok(VoiceState {
            transformer_state: StreamingTransformerState { layer_states },
        })
    }

    /// Reads a state written by `VoiceState::export`.
    pub fn import_state(&self, path: &Path) -> Result<VoiceState> {
        let file = SafetensorsFile::open(path)?;
        let mut layer_states = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            let module = format!("transformer.layers.{i}.self_attn");
            let cache_name = format!("{module}/cache");
            if !file.tensors.contains_key(&cache_name) {
                bail!(
                    "{} is not a voice state of this model: it has no {cache_name}",
                    path.display()
                )
            }
            let (cache, shape) = file.read_f32(&cache_name)?;
            let [2, b, capacity, h, d] = shape[..] else {
                bail!("{cache_name} has shape {shape:?}, expected [2, batch, time, heads, dim]")
            };
            let offset_name = format!("{module}/offset");
            let used = if file.tensors.contains_key(&offset_name) {
                file.read_i64(&offset_name)?.first().copied().unwrap_or(0) as usize
            } else {
                capacity
            };
            layer_states.push(self.layer_state(&cache, b, capacity, h, d, used)?);
        }
        Ok(VoiceState {
            transformer_state: StreamingTransformerState { layer_states },
        })
    }

    fn layer_state(
        &self,
        cache: &[f32],
        b: usize,
        capacity: usize,
        h: usize,
        d: usize,
        used: usize,
    ) -> Result<LayerAttentionState<T, B>> {
        if b != 1 || h != self.num_kv_heads || d != self.head_dim {
            bail!(
                "the voice state has shape [2, {b}, _, {h}, {d}], this model needs [2, 1, _, {}, {}]: it was made with another model size",
                self.num_kv_heads,
                self.head_dim
            )
        }
        if used > capacity {
            bail!("the voice state uses {used} positions, past its {capacity} cached ones")
        }
        let per_position = h * d;
        let plane = capacity * per_position;
        if cache.len() < 2 * plane {
            bail!("the voice state is truncated")
        }
        let take = |start: usize| -> Result<Tensor<T, B>> {
            // The Python runtime zeroes NaNs of a cache before use, do the same.
            let data = cache[start..start + used * per_position]
                .iter()
                .map(|&v| if v.is_finite() { v } else { 0.0 })
                .collect();
            Ok(Tensor::from_vec(
                data,
                (1, used, h, d),
                self.model.device(),
            )?)
        };
        Ok(LayerAttentionState::FlowLm(StreamingMHAState {
            k_cache: take(0)?,
            v_cache: take(plane)?,
            current_end: used,
        }))
    }

    fn estimate_max_gen_len(&self, token_count: usize) -> usize {
        let gen_len_sec = token_count as f64 / TOKENS_PER_SECOND_ESTIMATE + GEN_SECONDS_PADDING;
        (gen_len_sec * self.config.mimi.frame_rate).ceil() as usize
    }

    /// Splits the text into the chunks the model generates one at a time.
    pub fn split_text(&self, text: &str) -> Result<Vec<String>> {
        split_into_best_sentences(
            self.tokenizer.as_ref(),
            text,
            MAX_TOKEN_PER_CHUNK,
            &self.text_options,
        )
    }

    /// Generates one chunk of text (as `split_text` returns them) from the voice state, calling
    /// `on_audio` with the audio as it is decoded. Setting `stop` ends the generation early.
    pub fn generate_chunk(
        &self,
        voice: &VoiceState,
        chunk: &str,
        seed: u64,
        stop: &AtomicBool,
        on_audio: &mut (dyn FnMut(&[f32]) -> Result<()> + Send),
    ) -> Result<()> {
        let (text, frames_after_eos_guess) = prepare_text_prompt(chunk, &self.text_options)?;
        let frames_after_eos = self
            .config
            .model_recommended_frames_after_eos
            .unwrap_or(frames_after_eos_guess + 2);
        let rng = NoiseRng::new(self.temperature, None, seed)?;
        self.generate_short_text(voice, &text, frames_after_eos, rng, stop, on_audio)
    }

    fn generate_short_text(
        &self,
        voice: &VoiceState,
        text: &str,
        frames_after_eos: usize,
        rng: NoiseRng,
        stop: &AtomicBool,
        on_chunk: &mut (dyn FnMut(&[f32]) -> Result<()> + Send),
    ) -> Result<()> {
        let tokens = self.tokenizer.encode(text)?;
        let max_gen_len = self.estimate_max_gen_len(tokens.len());
        let seq_budget = voice.len() + tokens.len() + max_gen_len;
        let transformer_state = voice.transformer_state.with_seq_budget(seq_budget)?;
        let mut state = TTSState {
            flow_lm_state: FlowLMState {
                transformer_state,
                conditions: None,
            },
        };

        let start = Instant::now();
        self.model.prompt_text(&mut state, &tokens)?;
        log::debug!("Prompting text took {} ms", start.elapsed().as_millis());

        let rng = Mutex::new(rng);
        let (latent_tx, latent_rx) = std::sync::mpsc::channel::<Option<Tensor<T, B>>>();
        let (generated, decoded) = std::thread::scope(|s| {
            let decoder = s.spawn(move || self.decode_worker(latent_rx, on_chunk));
            let generated = self.autoregressive_generation(
                &mut state,
                max_gen_len,
                frames_after_eos,
                &latent_tx,
                &rng,
                stop,
            );
            // Closes the stream, also on error, so that the decoder finishes.
            let _ = latent_tx.send(None);
            let decoded = decoder
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("the decoder panicked")));
            (generated, decoded)
        });
        generated?;
        decoded?;
        Ok(())
    }

    fn autoregressive_generation(
        &self,
        state: &mut TTSState<Q>,
        max_gen_len: usize,
        frames_after_eos: usize,
        latent_tx: &std::sync::mpsc::Sender<Option<Tensor<T, B>>>,
        rng: &Mutex<NoiseRng>,
        stop: &AtomicBool,
    ) -> Result<()> {
        let mut previous: Option<Tensor<T, B>> = None;
        let mut eos_step = None;
        let mut reached_max_len = true;
        for generation_step in 0..max_gen_len {
            if stop.load(Ordering::Relaxed) {
                reached_max_len = false;
                break;
            }
            let input = match &previous {
                None => StepInput::Bos { batch: 1 },
                Some(latent) => StepInput::Latent(latent),
            };
            let (latent, is_eos) = {
                let mut rng = rng.lock().unwrap_or_else(|e| e.into_inner());
                self.model.generate_step(state, input, &mut *rng)?
            };
            if is_eos && eos_step.is_none() && generation_step >= MIN_FRAMES_BEFORE_EOS {
                eos_step = Some(generation_step);
            }
            if eos_step.is_some_and(|eos_step| generation_step >= eos_step + frames_after_eos) {
                reached_max_len = false;
                break;
            }
            // A closed channel means the decoder stopped on an error, which it reports.
            if latent_tx.send(Some(latent.clone())).is_err() {
                reached_max_len = false;
                break;
            }
            previous = Some(latent);
        }
        if reached_max_len {
            log::warn!("Maximum generation length reached without EOS");
        }
        Ok(())
    }

    /// Decodes the latents as they come, as many as are queued in one call, and hands the audio
    /// to `on_chunk`.
    fn decode_worker(
        &self,
        latent_rx: std::sync::mpsc::Receiver<Option<Tensor<T, B>>>,
        on_chunk: &mut (dyn FnMut(&[f32]) -> Result<()> + Send),
    ) -> Result<usize> {
        let mut mimi_state = self.model.init_mimi_state(1)?;
        // A fresh Mimi decoder state puts a small step in its first samples, heard as a click at
        // the start of every chunk: fade the first 5 ms in.
        let fade_len = self.sample_rate() / 200;
        let mut fade_in = true;
        let mut total = 0;
        while let Ok(Some(latent)) = latent_rx.recv() {
            let mut latents = vec![latent];
            let mut finished = false;
            loop {
                match latent_rx.try_recv() {
                    Ok(Some(latent)) => latents.push(latent),
                    Ok(None) | Err(TryRecvError::Disconnected) => {
                        finished = true;
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                }
            }
            let refs: Vec<&Tensor<T, B>> = latents.iter().collect();
            let batch = Tensor::cat(&refs, 1)?;
            let audio = self.model.decode_latent(&batch, &mut mimi_state)?;
            let mut pcm = audio.to_vec()?;
            if fade_in {
                let n = fade_len.min(pcm.len());
                for (i, sample) in pcm[..n].iter_mut().enumerate() {
                    *sample *= if fade_len > 1 {
                        i as f32 / (fade_len - 1) as f32
                    } else {
                        0.0
                    };
                }
                fade_in = false;
            }
            total += pcm.len();
            on_chunk(&pcm)?;
            if finished {
                break;
            }
        }
        Ok(total)
    }
}
