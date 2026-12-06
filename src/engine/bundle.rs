//! The offline bundles of VelvetVoice (`tts_backbone/velvet_{small,mini}.pt`), as
//! `velvet_tts/bundle.py` writes them: a pocket-tts model config, its weights and tokenizer, the
//! precomputed states of the preset voices, and the LavaSR enhancer that upsamples to 48 kHz.

use super::torch_pt::{Archive, DType, TensorRef, Value};
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::path::Path;

/// A tensor read out of the bundle, as f32.
#[derive(Debug, Clone)]
pub struct F32Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// The attention cache of one flow LM layer after a voice prompt.
#[derive(Debug, Clone)]
pub struct LayerCache {
    /// `[2, batch, time, kv_heads, head_dim]`: keys then values.
    pub cache: F32Tensor,
    /// How many positions of `cache` the prompt filled.
    pub used: usize,
}

/// A preset voice: the cache of every flow LM layer, by module name.
#[derive(Debug, Clone)]
pub struct BundleVoice {
    pub layers: Vec<(String, LayerCache)>,
}

/// The weights and config of the LavaSR (Vocos) enhancer.
pub struct LavaWeights {
    pub config: String,
    pub tensors: HashMap<String, F32Tensor>,
}

impl LavaWeights {
    /// The enhancer as `YatharthS/LavaSR` publishes it: `enhancer_v2/config.yaml` and
    /// `enhancer_v2/pytorch_model.bin`, which the bundles carry as they are.
    pub fn read(config: &Path, weights: &Path) -> Result<Self> {
        let config = std::fs::read_to_string(config)
            .with_context(|| format!("cannot read {}", config.display()))?;
        let (mut archive, root) = Archive::open(weights)?;
        let mut tensors = HashMap::new();
        for (name, value) in root.dict_entries()? {
            tensors.insert(name, read_f32(&mut archive, &value)?);
        }
        archive.release();
        Ok(Self { config, tensors })
    }
}

pub struct Bundle {
    /// `7m` or `18m`.
    pub model: String,
    /// The pocket-tts config, as the pydantic dump stored it.
    pub config: serde_json::Value,
    pub tokenizer_kind: String,
    pub tokenizer: Vec<u8>,
    /// The `TTSModel` state dict, in pocket-tts names, as an in-memory safetensors file.
    pub weights: Vec<(String, F32Tensor)>,
    pub voices: Vec<(String, BundleVoice)>,
    pub lava: Option<LavaWeights>,
}

fn tensor(value: &Value) -> Result<&TensorRef> {
    match value {
        Value::Tensor(t) => Ok(t),
        other => bail!("expected a tensor, found {}", other.kind()),
    }
}

fn read_f32(archive: &mut Archive, value: &Value) -> Result<F32Tensor> {
    let t = tensor(value)?;
    Ok(F32Tensor {
        shape: t.shape.clone(),
        data: archive.tensor_f32(t)?,
    })
}

impl Bundle {
    pub fn read(path: &Path) -> Result<Self> {
        let (mut archive, root) = Archive::open(path)?;
        let format = root.get("format")?;
        let version = root.get("format_version")?;
        if format.as_str() != Some("pocket-hybrid") || version.as_int() != Some(1) {
            bail!(
                "{} is not a VelvetVoice bundle (format {:?})",
                path.display(),
                format.as_str()
            )
        }
        let model = root
            .get("model")?
            .as_str()
            .context("model name")?
            .to_string();
        let config = root.get("config")?.to_json().context("bundle config")?;
        let tokenizer_kind = root
            .get("tokenizer_kind")?
            .as_str()
            .context("tokenizer kind")?
            .to_string();
        let tokenizer = match root.get("tokenizer")? {
            Value::Bytes(bytes) => bytes,
            other => bail!("tokenizer must be bytes, found {}", other.kind()),
        };

        let mut weights = Vec::new();
        for (name, value) in root.get("weights")?.dict_entries()? {
            let t = tensor(&value).with_context(|| format!("weight {name}"))?;
            if !matches!(t.dtype, DType::F32 | DType::F16 | DType::BF16 | DType::F64) {
                // Integer buffers (counters and the like) are not used for inference.
                continue;
            }
            weights.push((name, read_f32(&mut archive, &value)?));
        }

        let mut voices = Vec::new();
        for (voice_name, state) in root.get("voices")?.dict_entries()? {
            let mut layers = Vec::new();
            for (module, values) in state.dict_entries()? {
                let cache = read_f32(&mut archive, &values.get("cache")?)
                    .with_context(|| format!("voice {voice_name}, {module}"))?;
                let offset = archive.tensor_i64(tensor(&values.get("offset")?)?)?;
                let used = offset.first().copied().unwrap_or(0).max(0) as usize;
                layers.push((module, LayerCache { cache, used }));
            }
            voices.push((voice_name, BundleVoice { layers }));
        }

        let lava = match root.get("lava") {
            Ok(lava @ Value::Dict(_)) => {
                let config = lava
                    .get("config")?
                    .as_str()
                    .context("lava config")?
                    .to_string();
                let mut tensors = HashMap::new();
                for (name, value) in lava.get("weights")?.dict_entries()? {
                    tensors.insert(name, read_f32(&mut archive, &value)?);
                }
                Some(LavaWeights { config, tensors })
            }
            _ => None,
        };
        archive.release();
        Ok(Self {
            model,
            config,
            tokenizer_kind,
            tokenizer,
            weights,
            voices,
            lava,
        })
    }

    /// The weights as a safetensors file in memory, `flow_gain` applied to the conditioning of
    /// the flow head as `velvet_tts/_model.py` does.
    pub fn weights_safetensors(&self, flow_gain: f32) -> Result<Vec<u8>> {
        let mut buffers: Vec<(String, Vec<usize>, Vec<u8>)> =
            Vec::with_capacity(self.weights.len());
        for (name, t) in &self.weights {
            let gain = if name == "flow_lm.flow_net.cond_embed.weight" {
                flow_gain
            } else {
                1.0
            };
            let bytes = t
                .data
                .iter()
                .flat_map(|v| (v * gain).to_le_bytes())
                .collect();
            buffers.push((name.clone(), t.shape.clone(), bytes));
        }
        let views = buffers
            .iter()
            .map(|(name, shape, bytes)| {
                Ok((
                    name.clone(),
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::F32,
                        shape.clone(),
                        bytes,
                    )?,
                ))
            })
            .collect::<Result<Vec<_>, safetensors::SafeTensorError>>()?;
        Ok(safetensors::tensor::serialize(views, None)?)
    }
}
