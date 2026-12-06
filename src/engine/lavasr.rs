//! LavaSR v2, the enhancer VelvetVoice uses to turn the codec's 24 kHz audio into 48 kHz: a Vocos
//! (mel features, ConvNeXt backbone, ISTFT head) that predicts the high band, merged above 12 kHz
//! with the upsampled original. Port of `velvet_tts/enhance.py`, in plain Rust.

use super::bundle::{F32Tensor, LavaWeights};
use anyhow::{Context, Result, bail};
use realfft::RealFftPlanner;
use realfft::num_complex::Complex32;

pub const OUTPUT_SAMPLE_RATE: usize = 48000;
/// Below this frequency the upsampled original is kept, above it the enhancer's output.
const CUTOFF_HZ: f32 = 12000.0;

struct Linear {
    /// `[out, in]`, row-major.
    weight: Vec<f32>,
    bias: Vec<f32>,
    inp: usize,
    out: usize,
}

impl Linear {
    /// `x` is `[t, in]`, the result `[t, out]`.
    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = vec![0f32; t * self.out];
        for row in y.chunks_exact_mut(self.out) {
            row.copy_from_slice(&self.bias);
        }
        unsafe {
            matrixmultiply::sgemm(
                t,
                self.inp,
                self.out,
                1.0,
                x.as_ptr(),
                self.inp as isize,
                1,
                self.weight.as_ptr(),
                1,
                self.inp as isize,
                1.0,
                y.as_mut_ptr(),
                self.out as isize,
                1,
            );
        }
        y
    }
}

struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    fn forward_inplace(&self, x: &mut [f32]) {
        let dim = self.weight.len();
        for row in x.chunks_exact_mut(dim) {
            let mean = row.iter().sum::<f32>() / dim as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
            let inv = 1.0 / (var + 1e-6).sqrt();
            for ((v, w), b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *v = (*v - mean) * inv * w + b;
            }
        }
    }
}

struct ConvNeXtBlock {
    /// Depthwise kernel `[dim, k]`.
    dw_weight: Vec<f32>,
    dw_bias: Vec<f32>,
    kernel: usize,
    norm: LayerNorm,
    pw1: Linear,
    pw2: Linear,
    gamma: Vec<f32>,
}

impl ConvNeXtBlock {
    /// `x` is `[t, dim]`, updated in place.
    fn forward(&self, x: &mut [f32], t: usize) {
        let dim = self.gamma.len();
        let pad = self.kernel / 2;
        let mut h = vec![0f32; t * dim];
        for ti in 0..t {
            let out = &mut h[ti * dim..(ti + 1) * dim];
            out.copy_from_slice(&self.dw_bias);
            for k in 0..self.kernel {
                let src = ti as isize + k as isize - pad as isize;
                if src < 0 || src >= t as isize {
                    continue;
                }
                let src = &x[src as usize * dim..(src as usize + 1) * dim];
                for c in 0..dim {
                    out[c] += self.dw_weight[c * self.kernel + k] * src[c];
                }
            }
        }
        self.norm.forward_inplace(&mut h);
        let mut h = self.pw1.forward(&h, t);
        for v in h.iter_mut() {
            *v = 0.5 * *v * (1.0 + libm::erff(*v * std::f32::consts::FRAC_1_SQRT_2));
        }
        let h = self.pw2.forward(&h, t);
        for (row, hrow) in x.chunks_exact_mut(dim).zip(h.chunks_exact(dim)) {
            for ((v, g), d) in row.iter_mut().zip(&self.gamma).zip(hrow) {
                *v += g * d;
            }
        }
    }
}

pub struct LavaSr {
    n_fft: usize,
    hop: usize,
    n_mels: usize,
    /// Analysis window of the mel features.
    mel_window: Vec<f32>,
    /// Mel filterbank `[n_fft / 2 + 1, n_mels]`.
    mel_fb: Vec<f32>,
    /// `[dim, n_mels * k]`, the embedding convolution as a matrix.
    embed: Linear,
    embed_kernel: usize,
    norm: LayerNorm,
    blocks: Vec<ConvNeXtBlock>,
    final_norm: LayerNorm,
    head: Linear,
    istft_window: Vec<f32>,
}

fn take(weights: &LavaWeights, name: &str) -> Result<F32Tensor> {
    weights
        .tensors
        .get(name)
        .cloned()
        .with_context(|| format!("LavaSR weight {name} is missing"))
}

fn linear(weights: &LavaWeights, prefix: &str) -> Result<Linear> {
    let w = take(weights, &format!("{prefix}.weight"))?;
    let b = take(weights, &format!("{prefix}.bias"))?;
    let [out, inp] = w.shape[..] else {
        bail!("{prefix}.weight has shape {:?}", w.shape)
    };
    Ok(Linear {
        weight: w.data,
        bias: b.data,
        inp,
        out,
    })
}

fn layer_norm(weights: &LavaWeights, prefix: &str) -> Result<LayerNorm> {
    Ok(LayerNorm {
        weight: take(weights, &format!("{prefix}.weight"))?.data,
        bias: take(weights, &format!("{prefix}.bias"))?.data,
    })
}

/// A `key: value` of the YAML config, the first one found.
fn config_value(config: &str, key: &str) -> Option<usize> {
    config.lines().find_map(|line| {
        let (k, v) = line.trim().split_once(':')?;
        if k.trim() == key {
            v.trim().parse().ok()
        } else {
            None
        }
    })
}

impl LavaSr {
    pub fn load(weights: &LavaWeights) -> Result<Self> {
        let mel_window = take(weights, "feature_extractor.mel_spec.spectrogram.window")?.data;
        let fb = take(weights, "feature_extractor.mel_spec.mel_scale.fb")?;
        let n_fft = mel_window.len();
        let [bins, n_mels] = fb.shape[..] else {
            bail!("unexpected mel filterbank shape {:?}", fb.shape)
        };
        if bins != n_fft / 2 + 1 {
            bail!("mel filterbank has {bins} bins for an FFT of {n_fft}")
        }
        let hop = config_value(&weights.config, "hop_length").unwrap_or(n_fft / 4);

        let embed_w = take(weights, "backbone.embed.weight")?;
        let [dim, in_ch, embed_kernel] = embed_w.shape[..] else {
            bail!("unexpected embedding shape {:?}", embed_w.shape)
        };
        if in_ch != n_mels {
            bail!("the backbone takes {in_ch} channels, the features have {n_mels}")
        }
        let embed = Linear {
            weight: embed_w.data,
            bias: take(weights, "backbone.embed.bias")?.data,
            inp: in_ch * embed_kernel,
            out: dim,
        };

        let mut blocks = Vec::new();
        while weights
            .tensors
            .contains_key(&format!("backbone.convnext.{}.gamma", blocks.len()))
        {
            let p = format!("backbone.convnext.{}", blocks.len());
            let dw = take(weights, &format!("{p}.dwconv.weight"))?;
            let kernel = *dw.shape.last().context("dwconv shape")?;
            blocks.push(ConvNeXtBlock {
                dw_weight: dw.data,
                dw_bias: take(weights, &format!("{p}.dwconv.bias"))?.data,
                kernel,
                norm: layer_norm(weights, &format!("{p}.norm"))?,
                pw1: linear(weights, &format!("{p}.pwconv1"))?,
                pw2: linear(weights, &format!("{p}.pwconv2"))?,
                gamma: take(weights, &format!("{p}.gamma"))?.data,
            });
        }
        if blocks.is_empty() {
            bail!("the LavaSR backbone has no layers")
        }
        let head = linear(weights, "head.out")?;
        if head.out != n_fft + 2 {
            bail!(
                "the ISTFT head predicts {} values for an FFT of {n_fft}",
                head.out
            )
        }
        Ok(Self {
            n_fft,
            hop,
            n_mels,
            mel_window,
            mel_fb: fb.data,
            embed,
            embed_kernel,
            norm: layer_norm(weights, "backbone.norm")?,
            blocks,
            final_norm: layer_norm(weights, "backbone.final_layer_norm")?,
            head,
            istft_window: take(weights, "head.istft.window")?.data,
        })
    }

    /// Enhances mono audio at `sample_rate` (24 kHz for the codec) to 48 kHz.
    pub fn enhance(&self, audio: &[f32], sample_rate: usize) -> Result<Vec<f32>> {
        let x = resample_sinc(audio, sample_rate, OUTPUT_SAMPLE_RATE);
        if x.len() < 2 * self.n_fft {
            // Too short for the analysis window: keep the upsampled audio.
            return Ok(x);
        }
        let mut planner = RealFftPlanner::<f32>::new();
        let features = self.mel_features(&x, &mut planner);
        let frames = features.len() / self.n_mels;
        let hidden = self.backbone(&features, frames);
        let y = self.istft(&hidden, frames, &mut planner);
        Ok(self.merge(&x, &y, sample_rate, &mut planner))
    }

    /// `log(max(mel, 1e-5))` of the magnitude spectrogram, `[frames, n_mels]`, with the
    /// "same" padding of Vocos.
    fn mel_features(&self, x: &[f32], planner: &mut RealFftPlanner<f32>) -> Vec<f32> {
        let pad = (self.n_fft - self.hop) / 2;
        let n = x.len();
        let mut padded = Vec::with_capacity(n + 2 * pad);
        // Reflect padding, without repeating the edge sample.
        padded.extend((1..=pad).rev().map(|i| x[i.min(n - 1)]));
        padded.extend_from_slice(x);
        padded.extend((0..pad).map(|i| x[n.saturating_sub(2 + i)]));
        let frames = 1 + (padded.len() - self.n_fft) / self.hop;
        let fft = planner.plan_fft_forward(self.n_fft);
        let mut input = fft.make_input_vec();
        let mut spectrum = fft.make_output_vec();
        let bins = self.n_fft / 2 + 1;
        let mut magnitude = vec![0f32; bins];
        let mut out = vec![0f32; frames * self.n_mels];
        for t in 0..frames {
            let start = t * self.hop;
            for (i, v) in input.iter_mut().enumerate() {
                *v = padded[start + i] * self.mel_window[i];
            }
            fft.process(&mut input, &mut spectrum).expect("fft sizes");
            for (m, c) in magnitude.iter_mut().zip(&spectrum) {
                *m = c.norm();
            }
            let row = &mut out[t * self.n_mels..(t + 1) * self.n_mels];
            for (f, &mag) in magnitude.iter().enumerate() {
                if mag == 0.0 {
                    continue;
                }
                let fb = &self.mel_fb[f * self.n_mels..(f + 1) * self.n_mels];
                for (r, w) in row.iter_mut().zip(fb) {
                    *r += mag * w;
                }
            }
            for v in row.iter_mut() {
                *v = v.max(1e-5).ln();
            }
        }
        out
    }

    /// The ConvNeXt backbone and the head's linear layer: `[frames, n_fft + 2]`.
    fn backbone(&self, features: &[f32], t: usize) -> Vec<f32> {
        let k = self.embed_kernel;
        let pad = k / 2;
        // im2col for the embedding convolution: column `c * k + j` holds channel `c` at `j - pad`.
        let mut cols = vec![0f32; t * self.n_mels * k];
        for ti in 0..t {
            let row = &mut cols[ti * self.n_mels * k..(ti + 1) * self.n_mels * k];
            for j in 0..k {
                let src = ti as isize + j as isize - pad as isize;
                if src < 0 || src >= t as isize {
                    continue;
                }
                let src = &features[src as usize * self.n_mels..(src as usize + 1) * self.n_mels];
                for c in 0..self.n_mels {
                    row[c * k + j] = src[c];
                }
            }
        }
        let mut x = self.embed.forward(&cols, t);
        drop(cols);
        self.norm.forward_inplace(&mut x);
        for block in &self.blocks {
            block.forward(&mut x, t);
        }
        self.final_norm.forward_inplace(&mut x);
        self.head.forward(&x, t)
    }

    /// The ISTFT of the head with "same" padding: magnitudes `exp(.)` capped at 1000, phases.
    fn istft(&self, head: &[f32], frames: usize, planner: &mut RealFftPlanner<f32>) -> Vec<f32> {
        let n_fft = self.n_fft;
        let bins = n_fft / 2 + 1;
        let ifft = planner.plan_fft_inverse(n_fft);
        let mut spectrum = ifft.make_input_vec();
        let mut frame = ifft.make_output_vec();
        let total = (frames - 1) * self.hop + n_fft;
        let mut y = vec![0f32; total];
        let mut envelope = vec![0f32; total];
        let scale = 1.0 / n_fft as f32;
        for t in 0..frames {
            let row = &head[t * (n_fft + 2)..(t + 1) * (n_fft + 2)];
            let (mag, phase) = row.split_at(bins);
            for ((s, &m), &p) in spectrum.iter_mut().zip(mag).zip(phase) {
                let m = m.exp().min(1000.0);
                *s = Complex32::new(m * p.cos(), m * p.sin());
            }
            spectrum[0].im = 0.0;
            spectrum[bins - 1].im = 0.0;
            let _ = ifft.process(&mut spectrum, &mut frame);
            let start = t * self.hop;
            for i in 0..n_fft {
                let w = self.istft_window[i];
                y[start + i] += frame[i] * scale * w;
                envelope[start + i] += w * w;
            }
        }
        let pad = (n_fft - self.hop) / 2;
        y[pad..total - pad]
            .iter()
            .zip(&envelope[pad..total - pad])
            .map(|(v, e)| if *e > 1e-11 { v / e } else { 0.0 })
            .collect()
    }

    /// Keeps the original below the cutoff and the enhancer above it, crossfading over 1024
    /// bins with a smoothstep.
    fn merge(
        &self,
        x: &[f32],
        y: &[f32],
        sample_rate: usize,
        planner: &mut RealFftPlanner<f32>,
    ) -> Vec<f32> {
        let length = x.len().min(y.len());
        let fft = planner.plan_fft_forward(length);
        let ifft = planner.plan_fft_inverse(length);
        let mut buf = x[..length].to_vec();
        let mut b = fft.make_output_vec();
        let _ = fft.process(&mut buf, &mut b);
        let mut buf = y[..length].to_vec();
        let mut a = fft.make_output_vec();
        let _ = fft.process(&mut buf, &mut a);
        let bins = a.len();
        let cutoff = CUTOFF_HZ.min(sample_rate as f32 / 2.0);
        let center = (cutoff / 24000.0 * bins as f32) as usize;
        let start = center.saturating_sub(512);
        let end = (center + 512).min(bins);
        for (i, (bv, av)) in b.iter_mut().zip(&a).enumerate() {
            let mask = if i < start {
                0.0
            } else if i < end {
                // `((linspace(-1, 1, 1024) + 1) / 2)[i - start]`
                let t = (i - start) as f32 / 1023.0;
                3.0 * t * t - 2.0 * t * t * t
            } else {
                1.0
            };
            *bv += (av - *bv) * mask;
        }
        b[0].im = 0.0;
        if length % 2 == 0 {
            b[bins - 1].im = 0.0;
        }
        let mut out = ifft.make_output_vec();
        let _ = ifft.process(&mut b, &mut out);
        let scale = 1.0 / length as f32;
        out.iter_mut().for_each(|v| *v *= scale);
        out
    }
}

/// Band-limited resampling with a Hann-windowed sinc, as torchaudio's `Resample` does by default
/// (`lowpass_filter_width=6`, `rolloff=0.99`).
pub fn resample_sinc(x: &[f32], orig: usize, new: usize) -> Vec<f32> {
    if orig == new || x.is_empty() {
        return x.to_vec();
    }
    let gcd = gcd(orig, new);
    let (orig, new) = (orig / gcd, new / gcd);
    let lowpass_filter_width = 6.0f64;
    let base_freq = orig.min(new) as f64 * 0.99;
    let width = (lowpass_filter_width * orig as f64 / base_freq).ceil() as usize;
    let taps = 2 * width + orig;
    let mut kernels = vec![0f32; new * taps];
    for j in 0..new {
        for k in 0..taps {
            let idx = (k as f64 - width as f64) / orig as f64;
            let mut t = (-(j as f64) / new as f64 + idx) * base_freq;
            t = t.clamp(-lowpass_filter_width, lowpass_filter_width);
            let window = (t * std::f64::consts::PI / lowpass_filter_width / 2.0)
                .cos()
                .powi(2);
            let t = t * std::f64::consts::PI;
            let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
            kernels[j * taps + k] = (sinc * window * base_freq / orig as f64) as f32;
        }
    }
    let mut padded = vec![0f32; width];
    padded.extend_from_slice(x);
    padded.extend(std::iter::repeat_n(0.0, width + orig));
    let steps = (padded.len() - taps) / orig + 1;
    let target = (new as f64 * x.len() as f64 / orig as f64).ceil() as usize;
    let mut out = Vec::with_capacity(steps * new);
    for n in 0..steps {
        let window = &padded[n * orig..n * orig + taps];
        for j in 0..new {
            let kernel = &kernels[j * taps..(j + 1) * taps];
            out.push(window.iter().zip(kernel).map(|(a, b)| a * b).sum());
        }
    }
    out.truncate(target);
    out
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampling_doubles_the_length_and_keeps_a_tone() {
        let sr = 24000;
        let x: Vec<f32> = (0..sr)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let y = resample_sinc(&x, sr, 48000);
        assert_eq!(y.len(), 48000);
        // Away from the edges, every other output sample is the input.
        for i in 1000..1100 {
            assert!((y[2 * i] - x[i]).abs() < 1e-2, "{} vs {}", y[2 * i], x[i]);
        }
    }
}
