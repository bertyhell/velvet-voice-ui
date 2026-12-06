// Adapted from kyutai-labs/pocket-tts (rust/src/rng.rs), MIT license. See THIRD_PARTY_NOTICES.md.
//
// The noise the flow head starts from: Gaussian with standard deviation `sqrt(temperature)`,
// truncated to `[-noise_clamp, noise_clamp]` when a clamp is set.

use rand::SeedableRng;
use rand_distr::{Distribution, Normal};

pub struct NoiseRng {
    rng: rand::rngs::StdRng,
    normal: Normal<f32>,
    clamp: Option<f32>,
}

impl NoiseRng {
    pub fn new(temperature: f32, noise_clamp: Option<f32>, seed: u64) -> anyhow::Result<Self> {
        let normal = Normal::new(0.0, temperature.max(0.0).sqrt())?;
        Ok(Self {
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            normal,
            clamp: noise_clamp,
        })
    }

    fn draw(&mut self) -> f32 {
        let Some(clamp) = self.clamp else {
            return self.normal.sample(&mut self.rng);
        };
        if clamp <= 0.0 || self.normal.std_dev() == 0.0 {
            return 0.0;
        }
        for _ in 0..10_000 {
            let value = self.normal.sample(&mut self.rng);
            if value.abs() <= clamp {
                return value;
            }
        }
        rand::Rng::random_range(&mut self.rng, -clamp..=clamp)
    }
}

impl ptts::flow_lm::Rng for NoiseRng {
    fn sample(&mut self) -> f32 {
        self.draw()
    }
}
