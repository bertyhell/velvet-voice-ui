// Adapted from kyutai-labs/pocket-tts (rust/src/tokenizer.rs), MIT license. See THIRD_PARTY_NOTICES.md.
//
// A SentencePiece `.model` (the VelvetVoice bundles) or a Hugging Face `tokenizer.json` (Kyutai's
// language models), as the config's `tokenizer` field says.

use anyhow::{Context, Result, bail};
use std::sync::Arc;

pub enum Tokenizer {
    SentencePiece(sentencepiece::SentencePieceProcessor),
    Json(Box<tokenizers::Tokenizer>),
}

impl Tokenizer {
    /// `kind` is `sentencepiece` or `tokenizers`; `bytes` the tokenizer file.
    pub fn from_bytes(kind: &str, bytes: &[u8], n_bins: usize) -> Result<Self> {
        let (tokenizer, vocab_size) = match kind {
            "sentencepiece" => {
                let sp = sentencepiece::SentencePieceProcessor::from_serialized_proto(bytes)
                    .context("cannot load the SentencePiece tokenizer")?;
                let size = sp.len();
                (Self::SentencePiece(sp), size)
            }
            "tokenizers" | "json" => {
                let tokenizer = tokenizers::Tokenizer::from_bytes(bytes)
                    .map_err(|e| anyhow::anyhow!("{e}"))
                    .context("cannot load the tokenizer.json")?;
                let size = tokenizer.get_vocab_size(true);
                (Self::Json(Box::new(tokenizer)), size)
            }
            other => bail!("unsupported tokenizer kind {other:?}"),
        };
        if vocab_size != n_bins {
            bail!("the tokenizer has vocab size={vocab_size} but nbins={n_bins} was specified")
        }
        Ok(tokenizer)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::SentencePiece(sp) => Ok(sp.encode(text)?.into_iter().map(|p| p.id).collect()),
            // `add_special_tokens` as in Python's `Tokenizer.encode` default.
            Self::Json(tok) => Ok(tok
                .encode(text, true)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .get_ids()
                .to_vec()),
        }
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        match self {
            Self::SentencePiece(sp) => Ok(sp.decode_piece_ids(ids)?),
            Self::Json(tok) => tok.decode(ids, true).map_err(|e| anyhow::anyhow!("{e}")),
        }
    }
}

/// The tokenizer as xn-ptts's flow LM holds it, shared with the text chunking.
pub struct SharedTokenizer(pub Arc<Tokenizer>);

impl ptts::Tokenizer for SharedTokenizer {
    fn encode(&self, text: &str) -> xn::Result<Vec<u32>> {
        self.0
            .encode(text)
            .map_err(|e| xn::Error::msg(format!("{e:#}")))
    }

    fn decode(&self, tokens: &[u32]) -> xn::Result<String> {
        self.0
            .decode(tokens)
            .map_err(|e| xn::Error::msg(format!("{e:#}")))
    }
}
