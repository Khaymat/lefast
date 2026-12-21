use anyhow::{anyhow, Context, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

const ENCODER_URL: &str =
    "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/main/onnx/encoder_model_quantized.onnx";
const DECODER_URL: &str =
    "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/main/onnx/decoder_model_quantized.onnx";
const TOKENIZER_URL: &str =
    "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/main/tokenizer.json";

const BOS_ID: i64 = 1;
const EOS_ID: i64 = 2;

pub fn model_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join("models").join("moonshine-tiny");
            if beside.join("encoder_model_quantized.onnx").exists() {
                return beside;
            }
        }
    }
    PathBuf::from("models").join("moonshine-tiny")
}

fn download_if_missing(url: &str, dest: &Path, status: &mut dyn FnMut(&str)) -> Result<()> {
    if dest.exists() && fs::metadata(dest).map(|m| m.len() > 0).unwrap_or(false) {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    status(&format!("Mengunduh {name}..."));
    let resp = ureq::get(url)
        .call()
        .with_context(|| format!("Gagal mengunduh {url}"))?;
    let tmp = dest.with_extension("part");
    let mut reader = resp.into_reader();
    let mut out = File::create(&tmp)?;
    io::copy(&mut reader, &mut out)?;
    out.sync_all()?;
    drop(out);
    fs::rename(&tmp, dest)?;
    Ok(())
}

pub fn ensure_model_files(mut status: impl FnMut(&str)) -> Result<PathBuf> {
    let dir = model_dir();
    download_if_missing(ENCODER_URL, &dir.join("encoder_model_quantized.onnx"), &mut status)?;
    download_if_missing(DECODER_URL, &dir.join("decoder_model_quantized.onnx"), &mut status)?;
    download_if_missing(TOKENIZER_URL, &dir.join("tokenizer.json"), &mut status)?;
    Ok(dir)
}

pub struct MoonshineEngine {
    encoder: Session,
    decoder: Session,
    vocab: HashMap<i64, String>,
    enc_input_name: String,
    enc_output_name: String,
    dec_ids_name: String,
    dec_hidden_name: String,
    dec_logits_name: String,
}

impl MoonshineEngine {
    pub fn load(mut status: impl FnMut(&str)) -> Result<Self> {
        let dir = ensure_model_files(&mut status)?;
        status("Memuat Moonshine Tiny INT8...");

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 6))
            .unwrap_or(4);

        let env = ort::init()
            .with_name("lefast-rs")
            .build()
            .map_err(|e| anyhow!("Gagal inisialisasi ORT: {e}"))?;

        let encoder = Session::builder(&env)
            .map_err(|e| anyhow!("Gagal membuat encoder builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Gagal set opt level encoder: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("Gagal set thread encoder: {e}"))?
            .commit_from_file(dir.join("encoder_model_quantized.onnx"))
            .map_err(|e| anyhow!("Gagal memuat encoder Moonshine: {e}"))?;

        let decoder = Session::builder(&env)
            .map_err(|e| anyhow!("Gagal membuat decoder builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Gagal set opt level decoder: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("Gagal set thread decoder: {e}"))?
            .commit_from_file(dir.join("decoder_model_quantized.onnx"))
            .map_err(|e| anyhow!("Gagal memuat decoder Moonshine: {e}"))?;

        let enc_input_name = encoder
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "input_values".to_string());
        let enc_output_name = encoder
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .unwrap_or_else(|| "last_hidden_state".to_string());

        let dec_ids_name = decoder
            .inputs()
            .iter()
            .find(|i| i.name().contains("ids"))
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "input_ids".to_string());
        let dec_hidden_name = decoder
            .inputs()
            .iter()
            .find(|i| i.name().contains("hidden"))
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "encoder_hidden_states".to_string());
        let dec_logits_name = decoder
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .unwrap_or_else(|| "logits".to_string());

        let tok_text = fs::read_to_string(dir.join("tokenizer.json"))?;
        let vocab = parse_vocab(&tok_text)?;

        Ok(Self {
            encoder,
            decoder,
            vocab,
            enc_input_name,
            enc_output_name,
            dec_ids_name,
            dec_hidden_name,
            dec_logits_name,
        })
    }

    pub fn describe(&self) -> String {
        let enc_in: Vec<_> = self.encoder.inputs().iter().map(|i| i.name()).collect();
        let enc_out: Vec<_> = self.encoder.outputs().iter().map(|o| o.name()).collect();
        let dec_in: Vec<_> = self.decoder.inputs().iter().map(|i| i.name()).collect();
        let dec_out: Vec<_> = self.decoder.outputs().iter().map(|o| o.name()).collect();
        format!(
            "enc_in={enc_in:?} enc_out={enc_out:?} | dec_in={dec_in:?} dec_out={dec_out:?} | vocab={}",
            self.vocab.len()
        )
    }

    pub fn transcribe(&mut self, samples: &[f32]) -> Result<(String, f64)> {
        if samples.len() < 1600 {
            return Ok((String::new(), 0.0));
        }
        let t0 = Instant::now();

        let enc_tensor = Tensor::from_array(([1usize, samples.len()], samples.to_vec()))
            .map_err(|e| anyhow!("Encoder tensor error: {e}"))?;
        let enc_outputs = self
            .encoder
            .run(ort::inputs![self.enc_input_name.as_str() => enc_tensor])
            .map_err(|e| anyhow!("Encoder run error: {e}"))?;

        let hidden_val = enc_outputs
            .get(self.enc_output_name.as_str())
            .ok_or_else(|| anyhow!("Output encoder '{}' tidak ditemukan", self.enc_output_name))?;
        let (hidden_shape, hidden_data) = hidden_val
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Extract hidden error: {e}"))?;
        if hidden_shape.len() != 3 {
            return Err(anyhow!("Unexpected hidden shape: {hidden_shape:?}"));
        }
        let h_shape = [
            hidden_shape[0] as usize,
            hidden_shape[1] as usize,
            hidden_shape[2] as usize,
        ];
        let hidden_vec = hidden_data.to_vec();
        drop(enc_outputs);

        let duration_sec = samples.len() as f32 / 16000.0;
        let max_tokens = ((duration_sec * 6.0).ceil() as usize + 6).clamp(8, 48);
        let mut token_ids: Vec<i64> = vec![BOS_ID];

        for _ in 0..max_tokens {
            let ids_tensor = Tensor::from_array(([1usize, token_ids.len()], token_ids.clone()))
                .map_err(|e| anyhow!("Decoder ids tensor error: {e}"))?;
            let hidden_tensor = Tensor::from_array((h_shape, hidden_vec.clone()))
                .map_err(|e| anyhow!("Decoder hidden tensor error: {e}"))?;

            let dec_outputs = self
                .decoder
                .run(ort::inputs![
                    self.dec_ids_name.as_str() => ids_tensor,
                    self.dec_hidden_name.as_str() => hidden_tensor
                ])
                .map_err(|e| anyhow!("Decoder run error: {e}"))?;

            let logits_val = dec_outputs
                .get(self.dec_logits_name.as_str())
                .ok_or_else(|| anyhow!("Output decoder '{}' tidak ditemukan", self.dec_logits_name))?;
            let (l_shape, l_data) = logits_val
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("Extract logits error: {e}"))?;
            if l_shape.len() != 3 {
                return Err(anyhow!("Unexpected logits shape: {l_shape:?}"));
            }
            let vocab_size = l_shape[2] as usize;
            let last_start = (l_shape[1] as usize - 1) * vocab_size;
            let slice = &l_data[last_start..last_start + vocab_size];

            let mut best_id = EOS_ID;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in slice.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i as i64;
                }
            }

            if best_id == EOS_ID || best_id == 0 {
                break;
            }
            token_ids.push(best_id);

            let n = token_ids.len();
            if n >= 7 && token_ids[n - 3..n] == token_ids[n - 6..n - 3] {
                token_ids.truncate(n - 3);
                break;
            }
        }

        let text = self.decode(&token_ids[1..]);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((text, elapsed_ms))
    }

    fn decode(&self, ids: &[i64]) -> String {
        let mut out = String::new();
        for &id in ids {
            if let Some(tok) = self.vocab.get(&id) {
                if tok.starts_with("<|") && tok.ends_with("|>") {
                    continue;
                }
                if tok == "<s>" || tok == "</s>" || tok == "<unk>" {
                    continue;
                }
                out.push_str(tok);
            }
        }
        out.replace('\u{2581}', " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn parse_vocab(tok_json: &str) -> Result<HashMap<i64, String>> {
    let root: Value = serde_json::from_str(tok_json)?;
    let mut map = HashMap::new();
    if let Some(vocab) = root.pointer("/model/vocab") {
        match vocab {
            Value::Object(obj) => {
                for (tok, id_val) in obj {
                    if let Some(id) = id_val.as_i64() {
                        map.insert(id, tok.clone());
                    }
                }
            }
            Value::Array(arr) => {
                for (idx, item) in arr.iter().enumerate() {
                    if let Some(pair) = item.as_array() {
                        if let Some(tok) = pair.first().and_then(|v| v.as_str()) {
                            map.insert(idx as i64, tok.to_string());
                        }
                    } else if let Some(tok) = item.as_str() {
                        map.insert(idx as i64, tok.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
        for item in added {
            if let (Some(id), Some(content)) = (
                item.get("id").and_then(|v| v.as_i64()),
                item.get("content").and_then(|v| v.as_str()),
            ) {
                map.insert(id, content.to_string());
            }
        }
    }
    Ok(map)
}
