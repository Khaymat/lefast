use anyhow::{anyhow, Result};
use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread;
use std::time::{Duration, Instant};
use wasapi::{
    get_default_device, initialize_mta, Direction, SampleType, ShareMode, WaveFormat,
};

pub const TARGET_RATE: usize = 16000;
const PRE_ROLL_SAMPLES: usize = 3200; // 0.20s
const MAX_BUFFER_SAMPLES: usize = 72000; // 4.5s
const ENERGY_THRESHOLD: f32 = 0.008;
pub const SILENCE_COMMIT_MS: u128 = 450;

pub struct AudioState {
    pub pre_roll: VecDeque<f32>,
    pub utterance: Vec<f32>,
    pub in_speech: bool,
    pub last_voice_at: Option<Instant>,
    pub rms: f32,
    pub version: u64,
    pub device_name: String,
    pub error: Option<String>,
}

impl Default for AudioState {
    fn default() -> Self {
        Self {
            pre_roll: VecDeque::with_capacity(PRE_ROLL_SAMPLES + 1600),
            utterance: Vec::with_capacity(MAX_BUFFER_SAMPLES),
            in_speech: false,
            last_voice_at: None,
            rms: 0.0,
            version: 0,
            device_name: String::new(),
            error: None,
        }
    }
}

pub fn spawn_capture(state: Arc<Mutex<AudioState>>, stop: Arc<AtomicBool>) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        if let Err(err) = run_loopback(state.clone(), stop) {
            if let Ok(mut s) = state.lock() {
                s.error = Some(err.to_string());
            }
        }
    })
}

fn run_loopback(state: Arc<Mutex<AudioState>>, stop: Arc<AtomicBool>) -> Result<()> {
    let _ = initialize_mta().ok();
    let device = get_default_device(&Direction::Render)
        .map_err(|e| anyhow!("Speaker default Windows tidak ditemukan: {e}"))?;
    let name = device.get_friendlyname().unwrap_or_else(|_| "Default Speakers".to_string());
    if let Ok(mut s) = state.lock() {
        s.device_name = name;
    }

    let mut audio_client = device
        .get_iaudioclient()
        .map_err(|e| anyhow!("Gagal membuka IAudioClient: {e}"))?;
    let mix_fmt = audio_client
        .get_mixformat()
        .map_err(|e| anyhow!("Gagal membaca mix format WASAPI: {e}"))?;
    let channels = mix_fmt.get_nchannels() as usize;
    let src_rate = mix_fmt.get_samplespersec() as usize;
    let desired = WaveFormat::new(
        32,
        32,
        &SampleType::Float,
        src_rate,
        channels,
        None,
    );

    let (def_time, _min_time) = audio_client
        .get_periods()
        .map_err(|e| anyhow!("Gagal membaca periode WASAPI: {e}"))?;

    audio_client
        .initialize_client(
            &desired,
            def_time,
            &Direction::Capture,
            &ShareMode::Shared,
            false,
        )
        .or_else(|_| {
            audio_client.initialize_client(
                &mix_fmt,
                def_time,
                &Direction::Capture,
                &ShareMode::Shared,
                false,
            )
        })
        .map_err(|e| anyhow!("Gagal inisialisasi WASAPI loopback: {e}"))?;

    let is_float = desired.get_subformat().ok() == Some(SampleType::Float)
        || mix_fmt.get_subformat().ok() == Some(SampleType::Float);
    let bits = mix_fmt.get_bitspersample();
    let block_align = (channels * (bits as usize / 8)).max(channels * 4);

    let capture = audio_client
        .get_audiocaptureclient()
        .map_err(|e| anyhow!("Gagal membuka IAudioCaptureClient: {e}"))?;

    let h_event = audio_client
        .set_get_eventhandle()
        .map_err(|e| anyhow!("Gagal membuat event handle WASAPI: {e}"))?;

    audio_client
        .start_stream()
        .map_err(|e| anyhow!("Gagal memulai stream WASAPI: {e}"))?;

    let mut raw = VecDeque::<u8>::new();
    let mut mono_buf = Vec::<f32>::new();

    while !stop.load(Ordering::Relaxed) {
        let frames = capture.get_next_nbr_frames().unwrap_or(None).unwrap_or(0);
        if frames == 0 {
            let _ = h_event.wait_for_event(30);
            if let Ok(mut s) = state.lock() {
                s.rms *= 0.8;
            }
            continue;
        }
        raw.clear();
        if capture.read_from_device_to_deque(&mut raw).is_err() || raw.is_empty() {
            thread::sleep(Duration::from_millis(10));
            continue;
        }
        let slice = raw.make_contiguous();
        mono_buf.clear();
        decode_to_mono_f32(slice, channels, is_float, bits, block_align, &mut mono_buf);
        if mono_buf.is_empty() {
            continue;
        }
        let mono_16k = resample_linear(&mono_buf, src_rate, TARGET_RATE);
        if mono_16k.is_empty() {
            continue;
        }

        let sum_sq: f64 = mono_16k.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let rms = (sum_sq / mono_16k.len() as f64).sqrt() as f32;
        let now = Instant::now();

        if let Ok(mut s) = state.lock() {
            s.rms = rms;
            if rms >= ENERGY_THRESHOLD {
                if !s.in_speech {
                    s.in_speech = true;
                    s.utterance.clear();
                    let pre: Vec<f32> = s.pre_roll.drain(..).collect();
                    s.utterance.extend_from_slice(&pre);
                }
                s.utterance.extend_from_slice(&mono_16k);
                s.last_voice_at = Some(now);
                s.version = s.version.wrapping_add(1);
            } else if s.in_speech {
                s.utterance.extend_from_slice(&mono_16k);
                s.version = s.version.wrapping_add(1);
            } else {
                for &v in &mono_16k {
                    s.pre_roll.push_back(v);
                }
                while s.pre_roll.len() > PRE_ROLL_SAMPLES {
                    s.pre_roll.pop_front();
                }
            }
            if s.utterance.len() > MAX_BUFFER_SAMPLES {
                let overflow = s.utterance.len() - MAX_BUFFER_SAMPLES;
                s.utterance.drain(0..overflow);
            }
        }
    }

    let _ = audio_client.stop_stream();
    Ok(())
}

fn decode_to_mono_f32(
    bytes: &[u8],
    channels: usize,
    is_float: bool,
    bits: u16,
    _block_align: usize,
    out: &mut Vec<f32>,
) {
    if channels == 0 {
        return;
    }
    if is_float || bytes.len() % (channels * 4) == 0 && bits == 32 {
        let frames = bytes.len() / (channels * 4);
        out.reserve(frames);
        for f in 0..frames {
            let mut sum = 0.0f32;
            for c in 0..channels {
                let idx = (f * channels + c) * 4;
                let sample = f32::from_le_bytes([
                    bytes[idx],
                    bytes[idx + 1],
                    bytes[idx + 2],
                    bytes[idx + 3],
                ]);
                sum += sample;
            }
            out.push((sum / channels as f32).clamp(-1.0, 1.0));
        }
    } else if bits == 16 {
        let frames = bytes.len() / (channels * 2);
        out.reserve(frames);
        for f in 0..frames {
            let mut sum = 0.0f32;
            for c in 0..channels {
                let idx = (f * channels + c) * 2;
                let sample = i16::from_le_bytes([bytes[idx], bytes[idx + 1]]) as f32 / 32768.0;
                sum += sample;
            }
            out.push((sum / channels as f32).clamp(-1.0, 1.0));
        }
    }
}

fn resample_linear(input: &[f32], src_rate: usize, dst_rate: usize) -> Vec<f32> {
    if input.is_empty() || src_rate == 0 || src_rate == dst_rate {
        return input.to_vec();
    }
    let dst_len = ((input.len() as f64) * (dst_rate as f64) / (src_rate as f64)).round() as usize;
    if dst_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(dst_len);
    let max_idx = (input.len() - 1) as f64;
    let step = if dst_len > 1 {
        max_idx / (dst_len - 1) as f64
    } else {
        0.0
    };
    for i in 0..dst_len {
        let pos = i as f64 * step;
        let i0 = pos.floor() as usize;
        let i1 = (i0 + 1).min(input.len() - 1);
        let frac = (pos - i0 as f64) as f32;
        out.push(input[i0] + (input[i1] - input[i0]) * frac);
    }
    out
}
