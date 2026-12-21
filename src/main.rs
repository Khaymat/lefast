mod audio;
mod model;

use audio::{spawn_capture, AudioState, SILENCE_COMMIT_MS};
use eframe::egui;
use model::MoonshineEngine;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread;
use std::time::{Duration, Instant};

const PARTIAL_INTERVAL_MS: u64 = 180;
const MIN_DECODE_SAMPLES: usize = 4480; // 0.28s
const MAX_UTTERANCE_SAMPLES: usize = 68000; // 4.25s

struct UiState {
    status: String,
    committed: Vec<String>,
    partial: String,
    last_ms: f64,
    rms: f32,
    running: bool,
    error: Option<String>,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            status: "Siap".to_string(),
            committed: Vec::new(),
            partial: String::new(),
            last_ms: 0.0,
            rms: 0.0,
            running: false,
            error: None,
        }
    }
}

struct LefastApp {
    ui: Arc<Mutex<UiState>>,
    stop: Option<Arc<AtomicBool>>,
    always_on_top: bool,
    transparent_mode: bool,
}

impl LefastApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = egui::Color32::TRANSPARENT;
        visuals.window_fill = egui::Color32::TRANSPARENT;
        visuals.override_text_color = Some(egui::Color32::from_rgb(244, 244, 245));
        cc.egui_ctx.set_visuals(visuals);

        Self {
            ui: Arc::new(Mutex::new(UiState::default())),
            stop: None,
            always_on_top: true,
            transparent_mode: true,
        }
    }

    fn toggle(&mut self, ctx: &egui::Context) {
        if let Some(stop) = self.stop.take() {
            stop.store(true, Ordering::Relaxed);
            if let Ok(mut u) = self.ui.lock() {
                u.running = false;
                u.status = "Siap".to_string();
                u.partial.clear();
                u.rms = 0.0;
            }
            return;
        }

        let stop = Arc::new(AtomicBool::new(false));
        self.stop = Some(stop.clone());
        let ui = self.ui.clone();
        let ctx_clone = ctx.clone();

        if let Ok(mut u) = ui.lock() {
            u.running = true;
            u.error = None;
            u.status = "Menyiapkan Moonshine Tiny...".to_string();
        }

        thread::spawn(move || {
            let ui_load = ui.clone();
            let ctx_load = ctx_clone.clone();
            let mut engine = match MoonshineEngine::load(|msg| {
                if let Ok(mut u) = ui_load.lock() {
                    u.status = msg.to_string();
                }
                ctx_load.request_repaint();
            }) {
                Ok(e) => e,
                Err(err) => {
                    if let Ok(mut u) = ui.lock() {
                        u.running = false;
                        u.status = "Error".to_string();
                        u.error = Some(err.to_string());
                    }
                    ctx_clone.request_repaint();
                    return;
                }
            };

            let audio_state = Arc::new(Mutex::new(AudioState::default()));
            let _cap = spawn_capture(audio_state.clone(), stop.clone());
            let mut last_ver = 0u64;
            let mut last_text = String::new();

            if let Ok(mut u) = ui.lock() {
                u.status = "Live · Moonshine Tiny INT8".to_string();
            }
            ctx_clone.request_repaint();

            while !stop.load(Ordering::Relaxed) {
                let tick_start = Instant::now();
                let (samples, rms, ver, should_commit, dev_err) = {
                    let Ok(mut s) = audio_state.lock() else {
                        thread::sleep(Duration::from_millis(20));
                        continue;
                    };
                    let silence_elapsed = s
                        .last_voice_at
                        .map(|t| t.elapsed().as_millis() >= SILENCE_COMMIT_MS)
                        .unwrap_or(false);
                    let too_long = s.utterance.len() >= MAX_UTTERANCE_SAMPLES;
                    let commit = s.in_speech && (silence_elapsed || too_long);
                    let snap = if s.in_speech && s.utterance.len() >= MIN_DECODE_SAMPLES && s.version != last_ver {
                        Some(s.utterance.clone())
                    } else {
                        None
                    };
                    let v = s.version;
                    let r = s.rms;
                    let e = s.error.clone();
                    if commit {
                        s.utterance.clear();
                        s.in_speech = false;
                        s.last_voice_at = None;
                    }
                    (snap, r, v, commit, e)
                };

                if let Some(err) = dev_err {
                    if let Ok(mut u) = ui.lock() {
                        u.running = false;
                        u.status = "Error".to_string();
                        u.error = Some(err);
                    }
                    ctx_clone.request_repaint();
                    break;
                }

                if let Some(buf) = samples {
                    last_ver = ver;
                    if let Ok((text, ms)) = engine.transcribe(&buf) {
                        if !text.is_empty() {
                            last_text = text.clone();
                        }
                        if let Ok(mut u) = ui.lock() {
                            u.partial = last_text.clone();
                            u.last_ms = ms;
                            u.rms = rms;
                        }
                        ctx_clone.request_repaint();
                    }
                } else if let Ok(mut u) = ui.lock() {
                    u.rms = rms;
                    ctx_clone.request_repaint();
                }

                if should_commit && !last_text.is_empty() {
                    if let Ok(mut u) = ui.lock() {
                        u.committed.push(last_text.clone());
                        if u.committed.len() > 20 {
                            u.committed.remove(0);
                        }
                        u.partial.clear();
                    }
                    last_text.clear();
                    ctx_clone.request_repaint();
                }

                let spent = tick_start.elapsed();
                if spent < Duration::from_millis(PARTIAL_INTERVAL_MS) {
                    thread::sleep(Duration::from_millis(PARTIAL_INTERVAL_MS) - spent);
                }
            }

            stop.store(true, Ordering::Relaxed);
        });
    }
}

impl eframe::App for LefastApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        egui::Rgba::TRANSPARENT.to_array()
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let (status, committed, partial, last_ms, rms, running, error) = {
            let u = self.ui.lock().unwrap();
            (
                u.status.clone(),
                u.committed.clone(),
                u.partial.clone(),
                u.last_ms,
                u.rms,
                u.running,
                u.error.clone(),
            )
        };

        let hovered = ctx.input(|i| i.pointer.has_pointer());
        let show_bar = !running || !self.transparent_mode || hovered;

        if show_bar {
            let bar_resp = egui::TopBottomPanel::top("bar")
                .frame(
                    egui::Frame::new()
                        .fill(egui::Color32::from_rgba_unmultiplied(17, 17, 19, 225))
                        .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(244, 244, 245, 36)))
                        .corner_radius(egui::CornerRadius::same(6))
                        .inner_margin(egui::Margin::symmetric(10, 6)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("LEFAST-RS");
                        ui.separator();

                        let btn_label = if running { "Hentikan" } else { "Mulai" };
                        let btn_fill = if running {
                            egui::Color32::from_rgb(185, 28, 28)
                        } else {
                            egui::Color32::from_rgb(244, 244, 245)
                        };
                        let btn_text = if running {
                            egui::Color32::WHITE
                        } else {
                            egui::Color32::from_rgb(11, 11, 12)
                        };
                        let start_btn = egui::Button::new(
                            egui::RichText::new(btn_label).color(btn_text).strong(),
                        )
                        .fill(btn_fill);
                        if ui.add(start_btn).clicked() {
                            self.toggle(ctx);
                        }

                        let tr_label = if self.transparent_mode {
                            "Transparan: On"
                        } else {
                            "Transparan: Off"
                        };
                        if ui.button(tr_label).clicked() {
                            self.transparent_mode = !self.transparent_mode;
                        }

                        if ui.button("Bersihkan").clicked() {
                            if let Ok(mut u) = self.ui.lock() {
                                u.committed.clear();
                                u.partial.clear();
                            }
                        }

                        let pin_label = if self.always_on_top { "Pin: On" } else { "Pin: Off" };
                        if ui.button(pin_label).clicked() {
                            self.always_on_top = !self.always_on_top;
                            let level = if self.always_on_top {
                                egui::WindowLevel::AlwaysOnTop
                            } else {
                                egui::WindowLevel::Normal
                            };
                            ctx.send_viewport_cmd(egui::ViewportCommand::WindowLevel(level));
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("X").clicked() {
                                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                            }
                            let meter = (rms * 14.0).clamp(0.0, 1.0);
                            ui.add(
                                egui::ProgressBar::new(meter)
                                    .desired_width(56.0)
                                    .desired_height(6.0)
                                    .fill(egui::Color32::from_rgb(228, 228, 231)),
                            );
                            ui.monospace(format!("{last_ms:.0}ms"));
                            ui.label(
                                egui::RichText::new(&status)
                                    .small()
                                    .color(egui::Color32::from_rgb(161, 161, 170)),
                            );
                        });
                    });
                })
                .response;

            if bar_resp.interact(egui::Sense::drag()).drag_started() {
                ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
            }
        }

        let panel_frame = if self.transparent_mode {
            egui::Frame::new()
                .fill(egui::Color32::TRANSPARENT)
                .inner_margin(egui::Margin::symmetric(12, 8))
        } else {
            egui::Frame::new()
                .fill(egui::Color32::from_rgba_unmultiplied(11, 11, 12, 210))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(36, 36, 39)))
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(14, 10))
        };

        let center_resp = egui::CentralPanel::default()
            .frame(panel_frame)
            .show(ctx, |ui| {
                ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
                    if let Some(err) = error {
                        egui::Frame::new()
                            .fill(egui::Color32::from_rgba_unmultiplied(35, 18, 20, 225))
                            .corner_radius(egui::CornerRadius::same(6))
                            .inner_margin(egui::Margin::symmetric(12, 6))
                            .show(ui, |ui| {
                                ui.colored_label(egui::Color32::from_rgb(252, 165, 165), err);
                            });
                        ui.add_space(4.0);
                    }

                    let has_caption = !partial.is_empty() || !committed.is_empty();
                    if has_caption {
                        let active_text = if !partial.is_empty() {
                            partial.clone()
                        } else {
                            committed.last().cloned().unwrap_or_default()
                        };
                        let prev_text = if !partial.is_empty() {
                            committed.last().cloned()
                        } else if committed.len() >= 2 {
                            Some(committed[committed.len() - 2].clone())
                        } else {
                            None
                        };

                        let pill_bg = if self.transparent_mode {
                            egui::Color32::from_rgba_unmultiplied(11, 11, 12, 185)
                        } else {
                            egui::Color32::TRANSPARENT
                        };
                        egui::Frame::new()
                            .fill(pill_bg)
                            .corner_radius(egui::CornerRadius::same(6))
                            .inner_margin(egui::Margin::symmetric(12, 6))
                            .show(ui, |ui| {
                                ui.vertical_centered(|ui| {
                                    if let Some(prev) = prev_text {
                                        ui.label(
                                            egui::RichText::new(prev)
                                                .color(egui::Color32::from_rgb(161, 161, 170))
                                                .size(16.0),
                                        );
                                    }
                                    ui.label(
                                        egui::RichText::new(active_text)
                                            .color(egui::Color32::from_rgb(244, 244, 245))
                                            .size(21.0)
                                            .strong(),
                                    );
                                });
                            });
                    } else if !running {
                        egui::Frame::new()
                            .fill(egui::Color32::from_rgba_unmultiplied(11, 11, 12, 160))
                            .corner_radius(egui::CornerRadius::same(6))
                            .inner_margin(egui::Margin::symmetric(12, 6))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(
                                        "Geser dari bar atas · Klik Mulai untuk caption English (Moonshine Tiny INT8)",
                                    )
                                    .color(egui::Color32::from_rgb(212, 212, 216))
                                    .size(13.0),
                                );
                            });
                    }
                });
            })
            .response;

        if center_resp.interact(egui::Sense::drag()).drag_started() {
            ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
        }

        if running {
            ctx.request_repaint_after(Duration::from_millis(80));
        }
    }
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--bench") {
        let mut engine = MoonshineEngine::load(|m| println!("{m}"))
            .expect("Gagal memuat model Moonshine Tiny");
        println!("MODEL: {}", engine.describe());
        let sample = vec![0.0f32; 16000];
        let (t1, ms1) = engine.transcribe(&sample).expect("bench 1 failed");
        let (t2, ms2) = engine.transcribe(&sample).expect("bench 2 failed");
        println!("BENCH 1.0s audio: run1={ms1:.1}ms ({t1:?}) | run2={ms2:.1}ms ({t2:?})");
        return Ok(());
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LEFAST-RS")
            .with_inner_size([860.0, 150.0])
            .with_min_inner_size([420.0, 90.0])
            .with_transparent(true)
            .with_decorations(false)
            .with_always_on_top(),
        ..Default::default()
    };
    eframe::run_native(
        "LEFAST-RS",
        options,
        Box::new(|cc| Ok(Box::new(LefastApp::new(cc)))),
    )
}
