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
            running: false,
            error: None,
        }
    }
}

struct LefastApp {
    ui: Arc<Mutex<UiState>>,
    stop: Option<Arc<AtomicBool>>,
}

impl LefastApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = egui::Color32::TRANSPARENT;
        visuals.window_fill = egui::Color32::TRANSPARENT;
        visuals.override_text_color = Some(egui::Color32::from_rgb(244, 244, 245));
        cc.egui_ctx.set_visuals(visuals);

        let mut app = Self {
            ui: Arc::new(Mutex::new(UiState::default())),
            stop: None,
        };
        app.start(&cc.egui_ctx);
        app
    }

    fn stop_capture(&mut self) {
        if let Some(stop) = self.stop.take() {
            stop.store(true, Ordering::Relaxed);
        }
        if let Ok(mut u) = self.ui.lock() {
            u.running = false;
            u.status = "Jeda".to_string();
            u.partial.clear();
        }
    }

    fn start(&mut self, ctx: &egui::Context) {
        self.stop_capture();
        let stop = Arc::new(AtomicBool::new(false));
        self.stop = Some(stop.clone());
        let ui = self.ui.clone();
        let ctx_clone = ctx.clone();

        if let Ok(mut u) = ui.lock() {
            u.running = true;
            u.error = None;
            u.status = "Memuat...".to_string();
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
                u.status = "Live".to_string();
            }
            ctx_clone.request_repaint();

            while !stop.load(Ordering::Relaxed) {
                let tick_start = Instant::now();
                let (samples, ver, should_commit, dev_err) = {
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
                    let e = s.error.clone();
                    if commit {
                        s.utterance.clear();
                        s.in_speech = false;
                        s.last_voice_at = None;
                    }
                    (snap, v, commit, e)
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
                        }
                        ctx_clone.request_repaint();
                    }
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
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        let (status, committed, partial, last_ms, running, error) = {
            let u = self.ui.lock().unwrap();
            (
                u.status.clone(),
                u.committed.clone(),
                u.partial.clone(),
                u.last_ms,
                u.running,
                u.error.clone(),
            )
        };

        let hovered = ctx.input(|i| i.pointer.has_pointer());

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(egui::Color32::TRANSPARENT)
                    .inner_margin(egui::Margin::symmetric(12, 6)),
            )
            .show(ctx, |ui| {
                ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
                    if let Some(err) = error {
                        egui::Frame::new()
                            .fill(egui::Color32::from_rgba_unmultiplied(35, 18, 20, 230))
                            .corner_radius(egui::CornerRadius::same(6))
                            .inner_margin(egui::Margin::symmetric(12, 6))
                            .show(ui, |ui| {
                                ui.colored_label(egui::Color32::from_rgb(252, 165, 165), err);
                            });
                    } else if !partial.is_empty() || !committed.is_empty() {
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

                        egui::Frame::new()
                            .fill(egui::Color32::from_rgba_unmultiplied(11, 11, 12, 185))
                            .corner_radius(egui::CornerRadius::same(6))
                            .inner_margin(egui::Margin::symmetric(14, 6))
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
                                            .size(22.0)
                                            .strong(),
                                    );
                                });
                            });
                    }
                });
            });

        if hovered {
            egui::Area::new(egui::Id::new("hover_pill"))
                .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-8.0, 6.0))
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(egui::Color32::from_rgba_unmultiplied(17, 17, 19, 220))
                        .corner_radius(egui::CornerRadius::same(6))
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                let label = if last_ms > 0.0 {
                                    format!("{status} {last_ms:.0}ms")
                                } else {
                                    status.clone()
                                };
                                ui.label(
                                    egui::RichText::new(label)
                                        .small()
                                        .color(egui::Color32::from_rgb(161, 161, 170)),
                                );
                                if ui.small_button(if running { "Jeda" } else { "Mulai" }).clicked() {
                                    if running {
                                        self.stop_capture();
                                    } else {
                                        self.start(ctx);
                                    }
                                }
                                if ui.small_button("Bersihkan").clicked() {
                                    if let Ok(mut u) = self.ui.lock() {
                                        u.committed.clear();
                                        u.partial.clear();
                                    }
                                }
                                if ui.small_button("X").clicked() {
                                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                }
                            });
                        });
                });
        }

        let drag_empty = ctx.input(|i| i.pointer.primary_down() && i.pointer.is_moving())
            && !ctx.wants_pointer_input()
            && !ctx.is_pointer_over_area();
        if drag_empty {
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
            .with_inner_size([860.0, 120.0])
            .with_min_inner_size([420.0, 80.0])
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
