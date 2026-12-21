# LEFAST (Rust)

Live Caption English Fast berbasis **Rust**, **Moonshine Tiny INT8 ONNX**, **ONNX Runtime (`ort`)**, dan **Windows WASAPI Loopback**.

Dirancang agar caption muncul *sambil* pembicara masih berbicara (interval decoding parsial **180ms** tanpa menunggu kalimat selesai).

## Arsitektur

- **Audio**: Windows WASAPI Loopback native (`wasapi`), resampling linear ke 16 kHz mono f32.
- **Model**: `onnx-community/moonshine-tiny-ONNX` (INT8, khusus English, ~27M parameter, input waveform langsung). Diunduh otomatis ke `models/moonshine-tiny/` saat pertama kali dijalankan.
- **Streaming Partial Loop**: tiap 180ms mendecode buffer ucapan aktif secara greedy dan langsung memperbarui teks parsial di layar; saat hening >= 450ms (atau ucapan mencapai 4.25s), baris dipindahkan ke riwayat committed.
- **UI**: jendela always-on-top monokrom native (`eframe` / `egui`) dengan kontrol Mulai/Hentikan, Bersihkan, Pin On/Off, latensi ms live, dan level meter audio.

## Menjalankan & Benchmark

```bash
cargo build --release
./target/release/lefast-rs.exe --bench
./target/release/lefast-rs.exe
```

## Persyaratan

- Windows 10 / 11 (64-bit).
- Rust stable (`x86_64-pc-windows-msvc`) untuk build dari source.
