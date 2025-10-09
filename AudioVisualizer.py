"""
AudioVisualizer: Real-time microphone FFT visualizer.

Dependencies (install in your virtualenv):
  pip install sounddevice numpy matplotlib

Notes:
- Uses your system's default input device (microphone). You can choose another by device index/name.
- Press Ctrl+C or close the plot window to stop.
- Works on macOS, Windows, Linux (requires PortAudio which `sounddevice` bundles for wheels on most platforms).

Author: Junie (JetBrains autonomous programmer)
Date: 2025-10-09
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    import sounddevice as sd
except Exception as e:  # pragma: no cover — dependency/import-time guard
    sd = None  # type: ignore
    _sd_import_error = e
else:
    _sd_import_error = None

# Matplotlib is imported lazily in the visualizer start to allow headless import


@dataclass
class VisualizerConfig:
    samplerate: Optional[int] = None  # None = auto from device default
    blocksize: int = 1024             # frames per audio block (power of 2 recommended)
    channels: int = 1                 # 1=mono (use 2 for stereo; we mix down regardless)
    device: Optional[str] = None      # None = default input; or index or name
    fft_size: Optional[int] = None    # None => next power of two >= blocksize
    freq_max: Optional[float] = None  # Upper frequency limit for the plot (Hz); None = Nyquist
    smoothing: float = 0.6            # 0..1 EMA smoothing factor for magnitude
    db_floor: float = -90.0           # dBFS floor for visualization
    db_ceiling: float = -20.0         # dBFS ceiling for visualization
    window: str = "hann"              # window function used before FFT
    update_hz: float = 30.0           # target UI refresh rate


class AudioVisualizer:
    """Real-time audio FFT visualizer.

    Usage:
        vis = AudioVisualizer()
        vis.start()
        # Close the window or press Ctrl+C to stop
    """

    def __init__(self, config: VisualizerConfig | None = None):
        if _sd_import_error is not None:
            raise RuntimeError(
                "Could not import sounddevice. Install it via 'pip install sounddevice'."
            ) from _sd_import_error
        self.cfg = config or VisualizerConfig()
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=8)
        self._stream: Optional[sd.InputStream] = None
        self._stop_evt = threading.Event()
        self._mag_smooth: Optional[np.ndarray] = None
        self._last_update = 0.0

    # -------------------- Audio Callback --------------------
    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status):
        if status:
            # Print stream warnings/errors to stderr but continue
            print(status, file=sys.stderr)
        # Mix to mono if necessary
        data = indata
        if data.ndim == 2:
            data = np.mean(data, axis=1, dtype=np.float32)
        # Push to queue (drop oldest if full to keep latency low)
        try:
            self._q.put_nowait(data.copy())
        except queue.Full:
            try:
                _ = self._q.get_nowait()
            except queue.Empty:
                pass
            self._q.put_nowait(data.copy())

    # -------------------- Utility --------------------
    @staticmethod
    def _next_pow2(n: int) -> int:
        return 1 if n <= 1 else 1 << (n - 1).bit_length()

    def _prepare_fft_params(self, samplerate: int) -> Tuple[np.ndarray, np.ndarray, int]:
        cfg = self.cfg
        n_fft = cfg.fft_size or self._next_pow2(cfg.blocksize)
        window = self._make_window(cfg.window, n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / samplerate)
        if cfg.freq_max is not None:
            # Clip displayed bins to freq_max
            max_bin = int(np.searchsorted(freqs, cfg.freq_max))
            if max_bin < 1:
                max_bin = len(freqs)
            freqs = freqs[:max_bin]
            window = window  # window size stays n_fft for FFT, slicing happens post-FFT
        return freqs, window, n_fft

    @staticmethod
    def _make_window(name: str, n: int) -> np.ndarray:
        name = (name or "").lower()
        if name in ("hann", "hanning"):
            return np.hanning(n).astype(np.float32)
        if name in ("hamming",):
            return np.hamming(n).astype(np.float32)
        if name in ("blackman",):
            return np.blackman(n).astype(np.float32)
        return np.ones(n, dtype=np.float32)

    # -------------------- Start/Stop --------------------
    def start(self):
        import matplotlib
        # Let matplotlib choose an appropriate interactive backend
        # Remove the 'Agg' backend specification to allow interactive display
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        # Resolve device and samplerate
        device = self.cfg.device
        if device is None:
            info = sd.query_devices(kind='input')
            samplerate = int(self.cfg.samplerate or info.get('default_samplerate', 44100) or 44100)
        else:
            info = sd.query_devices(device, kind='input')
            samplerate = int(self.cfg.samplerate or info.get('default_samplerate', 44100) or 44100)

        freqs, window, n_fft = self._prepare_fft_params(samplerate)

        # Matplotlib figure setup
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.set_title("Audio FFT (Microphone)")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Level (dBFS)")
        # Initialize bar container
        y_init = np.full_like(freqs, fill_value=self.cfg.db_floor, dtype=float)
        bars = ax.bar(freqs, y_init, width=freqs[1] - freqs[0] if len(freqs) > 1 else 10.0, align='edge')
        ax.set_xlim(0, freqs[-1] if len(freqs) else samplerate / 2)
        ax.set_ylim(self.cfg.db_floor, self.cfg.db_ceiling)
        ax.grid(True, which='both', axis='both', alpha=0.2)

        # Audio stream
        self._stream = sd.InputStream(
            device=device,
            channels=self.cfg.channels,
            samplerate=samplerate,
            blocksize=self.cfg.blocksize,
            dtype='float32',
            callback=self._audio_callback,
        )
        self._stream.start()

        # Animation update function
        def update(_frame_idx):
            now = time.time()
            # Try to maintain ~update_hz refresh
            if now - self._last_update < (1.0 / max(1.0, self.cfg.update_hz)):
                return bars
            self._last_update = now

            # Pull all queued chunks, keep only the last few to reduce latency
            chunks = []
            try:
                while True:
                    chunks.append(self._q.get_nowait())
            except queue.Empty:
                pass
            if not chunks:
                return bars
            audio = chunks[-1]

            # Zero-pad or trim to n_fft
            if len(audio) < n_fft:
                pad = np.zeros(n_fft, dtype=np.float32)
                pad[: len(audio)] = audio
                audio = pad
            else:
                audio = audio[:n_fft]

            # Apply window and FFT
            windowed = audio * window
            spectrum = np.fft.rfft(windowed, n=n_fft)
            mag = np.abs(spectrum)

            # Normalize to dBFS (relative to full-scale 1.0 float)
            eps = 1e-12
            mag_db = 20 * np.log10(np.maximum(mag, eps))

            # Optional smoothing (EMA)
            if self._mag_smooth is None or self._mag_smooth.shape != mag_db.shape:
                self._mag_smooth = mag_db
            else:
                alpha = float(np.clip(self.cfg.smoothing, 0.0, 0.999))
                self._mag_smooth = alpha * self._mag_smooth + (1 - alpha) * mag_db

            # Clip to plotting range and, if freq_max set, slice bins
            plot_vals = self._mag_smooth
            if self.cfg.freq_max is not None:
                max_bin = int(np.searchsorted(np.fft.rfftfreq(n_fft, 1.0 / samplerate), self.cfg.freq_max))
                plot_vals = plot_vals[:max_bin]

            # Update bars
            for rect, h in zip(bars, plot_vals):
                rect.set_height(float(np.clip(h, self.cfg.db_floor, self.cfg.db_ceiling)))

            return bars

        interval_ms = int(1000.0 / max(1.0, self.cfg.update_hz))
        # Add save_count parameter to prevent caching warning
        anim = FuncAnimation(fig, update, interval=interval_ms, blit=False, save_count=100)

        try:
            plt.show()
        finally:
            self.stop()
            # Prevent premature garbage collection
            _ = anim

    def stop(self):
        self._stop_evt.set()
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None


# -------------------- CLI --------------------

def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Microphone FFT visualizer")
    p.add_argument("--samplerate", type=int, default=None, help="Sample rate (Hz), default: device default")
    p.add_argument("--blocksize", type=int, default=1024, help="Frames per audio block")
    p.add_argument("--channels", type=int, default=1, help="Input channels (1=mono)")
    p.add_argument("--device", type=str, default=None, help="Input device index or name")
    p.add_argument("--fft-size", type=int, default=None, help="FFT size (power of 2), default: >= blocksize")
    p.add_argument("--freq-max", type=float, default=None, help="Upper frequency limit for display (Hz)")
    p.add_argument("--smoothing", type=float, default=0.6, help="EMA smoothing factor 0..1")
    p.add_argument("--db-floor", type=float, default=-90.0, help="Lower dB limit")
    p.add_argument("--db-ceiling", type=float, default=-20.0, help="Upper dB limit")
    p.add_argument("--window", type=str, default="hann", help="Window function: hann|hamming|blackman|rect")
    p.add_argument("--update-hz", type=float, default=30.0, help="UI refresh rate (Hz)")
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    cfg = VisualizerConfig(
        samplerate=args.samplerate,
        blocksize=args.blocksize,
        channels=args.channels,
        device=args.device,
        fft_size=args.fft_size,
        freq_max=args.freq_max,
        smoothing=args.smoothing,
        db_floor=args.db_floor,
        db_ceiling=args.db_ceiling,
        window=args.window,
        update_hz=args.update_hz,
    )
    vis = AudioVisualizer(cfg)
    vis.start()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopping visualizer…", file=sys.stderr)
    except Exception as exc:
        # Give actionable diagnostics for common audio errors
        print(f"Error: {exc}", file=sys.stderr)
        if _sd_import_error is not None:
            print("Hint: install sounddevice: pip install sounddevice", file=sys.stderr)
        else:
            try:
                import sounddevice as sd  # noqa: F401
                print("Audio devices:")
                print(sd.query_devices())
            except Exception:
                pass
        sys.exit(1)