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
    # New: visualization modes
    mode: str = "bars"               # 'bars' (default) or 'spectrogram' or 'wave'
    spec_seconds: float = 8.0         # time window length for spectrogram (seconds)
    spec_colormap: str = "magma"     # matplotlib colormap name
    spec_vmin: Optional[float] = None # override vmin for spectrogram color scale (dB)
    spec_vmax: Optional[float] = None # override vmax for spectrogram color scale (dB)
    # Wave mode options
    wave_seconds: float = 3.0         # time window length for waveform (seconds)
    wave_color: str = "#00e5ff"      # line color for waveform
    wave_linewidth: float = 1.5       # line width for waveform
    wave_fill: bool = False           # fill area under curve for waveform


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
        n_bins = len(freqs)

        # Matplotlib figure setup
        fig, ax = plt.subplots(figsize=(10, 5))

        # Bars mode state
        bars = [None]
        # Spectrogram state
        img = [None]
        spec_buf = [None]
        t_extent = [self.cfg.spec_seconds]
        # Wave mode state
        wave_line = [None]
        wave_fill_poly = [None]
        wave_buf = [None]
        x_wave = [None]


        def rebuild_view():
            if self.cfg.mode == 'spectrogram':
                self.build_spectrogram(ax, n_bins, spec_buf, img, t_extent, freqs, samplerate)
            elif self.cfg.mode == 'wave':
                self.build_wave(ax, samplerate, wave_buf, x_wave, wave_line, wave_fill_poly)
            else:
                self.build_bars(ax, n_bins, samplerate, freqs, bars)
            fig.canvas.draw_idle()

        rebuild_view()

        # Keypress handler to toggle modes
        def on_key(event):
            if event.key == 'm':
                order = ['bars', 'spectrogram', 'wave']
                try:
                    idx = order.index(self.cfg.mode)
                except ValueError:
                    idx = 0
                self.cfg.mode = order[(idx + 1) % len(order)]
                rebuild_view()
        fig.canvas.mpl_connect('key_press_event', on_key)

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



        interval_ms = int(1000.0 / max(1.0, self.cfg.update_hz))
        anim = FuncAnimation(fig, self.update(0, wave_buf, x_wave, ax, samplerate, wave_line, wave_fill_poly, n_fft, img, spec_buf,
               bars, n_bins, freqs, t_extent), interval=interval_ms, blit=False)

        try:
            plt.show()
        finally:
            self.stop()
            _ = anim

    def build_bars(self, ax, n_bins, samplerate, freqs, bars):
        ax.clear()
        ax.set_title("Audio FFT (Bars)")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Level (dBFS)")
        y_init = np.full(n_bins, fill_value=self.cfg.db_floor, dtype=float)
        width = (freqs[1] - freqs[0]) if n_bins > 1 else (samplerate / 2.0)
        bars[0] = ax.bar(freqs, y_init, width=width, align='edge')
        ax.set_xlim(0, freqs[-1] if n_bins else samplerate / 2)
        ax.set_ylim(self.cfg.db_floor, self.cfg.db_ceiling)
        ax.grid(True, which='both', axis='both', alpha=0.2)

    def build_spectrogram(self, ax, n_bins, spec_buf, img, t_extent, freqs, samplerate):
        ax.clear()
        # Spectrogram look: hide axes for a "pure visualization" feel
        ax.set_title("Audio Spectrogram (Real-time)")
        ax.set_axis_off()
        time_bins = max(10, int(self.cfg.spec_seconds * max(1.0, self.cfg.update_hz)))
        buf = np.full((n_bins, time_bins), fill_value=self.cfg.db_floor, dtype=np.float32)
        spec_buf[0] = buf
        vmin = self.cfg.spec_vmin if self.cfg.spec_vmin is not None else self.cfg.db_floor
        vmax = self.cfg.spec_vmax if self.cfg.spec_vmax is not None else self.cfg.db_ceiling
        # imshow expects (rows, cols); map frequency -> rows, time -> cols
        img[0] = ax.imshow(
            buf,
            origin='lower',
            aspect='auto',
            interpolation='nearest',
            cmap=self.cfg.spec_colormap,
            vmin=vmin,
            vmax=vmax,
            extent=[0, self.cfg.spec_seconds, freqs[0] if n_bins else 0, freqs[-1] if n_bins else samplerate / 2],
        )
        t_extent[0] = self.cfg.spec_seconds

    def build_wave(self, ax, samplerate, wave_buf, x_wave, wave_line, wave_fill_poly):
        ax.clear()
        ax.set_title("Audio Wave (Real-time)")
        # Hide axes for non-graph look
        ax.set_axis_off()
        seconds = float(max(0.1, self.cfg.wave_seconds))
        samples = max(256, int(seconds * samplerate))
        wave_buf[0] = np.ones(samples, dtype=np.float32)
        # X from -seconds to 0
        x = np.linspace(-seconds, 0.0, samples)
        x_wave[0] = x
        # Y init zeros
        (line,) = ax.plot(x, wave_buf[0], color=self.cfg.wave_color, linewidth=float(self.cfg.wave_linewidth))
        wave_line[0] = line
        # Optional fill under the curve
        if self.cfg.wave_fill:
            wave_fill_poly[0] = ax.fill_between(x, wave_buf[0], 0, color=self.cfg.wave_color, alpha=0.2)
        else:
            wave_fill_poly[0] = None
        ax.set_xlim(-seconds, 0.0)
        ax.set_ylim(-1.0, 1.0)

    # Animation update function
    def update(self, _frame_idx, wave_buf, x_wave, ax, samplerate, wave_line, wave_fill_poly, n_fft, img, spec_buf,
               bars, n_bins, freqs, t_extent):
        now = time.time()
        if now - self._last_update < (1.0 / max(1.0, self.cfg.update_hz)):
            return ()
        self._last_update = now

        # Wave mode uses raw samples; bars/spec use FFT frame
        if self.cfg.mode == 'wave':
            # Drain queue
            chunks = []
            try:
                while True:
                    chunks.append(self._q.get_nowait())
            except queue.Empty:
                pass
            if not chunks:
                return ()
            if wave_buf[0] is None or x_wave[0] is None:
                self.build_wave(ax, samplerate, wave_buf, x_wave, wave_line, wave_fill_poly)
            buf = wave_buf[0]
            for c in chunks:
                c = np.asarray(c, dtype=np.float32).ravel()
                n = len(c)
                m = len(buf)
                if n >= m:
                    buf[:] = c[-m:]
                else:
                    buf[:-n] = buf[n:]
                    buf[-n:] = c
            # Update artists
            wave_line[0].set_data(x_wave[0], buf)
            if self.cfg.wave_fill:
                # Recreate fill for simplicity and correctness
                if wave_fill_poly[0] is not None:
                    try:
                        wave_fill_poly[0].remove()
                    except Exception:
                        pass
                wave_fill_poly[0] = ax.fill_between(x_wave[0], buf, 0, color=self.cfg.wave_color, alpha=0.2)
            return (wave_line[0],) if not self.cfg.wave_fill else (wave_line[0], wave_fill_poly[0])

        def compute_frame(n_fft):
            # Pull all queued chunks, keep only the last few to reduce latency
            chunks = []
            try:
                while True:
                    chunks.append(self._q.get_nowait())
            except queue.Empty:
                pass
            if not chunks:
                return None
            audio = chunks[-1]

            # Zero-pad or trim to n_fft
            if len(audio) < n_fft:
                pad = np.zeros(n_fft, dtype=np.float32)
                pad[: len(audio)] = audio
                audio = pad
            else:
                audio = audio[:n_fft]

            windowed = audio * window
            spectrum = np.fft.rfft(windowed, n=n_fft)
            mag = np.abs(spectrum)
            eps = 1e-12
            mag_db = 20 * np.log10(np.maximum(mag, eps))

            if self._mag_smooth is None or self._mag_smooth.shape != mag_db.shape:
                self._mag_smooth = mag_db
            else:
                alpha = float(np.clip(self.cfg.smoothing, 0.0, 0.999))
                self._mag_smooth = alpha * self._mag_smooth + (1 - alpha) * mag_db

            # Slice to freq_max if needed
            plot_vals = self._mag_smooth
            if self.cfg.freq_max is not None:
                max_bin = int(np.searchsorted(np.fft.rfftfreq(n_fft, 1.0 / samplerate), self.cfg.freq_max))
                plot_vals = plot_vals[:max_bin]
            return plot_vals


        # Compute FFT frame for other modes
        frame = compute_frame(n_fft)
        if frame is None:
            return ()

        if self.cfg.mode == 'spectrogram' and img[0] is not None and spec_buf[0] is not None:
            buf = spec_buf[0]
            if buf.shape[0] != len(frame):
                # Rebuild spectrogram if freq bins changed for any reason
                self.build_spectrogram(ax, n_bins, spec_buf, img, t_extent, freqs, samplerate)
                buf = spec_buf[0]
            # roll left and insert newest column at end
            buf[:, :-1] = buf[:, 1:]
            buf[:, -1] = np.clip(frame, self.cfg.db_floor, self.cfg.db_ceiling)
            img[0].set_data(buf)
            return (img[0],)
        else:
            # Bars
            if bars[0] is None:
                self.build_bars(ax, n_bins, samplerate, freqs, bars)
            for rect, h in zip(bars[0], frame):
                rect.set_height(float(np.clip(h, self.cfg.db_floor, self.cfg.db_ceiling)))
            return tuple(bars[0])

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
    # New mode & visualization options
    p.add_argument("--mode", type=str, choices=["bars", "spectrogram", "wave"], default="bars", help="Visualization mode")
    # Spectrogram
    p.add_argument("--spec-seconds", type=float, default=8.0, help="Spectrogram time window length (seconds)")
    p.add_argument("--spec-colormap", type=str, default="magma", help="Matplotlib colormap for spectrogram")
    p.add_argument("--spec-vmin", type=float, default=None, help="Spectrogram color min (dB)")
    p.add_argument("--spec-vmax", type=float, default=None, help="Spectrogram color max (dB)")
    # Waveform
    p.add_argument("--wave-seconds", type=float, default=3.0, help="Waveform time window length (seconds)")
    p.add_argument("--wave-color", type=str, default="#00e5ff", help="Waveform line color")
    p.add_argument("--wave-linewidth", type=float, default=1.5, help="Waveform line width")
    p.add_argument("--wave-fill", action="store_true", help="Fill area under waveform")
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
        mode=args.mode,
        spec_seconds=args.spec_seconds,
        spec_colormap=args.spec_colormap,
        spec_vmin=args.spec_vmin,
        spec_vmax=args.spec_vmax,
        wave_seconds=args.wave_seconds,
        wave_color=args.wave_color,
        wave_linewidth=args.wave_linewidth,
        wave_fill=args.wave_fill,
    )
    vis = AudioVisualizer(cfg)
    vis.start()

    #keep stopping until stopped
    while True:
        vis.stop()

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