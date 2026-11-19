"""Plot the HackRF recording exactly as recorded -- nothing fixed or adjusted.

Top:    waterfall  -- time across, frequency up, colour = how strong
Bottom: spectrum   -- frequency across, strength up (averaged over the window shown)
Slider: drag to scroll through the recording. Only the window on screen is analysed,
        so scrolling stays fast.

Run:  python lte_plot.py                       plot out/lte_rx.cf32 (the last lte_send.py run)
      python lte_plot.py out/starlink/<file>.cs8   plot a long field recording (any length:
                                                   only the part on screen is read from disk)
      python lte_plot.py <file> 42.5               open at 42.5 s instead of START_S
"""

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy import signal

import hackrf_cal

RX_FILE = sys.argv[1] if len(sys.argv) > 1 else "out/lte_rx.cf32"
START_S = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5   # where the slider starts (s)
LENGTH_MS = 20.0          # how much to show at once. 20 ms = 2 LTE frames

meta = json.loads(Path(RX_FILE).with_suffix(".json").read_text())
fs, fc = meta["sample_rate_hz"], meta["center_frequency_hz"]
if RX_FILE.endswith(".cs8"):
    # Long field recording (raw 8-bit I/Q from starlink_capture.py): far too big to load,
    # so read only the piece on screen, straight from disk.
    raw = np.memmap(RX_FILE, dtype=np.int8, mode="r")
    total_s = len(raw) / 2 / fs

    def read(i, n):
        iq = raw[2 * i:2 * (i + n)].astype(np.float32) / 128.0
        return (iq[0::2] + 1j * iq[1::2]).astype(np.complex64)
else:
    # Load into memory and release the file right away, so an open plot window never stops
    # lte_send.py from saving the next recording (Windows locks files that are kept open).
    x = np.fromfile(RX_FILE, dtype=np.complex64)
    total_s = len(x) / fs

    def read(i, n):
        return x[i:i + n]
START_S = min(START_S, max(0.0, total_s - LENGTH_MS / 1000))
n_show = int(LENGTH_MS / 1000 * fs)
started = dt.datetime.fromisoformat(meta["start_utc"]) if "start_utc" in meta else None

# Real power (dBm) needs a HackRF calibration made at the same frequency and gains as this
# recording (hackrf_cal.py finds it). Then: dBm = 10*log10(power as a fraction of full
# scale) + offset. Plotted per 15 kHz (one LTE subcarrier), the same bandwidth as RSRP.
SUBCARRIER_HZ = 15e3
cal, why = hackrf_cal.find(meta, Path(RX_FILE).parent)
if cal:
    OFFSET_DB = cal["offset_db"] + 10 * np.log10(SUBCARRIER_HZ)    # spectrogram is per Hz
    UNIT = "dBm per 15 kHz"
    print("Calibrated: showing real power in dBm (calibration from %s)" % cal["made"])
else:
    OFFSET_DB = 10 * np.log10(SUBCARRIER_HZ)
    UNIT = "dBFS per 15 kHz -- not calibrated"
    print("Not calibrated (%s) -- showing dBFS." % why)


def window(start_s):
    """Waterfall + spectrum for LENGTH_MS starting at start_s."""
    i = int(start_s * fs)
    chunk = read(i, n_show)
    # Short, overlapping pieces (128 samples = 0.017 ms, shorter than one 0.067 ms LTE symbol)
    f, t, power = signal.spectrogram(chunk, fs=fs, nperseg=128, noverlap=96, nfft=512,
                                     return_onesided=False)
    power_db = 10 * np.log10(np.fft.fftshift(power, axes=0) + 1e-30) + OFFSET_DB
    return np.fft.fftshift(f) / 1e6, (t + start_s) * 1000, power_db


# Fixed axis ranges, taken from windows spread across the whole recording,
# so quiet parts look quiet and loud parts look loud as you scroll.
samples = np.concatenate([window(s)[2].ravel() for s in np.linspace(0, total_s - LENGTH_MS / 1000, 8)])
vmin, vmax = np.percentile(samples, 20), np.percentile(samples, 99.5)

f, t, power_db = window(START_S)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8.5))
fig.subplots_adjust(bottom=0.14, hspace=0.35)

img = ax1.imshow(power_db, origin="lower", aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax,
                 extent=(t[0], t[-1], f[0], f[-1]))
ax1.set_xlabel("time (ms)")
ax1.set_ylabel("frequency (MHz from %.1f MHz)" % (fc / 1e6))
ax1.set_title("Waterfall: color = power (%s)" % UNIT)
fig.colorbar(img, ax=ax1, fraction=0.03, pad=0.01).set_label(UNIT)

# Average the power itself, then convert to dB (averaging dB values reads noise ~2.5 dB low).
mean_db = lambda p_db: 10 * np.log10(np.mean(10 ** (p_db / 10), axis=1))
(line,) = ax2.plot(f, mean_db(power_db))
ax2.set_ylim(vmin - 5, vmax + 5)
ax2.set_xlabel("frequency (MHz from %.1f MHz)" % (fc / 1e6))
ax2.set_ylabel("power (%s)" % UNIT)
ax2.set_title("Spectrum: average strength at each frequency (window shown above)")
ax2.grid(True)

slider = Slider(fig.add_axes([0.12, 0.03, 0.76, 0.03]), "start (s)",
                0, total_s - LENGTH_MS / 1000, valinit=START_S)
title = lambda s0: "%s%s" % (Path(RX_FILE).name, "   %s UTC" % (started + dt.timedelta(seconds=s0)).strftime(
    "%H:%M:%S.%f")[:-3] if started else "")
fig.suptitle(title(START_S))


def update(start_s):
    f, t, power_db = window(start_s)
    img.set_data(power_db)
    img.set_extent((t[0], t[-1], f[0], f[-1]))
    line.set_ydata(mean_db(power_db))
    fig.suptitle(title(start_s))
    fig.canvas.draw_idle()


slider.on_changed(update)
plt.show()
