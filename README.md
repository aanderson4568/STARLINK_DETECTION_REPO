# Starlink Direct-to-Cell Detection

Tools for detecting and decoding Starlink Direct-to-Cell (D2C) LTE downlink signals
(1990–1995 MHz) with low-cost SDRs, as groundwork for RadioHound-based sensing.

A PlutoSDR stands in for the satellite and a HackRF One for the ground sensor, so the
whole chain (record, plot, detect, decode) can be tested before field captures.

## What's here

| File | What it does |
|---|---|
| `lte_send.py` | Pluto transmits an LTE waveform (from MATLAB); HackRF records it; opens the plot |
| `lte_plot.py` | Waterfall + spectrum with a time slider; real dBm when a matching calibration exists |
| `decode.py` | Single-script LTE decoder: PSS/SSS (cell ID, frequency offset), MIB, CFI, DCI (with RNTI search), PDSCH (turbo decoding, CRC check), plus RSRP and SNR |
| `check_pluto_power.py` | Sends the LTE waveform at known dBm levels to a FieldFox and compares with its channel power |
| `check_hackrf_power.py` | Calibrates and checks the HackRF against the Pluto at 3 levels per gain setting (`strong` / `weak`) |
| `hackrf_cal.py` | Picks the HackRF calibration matching a recording's gains and frequency, for `decode.py` / `lte_plot.py` |
| `calibrate_hackrf.py` | Calibrates the HackRF against a signal generator (power offset, noise figure) |
| `check_level.py` | Checks the calibration with a very weak tone (e.g. −121 dBm) |
| `hackrf_rx.py` | HackRF recording with adjustable RF amp, LNA and VGA gain |
| `matlab/make_lte_waveform.m` | Generates the LTE test waveform (RMC R.6) in MATLAB's LTE Toolbox |
| `source.py`, `helper.py` | Pluto/HackRF control and file/plot helpers |
| `main.py`, `hop_test.py`, `scroll_view.py` | Earlier tone detection and frequency-hop tests |
| `out/lte_matlab.cf32` | The MATLAB LTE waveform used in the tests (5 MHz, 25 RB, cell ID 378) |

Recordings are not included (hundreds of MB each).

## Setup

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Also needed on PATH: `hackrf_transfer` (HackRF tools) and `iio_attr` / `iio_writedev` (libiio).

## Running

```bash
.venv\Scripts\python.exe lte_send.py      # send, record and plot
.venv\Scripts\python.exe decode.py        # decode the latest recording (out/lte_rx.cf32)
```

**Pluto power is set in dBm** (`PLUTO_TX_DBM`: average power at the Pluto's TX port). `source.pluto_atten_for()`
turns it into the Pluto's attenuation using the same model and FieldFox calibration as `hackathon_signals_cleaned`:
datasheet output at 0 dB attenuation (`PLUTO_MAX_DBM`) + the measured correction (`PLUTO_CAL_POINTS_DB`) + the
waveform's own RMS level (the LTE file sits 11.6 dB below full scale). Checked on a FieldFox (channel power):

| Frequency | Asked | Measured | Correction |
|---|---|---|---|
| 1992.5 MHz | −30.07 / −50.07 / −70.07 dBm (LTE, 4.5 MHz) | −30.3 / −50.0 / −69.7 dBm | **−10.9 dB** (errors −0.23 / +0.07 / +0.37 dB) |
| 2950 MHz | −30 / −50 dBm (BPSK, 300 kHz) | −41 / −61 dBm | **−11 dB** |

To add a point: `python check_pluto_power.py` (or `start` / `level` / `off` one step at a time).

**The HackRF reads the same dBm** (`check_hackrf_power.py`, Pluto cabled to the HackRF, 4.5 MHz channel power with
the HackRF's own noise subtracted). The middle level sets the offset for that gain setting; the others check it.

| HackRF gains | Pluto sent | HackRF read | Error |
|---|---|---|---|
| amp off / LNA 16 / VGA 16 (`strong`) | −29.97 / −49.97 / −69.97 dBm | −30.30 / offset / −70.21 dBm | −0.33 / — / −0.24 dB |
| amp on / LNA 40 / VGA 30 (`weak`, as `lte_send.py`) | −74.97 / −89.97 / −104.97 dBm | −74.85 / offset / −104.96 dBm* | +0.12 / — / −0.01 dB |

`decode.py` (RSRP, noise) and `lte_plot.py` (waterfall, spectrum) use these offsets automatically when the
recording's HackRF gains match and its frequency is within 5 MHz; otherwise they say why and show dBFS.

\*Without the Pluto's carrier leak. At its lowest settings the Pluto also leaks its carrier at about **−103 dBm**
(seen about 24 kHz from centre, the two radios' clock difference), so the total there is −101 dBm, not −105.
That leak is ~28 dB under the signal at −75 dBm and negligible above, but near the bottom of the Pluto's range
(a Starlink-level LTE carrier is about −96 dBm in 4.5 MHz) it adds up to a few dB -- an external attenuator after
the Pluto lowers both together.

**1990–1995 MHz is licensed spectrum.** Transmit there only over a coax cable with no
antennas. For over-the-air tests set `FREQ_HZ = 915e6` (unlicensed 902–928 MHz).
Receiving real Starlink signals is receive-only.

## Results so far

At 1992.5 MHz over cable, the decoder recovered the cell ID and MIB down to −3 dB SNR,
and the scheduling messages down to 0 dB (Starlink D2C's typical SINR). At Starlink's
signal strength (≈ −121 dBm RSRP) the HackRF alone reaches only about −7.5 dB SNR, so an
external low-noise amplifier (LNA) is needed for field captures.
