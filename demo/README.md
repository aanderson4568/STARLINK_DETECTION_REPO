# Demo: record, scan and plot the Starlink D2C channel

The three scripts used on Tuesday 10 Nov 2026 to record and decode Starlink Direct-to-Cell
(STARLINK-11609 and STARLINK-11328) from the Notre Dame campus. RECEIVE ONLY: nothing here transmits.

Run these from this `demo` folder, with the project's Python turned on first
(`..\.venv\Scripts\Activate.ps1`):

**1. Record** (HackRF + antenna, 3 minutes, about 2.8 GB):
```
python starlink_capture.py
```
`python starlink_capture.py 0.5` records 30 s instead. Ctrl+C stops early and keeps the file.
Settings at the top of the file are Tuesday's: 1992.5 MHz, amp on, LNA 40, VGA 30.
If the level check says CLIPPING, set `HACKRF_AMP = False` (near strong transmitters).

**2. Scan and decode** (one 70 ms slice every 10 s, about 3-5 minutes for 3 minutes of recording):
```
python starlink_scan.py out\starlink\d2c_<date>_<time>.cs8
```
The capture prints this exact command when it finishes. Add a number to change the spacing
(`... .cs8 5` = every 5 s). Results go to `<file>_scan.csv`. A detection is a line with
`*** LTE CELL FOUND`; `SIB1 PASS` means the broadcast message decoded with its CRC passing.

**3. Plot** (waterfall + spectrum with a slider): opens automatically after the scan, at the first
cell found. To open it directly, optionally at a start time in seconds:
```
python lte_plot.py out\starlink\d2c_<date>_<time>.cs8 30
```

Recordings are saved in `demo\out\starlink\`. dBm is shown when the gains match a calibration in
`demo\out\` (amp on / LNA 40 / VGA 30 does), assuming no external LNA.

The other files are what these three import: `decode.py` (the LTE decoder), `starlink_record.py`
(the per-slice check), `hackrf_rx.py`, `hackrf_cal.py`, `helper.py`, `source.py`.
These are copies; the main versions are in the folder above.
