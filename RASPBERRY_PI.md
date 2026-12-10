# Running SignalX on a Raspberry Pi 5 with an AD9363 SDR

SignalX receives through the PlutoSDR interface (`adi.Pluto`, IIO device
`cf-ad9361-lpc`). AD9363 boards that run Pluto-compatible firmware use the same
path. This setup has not yet been qualified on ARM or on physical SDR hardware;
see [PLUTO_ACQUISITION.md](PLUTO_ACQUISITION.md) for the acquisition contract and
the hardware tests that remain.

## 1. Hardware and OS

- Raspberry Pi OS **64-bit with desktop** (the GUI needs a desktop session).
- Official 27 W USB-C supply; the SDR draws significant USB power.
- Connect the SDR to a USB 3 (blue) port. A Pluto-style board appears as a USB
  network device at `192.168.2.1`. An Ethernet board uses its own IP address.

## 2. System packages and SDR check

```bash
sudo apt update
sudo apt install -y git git-lfs python3-venv python3-dev build-essential \
    libiio-utils libiio0 libiio-dev libfftw3-dev libxcb-cursor0 libxkbcommon-x11-0
iio_info -u ip:192.168.2.1     # must list ad9361-phy and cf-ad9361-lpc
```

If `cf-ad9361-lpc` is missing, the board is not running Pluto-compatible
firmware and the receiver will refuse it.

## 3. Clone with the large files

```bash
git lfs install
git clone https://github.com/hasaanamin/SignalX.git
cd SignalX
git lfs pull
```

The repository includes the classifier checkpoints under `output/`, the demo
recordings under `data/demo/` and the evidence the Validation tab reads.

## 4. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[ui,classification,sib1,pluto]" psutil
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[acceleration]"      # optional; skip if numba/pyfftw fail to build
python -m signal_processing.lte.native.build_srsran   # builds srsran_fec.so with gcc
```

- Keep scikit-learn at 1.9.x. The checkpoints were saved with it.
- The srsRAN PSS search adapter (`--blind-search srsran`) is Windows-only. Use
  the default search on the Pi.

## 5. Check the installation without the radio

```bash
python -m pytest tests -k "pluto or waveform_classification or turbo" -q
```

These tests use a simulated SDR driver.

## 6. Test with the SDR

**LTE (command line).** Tune to a nearby FDD LTE downlink, for example Band 3
around 1860 MHz:

```bash
export OPENBLAS_NUM_THREADS=1
python -m signal_processing.runtime.pluto_cli lte --uri ip:192.168.2.1 \
  --center-frequency 1860000000 --sample-rate 1920000 --gain-db 40 \
  --seconds 30 --require-mib > lte.jsonl
tail -1 lte.jsonl
```

Success is one or more `mib` lines and exit status 0. In the final `summary`
line, check `decoded_mibs` and the loss counters.

**GUI.** From the desktop session:

```bash
chmod +x run_signalx_demo.sh
./run_signalx_demo.sh
```

In **Wideband**, select **Start Pluto…**, enter `ip:192.168.2.1`, the centre
frequency, rate, bandwidth and gain. Drag across a band and select
**Analyze selected channel**. Useful real signals: LTE downlinks at 1800 or
2100 MHz, 433 MHz key fobs and weather sensors for Pulse Analysis, and 1090 MHz
ADS-B pulses.

## Notes

- The real-time gates were measured on a Windows laptop. If the summary reports
  queue drops on the Pi, stay at 1.92 MS/s, close other applications and prefer
  the command line to the GUI.
- The software enforces the standard 325 MHz to 3.8 GHz Pluto range.
- Acquisition is receive-only; SignalX never transmits.
- `pluto_cli adaptive` requires `--initial-noise-power` measured at the same
  manual gain, so test LTE and the GUI first.
