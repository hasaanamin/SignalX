# SignalX: Portable Multi-Mode Signal Generation and Real-Time Signal Analysis Platform with LTE-Based Validation Framework

[![CI Pipeline](https://github.com/hasaanamin/SignalX/actions/workflows/ci.yml/badge.svg)](https://github.com/hasaanamin/SignalX/actions/workflows/ci.yml)
[![CD Release](https://github.com/hasaanamin/SignalX/actions/workflows/cd.yml/badge.svg)](https://github.com/hasaanamin/SignalX/actions/workflows/cd.yml)
[![Python Version](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/)
[![Tests Status](https://img.shields.io/badge/tests-1%2C878%2B%20passed-brightgreen.svg)](tests/)
[![Milestone](https://img.shields.io/badge/Milestone-FYP--1%20Mid--Supervisory%20Evaluation-orange.svg)](#)
[![Institution](https://img.shields.io/badge/FAST-School%20of%20Computing-red.svg)](http://nu.edu.pk/)
[![Industry Partner](https://img.shields.io/badge/Partner-RIMS-blueviolet.svg)](#)

---

## 1. Executive Summary & Product Vision

**SignalX** is an industry-grade software-defined radio (SDR) platform providing real-time RF signal ingestion, causal noise estimation, adaptive energy detection, transient burst segmentation, zero-copy circular buffering, and mathematical feature extraction. It incorporates an end-to-end **3GPP 4G LTE Receiver and Protocol Studio** serving as an over-the-air validation benchmark for hardware, DSP pipelines, and cellular network telemetry.

Developed as a Final Year Project at the **FAST School of Computing, National University of Computer and Emerging Sciences (NUCES)** in collaboration with **RIMS**:
- **Muhammad Hasaan (23i-0019)**: Core DSP Architecture, 8-Step LTE Receiver Pipeline, Native srsRAN Turbo Decoding, Protocol Studio UI.
- **Saleh Mubashar (23i-0724)**: High-Throughput Ring Buffering, Zero-Copy Shared Transport, SDR Ingestion (ADALM-PLUTO / RTL-SDR), and CI/CD Automation.
- **Project Supervisor**: **Dr. Hina Ayaz**

---

## 2. Architecture & Pipeline Overview

The platform is designed following strict IT industry practices, featuring zero-allocation hot paths, immutable sample contracts, and decoupled multi-process execution:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        Signal Ingestion Layer                          │
│  [ADALM-PLUTO SDR]  │  [RTL-SDR / HackRF]  │  [Binary Replay (cf32)]   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Positioned complex64 IQ Blocks
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   High-Throughput Transport & Buffering                │
│       • CircularIQBuffer (16k - 64k samples, zero-copy slot reuse)     │
│       • Windows MMCSS / HighQoS Performance Scheduling                 │
└───────────────────┬────────────────────────────────┬───────────────────┘
                    │                                │
                    ▼                                ▼
┌──────────────────────────────────────┐ ┌───────────────────────────────┐
│     Adaptive Detection Engine        │ │   8-Step LTE Protocol Studio  │
│  • Causal AR1/Gaussian Noise Tracker │ │  1. Kaiser FIR Resampler      │
│  • Multi-band Energy Detector        │ │  2. Coarse/Fine CFO Sweeper   │
│  • Pre/Post Trigger Event Segmenter  │ │  3. PSS/SSS Synchronization   │
│  • 56-Scalar Numerical Feature Vector│ │  4. Physical Cell ID (PCI)    │
│    (Welch PSD, Cumulants, Phase)     │ │  5. PBCH Slot Extractor       │
│  • Labelled HDF5 / Smoke Testbench   │ │  6. CRS SFBC Equalization     │
└──────────────────────────────────────┘ │  7. MIB Viterbi Decoder (CRC) │
                                         │  8. srsRAN C Turbo Decoder &  │
                                         │     SIB1 ASN.1 Telemetry      │
                                         └───────────────┬───────────────┘
                                                         │
                                                         ▼
                                         ┌───────────────────────────────┐
                                         │  Live Functional Interface    │
                                         │   • Tab 1: Pipeline Inspector │
                                         │   • Tab 2: Telemetry JSON     │
                                         │   • Tab 3: 60 FPS Real-Time   │
                                         └───────────────────────────────┘
```

---

## 3. The 8-Step LTE DSP & Protocol Studio (POC to Product)

As presented during the proposal defense proof-of-concept and baselined for the Mid-Supervisory Evaluation, SignalX implements the full LTE physical and control channel decoding chain:

| Step | Processing Block | Description & Standards Implementation |
|---|---|---|
| **Step 1** | **Raw IQ Ingestion** | Ingests complex64 samples from live SDR, `.cf32`, `.bin`, or `.npy` files with spectral power analysis. |
| **Step 2** | **Kaiser FIR Resampler** | 1201-tap Kaiser-windowed polyphase resampler converting $2.0\text{ MS/s} \to 1.92\text{ MS/s}$ (1:1 bypass for native rate). |
| **Step 3** | **PSS Synchronization** | Frequency-domain Zadoff-Chu correlation across roots $u \in \{25, 29, 34\}$ with coarse CFO sweep ($\pm 45\text{ kHz}$). |
| **Step 4** | **SSS & PCI Resolution** | Subframe-boundary detection, fine CFO phase estimation, and Physical Cell ID computation ($N_{\text{ID}}^{\text{cell}} = 3 N_{\text{ID}}^{(1)} + N_{\text{ID}}^{(2)}$). |
| **Step 5** | **PBCH Slot Extraction** | Extracts the 72 central subcarriers across symbols 0–3 of subframe 0 with multi-frame 40 ms BCH tracking. |
| **Step 6** | **CRS & Equalization** | Cell-specific Reference Signal (CRS) channel estimation and Space-Frequency Block Coding (SFBC) diversity equalization. |
| **Step 7** | **MIB Viterbi Decoding** | Rate un-matching, 64-state tail-biting Viterbi decoding, and 16-bit CRC mask check for 1, 2, or 4 Tx antenna ports. |
| **Step 8** | **PDSCH Turbo & SIB1** | High-performance 3GPP Turbo decoding via native **srsRAN C** library (`srsran_fec.dll` / `.so`), CRC-24A validation, and ASN.1 PER SIB1 parsing. |

---

## 4. Live Functional Interface (GUI)

The platform provides a modern, high-framerate desktop interface developed with Qt and Tkinter:

- **Tab 1: Step-by-Step Inspector (Single Snapshot)**:
  Examines each of the 8 DSP pipeline stages on any selected dataset snapshot or live capture. Displays spectrum, Zadoff-Chu correlation peaks, constellation diagrams (QPSK/SFBC), and equalized channel frequency responses.
- **Tab 2: Decoded Protocol Data (JSON & Telemetry Cards)**:
  Real-time telemetry dashboard presenting decoded cellular information:
  - **Cell Identity**: Physical Cell ID (PCI), $N_{\text{ID}}^{(1)}$, $N_{\text{ID}}^{(2)}$, ECI, eNodeB ID, Sector ID, Tracking Area Code (TAC).
  - **Network Operator**: Mobile Network Operator (MNO) name, PLMN ID, MCC, MNC.
  - **Master Information Block (MIB)**: System Frame Number (SFN), Downlink Bandwidth (MHz & Resource Blocks), Antenna Ports, PHICH config.
  - **Control & Broadcast**: PCFICH CFI, PDCCH DCI 1A, SIB1 payload bits.
- **Tab 3: Continuous Live Stream (60 FPS Real-Time)**:
  Zero-lag 60 FPS real-time waterfall, FFT spectrum analyzer, and running cell synchronization status at 2 MS/s streaming rates.

---

## 5. Over-The-Air Validation Against MATLAB Ground Truth

SignalX was evaluated against real-world over-the-air LTE transmissions recorded via RTL-SDR at 1860 MHz (`f1860_s1.92_g0_1s_strong_rtlsdr.bin`). The decoded parameters achieved 100% agreement with published MATLAB LTE Toolbox ground truth:

| Decoded Metric | SignalX Observed Result | MATLAB Ground Truth | Verification Status |
|---|---|---|:---:|
| **Physical Cell ID (PCI)** | **142** ($N_{\text{ID}}^{(1)}=47, N_{\text{ID}}^{(2)}=1$) | **142** ($N_{\text{ID}}^{(1)}=47, N_{\text{ID}}^{(2)}=1$) | **MATCH** |
| **Antenna Ports** | **2 Tx Ports** | **2 Tx Ports** | **MATCH** |
| **Downlink Bandwidth** | **20.0 MHz** (100 Resource Blocks) | **20.0 MHz** (100 Resource Blocks) | **MATCH** |
| **System Frame Number (SFN)** | **589** | **589** | **MATCH** |
| **Carrier Frequency Offset (CFO)**| **-41.4 kHz** | **-41.5 kHz** | **MATCH** |
| **PHICH Configuration** | Normal Duration, Resource = 1 | Normal Duration, Resource = 1 | **MATCH** |
| **PBCH CRC-16 Check** | **PASSED** (Valid Ant-2 Mask) | **PASSED** | **MATCH** |

---

## 6. Git Branching Strategy & CI/CD Pipeline

To meet FAST School of Computing and international IT industry product standards, SignalX implements a structured **GitFlow** model with full CI/CD automation:

```
  main ──────●─────────────────────────────● (v1.0.0-mid-eval Tagged Release)
              \                           /
  develop ─────●──────●───────────●──────● (Integration & Verification)
                \    /             \    /
  feature/* ─────●──●               ●──● (Isolated Feature Workstreams)
```

### 6.1 Meaningful Branch Hierarchy
- **`main`**: Production-ready release branch. Strictly tagged (`v1.0.0-mid-eval`). Direct commits disabled.
- **`develop`**: Integration branch for ongoing verified engineering work.
- **`feature/lte-dsp-and-protocol-studio`**: Contains the 8-step LTE receiver, native srsRAN C Turbo decoder, and live UI studio.
- **`feature/realtime-iq-stream-processing`**: Contains the high-throughput circular buffer, causal noise estimation, and SDR adapters.
- **`release/v1.0.0-mid-eval`**: Dedicated release staging branch for the FYP-1 mid-evaluation milestone.

### 6.2 GitHub Actions Continuous Integration (CI)
The automated CI pipeline (`.github/workflows/ci.yml`) runs on project branch pushes and pull requests to `main` or `develop`.
1. **Linting & Code Style**: Ruff syntax and correctness errors block CI. Full Ruff and Black reports identify style cleanup separately.
2. **Multi-OS Test Matrix**: Runs full pytest test suites across **Ubuntu** and **Windows** on Python 3.12 and 3.13.
3. **Native C Shared Library Build**: Builds the srsRAN FEC library with GCC on Linux and the srsRAN PSS adapter with MSVC on Windows.
4. **DSP & Numerical Gate**: Compares Periodograms, Welch PSD, circular variance, and cumulants against independent SciPy references.
5. **Over-The-Air Regression Gate**: Validates continuous synchronization and MIB decoding on reference OTA data.

### 6.3 GitHub Actions Continuous Delivery (CD)
The CD pipeline (`.github/workflows/cd.yml`) builds artifacts on version tags or manual runs. Version-tag pushes also publish a GitHub release.
1. **Python Distribution Packages**: Builds standard wheels (`.whl`) and source archives (`.tar.gz`).
2. **Windows Standalone Portable Bundle**: Packages an out-of-the-box portable application zip including runners (`run_lte_ui.bat`), configurations, test data, and pre-compiled DLLs.
3. **SHA-256 Checksums**: Automatically computes cryptographic hashes for supply chain security.
4. **Automated GitHub Release**: Publishes a release with changelog and downloadable binary assets.

---

## 7. Quickstart Guide

### 7.1 Installation
```bash
# 1. Clone repository with Git LFS
git lfs install
git clone https://github.com/hasaanamin/SignalX.git
cd SignalX
git lfs pull

# 2. Set up virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install --upgrade pip setuptools wheel
pip install -e ".[test,ui,classification,sib1]"
pip install torch   # needed by the over-the-air demo checkpoint
```

The trained checkpoints, demo recordings and validation evidence the demo loads are
stored in the repository through Git LFS. Launch the demo with `run_signalx_demo.bat`
(Windows) or `./run_signalx_demo.sh` (Linux). To run on a Raspberry Pi with a
PlutoSDR or AD9363 receiver, follow [RASPBERRY_PI.md](RASPBERRY_PI.md).

### 7.2 Launching the Live Functional Studio
```bash
# Windows Quick Launch:
run_lte_ui.bat

# Or via Python module:
python -m signal_processing.ui.lte_app
```

#### Wideband channel selection

Open **Wideband** in `run_signalx_demo.bat`. The **Simultaneous-signal demo**
shows BPSK, QPSK, and LTE together in a 5 MS/s capture. You can also open a
SigMF, `.cf32`, or `.npy` recording or start a live Pluto receive session.
**Record IQ** saves incoming Pluto samples or the displayed file or demo capture
as SigMF. Keep the `.sigmf-meta` and `.sigmf-data` files together.

Use **Selected row**, **Snapshot average**, or **Max hold** to choose the
spectrum trace. **Peak search** places a marker on the strongest visible bin.
Drag the marker after using **Set delta ref** to measure frequency and level
differences. The selected waterfall row provides channel power and 99% occupied
bandwidth inside the shaded band. **Upper limit** tests the displayed trace
within that band, and **Export CSV** saves the trace and its sample coordinates.
See [the spectrum analyzer architecture](SPECTRUM_ANALYZER_ARCHITECTURE.md) for
the vendor comparison, measurement definitions, and live coverage limits.

Click the waterfall to select a time and frequency, adjust the shaded band,
then click **Analyze selected channel**. **Spectrum & LTE** opens on the isolated
channel and tries LTE synchronization when the selection is wide enough. Its
spectrum and waterfall retain the source frequency offsets, snapshot time, and
displayed Wideband FFT values. Narrow selections can use a finer FFT when the
Wideband bins are too coarse. The synthetic channel buttons set the appropriate
selection width for BPSK, QPSK or LTE. For
central-band PBCH/MIB decoding, select 1.20–1.80 MHz around the LTE carrier center.
Move the **Inspect time** slider or click the waterfall to decode from a new
time. If you already recovered data from the previous selection, the receiver
refreshes it for the selected channel and time.
When a cell is confirmed, **Open LTE Broadcast** shows the synchronization,
PBCH CRC, MIB, and any verified SIB1 as JSON alongside the decoded summary.
Select the full downlink bandwidth when you want to decode SIB1.
**Find bursts in this signal** measures the selected band across the full
snapshot so the timeline retains onsets before the clicked time. In **Find
bursts**, select an event and click **Classify selected burst**. With no event
selected, **Classify channel** uses the current Spectrum & LTE time and band.
**Classification** shows the model inputs and receiver checks for that decision.
**Open Demodulated Data** shows recovered bits, verified packet or LTE fields,
or why recovery was unavailable. Live acquisition continues while the view is
frozen for selection.

The complex sample rate covers the full displayed span. The configured analog
bandwidth and guard near the edges determine the usable span. The new wideband
view supports selecting rates above 1.92 MS/s. Live throughput at those rates
depends on the Pluto connection and host. Use separate selections for signals
with disjoint spectra. Overlapping spectra within one selected channel remain
mixed in the isolated IQ.

#### Demo files for manual selection

Open the `.sigmf-meta` file and keep its matching `.sigmf-data` file beside it.
SigMF supplies the sample rate automatically. Leave Wideband's recording start
time at 0 seconds when opening these files.

| File | Open in | What to inspect |
| --- | --- | --- |
| [wideband_bpsk_qpsk_lte](data/demo/wideband_bpsk_qpsk_lte.sigmf-meta) | Wideband | The built-in synthetic scene. At about 70 ms, select BPSK at −1.45 MHz, QPSK at −0.65 MHz, or LTE at +1.10 MHz. Use a 0.36 MHz selection for PSK or 1.30 MHz for LTE. |
| [wideband_lte_rtlsdr_1860](data/demo/wideband_lte_rtlsdr_1860.sigmf-meta) | Wideband | Over-the-air LTE centered at 1860 MHz. Select −0.72 to +0.72 MHz to inspect the verified MIB. |
| `wideband_lte_band28_full.sigmf-meta` (local demo) | Wideband | Over-the-air Band 28. Select −5.2 to +5.2 MHz to inspect the MIB and CRC-verified SIB1 with PLMN 621-30. [Original recording and results](https://github.com/Oluwanifemilua/4G-LTE-Cell-Search-MIB-and-SIB1-recovery#capture). |
| [pulse_chirps](data/demo/pulse_chirps.sigmf-meta) | Deep Analysis | 12 ascending chirps at about 200 Hz. This is the same file the pulse demo button opens. |
| [pulse_tone_1khz](data/demo/pulse_tone_1khz.sigmf-meta) | Deep Analysis | 12 fixed-frequency pulses at +140 kHz, repeating at about 1 kHz. |
| [pulse_staggered_chirps](data/demo/pulse_staggered_chirps.sigmf-meta) | Deep Analysis | 14 descending chirps with alternating 2 ms and 3 ms pulse intervals. |

For the pulse files, use **Select visible area** and **Send selection to Pulse
Analysis** to inspect the entire train.

#### Pulse Analysis and Deep Analysis

Use **Select recording** in **Deep Analysis** to load SigMF, raw `.cf32`, or
complex `.npy` IQ. Supply the original sample rate for raw files. You can also
open a recording directly after saving it in Wideband.

**Open pulse demo recording** opens `data/demo/pulse_chirps.sigmf-meta`, a
60 ms synthetic recording with 12 chirp pulses. Use **Select visible area** and
**Send selection to Pulse Analysis** to inspect all 12 pulses at about 200 Hz.

Click a point on the waterfall to center the selection there. Scroll to zoom,
drag to pan, or move and resize the highlighted rectangle for finer control.
**Send selection to Pulse Analysis** measures pulses in that time and frequency
slice. Choose a detected pulse to see its power, frequency, phase and spectrum.
Change the threshold or minimum width and use **Detect pulses** to measure the
same selection again.
See [the analysis architecture](SIGNAL_ANALYSIS_ARCHITECTURE.md) for the vendor
references, measurement definitions, and recording format.

#### Live UDP loopback

Open **Live UDP / replay** from `run_signalx_demo.bat`, select **UDP IQ input**,
and click **Start receiver**. The default listener is `127.0.0.1:5510` at
2 MS/s. In a second PowerShell window, start the independent sender:

```powershell
.\run_lte_synth.bat
# Or next time, with a different port and waveform settings:
.\run_lte_synth.bat --port 5511 --pci 42 --snr-db 20 --cfo-hz 1000
```

Set the same destination port in the receiver before starting it. The sender
runs until you press Ctrl+C. Its waveform contains PSS, SSS, and PBCH, and the
receiver can verify the MIB CRC on the received IQ.

The listener accepts one sender per run. It accepts raw little-endian complex64
samples (interleaved float32 I and Q) or SignalX frames. A SignalX frame starts
with the four ASCII bytes `SXU1` and a little-endian unsigned 64-bit first-sample
offset, followed by the same IQ payload. Offsets let the receiver count missing
samples and reset synchronization across a gap. Use `--raw` to test hardware-style
datagrams without offsets, where UDP loss cannot be measured from the payload.
The receiver displays network gaps and local processing queue drops separately.
For a loaded demo PC, `--speed 0.25` slows delivery while keeping the LTE IQ
sample rate and receiver settings unchanged.

For compatible hardware or a local hardware bridge, send to the configured port
at 1.92 or 2 MS/s. If the sender is on another machine, use the receiving PC's
IPv4 address as the destination and bind the listener to that local interface.
An adapter is needed for other IQ encodings or packet formats.

### 7.3 Running the Complete Dataset UI
```bash
# Windows Quick Launch:
run_detector_complete_ui.bat

# Or via Python module:
python -m signal_processing.ui.hdf5_app --smoke-dataset detector_dataset_complete
```

### 7.4 Running Automated Verification Suites
```bash
# Run all 1,878+ unit and regression tests
python -m pytest tests/ -v

# Run LTE receiver install verification
python benchmarks/verify_lte_install.py
```

---

### 7.5 Classifying a Recorded Waveform

Use `rf-classify` to inspect a positioned `.npy` or little-endian `.cf32` IQ
observation. The legacy standalone checkpoint requires 8.192 ms of
contiguous IQ after rate conversion. At 1.92 or 2 MS/s, `--profile auto` checks for LTE
when the observation is at least 80 ms. Repeated, timing-consistent PSS/SSS
matches establish the LTE classification and enable PBCH decoding for the
selected cell. The result includes an `lte_mib` only when BCH CRC validation
succeeds. Supply `--model` to enable standalone classification in auto mode.
Explicit LTE analysis also accepts captures from 6 ms and requires a valid MIB
for captures shorter than 80 ms. The streaming CLI defaults to the FDD field
profile with a ±52.5 kHz carrier search.

```powershell
rf-classify --input data/lte_samples/f1860_s1.92_1s_strong.cf32 --sample-rate 1920000 --profile lte
rf-classify --input capture.cf32 --sample-rate 1920000 --profile auto --model output/waveform_classifier/positive_snr_release/model.joblib
```

Install the `classification` extra for standalone model inference. Use only a
trusted local checkpoint. The decision includes `demodulation_route` when a
receiver can be selected. The capture API accepts immutable `SignalEvent`
objects. See the [classification plan](MODULATION_INTEGRATION_PLAN.md) for the
qualification criteria and capture profile, and the
[evaluation report](MODULATION_INTEGRATION_RESULTS.md) for the tested SNR
levels and approved routes.

#### Over-the-air modulation candidate

The OTA-only candidate estimates modulation in isolated channels and uses up
to 32,768 contiguous IQ samples for its initial decision. At 2 MS/s, a rejected
estimate can use 131,072 contiguous IQ samples for a QPSK retry. The retry uses
an amplitude statistic to check for weak signal evidence before applying the
channel filter. The SignalX demo launcher loads the local OTA checkpoint when
available. In Spectrum, select a channel wide enough to enclose the signal.
The narrow FSK path supports selections down to 400 Hz when the capture
contains enough samples. Spectrum
and the CLI read the sample rate from SigMF metadata. Provide the original
sample rate for raw CF32 and NumPy recordings.

```powershell
& .venv-amc/Scripts/python.exe -m signal_processing.classification.waveform_cli --input capture.cf32 --sample-rate 2000000 --profile standalone --model output/ota_retrain/ota_only_improved/model.joblib
$env:SIGNALX_AMC_CHECKPOINT = "output/ota_retrain/ota_only_improved/model.joblib"
.\run_signalx_demo.bat
```

The launcher’s OTA checkpoint enables standalone symbol and bit recovery for
BPSK, QPSK, 8-PSK, square 16/64-QAM, binary FSK, and GMSK. A standalone
route requires burst-level recovery evidence. The CLI includes a `demodulation`
object with the recovered baud rate, carrier offset, bit count, and
`packed_bits_hex`. The last byte is zero-padded when necessary. `bit_mapping`
and `phase_ambiguity` describe the hard decisions and any unresolved rotations
or polarity. `clock_source` identifies blind acquisition and protocol-assisted
synchronization. AIS, Fine Offset WN34, and Oregon WMR500 frames appear in `packets`
when their checks pass. `symbol_recovery_failed` retains the modulation
estimate for additional inspection.

For a single isolated channel, the adaptive replay CLI can keep the first
verified modulation route for the rest of a detected signal. The measured-quiet
profile links adjacent chunks when a long capture reaches the storage limit.
The receiver can retry acquisition until it verifies a route. It then reuses
that route across linked chunks and clears it at signal end or when the IQ
stream is interrupted.

```powershell
python -m signal_processing.runtime.adaptive_cli --input capture.cf32 --sample-rate 2000000 --quiet-reference quiet.cf32 --standalone-model output/ota_retrain/ota_only_improved/model.joblib --demod-jsonl routed.jsonl --enforce-acquisition
```

Each output record includes a signal ID, sample interval, route, classifier-use
flag, and recovery result. PSK and square QAM preserve carrier, filter, and
symbol clock state after native acquisition. The tracker can bridge weak phase
observations and check nearby sampling times before reacquiring on the same
route. `clock_source` reports `tracked` or `blind`. A new blind lock can change
the unresolved phase ambiguity. Weak QPSK in a single IQ stream can use a
filter estimated from the quiet spectrum when noise varies across the band.
AIS recovery can retry with a narrower filter and requires a valid CRC.
The CLI publishes output as captures become available.

Use `--auto-quiet` in place of `--quiet-reference` to estimate quiet power
from the first 750 ms. Calibration excludes high-power outlier windows, and
replay still starts at the first input sample. Supply a separate quiet recording
when the input starts with a sustained signal and contains little quiet IQ.

For a recording with multiple narrow carriers, `--auto-channelize` discovers
occupied bands from overlapping raw IQ windows. Each new band receives the
recent IQ that led to its discovery, then keeps its own filter, detector and
demodulation route. Give the CLI the original recording rate.

```powershell
python -m signal_processing.runtime.adaptive_cli --input raw.cf32 --sample-rate 250000 --auto-quiet --auto-channelize --pulse-window-us 2000 --standalone-model output/ota_retrain/ota_only_improved/model.joblib --demod-jsonl narrowband.jsonl --enforce-acquisition
```

The summary shows the discovered frequency offsets and channel sample rates.
Routed sample indices are on the identified channel's sample grid. A busy
capture can fill the paced demodulation queue even when raw sample acquisition
keeps up.

#### Pulse detection and repetition measurements

Pass `--pulse-jsonl` to measure individual pulses and track their rising edges.
Use a quiet recording from the same sample rate and receiver settings.

```powershell
python -m signal_processing.runtime.adaptive_cli --input raw.cf32 --sample-rate 1000000 --quiet-reference quiet.cf32 --pulse-window-us 96 --pulse-min-width-us 128 --pulse-jsonl pulses.jsonl --offline
```

Pulse records contain arrival time, half-power width, SNR, and the observed
PRI and PRF since the previous complete pulse. The median PRF and PRI jitter
use up to eight intervals per channel and reset after input gaps. Adjust the
integration window for the pulse duration and sample rate. Short windows have
less noise averaging, and long windows can join closely spaced pulses.

#### Full-band LTE SIB1 and weak-burst detection

The full-band LTE file receiver can decode SIB1 on a centered FDD capture
with enough bandwidth for the cell's resource grid. Install the `sib1` extra
for ASN.1 parsing and use an environment with the native srsRAN Turbo decoder.
The OTA path checks the PDCCH grant CRC and PDSCH transport block CRC before
showing decoded SIB1 fields.

```powershell
python -m signal_processing.lte.sib1_ota --input full_band.cf32 --sample-rate 30720000
python -m signal_processing.runtime.adaptive_cli --input capture.cf32 --sample-rate 2000000 --quiet-reference quiet.cf32 --enforce-acquisition
```

The measured-quiet detector uses about 8 ms of integration. Supply a preceding
quiet IQ recording made with the same sample rate and receiver settings. The
OTA replay measured detection on long recorded bursts near −5 dB.

## 8. Requirements Traceability Matrix

| Requirement ID | Specification Description | Primary Implementation | Verification Suite | Status |
|---|---|---|---|:---:|
| **FR-01** | Immutable complex64 stream contracts | `signal_processing/core/contracts.py` | `tests/core/` | **Implemented** |
| **FR-02** | Timebase and sample discontinuity detection | `signal_processing/core/stream_compatibility.py` | `tests/core/` | **Implemented** |
| **FR-03** | Fixed-capacity ring buffering and zero-copy transport | `signal_processing/buffering/ring_buffer.py` | `tests/buffering/` | **Implemented** |
| **FR-04** | Causal energy detection and online AR1 noise tracker | `signal_processing/detection/online_noise.py` | `tests/test_online_noise.py` | **Implemented** |
| **FR-05** | Transient event segmentation with pre/post trigger | `signal_processing/segmentation/` | `tests/segmentation/` | **Implemented** |
| **FR-06** | 56-scalar feature extraction vector | `signal_processing/features/` | `tests/features/` | **Implemented** |
| **FR-07** | Decoupled multi-process worker architecture | `signal_processing/runtime/worker.py` | `tests/runtime/` | **Implemented** |
| **FR-08** | Desktop dataset replay and evaluation testbench | `signal_processing/ui/hdf5_runner.py` | `tests/test_hdf5_pipeline_ui.py` | **Implemented** |
| **FR-09** | Hardware SDR ingestion (ADALM-PLUTO / RTL-SDR) | `signal_processing/sources/pluto_source.py` | `tests/test_pluto_source.py` | **Implemented** |
| **FR-10** | Modulation classification baseline integration | `signal_processing/classification/` | Iteration 2 | *Planned* |
| **FR-11** | Carrier frequency recovery and constellation demod | `signal_processing/demodulation/` | Iteration 2 | *Planned* |
| **FR-12** | 8-step LTE receiver, MIB decoding & Turbo SIB1 | `signal_processing/lte/` | `tests/test_lte_*.py` | **Implemented** |

---

## 9. Project Governance & Compliance

- **Branching & Contribution Policy**: See [CONTRIBUTING.md](CONTRIBUTING.md).
- **Issue Templates**: Available in `.github/ISSUE_TEMPLATE/` for bug reports and feature requests.
- **Pull Request Template**: Available in `.github/pull_request_template.md`.
- **License**: Proprietary / FAST School of Computing Academic Project.
