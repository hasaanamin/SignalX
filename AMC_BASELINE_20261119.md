# SignalX modulation baseline, 19 November 2026

The first CPU Random Forest is trained for isolated BPSK, QPSK, 16-QAM and 64-QAM
at 1 MS/s. Its inputs are 4,096 complex samples. On held-out synthetic parents,
the model reached **89.26% accuracy and 89.22% macro-F1 at SNR ≥10 dB**, just below
the 90% target. The complete −10 to +20 dB sweep reached 64.44% accuracy and
64.22% macro-F1. Live SDR data, detector-produced windows, cellular classification
and inference alongside acquisition remain unverified.

| SNR | Accuracy | Macro-F1 |
|---:|---:|---:|
| −10 dB | 26.67% | 26.41% |
| −5 dB | 27.22% | 26.63% |
| 0 dB | 51.67% | 49.67% |
| 5 dB | 77.78% | 77.75% |
| 10 dB | 83.33% | 83.22% |
| 15 dB | 92.22% | 92.19% |
| 20 dB | 92.22% | 92.11% |

Each SNR has 180 test windows from 60 independent parents. Across the three
high-SNR conditions, the forest mistook 25 of 135 16-QAM windows for 64-QAM and
17 of 135 64-QAM windows for 16-QAM. The majority-class baseline reached 25.00%
across the full sweep. A forest using only generator nuisance settings reached
23.33% on the same held-out parents.

## Corpus and training

TorchSig 2.2.0 generated 100 independent parents per class. The 70/15/15 split was
assigned before waveform generation. Each parent contributed three disjoint
4,096-sample crops and seven SNR variants per crop. The 8,400 known-class windows
were split into 5,880 training, 1,260 validation and 1,260 test windows. An
additional 520 challenge windows came from independent noise, tone, FSK, OFDM,
8-PSK and GFSK parents, with 8-PSK and GFSK held out until the test. The audit
confirmed unique IQ windows, parent hashes and waveform seeds across splits.

Generation uses the same 80–180 kHz nominal bandwidth range for all four classes,
random fractional timing, carrier offset up to ±5 kHz, sample-clock offset up to
±40 ppm, gain, phase, a possible fractional-timed delayed echo and complex AWGN.
SNR is clean channel-output power divided by AWGN power over the full sample
bandwidth. The manifest records waveform metadata and augmentation parameters.
The existing detector corpus stayed separate.

SignalX extracts 21 amplitude, phase, cumulant and correlation features after
DC removal and joint I/Q RMS normalization. The median imputer fits on training
data only. Validation macro-F1 selected an unrestricted-depth forest with 200
trees and a four-sample minimum leaf from six candidates. Validation macro-F1
was 67.07%. The artifact was serialized before test scoring and reloaded for
evaluation. An independent audit recalculated 97 predictions from the stored IQ,
including one through the positioned raw-IQ CLI.

The experimental confidence cutoff retained 88.73% of known test windows and
falsely accepted **97.50%** of challenge windows. It is unsuitable for reliable
unknown or noise rejection. The checkpoint is an offline baseline. Feature
extraction plus inference measured 46.34 ms p50 and 55.98 ms p95 over the 97
audited windows, excluding model load and file reads.

## Artifacts and reproduction

The run directory is `output/amc_20261119/baseline/`. It contains `model.joblib`
(5,056,738 bytes), `metrics.json`, `test_predictions.jsonl`, `manifest.jsonl`,
`iq.npy`, `features.npz`, `audit.json` and `heldout_example.cf32`. The metrics
record the checkpoint and manifest SHA-256 hashes. Load the local trusted
checkpoint with the matching scikit-learn version.

The observed environment used Python 3.14.7, NumPy 2.5.2, SciPy 1.18.0,
TorchSig 2.2.0, PyTorch 2.13.0, Numba 0.67.0, scikit-learn 1.9.1 and joblib 1.6.0.
Run from the repository root in a training environment with those libraries.

```powershell
python -m benchmarks.train_modulation --output output/amc_reproduction
python -m signal_processing.classification.cli --model output/amc_20261119/baseline/model.joblib --input output/amc_20261119/baseline/heldout_example.cf32 --sample-rate 1000000 --start 16
```

The feature aggregation and higher-order suites passed all 63 tests. Ruff and
`git diff --check` passed for the added code.
