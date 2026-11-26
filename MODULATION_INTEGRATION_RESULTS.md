# SignalX waveform classification results

The checkpoint under `output/waveform_classifier/qualified_routes/model.joblib`
can route **BPSK, QPSK, 8-PSK, 16-QAM, binary FSK and GMSK** within the tested
standalone profile. It uses 8.192 ms of contiguous IQ, normalized to 1 MS/s.
LTE classification uses repeated PSS/SSS synchronization to authorize PBCH
decoding for the selected cell. A MIB requires a valid BCH CRC. The baseline
64-QAM route remains gated off because adjacent 256-QAM can produce
nearly indistinguishable classifier scores in these observations.

## Independent route qualification

The frozen six-route checkpoint was evaluated on 617 fresh parent waveforms
and 2,999 windows. At true SNR ≥10 dB, 736 of 744 eligible windows were routed,
and every routed label matched ground truth. There were 36 false accepts among
1,480 unsupported or noise challenge windows. The 124 high-SNR 64-QAM windows
were all declined.

| Route | Accepted and correct | Available at SNR ≥10 dB | Coverage |
|---|---:|---:|---:|
| BPSK | 124 | 124 | 100% |
| QPSK | 124 | 124 | 100% |
| 8-PSK | 124 | 124 | 100% |
| 16-QAM | 124 | 124 | 100% |
| Binary FSK | 124 | 124 | 100% |
| GMSK | 116 | 124 | 93.55% |

The six-route qualification met the 95% per-class precision, 70% per-class
coverage and 5% aggregate challenge false acceptance gates. The observed false
acceptance rates on adjacent 256-QAM and 4-FSK were 2.50% and 8.13% respectively.
4-GFSK and MSK were falsely accepted at 6.25% and 5.63%, so unfamiliar or closely
related waveforms still require care. Per-SNR accuracy, confusion matrices,
thresholds, test predictions and manifest hashes are in the run directory.
These results cover the synthetic profile with isolated emitters, approximately
80–180 kHz nominal occupied bandwidth, and the generated impairments. The AMC
model still needs independent over-the-air sessions for deployment validation.

## Training and retries

TorchSig and an independent pulse-shaping implementation supplied labeled
parents. Parent groups were split before creating IQ variants. Gain, CFO, phase,
sample-clock offset, timing, short echoes and AWGN varied across the tests. The
audit found no repeated parent seeds or waveform hashes across partitions or
attempts. The selected histogram gradient boosting model uses band-limited
features, blind timing and constellation fit, with class-specific thresholds
estimated using validation data. The route qualification changed dispatch
permissions only. The estimator and thresholds were frozen before that cohort.

| Attempt | High-SNR accuracy before acceptance gates | Precision among accepted high-SNR predictions | High-SNR coverage across seven labels | Unsupported false acceptance |
|---|---:|---:|---:|---:|
| First fit, 2,070 parents | 97.58% | 99.63% | 92.97% | 15.63% |
| Retrain with adjacent controls, 2,422 fresh parents | 98.27% | 100% | 84.79% | 2.09% |

The first fit accepted 63.28% of 256-QAM and 77.34% of 4-FSK. It covered only
65.32% of high-SNR 64-QAM. The retrain added both as separate rejection classes
and reduced their false acceptance to 1.88% and 6.88%. The 64-QAM threshold still
failed development precision and coverage. A follow-up using in-band SNR as
additional evidence did not find a threshold that met both limits. A separate
three-window comparison reached 80% precision and 8.33% coverage on 48 fresh
64-QAM parents, so that rule was not retained.

## LTE and receiver handoff

The short LTE acquisition initially missed PBCH on the repository's RTL-SDR
recording. An extended acquisition with finer CFO spacing recovered the expected
PCI 142. The classification gate recovered the expected PCI and a CRC-valid
MIB in all 64 generated LTE captures at 1.92 and 2 MS/s, and in the 1860 MHz
recording. The generated suite included eight captures at each of −5, 0, +0.5,
+1, +2, +3, +5 and +10 dB. Eight additional captures with deliberate PBCH
corruption were correctly classified as LTE and yielded no MIB. Noise, generic
OFDM and standalone QPSK accounted for 24 controls and zero PBCH attempts.
The LTE receiver determines data-channel modulation during subsequent processing.

The public entry points are `rf-classify` and `WaveformClassifier.classify_event`.
`create_standalone_capture_pipeline` provides a separate 32,768-sample event
limit for native-rate adaptive captures. Run classification after capture or in
an on-demand worker. The existing real-time profile has a 4,096-sample limit and
retains its own qualification. Sustained performance of the longer capture
profile with simultaneous classification still needs measurement.

On independent synthetic burst recordings, the detector-to-classifier path
routed **48 of 48 supported bursts** correctly at each of 1 and 1.92 MS/s. It
issued zero routes on 32 out-of-scope cases at each rate. Emitted capture bytes
matched their input spans. The file CLI also produced the expected GMSK route
from a held-out positioned IQ window.

The packed numeric tree evaluator agreed with scikit-learn on all 2,999 held-out
top labels, with a maximum probability difference of 6.67e-16. Decisions near a
tie or threshold fall back to the estimator. The repeated capture check kept
the same route counts. The warmed inference measurements, including features
and rate conversion, were 73.24 ms p50 and 119.56 ms p95 at 1 MS/s and 84.55 ms
p50 and 121.67 ms p95 at 1.92 MS/s on this host. These timings place the
classifier outside the synchronous acquisition path.

## Positive-SNR follow-up

The follow-up uses separate test cohorts at +0.5, +1, +2, +3, +5, +10, +15,
+20 and +25 dB. A route must correctly dispatch at least 70% of its test
windows at every measured level and reach at least 95% precision. The
challenge set includes noise, adjacent modulation orders and waveform types
outside the model's scope. Its overall false-route limit is 5%.

In the new detector-to-classifier baseline, the detector retained all 126
known bursts at each input rate. The original six-route checkpoint routed
100 of 108 in-scope bursts at 1 MS/s and 99 of 108 at 1.92 MS/s. No burst went
to the wrong receiver. At 1.92 MS/s, 16-QAM accounted for eight of the nine
declines. All eight were between +0.5 and +3 dB. Synthetic burst SNR here is
referenced to a 1 MHz noise bandwidth.

The first positive-SNR fit increased the training weight near the boundary.
It correctly routed 11 of 31 16-QAM windows at +0.5 dB, 18 at +1 dB and 21 at
+2 dB. A second fit used noise-corrected cumulants after filtering near the
recovered symbol rate. On its separate holdout it routed 27, 27 and 26 of 31
16-QAM windows at the same levels. Recalibration on the development split
raised the confidence thresholds and added a 6 dB estimated in-band SNR
floor for the 16-QAM route. The fresh evaluation routed 1,610 of 1,674 eligible
windows correctly, compared with 1,524 for the original checkpoint on the
same IQ. The false-route rate fell from 4.34% to 0.56%.

The recalibrated six-route trial failed the per-SNR gate for 16-QAM. At +0.5 dB
it routed 20 of 31 correctly, below the 70% coverage floor. At +1 and +3 dB
the accepted 16-QAM decisions had 92.9% and 93.3% precision, respectively.
The 64-QAM fit continued to confuse adjacent QAM orders. Both QAM orders
remain outside the positive-SNR route scope. The original ≥10 dB checkpoint
retains its separate historical six-route qualification.

The released positive-SNR checkpoint is
`output/waveform_classifier/positive_snr_release/model.joblib`. Five routes
passed all nine SNR cohorts on a new holdout with 40 independently generated
parents per class. The checkpoint correctly routed **1,766 of 1,800** eligible
windows and falsely routed 0.15% of challenge windows. At +0.5 dB it correctly
routed 196 of 200 eligible windows.

| Route | Correct routes | Lowest correct-route rate across SNR levels | Precision |
|---|---:|---:|---:|
| BPSK | 360 / 360 | 100% | 100% |
| QPSK | 357 / 360 | 97.5% | 100% |
| 8-PSK | 360 / 360 | 100% | 99.45% |
| Binary FSK | 360 / 360 | 100% | 98.90% |
| GMSK | 329 / 360 | 87.5% | 99.70% |

Through the detector and capture API, the released checkpoint correctly routed
86 of 90 supported bursts at 1 MS/s and 87 of 90 at 1.92 MS/s, with zero wrong
routes among those supported bursts. At 1.92 MS/s one of 90 out-of-scope bursts
was falsely routed. The burst was 4-FSK at nominal +5 dB and went to GMSK.
Inference p95 on the exact windows was 64.0 ms at 1 MS/s and 70.9 ms at
1.92 MS/s. Emitted event IQ matched the input bytes.

The holdout used synthetic IQ. Standalone measurements below +0.5 dB, on
independent radio captures, and with sustained live acquisition and inference
remain open.

## Downloaded public IQ evaluation

The released checkpoint was evaluated with its saved confidence thresholds and
route list. Its SHA-256 was
`ab27099091443f79870bc0244871bc2c4e05770be2152526d50294999cbc8ea0`.

- **CSPB.ML.2018R2 Batch 1.** Downloaded 320 original `.tim` records in 16 runs
  of 20 equally spaced through the archive's physical order. Checked each ZIP
  member's CRC and paired it with the author's revised truth file. Scored one
  contiguous 8,192-sample window at offset 4,096 from each 32,768-sample record.
  The dataset defines frequencies relative to the sample rate. The benchmark
  preserves the IQ samples and uses the equivalent 1 MS/s frequency axis.
  For the raised-cosine signals, the full-band SNR estimate is the published
  in-band SNR plus `10 log10(normalized signal bandwidth)`, with bandwidth
  derived from the published symbol rate and roll-off. [Dataset and revised labels](https://cyclostationary.blog/2023/09/25/cspb-ml-2018r2-correcting-an-rng-flaw-in-cspb-ml-2018/) · [Truth-file field definitions](https://cyclostationary.blog/2019/02/15/data-set-for-the-machine-learning-challenge/)
- **RF-StegoSignals.** Downloaded the first 80 ms of all 25 published clips at
  2 MS/s and used auto routing. The payload size and annotated sample count
  identified eight 64-bit-per-component files despite their declared 32-bit
  format. The publisher's source draws the reported SNR separately from the
  applied noise setting. These wide, rectangular-pulse PSK and QAM clips and
  the accompanying GFSK clips provide a stress test with unverified SNR.
  [Publisher's files](https://github.com/tegridydev/rf-stego-dataset/tree/918a29640d1dd5cc8c7fe6f9c74c60241b9189d0/rf_dataset/sample-25-run) · [Generator source](https://github.com/tegridydev/rf-stego-dataset/blob/918a29640d1dd5cc8c7fe6f9c74c60241b9189d0/rf-gen.py)
- **LTE-Cell-Scanner.** Downloaded the 1,815.3 MHz HackRF downlink capture.
  Converted interleaved signed 8-bit IQ and applied anti-alias filtering and
  a 10:1 rate conversion from 19.2 to 1.92 MS/s before auto routing. The LTE
  gate selected PCI 301. All three PBCH attempts were restricted to that cell,
  and the CRC-valid MIB reported 100 resource blocks and 20 MHz downlink
  bandwidth. [Published capture and format notes](https://github.com/JiaoXianjun/LTE-Cell-Scanner/tree/e7f71cbd4fa9f5ee5b97a58b2fb236ac13e4b8b1/regression_test_signal_file)

| CSPB truth label | Tested | Correct demodulator route | Declined | Wrong demodulator route |
|---|---:|---:|---:|---:|
| BPSK | 40 | 38 | 2 | 0 |
| QPSK | 40 | 27 | 13 | 0 |
| 8-PSK | 40 | 32 | 8 | 0 |
| π/4-DQPSK | 37 | 0 | 13 | 24 to QPSK |
| MSK | 41 | 0 | 41 | 0 |
| 16-QAM | 41 | 0 | 41 | 0 |
| 64-QAM | 41 | 0 | 41 | 0 |
| 256-QAM | 40 | 0 | 40 | 0 |

Across the full CSPB sample, 97 of 120 supported windows routed correctly
and 24 of 200 challenge windows were falsely routed. Overall precision among
issued routes was 80.2%. The 80–180 kHz equivalent-bandwidth subset at an
estimated positive full-band SNR contained 21 supported windows and 28
challenge windows. All fell between 0 and +3 dB. It yielded 20 correct routes
and six false routes, all π/4-DQPSK sent to QPSK. This exceeded the 5% maximum
challenge false-route rate even within the matched subset. The synthetic
CSPB sample covered BPSK, QPSK and 8-PSK among the released routes. External
positive-SNR coverage for GMSK and binary FSK remains open.

The RF-StegoSignals test declined 23 clips and routed two 8-PSK clips to
BPSK. These were the only two routes among its 14 supported-label clips.
The 25 clips caused zero LTE detections and zero PBCH calls.

The per-window predictions, source hashes, and decoding records are in
`output/external_waveform_test/public_iq_full_results.json`. From the downloaded
files, reproduce the evaluation with

```powershell
python -m benchmarks.evaluate_public_waveforms --data output/external_waveform_test --model output/waveform_classifier/positive_snr_release/model.joblib --cspb output/external_waveform_test/cspb_spread320.zip --output output/external_waveform_test/public_iq_reproduction.json
```

## Reproduction

Use a training environment with TorchSig 2.2.0 and scikit-learn 1.9.1. For local
inference use `pip install -e '.[classification]'` with the same scikit-learn
version as the checkpoint. All trained files are in `output/waveform_classifier/`.

```powershell
python -m benchmarks.train_waveform_classifier --output output/new_attempt_1
python -m benchmarks.train_waveform_classifier --output output/new_attempt_2 --seed 20261121 --retry --parents 124 --controls 40
python -m benchmarks.qualify_waveform_routes --model output/new_attempt_2/model.joblib --output output/new_routes
python -m benchmarks.evaluate_waveform_capture --model output/new_routes/model.joblib --output output/new_capture_run.json --seed 20439 --repetitions 8
python -m signal_processing.classification.waveform_cli --input data/lte_samples/f1860_s1.92_1s_strong.cf32 --sample-rate 1920000 --profile lte
```

To reproduce the released positive-SNR scope, retain the training report and
the development feature matrix when passing the checkpoint to qualification.

```powershell
python -m benchmarks.train_waveform_classifier --retry --positive-snr --matched-symbols --controls 40 --jobs 2 --feature-workers 3 --seed 20261127 --output output/positive_snr_fit
python -m benchmarks.train_waveform_classifier --test-only --retry --positive-snr --matched-symbols --parents 160 --controls 40 --feature-workers 4 --seed 20261201 --output output/positive_snr_holdout
python -m benchmarks.qualify_waveform_routes --positive-snr --model output/positive_snr_fit/model.joblib --fresh-holdout output/positive_snr_holdout --scope bpsk qpsk 8psk 2fsk gmsk --output output/positive_snr_release
python -m benchmarks.evaluate_waveform_capture --model output/positive_snr_release/model.joblib --output output/capture_positive_release.json --seed 20461 --repetitions 2 --positive-snr
```

The selected regression run passed 94 tests. Ruff and `git diff --check` passed.
