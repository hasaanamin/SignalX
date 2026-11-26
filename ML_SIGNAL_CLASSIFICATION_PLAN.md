# SignalX ML signal classification plan

Prepared: 17 November 2026. This is a proposed implementation and evaluation plan, not a report of trained-model results.

## 1. Recommended scope and deliverable

Build a single classification service with two related capabilities:

1. Automatic modulation classification (AMC) for standalone single-carrier BPSK, QPSK, 16-QAM and 64-QAM.
2. Wireless technology classification for LTE and 5G NR downlink waveforms, initially restricted to declared FR1 profiles.

The UI can expose BPSK, QPSK, QAM, LTE and 5G NR, but the model should retain 16-QAM and 64-QAM as separate internal labels. Add explicit `unknown`, `noise/no_signal`, `mixed/unsupported` and `insufficient_data` outcomes. A confidence score does not establish standards compliance.

LTE and NR can themselves carry QPSK/QAM. Therefore these are not six mutually exclusive modulation names. For a six-class experimental baseline, define BPSK/QPSK/QAM labels as standalone single-carrier waveforms and LTE/NR labels as structured cellular waveforms. Do not infer the modulation of LTE/NR data channels from an unprocessed time-domain constellation. That is a separate receiver/demodulation task.

Treat QAM order as part of the specification; avoid a 4-QAM class alongside QPSK because of their equivalent constellation geometry up to rotation/scaling. Add 256-QAM only after the initial four modulation classes work.

Recommended model progression: feature-based Random Forest baseline, compact raw-IQ CNN/ResNet for AMC, and a compact longer-context spectrogram CNN for LTE versus NR. Use a hierarchical router only after a compatible acquisition profile and training set exist for all routed classes. The operator can select the capture profile for the first integrated version.

## 2. What SignalX already supplies

Inspected repository components:

- `signal_processing/features/`: ten feature families and the existing numerical feature pipeline, including normalized higher-order cumulants, amplitude, phase, correlation and spectral statistics.
- `signal_processing/runtime/feature_requests.py`: bounded asynchronous feature requests, including a classification request purpose. This is a request mechanism, not an implemented classifier.
- `signal_processing/runtime/process_analysis.py`: current process feature backend limit of 4096 IQ samples per event.
- `generate_torchsig_detector_dataset.py`: a TorchSig 2.2.0 generation wrapper.
- `detector_dataset_complete/dataset.json`: 480 detector-test recordings, 11 signal classes, white/AR1 noise, 1 MS/s, six full-band SNR levels, with overlap and noise-only scenarios. This is a detector test suite, not a ready-made AMC training corpus.
- `data/lte_samples/`: a small number of LTE recordings around 1.92 MS/s. These are useful regression fixtures, not enough independent training examples by themselves.
- `FINAL_RELEASE_LOCK.md`: unresolved acquisition/timing qualification issues. Adding ML must not be represented as resolving these.

The local machine reports approximately 7.7 GiB RAM and an NVIDIA GeForce MX550 with 2 GiB adapter memory. Use CPU feature baselines and small local smoke runs. Prefer a university/cloud GPU for repeated neural-network experiments. The Windows-reported memory is a planning observation; validate usable CUDA memory with the selected training environment.

## 3. Label and acquisition contracts

Store distinct fields instead of one ambiguous label:

```text
waveform_family: single_carrier | cellular | other | noise
modulation: bpsk | qpsk | qam16 | qam64 | unknown | not_applicable
technology: lte | nr | other | unknown | not_applicable
observation_profile: versioned bandwidth/rate/duration definition
```

For cellular samples, use `modulation=unknown/not_applicable` unless a specific demodulated physical channel and its true modulation are available. A cellular frame may include several channel modulation types.

Start with isolated emitters. Existing detector overlap examples remain challenge tests. A full-band activity event can contain multiple signals; one softmax label cannot identify them all. Frequency-separated signals require channelization first. Co-channel mixtures require rejection or a separately scoped separation/multi-label system.

### Profile A: standalone modulation

- Preserve native IQ and metadata. Start with 1024-sample and 4096-sample windows and compare them.
- Start at the existing synthetic 1 MS/s profile; use a declared 2 MS/s profile when required by actual capture. The duration is N/Fs, not a universal fixed time.
- Keep occupied bandwidth, symbol-rate distribution, gain, sample rate and window duration matched across modulation classes. Randomize plausible samples per symbol and pulse-shaping roll-off.
- Exclude clipped, discontinuous or mostly padded windows. Record quality reasons instead of forcing a label.

### Profile B: LTE/NR technology

- Start with standards-compliant full-channel file/replay examples around a common 10 MHz observation bandwidth where supported by the source data. A 15.36 MS/s representation is a candidate for matched 10 MHz examples, not a universal requirement and not a promise of live Pluto throughput.
- Record actual source rate, channel bandwidth, center offset, duplex mode, direction, NR numerology and capture duration. Select configurations whose useful spectrum fits the declared profile and filter transitions.
- Compare 10, 20 and 40 ms observations. Restrict initial NR results to the trained FR1 downlink configurations; do not claim all 5G, uplink or FR2 support.
- Longer windows may contain TDD silence or miss sparse synchronization bursts; keep that information and test random timing. Do not assume every crop contains an SSB.
- Do not upsample a 1.92 MS/s LTE capture and describe it as full-band cellular data. Upsampling does not restore unrecorded spectrum.

NR SS/PBCH blocks span 240 subcarriers: 3.6 MHz at 15 kHz SCS and 7.2 MHz at 30 kHz SCS before practical filter margins. Thus the existing approximately 2 MS/s path cannot preserve an entire such block. Narrow partial-band technology recognition can be investigated, but needs its own dataset and limited claim. See [3GPP TS 38.211](https://atisorg.s3.amazonaws.com/archive/3gpp-documents/Rel15/ATIS.3GPP.38.211.V1580.pdf).

Pluto's RF bandwidth and ADC rate are different from sustainable host streaming. Its specified RF coverage is 325 MHz to 3.8 GHz with up to 20 MHz instantaneous bandwidth; characterize actual loss-free transfer and CPU processing separately. See [Analog Devices product specifications](https://www.analog.com/en/resources/evaluation-hardware-and-software/evaluation-boards-kits/adalm-pluto.html) and [USB interface documentation](https://developer.analog.com/docs/system-level/tools/pluto/users/intro/).

For the FYP, a useful first demonstration is live standalone modulation classification plus LTE/NR classification from appropriate recorded IQ. Qualify wider-band live NR as a separate deliverable. Classification does not require implementing a complete 5G decoder.

## 4. Dataset selection

### A. TorchSig: primary controllable AMC training source

Use the version already recorded by the project, 2.2.0, for BPSK, QPSK, 16-QAM and 64-QAM generation and augmentation. Generate fresh classification recordings with independent payloads, seeds and channel realizations. Use generic OFDM as a negative/control class, not as cellular ground truth. Its pinned class list includes OFDM and GSM but no LTE or NR class: [TorchSig 2.2.0 class definitions](https://raw.githubusercontent.com/TorchDSP/torchsig/v2.2.0/torchsig/signals/signal_lists.py).

Retain the existing detector dataset as a regression/challenge set. If any part is used for training, remove it from final independent evaluation and document the change. Never apply the dominant emitter label to an unresolved mixture.

### B. RadioML: optional benchmark, not the deployment corpus

[DeepSig RadioML datasets](https://www.deepsig.ai/datasets/) provide historical modulation-recognition examples. 2016.10A has 11 modulation classes; 2018.01A has 24 types and 1024-sample examples. Use the required BPSK/QPSK/QAM subsets to reproduce a published-style benchmark. Neither supplies the complete LTE/NR task. DeepSig warns of known errata and recommends newly generated or real OTA data for new work. Its listed license is CC BY-NC-SA 4.0; confirm suitability before industry redistribution/use. Do not merge benchmark rows into a deployment corpus without provenance and split analysis.

Do not concatenate 128-sample 2016 examples to invent long coherent recordings. If parent-recording identifiers are unavailable, report that a row split cannot establish session-independent generalization. Dataset downloads and internal archive schemas have not been audited in this planning task.

### C. IDLab multi-RAT IQ dataset: first LTE/NR candidate

[Zenodo record 10811147](https://zenodo.org/records/10811147) supplies LTE, NR, Wi-Fi, ITS-G5, C-V2X PC5 and noise recordings, distributed as an approximately 1.2 GB ZIP. The LTE setup uses FDD and 10 MHz bandwidth; the NR setup uses NSA, TDD and numerology 1 at 10 MHz. The page reports 7500 examples per technology in each dataset cluster.

Use it for cellular classification and out-of-scope controls. Its limited configurations can make duplex timing or testbed characteristics correlate with labels. Inspect actual IQ encoding, sample rate, recording/session grouping and license before adopting it. Do not generalize its results to all cellular configurations.

### D. POWDER/GENESYS: external LTE/NR and session testing

[The dataset authors' POWDER page](https://genesys-lab.org/powder) describes OTA captures of MATLAB-generated LTE, NR and Wi-Fi waveforms from four base stations, with repeated recording sets across two days. It includes sample data plus SigMF-style metadata. It was collected for fingerprinting; relabel by waveform technology rather than transmitter identity. Preserve day, station and recording identifiers for evaluation. Confirm transfer availability and metadata-derived sample rates before ingestion.

Use one source for development and the other for external testing where profiles can be made compatible. If adapting to the external source, set aside separate sessions first and retain a fresh untouched target-domain test set.

### E. MATLAB: strongest optional controlled cellular generator

If the university provides the relevant toolboxes, use LTE waveform generation and `nrWaveformGenerator` to vary legitimate frame parameters, payloads, resource allocations, cell identities and channels. Export IQ plus a configuration manifest; train Python models on the exports. See [nrWaveformGenerator](https://www.mathworks.com/help/5g/ref/nrwaveformgenerator.html).

[MathWorks' spectrum-sensing example](https://www.mathworks.com/help/comm/ug/spectrum-sensing-with-deep-learning-to-identify-5g-and-lte-signals.html) is a useful reference, but its downloadable training material includes spectrogram images and pixel labels for segmentation. Verify whether time-domain IQ is included before choosing it for an IQ model. Adopting its image task would be a distinct experiment.

Without MATLAB, start with the real datasets and existing modulation generators. srsRAN/OpenAirInterface recording pipelines are possible later sources, but setup and waveform validation are separate engineering work. [py3gpp](https://github.com/catkira/py3gpp) supplies NR processing/simulation components; inspect supported configurations rather than assuming a complete replacement for the MATLAB waveform generator.

### F. Your own SDR data: required for the final hardware claim

Collect all supported waveform classes through the same receive hardware and preprocessing chain, using a controlled lab link. Capture several sessions with different gain, frequency offset, signal power, channel conditions and, where possible, devices/days. Use transmitter configuration or independent reference synchronization/decoding as ground truth. Frequency and the classifier's own prediction are insufficient labels.

Keep original recordings in SigMF or complex64 plus JSON; [SigMF](https://sigmf.org/) defines sample and metadata storage. Use HDF5 shards/manifests for training without losing parent identifiers. Do not upload an entire corpus to Git.

## 5. Model experiments

| Candidate | Inputs | Role |
|---|---|---|
| Logistic regression or linear SVM | Audited numerical features | Cheap sanity baseline |
| Random Forest, then optional histogram gradient boosting | Audited features and validity indicators | Main baseline and first CPU integration |
| Small 1D CNN / 1D ResNet | Two real-valued I/Q channels | Recommended AMC neural model |
| Small 2D CNN | Numeric log-power spectrograms over 10-40 ms | Recommended first LTE/NR neural model |
| Feature + IQ embedding fusion | Feature vector and learned IQ embedding | Optional experiment after baselines |
| CNN-LSTM/TCN | Sequence of IQ embeddings | Optional if temporal context is the demonstrated bottleneck |
| Transformer/foundation model | Large signal collections | Defer unless data/compute and baseline failures justify it |

CNNs and feature-based trees are established comparisons in RF classification, but no paper establishes which will win on SignalX data. See [O'Shea et al., Over the Air Deep Learning Based Radio Signal Classification](https://arxiv.org/abs/1712.04578).

### Feature baseline

Start from the repository's feature schema, not an assumed fixed unvalidated list of 56 floats. Read each feature's validity flag. Fit imputation only on training data; optionally include missingness indicators and audit whether they reveal the data source. Use scaling in linear/SVM models. Scaling is not required by tree models.

Audit absolute power, event duration, frequency offsets and bandwidth: these can be genuine information, but can also encode class-specific generation settings. Compare shape/statistical features alone against the full set. Do not feed path names, seeds, true SNR, transmitter IDs, class-dependent sample rates or annotation-derived boundaries into the classifier. SNR estimated from received IQ is different from generator truth and must be available under the same rules at deployment.

### Compact AMC network starting point

```text
float32 I/Q [batch, 2, 4096]
Conv1D stem, 32 channels, kernel 7
Residual stages: 32 / 64 / 128 channels, kernels 5
Strided downsampling + normalization + ReLU
Global average pooling
Small dense layer + dropout
Four class logits: BPSK / QPSK / 16-QAM / 64-QAM
```

Target fewer than roughly one million parameters as a design budget; compute the actual count and receptive field after implementation. A plain 3-4-layer CNN is an acceptable simpler starting point. Benchmark 1024 versus 4096 samples; do not assume a longer crop is always better.

### Cellular network starting point

Generate complex-IQ spectrograms numerically, including the correct positive and negative baseband frequency bins. Start with 1024-point Hann STFT and hop 512 for the candidate 15.36 MS/s profile, then test other resolutions. Preserve physical units and anti-alias when reducing image resolution. Use log-power arrays, not colored screenshots with axes, text or legends.

Begin with a small CNN using 16/32/64-channel stages, global pooling and a small head. Compare 128x256 and 256x512 input representations on local memory/accuracy; resizing can remove useful cellular structure, so evaluate it rather than treating it as harmless. Include generic OFDM/Wi-Fi controls and noise. Make the head's exact labels explicit, for example LTE / NR / in-scope other, with an independent rejection rule for unseen signals.

An optional flat six-class IQ baseline is useful only on a matched observation profile. Do not merge data captured through incompatible bandwidth/rate profiles and interpret a good score as full six-class recognition. A learned automatic router must itself be evaluated across every deployment class and supported profile; the conditional accuracy of its two specialist models is not the end-to-end score.

## 6. Data construction and leakage prevention

1. Inventory each source, file checksum, encoding, endian, actual rate, bandwidth, signal direction, parent capture, session/device/day, generation settings, ground-truth origin and license.
2. Create train/validation/test partitions by parent groups before making crops or augmentation. A 70/15/15 target is reasonable if enough groups cover every class; otherwise use group cross-validation and a separate session test. See [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html).
3. Keep every overlapping crop, gain copy, SNR copy, payload repetition and channel-augmented descendant of a parent waveform in the same split. Hold out base waveform seeds/configurations as well as noise seeds.
4. Fit learned transforms, imputation, calibration and thresholds using training/development partitions only. Retain an untouched test set.
5. Reuse one preprocessing implementation offline and at inference. DC removal and joint I/Q RMS normalization are candidate steps; maintain the relative I/Q scale and QAM amplitude information. Do not normalize each complex sample to unit magnitude or normalize I and Q independently.
6. Add physically plausible random phase, CFO, sample-clock offset, timing offset, gain, AWGN and multipath. Fit ranges to intended hardware; preserve metadata and valid bandwidth. Avoid clipped or aliased augmentations unless explicitly testing them.
7. For synthetic data, begin with SNR -10 to +20 dB in 5 dB increments; expand stress tests later. Record the SNR definition. Adding noise to a real recording with unknown original SNR does not establish an exact resulting SNR label.
8. Inspect constellations, spectra, raw samples and class distributions. Train a nuisance-only model from gain/rate/source/length metadata: strong prediction indicates confounds that need correction. Hold out a data source and a generator where feasible.

Noise is a separate decision from unknown waveform. Use representative noise-only captures and tune a validated signal-presence/quality gate. A maximum softmax threshold alone does not guarantee out-of-distribution detection. Calibrate scores on held-out development data and evaluate rejection against both exposed and previously unseen out-of-scope families. See [scikit-learn probability calibration](https://scikit-learn.org/stable/modules/calibration.html).

## 7. Practical dataset and training budget

These are starting budgets, not minimum sample counts that guarantee accuracy:

- AMC pilot: 2000 windows per class, four classes. At 4096 complex64 samples per window, raw IQ is about 262 MB before overhead.
- AMC expanded: 20,000 windows per class, four classes; about 2.62 GB raw IQ. Increase independent waveform/channel diversity before increasing nearly duplicate crops.
- Cellular pilot: use available parent recordings, initially several hundred to a few thousand windows per class. Aim for multiple independent sessions/configurations, and record the actual number of independent groups. Do not describe thousands of crops from one file as thousands of independent captures.
- A 20 ms observation at 15.36 MS/s occupies about 2.46 MB as complex64. Ten thousand materialized observations would use about 24.6 GB. Keep parent files plus crop manifests; cache compact STFT tensors selectively and load batches from disk.
- Reserve approximately 20-50 GB working disk initially, subject to the chosen downloads. An 8 GB RAM laptop must stream data rather than load the full corpus.

Use separate generation/training environments from the current application. Start with Python 3.11 or 3.12, choose mutually supported package versions, run CPU/CUDA smoke checks and then lock them. Preserve the repository's existing working environment.

Suggested neural defaults: AdamW, learning rate 1e-3, weight decay 1e-4, dropout 0.1-0.3, up to 30-50 epochs, early stopping after 7-10 unimproved validation epochs, and three final training seeds. Select by grouped validation macro-F1. Begin with small batches (for example 8-16 for the AMC CNN and 2-4 for the cellular CNN on the MX550), measure memory and adjust; these are not fit guarantees. A larger shared/cloud GPU can support larger batches. Do not promise a training duration before a measured pilot epoch.

Small hyperparameter search: input length, stage widths, learning rate and augmentation severity. Avoid a large model sweep before data integrity passes. Keep class-balanced sampling or weighted loss without generating implausible class-specific channels.

## 8. Evaluation and proposed acceptance criteria

Report separate results for synthetic held-out groups, held-out real sessions and an external dataset. Include the exact acquisition profile and ground-truth definition on every result table.

Required measurements:

- Macro-F1, balanced accuracy, per-class precision/recall, normalized confusion matrix.
- Per-SNR results where true or defensibly measured SNR is available.
- 16-QAM versus 64-QAM, LTE versus NR, cellular versus generic OFDM/Wi-Fi challenge results.
- Unknown false acceptance, known-signal rejection and retained coverage at the chosen operating threshold. Report both coverage and accuracy after rejection.
- Detector miss/reject rate and classifier performance on detector-produced crops, not only ground-truth-perfect windows.
- End-to-end results including router mistakes, abstentions and dropped jobs.
- Model size, model-only latency, preprocessing latency, observation duration, queue delay, total decision latency, memory, throughput and capture loss. Report cold and warmed operation separately.
- Confidence intervals or uncertainty across capture groups/seeds, not a misleading window-wise precision estimate.

Proposed review targets, to be agreed after the pilot: AMC macro-F1 >=0.90 for isolated signals at known SNR >=10 dB on held-out synthetic groups; real-session AMC and LTE/NR macro-F1 >=0.85 within the declared capture profile; unknown false acceptance <=5% on a declared challenge set, with known-signal coverage reported. These are goals, not expected or measured results, and may need adjustment based on the pilot. Do not promise high accuracy at -20 dB or general 5G recognition.

Include ablations: feature model versus IQ CNN; short versus long windows; with versus without augmentation; clean versus channel-impaired; within-source versus cross-source; all features versus nuisance-reduced features. The core FYP comparison can remain three meaningful models rather than many similar architectures.

## 9. Integration into SignalX

```text
SDR / file replay
  -> validated positioned IQ / ring buffer
  -> channelization and fixed observation windows
  -> quality and signal-presence checks
  -> bounded asynchronous classification request
       -> AMC feature baseline or IQ CNN
       -> LTE/NR longer-context classifier
  -> result with evidence, confidence, supported-profile status and timestamp
  -> desktop studio

Independent LTE synchronizer / CRC evidence can corroborate a technology result.
```

A cellular classifier needs sliding observations even when no energy-triggered event occurs. Do not make LTE/NR recognition depend exclusively on burst ON/OFF segmentation. Select/channelize one emitter before single-label classification.

For longer cellular windows, introduce a dedicated bounded observation/inference worker or extend the transport with tests. Do not push them into the current process feature backend's 4096-sample cap. Keep inference, feature extraction, disk access and UI rendering off the acquisition callback. Bound history and queues, define overload outcomes and reject stale results across reset/retune generations.

Start with a few classifications per second per selected channel and measure the complete latency budget. UI refresh rate does not require that many new ML inferences. Preserve raw IQ and metadata; normalization and resampling belong to explicitly derived data.

Suggested result contract:

```json
{
  "capture_id": "...",
  "stream_generation": 0,
  "sample_start": 0,
  "sample_stop": 4096,
  "observation_profile": "amc-v1",
  "waveform_family": "single_carrier",
  "modulation": "qam16",
  "technology": null,
  "confidence": 0.91,
  "status": "classified",
  "model_version": "amc-cnn-v1",
  "preprocessing_version": "iq-v1",
  "inference_ms": 0.0
}
```

Values above illustrate the schema and are not measurements. Use typed outcomes such as `unknown`, `noise`, `insufficient_data`, `unsupported_profile`, `mixed` and `dropped_overload`. Keep ML prediction separate from independently decoded protocol evidence in the UI.

Export a PyTorch model to ONNX only after freezing preprocessing and labels. Compare exported probabilities/logits and decisions against the original on saved test fixtures. Profile ONNX Runtime on the actual CPU before assuming it is faster. If needed, try static INT8 calibration for CNNs using representative development data and re-evaluate accuracy; [ONNX Runtime recommends static quantization for CNNs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

## 10. Iterative delivery plan

| Iteration | Approximate time | Developed outcome |
|---|---|---|
| 1 | Week 1 | Label/profile specification, source inventory, grouped manifests and a small AMC dataset |
| 2 | Week 2 | CPU feature classifier, offline inference CLI and a reproducible evaluation report |
| 3 | Weeks 3-4 | Compact AMC CNN/ResNet, impairment tests, live/replay modulation predictions |
| 4 | Weeks 5-6 | Separate LTE/NR classifier with longer contexts and independent-session evaluation |
| 5 | Week 7 | Combined service, quality/unknown outcomes, confidence calibration and UI integration |
| 6 | Week 8 | Controlled SDR/external-data test, CPU latency report, versioned model package and final demo |

Two-person division: Muhammad Hasaan owns label semantics, waveform/reference validation and ML experiments; Saleh Mubashar owns capture/manifests, grouped data loading, bounded inference integration and hardware performance. Review labels, splits and final independent evaluation together. This is a suggested allocation based on existing project roles.

Do not wait for all datasets before producing a working baseline. If a cellular source lacks usable metadata or a live bandwidth profile is infeasible, keep the supported file-based classifier deliverable and report the precise limitation.

## 11. Proposed repository artifacts

```text
ml/
  configs/                 # acquisition profiles, class maps and training settings
  data/                    # importers, manifests, split construction, windowing
  models/                  # feature baseline, AMC CNN, cellular CNN
  train/                   # reproducible training entry points
  evaluate/                # group-aware metrics, SNR/OOD/latency reports
  export/                  # ONNX conversion and parity checks
signal_processing/classification/
  contracts.py             # typed requests/results
  preprocessing.py         # shared inference-compatible transforms
  predictor.py             # model adapter
  worker.py                # bounded asynchronous integration
artifacts/models/<version>/
  model.onnx
  classes.json
  preprocessing.json
  acquisition_profile.json
  calibration.json
  metrics.json
  model_card.md
```

Training-only dependencies remain optional and separate from core DSP imports. Model cards record data sources/licenses, label semantics, valid sample rates/bandwidths, train/test groups, known failure modes and measured hardware performance.

First action after accepting this plan: freeze the four standalone modulation labels and two cellular technology labels, audit one LTE/NR source archive, generate the AMC pilot with group metadata, and train the feature baseline. No bulk dataset download, package installation or training was performed for this planning task.
