# Iteration 2: modulation recognition and srsRAN integration

Prepared 17 November 2026. Planning horizon: 14 days, with a submission around 1 December if the stated two-week deadline runs from today. No training or network deployment has been performed as part of this planning task.

## Recommended commitment

Deliver four-class modulation recognition plus verified srsRAN 4G integration and reproducible measurements. Use Option A as the minimum committed result. Option B is an alternative, larger interpretation of integration; attempt its virtual-network form if a suitable Linux environment is available early. Keep the classifier scope the same in both options.

Initial modulation classes: standalone BPSK, QPSK, 16-QAM and 64-QAM. Display the two QAM orders separately in evaluation, optionally grouped under QAM in the UI. LTE test cases validate the cellular branch; they are not automatically QPSK/QAM ground truth for the standalone-modulation model. 5G NR recognition, broad LTE/NR ML classification and large neural architecture searches remain subsequent-iteration work.

There are two different meanings of srsRAN integration:

| | Option A: library integration | Option B: complete LTE test network |
|---|---|---|
| What is integrated | Selected srsRAN 4G algorithms into SignalX | srsEPC, srsENB and srsUE, with an observation connection to SignalX |
| Core proof | SignalX actually invokes native srsRAN on known test vectors | UE attaches, receives an IP address and transfers traffic through the LTE stack |
| Radio requirement | Recorded IQ / test vectors are sufficient | ZeroMQ virtual radios are sufficient for the first demo |
| Environment | Existing Windows application and native build tooling | Linux environment with networking/TUN support |
| Main risk | Fallback paths, build provenance and independent correctness | Build dependencies, subscriber configuration, namespaces, timing and IQ capture integration |
| Two-week recommendation | Committed minimum | Conditional alternative/stretch, with a Day-4 go/no-go |

## Common classification work

### Scope and data

1. Reuse the existing numerical feature extraction pipeline and build a Random Forest classifier first. Random Forest is an ML model and satisfies the goal's classification/modulation-recognition wording; a deep network is not a prerequisite.
2. Generate a fresh isolated-emitter classification corpus using the project's TorchSig wrapper or an adapted classification generator. Preserve the existing 480-record detector suite for regression/challenge evaluation. Do not label unresolved mixtures with a single emitter's modulation.
3. Start with approximately 2000 windows per modulation class at 4096 complex64 samples: approximately 262 MB of raw IQ across four classes. Draw them from at least roughly 100 independent base waveform/payload groups per class where feasible, not one long repeated signal.
4. Include a declared SNR sweep such as -5, 0, 5, 10, 15 and 20 dB. Balance gain, symbol-rate distributions, occupied bandwidth and noise conditions across classes. Group all SNR/channel copies of a base waveform together.
5. Assign train/validation/test groups before windowing, with a target 70/15/15 split. Repeated and overlapping windows from the same parent never cross partitions.
6. Use the same feature validity rules and preprocessing in training and inference. Impute from training data only. Do not use generator truth, filenames or class-specific metadata as features. Audit amplitude, duration and frequency-related features for shortcuts.
7. Use noise, tone, FSK and generic OFDM as development/challenge cases. Tune any rejection threshold on development data. Confidence-based rejection is an evaluated heuristic, not proof of open-set recognition.

### Model and integration

Baseline starting configuration: Random Forest with approximately 200 trees, a bounded depth search such as 12/20/unlimited, and minimum leaf size 2/4. Select using validation macro-F1. Compare a majority-class baseline and, if time permits, one second inexpensive model. Freeze the preferred configuration before the final test.

Persist the model, ordered feature list, imputation policy, label mapping, preprocessing version and training-data manifest hash. Add a prediction CLI before the GUI. A prediction includes capture ID, sample interval, label, confidence, quality/status and model version.

Run predictions through a bounded worker or the existing asynchronous feature-completion path. Do not add training/inference work to the acquisition callback. Display stale, insufficient-data and overload states explicitly. First accept file/replay integration; live capture performance is a measured extension.

Only attempt a compact CNN if the complete baseline, grouped evaluation and application integration work by Day 7. Do not make the two-week deliverable depend on GPU setup or a large RadioML download.

## Option A: integrate and verify the native library

### Starting point found in the repository

- `signal_processing/lte/turbo.py` already includes ctypes bindings to srsRAN FEC functions and a Python/Numba fallback.
- `signal_processing/lte/native/build_srsran.py` already attempts a native DLL/shared-library build.
- `signal_processing/lte/native/srsran_fec_adapter.c` exposes CRC, Turbo and rate-matching interfaces.
- `tests/test_lte_turbo.py`, `tests/test_lte_sib.py` and LTE reference fixtures supply starting tests.

These observations establish existing scaffolding, not freshly verified correctness. Some current tests use local round trips; add independent references before claiming external correctness.

### Work to complete

1. Pin and record the upstream source revision or otherwise identify the provenance of every vendored module. Record local adapter changes, compiler/options and binary hash.
2. Build from source in a documented environment; preserve a reproducible command and logs. Verify ABI and load errors explicitly.
3. Add a strict native test mode: missing or failing srsRAN must fail the native-integration check, not silently use fallback. Record the backend actually used for each relevant operation.
4. Validate known payload/LLR fixtures across supported block sizes, rate matching, LLR polarity and CRC handling. Independent upstream/reference outputs are preferable to encoding and decoding only with the same local implementation.
5. Test corrupted inputs, failed CRC and unsupported configurations. Do not publish decoded payload or protocol fields when validation fails.
6. Run synthetic LTE IQ and existing LTE recordings through SignalX. Report synchronization, physical cell ID, PBCH/MIB recovery, expected fields and failures against trustworthy references.
7. If PDSCH/Turbo transport decoding is exercised, report bit errors, block/CRC results and latency separately. PBCH/MIB decoding alone does not establish that the native Turbo code ran; MIB follows a different coding path.
8. Treat SIB1 parsing and full-cellular decoding as optional unless independent, standards-valid fixtures and the required bandwidth already exist. A locally packed synthetic payload round trip does not establish real SIB1 ASN.1 interoperability.

### Schedule

| Days | Classification work | srsRAN/LTE work | Developed outcome |
|---|---|---|---|
| 1 | Freeze four labels and observation profile | Audit existing wrapper, binary and source provenance | Written acceptance cases and known starting state |
| 2-3 | Generate/import pilot and grouped splits | Reproducible native build and strict backend check | Versioned dataset plus proven native loading |
| 4-5 | Extract features and train baseline | Reference CRC/Turbo/rate-matching tests | Saved classifier and algorithm-correctness results |
| 6-7 | Validation confusion matrix and prediction CLI | LTE replay/reference comparison | Two working CLI demonstrations |
| 8-9 | Bounded inference and minimal GUI/result export | Native-backend evidence and LTE result integration | One SignalX demonstration workflow |
| 10-11 | Locked held-out modulation/challenge runs | LTE test matrix and repeated timing runs | Raw results plus summary tables |
| 12 | Freeze model/configuration | Freeze native build and fixture manifests | Reproducible candidate and draft report |
| 13 | Re-run selected cases from clean instructions | Check regression and negative cases | Reproduction record |
| 14 | Demo rehearsal and contingency | Demo rehearsal and contingency | Submission-ready package |

By Day 7 the classifier and native LTE checks should both run independently. Stop extra model work if either is incomplete. Freeze code/results by Day 12; the last two days are for reproducibility, repair and presentation.

## Option B: run and observe a full LTE network

### What “full network” means

This uses the LTE stack for a real end-to-end data session, including cell access, subscriber authentication, bearer setup and IP traffic. SignalX remains the observation/analysis application, rather than becoming the eNodeB or core.

- **srsUE** is the software LTE device/modem; it can use a software USIM. See the [official UE overview](https://docs.srsran.com/projects/4g/en/latest/usermanuals/source/srsue/source/1_ue_intro.html).
- **srsENB** is the software base station that provides the LTE cell and radio protocol stack. See the [eNodeB overview](https://docs.srsran.com/projects/4g/en/latest/usermanuals/source/srsenb/source/1_enb_intro.html).
- **srsEPC** provides the core's subscriber/authentication, attach/session control and packet gateways. See the [core-network overview](https://docs.srsran.com/projects/4g/en/latest/usermanuals/source/srsepc/source/1_epc_intro.html).

```text
UE-side application / ping / throughput test
  -> srsUE
  <-> ZeroMQ virtual radio carrying IQ samples
  <-> srsENB
  <-> srsEPC
  -> core-side IP endpoint

Virtual-radio observation/capture
  -> labelled IQ + rate/configuration manifest
  -> SignalX LTE replay/analysis
  -> comparison against configured cell and stack logs
```

ZeroMQ replaces the physical radio connection with sample transport; no SDR or physical SIM is needed for that software setup. The network still runs LTE procedures. Use Linux network namespaces so test packets cannot bypass the intended UE/core tunnel path. Follow the [official virtual-radio tutorial](https://docs.srsran.com/projects/4g/en/latest/app_notes/source/zeromq/source/index.html).

Successful local ping demonstrates a virtual LTE session, not RF propagation or OTA hardware performance. Likewise, network throughput is not IQ-classification throughput or a guarantee that SignalX can process every live sample.

Use **srsRAN 4G** for this LTE exercise. The separate [srsRAN Project](https://docs.srsran.com/projects/project/en/latest/) is a 5G CU/DU/RAN implementation; it should not be treated as a drop-in complete LTE/5G network with its own core and UE.

### Dependencies and machine choice

Prefer a lab/university Linux machine. The current Windows laptop's approximately 8 GB RAM makes a large Ubuntu VM plus concurrent Windows ML/application processes an unnecessary deadline risk. WSL2 can be investigated, but validate its TUN, namespace, routing and performance behavior on Day 1 rather than assuming it works.

Install/build a pinned srsRAN 4G revision with ZeroMQ detected at configuration time. Follow the [official installation guide](https://docs.srsran.com/projects/4g/en/latest/general/source/1_installation.html). Keep one cell and one software UE; choose a narrow LTE configuration first, record the actual virtual-radio base rate and any derived rates, and match the UE/eNB settings.

Configure cell identity, PLMN, APN, subscriber identity and matching software-USIM authentication parameters. These parameters belong in the private lab configuration, not the trained feature vector. Packet reachability inside the lab is sufficient; external Internet/NAT and a phone-based demo are unnecessary for this iteration.

### What counts as integration with SignalX

Launching three srsRAN processes and showing ping is a network demonstration. To count it as SignalX integration, also implement at least one reproducible observation path:

1. Capture a correctly identified downlink IQ segment from the virtual link.
2. Store datatype, source sample rate, center convention, actual cell configuration and timing information with it.
3. Channel-prepare/resample it for the supported SignalX LTE profile using a real filter/rate conversion, without relabeling samples.
4. Replay it in SignalX and compare recovered LTE information to the network's configuration/reference evidence.

A broker/recording branch can provide the IQ observation point. Do not assume an arbitrary second ZeroMQ client can subscribe to the existing point-to-point radio sockets without disrupting them. Choose a supported broker path and initially keep SignalX analysis offline. Record capture completeness and any loss.

The same iteration still supplies the four-class modulation classifier on separate labelled cases. The network's LTE IQ is cellular-validation material; the four-class classifier does not suddenly gain an LTE output because the test network generated it.

### Schedule

| Days | Classification work | Network/SignalX work | Developed outcome |
|---|---|---|---|
| 1 | Fix the same four-class scope | Select Linux host and pin revisions/configuration | Dependencies and acceptance criteria agreed |
| 2-3 | Pilot dataset and features | Build with ZMQ; start EPC/eNB/UE | Working components and initial attach attempt |
| 4 | Train first model | Demonstrate attach, assigned UE IP and tunnel-path ping | Go/no-go checkpoint for full-network scope |
| 5-6 | Grouped validation and prediction CLI | Repeat attach; collect logs and conservative traffic tests | Baseline classifier and network measurements |
| 7-8 | Integrate classifier into SignalX | Add IQ observation/capture and metadata | Labelled IQ originating from the LTE setup |
| 9-10 | Freeze model and evaluate pipeline crops | Replay captured IQ through SignalX LTE branch | Combined reproducible demo |
| 11-12 | Locked final measurements | Repeated network, IQ and LTE replay measurements | Results tables and frozen candidate |
| 13-14 | Reproduce and rehearse | Reproduce and rehearse | Submission package and contingency time |

If the network cannot attach by Day 4, use Option A for the committed iteration and record the network experiment separately. This does not mean the network objective is complete. If attachment works but the IQ path is missing, report a standalone network demo rather than claiming complete SignalX integration.

OTA network operation is a later hardware extension: it introduces supported radio front ends, clocks, RF link conditions and potentially a physical UE/SIM path. Do not make the two-week result depend on unverified Pluto compatibility with the full eNB/UE stack. The existing Python Pluto acquisition adapter is not proof of that compatibility.

## Measurements and completion criteria

### Common classifier results

- Test-set provenance, group counts and class/SNR counts.
- Overall accuracy, macro-F1, per-class precision/recall and normalized confusion matrix.
- Per-SNR performance; 16-QAM/64-QAM confusion specifically.
- Noise/out-of-scope challenge predictions and rejection/coverage rates with threshold provenance.
- Perfect-window versus detector-produced-window results, including missed/rejected events.
- Feature extraction, inference and total decision latency; model size, memory and dropped/stale jobs.

An indicative target is at least 90% accuracy at known SNR >=10 dB on isolated synthetic held-out groups. It is a target, not a current result or a substitute for reporting all failures. No score should be invented or guaranteed before the pilot.

### Option A results

- Source/build identity, loaded DLL/shared-library path and hash, and actual selected backend.
- Known-bit reference agreement, CRC results, bit/block errors where applicable, supported block-size matrix and explicit failure cases.
- LTE IQ cases: expected/observed PCI and MIB fields, CRC validity, synchronization success/failure and processing time.
- Native/fallback timing comparison only for comparable supported cases; separate warm-up from steady processing.

### Option B results

- Repeat, for example, ten independent network startups; report attach successes/attempts and time to attach with the measurement start/end defined.
- Prove that the UE IP and test packets traverse the intended TUN/network-namespace path.
- Measure controlled ping RTT/loss and several fixed-load traffic runs with direction, duration and offered rate recorded.
- Record any available stack error counters. Do not use a successful ping as a substitute for PHY correctness measurements.
- Validate IQ encoding/rate/sample counts, capture loss and reference cell configuration; report SignalX LTE replay results on that capture.
- Label every network measurement as virtual ZMQ or OTA, as applicable.

Both options require raw CSV/JSON results, reproducible commands, exact model/build/configuration identities, a concise evaluation report and a scripted demo. Existing unit-test counts alone do not satisfy “measured results from labelled and LTE test cases.”

## Suggested owners and evidence package

Based on current project roles, Muhammad Hasaan can own waveform/feature validation, the classifier and LTE result comparison. Saleh Mubashar can own data manifests, runtime integration and either the native build or the Linux/ZMQ network. Review independent test labels, backend evidence and final measurements together.

Proposed output layout:

```text
output/iteration_2/
  scope.md
  environment.json
  data_manifest.jsonl
  splits.json
  model/
    classifier.joblib
    feature_schema.json
    preprocessing.json
    classes.json
  results/
    classification_predictions.csv
    classification_metrics.json
    confusion_matrix.png
    snr_metrics.csv
    lte_cases.csv
    native_backend.json              # Option A
    native_reference_cases.csv        # Option A
    network_attach.csv               # Option B
    network_traffic.csv               # Option B
  configs/                           # Exact nonsecret test configuration
  logs/
  reproduce.md
  evaluation_report.md
```

Suggested wording for the iteration report:

**Option A:** Implement BPSK, QPSK, 16-QAM and 64-QAM recognition using extracted IQ features; integrate and verify native srsRAN 4G processing; report held-out classification and reference LTE test results.

**Option B:** Implement four-class modulation recognition and connect SignalX to a reproducible srsRAN 4G virtual LTE test network; demonstrate UE attachment/data transfer and report classification, network and captured-LTE analysis results.
