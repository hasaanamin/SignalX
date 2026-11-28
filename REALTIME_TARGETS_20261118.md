# 1.92 MS/s target work — 18 November 2026

**Passed three ten-minute idle-host replay gates at 1.92 MS/s.** Adaptive
capture, LTE decoding and continuous LTE search each processed all 1,152,000,000
scheduled samples with zero source expiry and zero host queue drops. Live SDR
acquisition and sustained operation under concurrent workloads remain unverified.

## Runtime map and preserved requirements

`ProcessSourceRunner` owns acquisition in a separate spawn process, using a
bounded shared slot pool. Slots remain reserved until the DSP owner acknowledges
them. Positioned immutable `IQBlock` objects retain source loss information.

Adaptive acquisition uses `runtime/adaptive_cli.py`, the native-rate
`POSITIVE_SNR_IID_1920` profile and `StreamingCapturePipeline`. Detection and noise
updates remain chronological and causal; capture assembly retains the original
IQ. Generic feature extraction is disabled in these qualifications. The capture
oracle compares every emitted capture with its positioned source bytes.

LTE uses `LTEBroadcastReceiver`: preprocessing/history, PSS/SSS synchronization,
tracking/blind reacquisition, PBCH extraction/equalization and exact BCH recovery
with CRC/semantic validation. `bch_block` decoding requires a real verified MIB
per 40-ms codeword; it avoids remaining repetitions only after actual success.
No detector threshold, frequency hypothesis, CRC rule or reacquisition cadence
was changed in this work.

## Retained changes

- Adaptive and LTE command-line acquisition now default to blocking semaphore
  waits. Full DSP spinning and the SMT helper require explicit spin selection.
  Existing performance QoS and owned-process priority scopes remain available.
- Main latency percentiles cover the whole run using a fixed 10,001-bin
  histogram, rather than aging out early stalls from a tail deque. Bucket values
  are conservative upper edges at 0.01 ms through 100 ms. If a requested quantile
  lies above that range, its reported upper bound is the actual whole-run maximum.
  Tail percentiles remain separately available as diagnostics.
- LTE's maximum-latency gate also enforces an independently configurable
  `--p99-latency-ms` bound, default 50 ms. Source expiry and queue drops still fail
  acceptance. The source expiry budget remains **10 ms**.
- Qualification helpers accept `--dsp-scheduling priority|mmcss` consistently,
  including transition tests. The passed sustained LTE decode run selected
  MMCSS explicitly. Adaptive capture and continuous LTE search selected priority.
- `benchmarks.profile_lte_live --trace-memory` adds bounded per-block page-fault,
  working-set and private-memory observations. Instrumented runs are diagnostic.

Microsoft documents the priority mechanism and its CPU-resource policy in
[Multimedia Class Scheduler Service](https://learn.microsoft.com/en-us/windows/win32/procthread/multimedia-class-scheduler-service).
The implementation owns and restores its registration; it changes no global
power plan, timer resolution, registry scheduling policy or other application's
priority.

## Executed timing evidence

All inputs are genuine native-rate 1,920,000-complex-sample/s file fixtures.
These are software acquisition tests, not Pluto hardware measurements.
Latency is measured from block availability through completed processing and
the relevant capture sink/scorer; transition CLI latency includes ordered stdout
publication. RF integration/confirmation dwell is separate, as in the existing
acceptance harness. EOF cleanup is an additional mandatory gate below 100 ms.

After the user signaled readiness for idle-host testing, these three runs were
executed serially. Each processed all 1,152,000,000 scheduled samples and passed
the existing 10-ms source expiry gate, the 50-ms whole-run p99 gate, and the
strictly below 100-ms maximum and EOF gates.

| Ten-minute run | DSP scheduling | Source expiry | Queue drops | Whole-run p99 | Maximum block latency | EOF | Verified output |
|---|---|---:|---:|---:|---:|---:|---|
| LTE decoding | Blocking / MMCSS | 0 | 0 | 7.86 ms | 17.27 ms | 85.05 ms | 15,000 of 15,000 BCH codewords with CRC-verified MIBs |
| Adaptive | Blocking / priority | 0 | 0 | 9.46 ms | 40.45 ms | 97.99 ms | 281,250 of 281,250 bursts detected and 281,724 emitted captures matched byte for byte |
| LTE no-cell search | Blocking / priority | 0 | 0 | 9.83 ms | 29.71 ms | 59.60 ms | Zero sync observations or MIBs |

Results, logs, and pre-run host snapshots are in
`output/realtime_targets_20261118/idle_host/`. The three-second pre-run CPU
samples were 13.1%, 18.0%, and 14.7%, with 1,188 MiB, 642 MiB, and 1,063 MiB
available RAM respectively. Each whole-run latency histogram accounted for
70,313 blocks with zero observations above 100 ms. All runs used high process
priority. The 30-second LTE/noise transition result below covers reacquisition.

Earlier runs are retained for comparison.

| Run | Source expiry | Queue drops | Whole-run p99 / maximum block latency | Protocol/capture result | Gate |
|---|---:|---:|---|---|---|
| Adaptive, 30 s, blocking/priority | 0 | 0 | 14.90 / 48.57 ms | All 14,063 expected bursts; 14,084 emitted captures byte-checked | PASS; EOF 54.82 ms |
| LTE, 30 s, blocking/priority | 0 | 1,114,112 | Conservative p99 bound 427.86 / max 427.86 ms | 738 verified MIBs | FAIL |
| LTE, 30 s, blocking/MMCSS | 0 | 0 | 7.92 / 22.40 ms | 750/750 BCH codewords verified | PASS; EOF 47.48 ms |
| LTE, 600 s, blocking/MMCSS | 32,768 | 0 | 8.22 / 30.75 ms | 15,000/15,000 BCH codewords verified | FAIL acquisition; EOF 94.82 ms |
| LTE, 600 s, experimental source guard/MMCSS | 2,113,536 | 14,516,224 | 10.09 / 1,103.39 ms | 14,706/15,000 BCH codewords verified | FAIL; EOF 343.06 ms |
| LTE/noise transitions, 30 s, blocking/MMCSS | 0 | 0 | 11.84 / 75.00 ms | All 400 active BCH codewords verified; actual repeated reacquisition | PASS; EOF 47.36 ms |

Evidence is under `output/realtime_targets_20261118/`. The earlier no-cell
baseline, before the new whole-run statistics, retained all 1,152,000,000 samples
for 600 s with zero expiry/queue loss and 72.34-ms maximum block latency. Its
8.17-ms p99 was **tail-only**, so it is not substituted for current whole-run
qualification. That log is
`output/realtime_1920_20261020/resume_baseline_600_20261117.log`.

The failed priority trace includes a bank call lasting approximately 453 ms
wall time versus approximately 16 ms of quantized process CPU time, with no
page faults recorded during that particular call. This supports investigating
scheduling stalls; it does not establish a unique cause. Startup calls did have
page faults. No garbage collections were recorded during that trace.

The host has approximately 7,865 MiB of usable RAM. Failed runs recorded about
502–508 MiB available. Separate observations found active Windows Search and
Defender work and running VMs/browser processes. These observations are context,
not a controlled attribution of every stall to one application or to paging.
The user selected **idle-host qualification** for the subsequent sustained tests.

## Rejected experiments

- Alternate FFT sizes did not establish a worthwhile improvement; the existing
  production native FFT geometry remains unchanged.
- A squared Cauchy-Schwarz screen preserved candidate identities, but the paired
  full-pipeline probe was about 4.5% slower. It was removed.
- A source clock guard polled the final 200 microseconds without moving sample
  release/expiry times. Its 63 focused checks passed, but a subsequent ten-minute
  run failed badly. It was removed; source clock code is unchanged. Its patch
  and test are retained only as rejected evidence in the output directory.

## Verification

The final source suite passed **1,883 tests in 353.01 seconds**, with the one
existing intentional arithmetic overflow warning. The rerun after helper and
diagnostic cleanup is recorded as
`output/realtime_targets_20261118/final_source.log` and `.xml`. Changed files pass
Ruff and `git diff --check`. The new tests cover early stalls surviving whole-run
p99 accounting, bounded histogram storage, conservative quantiles, and real CLI
p99 enforcement independently of the maximum bound.

To reproduce the sustained results from the repository root, run each mode
serially with `python -m benchmarks.qualify_realtime_1920 MODE --input FIXTURE
--dsp-scheduling POLICY --output NEW_JSON`. Use `lte` with `lte_600s.cf32` and
`mmcss`, `adaptive` with `adaptive_600s.cf32` and `priority`, and `no_cell` with
`no_cell_600s.cf32` and `priority`. The fixtures are under
`output/realtime_1920_20261020/`. The strict gates remain enabled in these modes.
