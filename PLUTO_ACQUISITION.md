# PlutoSDR acquisition

The receiver supports **1.92 or 2 million complex samples/second** in separate
adaptive and LTE modes. The CLI defaults to 1.92 MS/s. Select 2 MS/s with
`--sample-rate 2000000`.
Every acquired IQ sample enters preprocessing; generic feature analysis is
disabled. LTE implements FDD normal-CP central-six-RB synchronization and
CRC-verified PBCH/BCH/MIB decoding. PDSCH traffic decoding is outside this scope.

## Installation and use

Install ADI's native libiio 0.x driver first. The Python extra does not install
the native DLL or USB driver. Then:

```powershell
py -3.14 -m pip install -e ".[acceleration,pluto]"
$env:OPENBLAS_NUM_THREADS='1'
py -3.14 -m signal_processing.runtime.pluto_cli lte --uri ip:192.168.2.1 --sample-rate 2000000 --center-frequency 2140000000 --gain-db 30 --seconds 600 > pluto-lte.jsonl
py -3.14 -m signal_processing.runtime.pluto_cli adaptive --uri ip:192.168.2.1 --sample-rate 2000000 --center-frequency 2140000000 --gain-db 30 --initial-noise-power 0.0001 --seconds 600 > pluto-adaptive.jsonl
```

Replace the example URI, frequency and quiet power. A supported USB IIO URI can
also be used. The installed entry point is `rf-pluto`. Standard Pluto frequency
limits are enforced; firmware is not modified to extend them.

Adaptive quiet power must be independently measured with **the same manual gain,
bandwidth and normalized IQ scale**. ADC values are divided by 2048, so quiet
power measured in raw ADC counts must be divided by 2048². Manual gain in both
modes prevents AGC changes invalidating adaptive calibration. Its readback is
recorded in source metadata.

The CLI emits LTE observations/MIBs or adaptive capture metadata, then a summary.
Use LTE's `--require-mib` when testing an expected cell; it returns a nonzero
exit status if no CRC-valid MIB is decoded, even if sample acquisition succeeds.
Python `run(..., result_sink=callback)` receives each complete adaptive capture;
`capture.event.iq` holds the exact normalized input slice. Raw IQ arrays are not
serialized into JSON. The sink's work and flush costs are included in latency.

## Receive path

`PlutoSourceFactory` configures the device inside the independent spawn source
process. pyadi-iio configures AD936x FIR decimation for the low rates, and the
adapter verifies that sample-rate readback equals the requested clock. At 2 MS/s,
LTE uses a causal 24/25 converter to its 1.92 MS/s processing rate. The
accelerated path packs the same FIR taps with Numba. Keep
`OPENBLAS_NUM_THREADS=1` for the packed FIR when the
receiver is also using two FFT workers. DSP FFT/JIT initialization and device
configuration precede `runner.begin()`. No receive
buffer exists, and no startup IQ is discarded, before acquisition begins.

One libiio buffer is reused continuously with one I/Q pair enabled. Defaults:
16,384 complex samples/block, four kernel buffers (~34 ms), sixteen bounded host
slots (~137 ms). These bounds do not relax the 100 ms maximum host latency gate
or 50 ms whole-run p99 gate. Acquisition proceeds independently of DSP; host queue
overflow is counted and fails acceptance.

Declared little-endian signed 12-in-16 samples, including channel bit shifts,
convert directly to normalized complex64. Immutable positioned input goes to
the existing adaptive or LTE pipeline. Host sample coordinates count returned
samples; they are not presented as device sequence counters.

Stale DMA overflow status is cleared immediately before buffer creation. The
sticky receive overflow flag is checked after every refill. Overflow, short
read, or transport error (including timeout) ends the run and reports unknown
loss. An uncertain partial buffer is never retried or treated as EOF. Cancellation
interrupts libiio refill; cleanup waits for the reader before releasing its buffer.

Only receive hardware is configured. No transmission, loopback, firmware change
or host power-plan change is performed. Live DSP uses scoped Windows performance
scheduling and blocking waits. The 2 MS/s srsRAN weak-cell replay qualified with
`--dsp-scheduling mmcss`. The CLI still defaults to process-priority scheduling.

## Validation limits and later hardware test

**No physical PlutoSDR was available. Hardware testing is pending, as requested.**
Simulated-driver tests cover conversion, buffer reuse, paused startup, cancellation,
readback rejection, overflow/timeout failure, and actual spawned acquisition
feeding adaptive capture and genuine LTE decoding. They cannot measure USB or
prove RF continuity.

Paced file replay checks host throughput, queue accounting and latency at the
requested acquisition rate. The qualification command is
`python -m benchmarks.qualify_realtime_1920` with `--sample-rate 2000000` and
the `adaptive`, `lte` or `no_cell` workload. Use `--file-backend prefetch` for
long LTE recordings to absorb disk read stalls with a 128 MiB read-ahead queue.
The replay clock, source expiry and host latency gates still apply. See the
[1.92 MS/s optimization report](REALTIME_1920_OPTIMIZATION_20261020.md)
for the earlier host measurements.

No-cell replay reports source-delivered samples, replay expiries and host queue
drops explicitly. `host_passed` checks accounting and latency for the delivered
IQ. The full 2 MS/s replay gate also requires all scheduled input to arrive.

### srsRAN PSS search

On Windows x64 with AVX2, MSVC and pyFFTW installed, build the optional local
adapter with `python -m benchmarks.build_srsran_pss`. The builder downloads a
pinned srsRAN 4G source and records its license and hashes under
`output/srsran-pss`. An installed application can load the library named by
`SIGNALX_SRSRAN_PSS_LIBRARY`.

Select `--blind-search srsran` on the LTE replay or Pluto CLI. Scheduled file
replay uses `--profile low_snr` and the qualification runs use
`--decode-cadence bch_block`. A half-frame repetition check identifies
windows for a native PSS search on a coarser timing and frequency grid while
the receiver is looking for a cell. The FFT combines both sample phases, then
checks nearby timings and frequencies on the original IQ. A proposal that meets
the full-resolution threshold can enter SSS synchronization and CRC-verified
PBCH decoding. Dense proposals use cached full-grid peak selection. Search
evaluates new timing windows continuously, including after lock loss. The
tracker checks the confirmed cell's PSS root first, with full-grid fallback
when the tracking threshold fails. The repetition check depends on coherence
across four half-frames. Sensitivity under fast channel variation needs
separate measurement. At 2 MS/s this mode uses
single-precision FIR arithmetic for ordinary input levels with the same input
sample coordinates and filter.
The native routine follows the [pinned srsRAN 4G convolution source](https://github.com/srsran/srsRAN_4G/blob/bef8680d5f9714f3e040e6f9cbc88d7888439b6d/lib/src/phy/utils/convolution.c).

The receiver primes the native FFT plans before acquisition and prepares
initial PSS correlations as IQ arrives. Tracking reuses overlapping PSS
correlations for identical received windows in the same acquisition epoch.
SSS still scores all 336 hypotheses.
In `bch_block` mode, a previously CRC-verified MIB establishes the next expected
frame phase and port count. Each new block must pass a fresh CRC and match the
expected frame number and payload fields to use this path. A failed check
triggers the full PBCH hypothesis and soft-combining search.

LTE replay records the time through processing and publication of the final
block as `eof_tail_latency_ms`. `shutdown_tail_latency_ms` also includes source
and runner teardown. Successful cleanup is still required for qualification.

With Wispr Flow closed, the Windows host processed all 1,200,000,000 samples
in a ten-minute noise-only replay at 2 MS/s. It recorded zero source expiries,
zero host queue drops, 21.64 ms p99 and 49.64 ms maximum block latency. The
final flush and publication completed at 60.97 ms. No synchronization
observations or MIBs were emitted. The test repeated a five-second IQ recording
from RAM and used 32,768-sample blocks, three FFT workers and logical CPU 6 for
acquisition.

The two-minute −5 dB replay at 2 MS/s on the idle Windows host verified all
3,000 BCH blocks. All 240 million samples arrived and were processed with
zero host queue drops, 13.74 ms p99 and 47.67 ms maximum block latency. The
final flush took 3.68 ms from the last block's availability. The tested
settings were `--blind-search srsran --dsp-scheduling mmcss --fft-workers 2
--block-size 16384 --source-cpus 6`. CPU 6 is specific to the qualification host.
Wispr Flow was closed during qualification.

A two-minute noise-only replay with the same settings processed all 240
million samples with zero source expiries and zero host queue drops. It measured
6.44 ms p99 and 17.75 ms maximum block latency, with no synchronization
observations or MIBs.

The December 2, 2026 Windows tests processed 240 million samples per mode at
2 MS/s with zero source expiries and zero host queue drops in adaptive capture
and LTE decode. Adaptive capture recovered all 58,594 injected bursts and
verified the source bytes of 58,690 captures. It measured 31.64 ms p99 and
93.41 ms maximum. The LTE audit verified all 3,000 expected BCH blocks and
measured 10.34 ms p99 and 29.12 ms maximum, plus 50.35 ms for the final flush.
Before the srsRAN search, a ten-minute no-cell file replay expired 38,649,856
source samples and dropped 20,463,616 at the host queue. A two-minute replay
from RAM had zero source expiries, 229,376 host sample drops and 192.11 ms
maximum latency.

`acquisition_passed` requires the requested finite interval to be fully processed
with balanced closed accounting, zero host queue drops, zero reported DMA
overflow/transport failure and no incomplete adaptive captures. `passed` also
requires host latency acceptance. Duration rounds up to a whole block; that
entire final block is processed.

Standard Pluto IQ has no per-sample hardware sequence counter or RF timestamp.
The adapter always reports `hardware_qualified: false`: success means no
**observed** acquisition loss. Latency starts at successful libiio refill and
includes DSP, actual sink publication/flush and cleanup. Device/kernel buffering
and RF integration dwell are outside this host latency measurement. Each summary
states these limits explicitly.

Later, test a sustained independent known receive sequence that exposes missing
or repeated samples across buffer boundaries. Use the intended Pluto, firmware,
native driver, transport, laptop and result sink. Exercise quiet/no-cell search,
LTE acquisition/lock loss and adaptive quiet/active transitions. Verify separately
that an intentionally induced receive overrun actually trips the DMA flag.
File replay and source tests cannot substitute for that hardware evidence.

## Primary references

- [ADI driver installation](https://analogdevicesinc.github.io/documentation/solutions/platforms/pluto/get-started/drivers.html)
- [AD936x native-rate/FIR configuration](https://github.com/analogdevicesinc/pyadi-iio/blob/main/adi/ad936x.py)
- [ADI DMA overflow verification](https://github.com/analogdevicesinc/pyadi-iio/blob/main/test/dma_tests.py)
- [libiio buffer/cancellation API](https://github.com/analogdevicesinc/libiio/blob/v0.26/bindings/python/iio.py)
