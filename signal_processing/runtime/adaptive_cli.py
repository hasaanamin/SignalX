"""Bounded adaptive preprocessing/capture with independent scheduled acquisition."""

import argparse
import collections
import dataclasses
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

_CALIBRATION_SECONDS = .75


def _replay_offline(factory, pipe, capture_sink, *, sample_rate_hz, block_size, calibration, auto_channelize):
    """Let the detector and receiver pull IQ without a real-time deadline."""
    try:
        source = factory()
    except Exception:
        pipe.shutdown()
        raise
    started = time.perf_counter()
    processed = captures = incomplete = 0
    errors = []

    def deliver(values):
        nonlocal captures, incomplete
        for value in values:
            captures += 1
            incomplete += bool(value.known_lost_samples or value.unknown_loss)
            if capture_sink is not None:
                capture_sink(value)

    try:
        while (envelope := source.read_envelope()) is not None:
            deliver(pipe.process_block(envelope.block))
            processed += envelope.block.num_samples
        deliver(pipe.flush())
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        snapshot = source.snapshot()
        try:
            source.close()
        finally:
            pipe.shutdown()
    return dict(sample_rate_hz=sample_rate_hz, block_size=block_size, scheduled=False,
                processed_samples=processed, total_samples=snapshot.total_samples,
                acquisition_passed=snapshot.finished and processed == snapshot.total_samples and not errors,
                scheduled_lossless_passed=None, captures=captures, captures_with_input_loss=incomplete,
                profile_id=pipe.detection_profile_id, quiet_calibration=calibration,
                channels=pipe.describe() if auto_channelize else None, errors=errors,
                source=dataclasses.asdict(snapshot), _last_release_ns=None, _acquisition_started=started)


def _run(
    path,
    *,
    sample_rate_hz=1_920_000.0,
    block_size=16384,
    initial_noise_power=None,
    quiet_reference=None,
    auto_quiet=False,
    auto_channelize=False,
    pulse_window_us=None,
    capture_sink=None,
    channel_quiet_sink=None,
    force_pulse=False,
    processing_cpus=None,
    acquisition_cpus=None,
    queue_capacity=128,
    priority_class="normal",
    realtime_scheduling=True,
    dsp_scheduling="priority",
    file_backend="buffered",
    dsp_wait=None,
    offline=False,
):
    """Process every admitted sample; deliver captures without feature jobs.

    Scheduled input is read by an independent spawn process into 128 finite
    slots. DSP and capture delivery have one owner, avoiding a second IQ/result
    serialization boundary. A sink runs on this owner and its cost is included.
    Real-time callers must bound their sink work and keep selected IQ bounded.
    """
    import numpy as np

    from signal_processing.core import StreamInfo
    from signal_processing.detection.profiles import ADAPTIVE_PROFILES, create_ota_capture_pipeline
    from signal_processing.runtime import ProcessSourceRunner, ReplayFileFactory

    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("Sample rate must be finite and positive")
    if type(block_size) is not int or not 1 <= block_size <= 262144:
        raise ValueError("block_size must be an integer in [1, 262144]")
    if (
        type(queue_capacity) is not int
        or queue_capacity < 1
        or queue_capacity * (block_size * 8 + 8200) > 256 * 1024 * 1024
    ):
        raise ValueError("Acquisition pool must have positive capacity and use at most 256 MiB")
    if sum((initial_noise_power is not None, quiet_reference is not None, auto_quiet)) != 1:
        raise ValueError("Choose one quiet reference, automatic calibration, or measured initial noise power")
    if pulse_window_us is not None and initial_noise_power is not None:
        raise ValueError("A pulse window requires a measured quiet IQ reference")
    if pulse_window_us is not None and (not math.isfinite(pulse_window_us) or not 0 < pulse_window_us < 8192):
        raise ValueError("Pulse window must be positive and shorter than 8192 us")
    if auto_channelize and initial_noise_power is not None:
        raise ValueError("Automatic channelization requires measured quiet IQ for each band")
    if initial_noise_power is not None and (
        isinstance(initial_noise_power, bool) or not math.isfinite(initial_noise_power) or initial_noise_power <= 0
    ):
        raise ValueError("Supply a finite positive measured quiet noise power")
    import sys
    if priority_class not in ("normal","above-normal","high"):
        raise ValueError("Unsupported process priority class")
    if dsp_scheduling not in ('priority','mmcss'):
        raise ValueError('DSP scheduling must be priority or mmcss')
    if dsp_wait is None:
        dsp_wait = 'block'
    if dsp_wait not in ('spin','block'):
        raise ValueError('DSP wait must be spin or block')
    if file_backend not in ('buffered','mmap'):
        raise ValueError('File backend must be buffered or mmap')
    if priority_class != "normal" and sys.platform != "win32":
        raise ValueError("Explicit priority classes require Windows")
    placement = None
    original_priority = None
    if processing_cpus is not None or acquisition_cpus is not None or priority_class != "normal":
        import psutil

        placement = psutil.Process()
        allowed = placement.cpu_affinity()
        original_priority = placement.nice()
        for cpus in (processing_cpus, acquisition_cpus):
            if cpus is not None and (
                not cpus or any(type(cpu) is not int or cpu not in allowed for cpu in cpus)
            ):
                raise ValueError("CPU placement must be a nonempty subset of the current affinity")
    initialized = time.perf_counter()
    path = Path(path).resolve()
    stream = StreamInfo("adaptive-recording", str(path), sample_rate_hz)
    calibration = None
    if initial_noise_power is not None:
        profile = ADAPTIVE_PROFILES.get(sample_rate_hz)
        if profile is None:
            raise ValueError("Power-only adaptive replay supports 1, 1.92 or 2 MS/s")
        pipe = profile.create_pipeline(stream, initial_noise_power, enable_feature_analysis=False)
    else:
        probe = (np.memmap(path, mode="r", dtype="<c8")[:round(_CALIBRATION_SECONDS * sample_rate_hz)]
                 if auto_quiet or auto_channelize else None)
        quiet = probe if auto_quiet else np.memmap(quiet_reference, mode="r", dtype="<c8")
        if auto_channelize:
            from .narrowband_capture import NarrowbandCapture

            pipe = NarrowbandCapture(stream, probe, quiet, pulse_window_us, quiet_sink=channel_quiet_sink,
                                     force_pulse=force_pulse)
        else:
            pipe = create_ota_capture_pipeline(stream, quiet, pulse_window_us=pulse_window_us,
                                               measure_pulses=force_pulse)
            policy = pipe.detector.threshold_policy
            if channel_quiet_sink is not None:
                channel_quiet_sink(stream, quiet)
            calibration = dict(
                source="input_prefix" if auto_quiet else "quiet_reference",
                considered_windows=len(quiet) // policy.window_size,
                retained_windows=policy.training_windows,
                mean_power=policy.mean_power_linear,
                threshold_on=policy.t_on_linear,
                threshold_off=policy.t_off_linear,
            )
    factory = ReplayFileFactory(str(path), stream, block_size, not offline, 0.01, read_backend=file_backend)
    if offline:
        return _replay_offline(factory, pipe, capture_sink, sample_rate_hz=sample_rate_hz, block_size=block_size,
                               calibration=calibration, auto_channelize=auto_channelize)
    runner = ProcessSourceRunner(
        factory, stream, capacity=queue_capacity, max_block_samples=block_size,performance_qos=realtime_scheduling,
        acquisition_cpus=acquisition_cpus
    )
    init_seconds = None
    latency = collections.deque(maxlen=65536)
    from ._latency import LatencyHistogram
    latency_all = LatencyHistogram()
    processing = collections.deque(maxlen=65536)
    maximum = 0.0
    captures = incomplete = 0
    last_release = eof_latency_ms = None
    errors = []
    from ._performance import realtime_scope
    realtime_resources = ExitStack()
    realtime_policy = None

    def deliver(values):
        nonlocal captures, incomplete
        for value in values:
            captures += 1
            incomplete += bool(value.known_lost_samples or value.unknown_loss)
            if capture_sink is not None:
                capture_sink(value)

    started = time.perf_counter()
    try:
        runner.start(start_paused=True)
        if placement is not None:
            if processing_cpus is not None:
                placement.cpu_affinity(list(processing_cpus))
            if priority_class != "normal":
                priority = (psutil.HIGH_PRIORITY_CLASS if priority_class == "high"
                            else psutil.ABOVE_NORMAL_PRIORITY_CLASS)
                placement.nice(priority)
                psutil.Process(runner.pid).nice(priority)
        import gc
        gc.collect()
        init_seconds = time.perf_counter() - initialized
        realtime_policy = realtime_resources.enter_context(realtime_scope(
            realtime_scheduling and dsp_scheduling == 'mmcss'))
        started = time.perf_counter()
        runner.begin()
        while (lease := runner.get(timeout=5,spin=dsp_wait == 'spin')) is not None:
            last_release = lease.envelope.scheduled_monotonic_ns
            before = time.perf_counter()
            try:
                deliver(pipe.process_block(lease.envelope.block))
                processing.append((time.perf_counter() - before) * 1000)
                anchor = lease.envelope.scheduled_monotonic_ns
                if anchor is not None:
                    delay = max(0.0, (time.perf_counter_ns() - anchor) / 1e6)
                    latency.append(delay)
                    latency_all.observe(delay)
                    maximum = max(maximum, delay)
            except BaseException:
                runner.ack(lease, outcome="failed")
                raise
            runner.ack(lease)
        deliver(pipe.flush())
        if last_release is not None:
            eof_latency_ms = max(0.,(time.perf_counter_ns()-last_release)/1e6)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        try:
            runner.shutdown(drain=False, timeout=5)
        except Exception as exc:
            errors.append(f"cleanup: {type(exc).__name__}: {exc}")
        try:
            pipe.shutdown()
        finally:
            try:
                realtime_resources.close()
            except Exception as exc:
                errors.append(f'scheduling cleanup: {type(exc).__name__}: {exc}')
            finally:
                if placement is not None:
                    try:
                        placement.cpu_affinity(allowed)
                    finally:
                        placement.nice(original_priority)
    source, acquisition = runner.source_snapshot(), runner.snapshot()
    lossless = bool(
        source is not None
        and source.finished
        and not errors
        and acquisition.state == "CLOSED"
        and acquisition.accounting_balanced
        and acquisition.processed_samples == source.total_samples
        and not source.expired_samples
        and not acquisition.queue_dropped_samples
        and not acquisition.failed_samples
        and not acquisition.cancelled_samples
        and not acquisition.unaccepted_cancelled_samples
        and not acquisition.outstanding_deliveries
    )
    return dict(
        sample_rate_hz=sample_rate_hz,
        block_size=block_size,
        queue_capacity=queue_capacity,
        acquisition_pool_bytes=queue_capacity * (block_size * 8 + 8200),
        acquisition_buffer_seconds=queue_capacity * block_size / sample_rate_hz,
        scheduled=True,
        initialization_seconds=init_seconds,
        elapsed_seconds=time.perf_counter() - started,
        processing_cpus=processing_cpus,
        acquisition_cpus=acquisition_cpus,
        priority_class=priority_class,
        dsp_scheduling=dsp_scheduling,
        dsp_wait=dsp_wait,
        file_backend=file_backend,
        profile_id=pipe.detection_profile_id,
        quiet_calibration=calibration,
        channels=pipe.describe() if auto_channelize else None,
        captures=captures,
        captures_with_input_loss=incomplete,
        processed_samples=acquisition.processed_samples,
        total_samples=source.total_samples if source else None,
        acquisition_passed=lossless,
        scheduled_lossless_passed=lossless,
        latency_ms_percentiles=latency_all.percentiles([50, 95, 99]),
        latency_tail_ms_percentiles=np.percentile(latency, [50, 95, 99]).tolist() if latency else [],
        latency_statistics=latency_all.snapshot(),
        maximum_latency_ms=maximum,
        eof_tail_latency_ms=eof_latency_ms,
        _last_release_ns=last_release,
        _acquisition_started=started,
        processing_ms_percentiles=np.percentile(processing, [50, 95, 99, 100]).tolist()
        if processing
        else [],
        latency_scope="Block availability through preprocessing, capture assembly and capture sink",
        features="disabled; every admitted IQ sample traverses detection/noise/segmentation/capture",
        runner=dataclasses.asdict(acquisition),
        source=dataclasses.asdict(source) if source else None,
        retained=pipe.retention_snapshot(),
        errors=errors,
        realtime_scheduling=realtime_policy,
        acquisition_scheduling=runner.source_execution(),
    )


def run(path, *, sample_rate_hz=1_920_000.0,block_size=16384,initial_noise_power=None,quiet_reference=None,auto_quiet=False,
        auto_channelize=False,pulse_window_us=None,
        capture_sink=None,processing_cpus=None,acquisition_cpus=None,queue_capacity=128,
        performance_qos=True,priority_class="normal",dsp_scheduling="priority",file_backend="buffered",dsp_wait=None,dsp_smt='reserve',
        offline=False,channel_quiet_sink=None,force_pulse=False):
    """Acquire and preprocess with scoped process performance scheduling."""
    from ._core_reservation import core_reservation
    from ._performance import performance_scope
    if dsp_smt not in ('reserve','shared'):
        raise ValueError('DSP SMT policy must be reserve or shared')
    with performance_scope(performance_qos,prefer_fast_cpus=processing_cpus is None and acquisition_cpus is None) as scheduling:
        enabled = performance_qos and dsp_smt == 'reserve' and dsp_wait == 'spin'
        with core_reservation(scheduling['preferred_core_cpus'],enabled=enabled) as reservation:
            result = _run(path,sample_rate_hz=sample_rate_hz,block_size=block_size,
                initial_noise_power=initial_noise_power,quiet_reference=quiet_reference,auto_quiet=auto_quiet,
                auto_channelize=auto_channelize,pulse_window_us=pulse_window_us,capture_sink=capture_sink,
                channel_quiet_sink=channel_quiet_sink,
                force_pulse=force_pulse,
                processing_cpus=processing_cpus,acquisition_cpus=acquisition_cpus,
                queue_capacity=queue_capacity,priority_class=priority_class,realtime_scheduling=performance_qos,
                dsp_scheduling=dsp_scheduling,file_backend=file_backend,dsp_wait=dsp_wait,offline=offline)
    result['performance_qos'] = scheduling
    result['smt_reservation'] = reservation
    anchor = result.pop('_last_release_ns')
    result['elapsed_seconds'] = time.perf_counter()-result.pop('_acquisition_started')
    if anchor is not None:
        result['eof_tail_latency_ms'] = max(0.,(time.perf_counter_ns()-anchor)/1e6)
    return result


def _run_with_demodulation(args, *, capture_sink=None, channel_quiet_sink=None, **options):
    import numpy as np

    from signal_processing.classification.capture_router import CaptureDemodulationRouter
    from signal_processing.classification.psk_tracking import quiet_noise_spectrum
    from signal_processing.classification.receiver import WaveformClassifier

    from ._publication import OrderedPublisher

    classifier = WaveformClassifier(args.standalone_model)
    quiet_iq = None
    if not options.get("auto_channelize"):
        if options.get("auto_quiet"):
            quiet_iq = np.memmap(args.input, mode="r", dtype="<c8")[:round(_CALIBRATION_SECONDS * args.sample_rate)]
        elif options.get("quiet_reference") is not None:
            quiet_iq = np.memmap(options["quiet_reference"], mode="r", dtype="<c8")
    routers = {}
    channel_spectra = {}

    def calibrate_channel(stream, reference):
        if options.get("auto_channelize"):
            channel_spectra[stream] = quiet_noise_spectrum(reference)
        if channel_quiet_sink is not None:
            channel_quiet_sink(stream, reference)

    started = time.perf_counter()
    status_counts = collections.Counter()
    classifier_calls = routed_samples = 0
    with args.demod_jsonl.open("x", encoding="utf-8") as destination:
        def emit(stream, records):
            nonlocal classifier_calls, routed_samples
            for record in records:
                output = record.to_dict(soft_bits=args.soft_bits)
                if stream.channel_id is not None:
                    output.update(channel_id=stream.channel_id, sample_rate_hz=stream.sample_rate_hz)
                destination.write(json.dumps(output, allow_nan=False) + "\n")
                classifier_calls += record.classifier_used
                status_counts[record.status] += 1
                if record.route is not None:
                    routed_samples += record.end_sample - record.start_sample

        def demodulate(capture):
            if capture_sink is not None:
                capture_sink(capture)
            stream = capture.event.stream
            if stream not in routers:
                routers[stream] = CaptureDemodulationRouter(classifier, quiet_iq=quiet_iq,
                                                           quiet_spectrum=channel_spectra.pop(stream, None))
            emit(stream, routers[stream].process(capture))

        publication = None
        if options.get("offline"):
            result = run(args.input, capture_sink=demodulate, channel_quiet_sink=calibrate_channel, **options)
        else:
            publisher = OrderedPublisher(demodulate, capacity=8)
            try:
                result = run(args.input, capture_sink=publisher.submit, channel_quiet_sink=calibrate_channel, **options)
            finally:
                publisher.finish(timeout=None)
            publication = publisher.snapshot()
        for stream, router in routers.items():
            emit(stream, router.finish())
    result["standalone_demodulation"] = {
        "output": str(args.demod_jsonl),
        "classifier_calls": classifier_calls,
        "routed_samples": routed_samples,
        "elapsed_seconds": time.perf_counter() - started,
        "status_counts": dict(status_counts),
        "publication": publication,
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Little-endian complex64 IQ")
    parser.add_argument("--offline", action="store_true", help="Read recorded IQ at the receiver's processing speed")
    parser.add_argument(
        "--sample-rate", type=float, default=1_920_000.0
    )
    parser.add_argument("--block-size", type=int, default=16384)
    parser.add_argument(
        "--queue-capacity",
        type=int,
        default=128,
        help="Finite input slots; default covers 1.09 s at 1.92 MS/s (about 17 MiB)",
    )
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument(
        "--initial-noise-power",
        type=float,
        help="Measured quiet IQ mean power, linear",
    )
    reference.add_argument("--quiet-reference", type=Path,
                           help="Quiet CF32 recording at the same rate and gain")
    reference.add_argument("--auto-quiet", action="store_true",
                           help="Estimate quiet power from the first 750 ms, then replay from the beginning")
    parser.add_argument("--auto-channelize", action="store_true",
                        help="Discover bands as IQ arrives and detect each band at its own sample rate")
    parser.add_argument("--pulse-window-us", type=float,
                        help="Use an adaptive pulse detector with this integration window and a quiet IQ reference")
    parser.add_argument("--pulse-jsonl", type=Path, help="New file for per-channel pulse timing and repetition metrics")
    parser.add_argument("--pulse-min-width-us", type=float, default=None,
                        help="Minimum measured width to include in pulse timing records")
    parser.add_argument("--standalone-model", type=Path, help="Standalone modulation classifier checkpoint")
    parser.add_argument("--demod-jsonl", type=Path, help="New file for routed demodulation records")
    parser.add_argument("--soft-bits", action="store_true", help="Include PSK and QAM bit likelihoods in demodulation JSONL")
    parser.add_argument("--enforce-acquisition", action="store_true")
    parser.add_argument(
        "--dsp-cpus",
        type=int,
        nargs="+",
        help="Optional explicit processing CPU placement (requires psutil)",
    )
    parser.add_argument(
        "--source-cpus",
        type=int,
        nargs="+",
        help="Optional independent acquisition CPU placement (requires psutil)",
    )
    parser.add_argument("--cpu-qos",choices=("performance","system"),default="performance")
    parser.add_argument("--priority-class",choices=("normal","above-normal","high"),default=None)
    parser.add_argument('--dsp-scheduling',choices=('priority','mmcss'),default='priority')
    parser.add_argument('--file-backend',choices=('buffered','mmap'),default='buffered')
    parser.add_argument('--dsp-wait',choices=('spin','block'),default=None,
                        help='Blocking semaphore waits by default; spin is an explicit reserved-core experiment')
    parser.add_argument('--dsp-smt',choices=('reserve','shared'),default='reserve',
                        help='Spin mode reserves the selected core\'s SMT sibling; shared uses less CPU')
    args = parser.parse_args(argv)
    if args.pulse_window_us is not None and args.initial_noise_power is not None:
        parser.error("--pulse-window-us requires --quiet-reference or --auto-quiet")
    if args.pulse_jsonl is not None and args.pulse_window_us is None:
        parser.error("--pulse-jsonl requires --pulse-window-us")
    if args.pulse_min_width_us is not None and (args.pulse_jsonl is None or not math.isfinite(args.pulse_min_width_us)
                                               or args.pulse_min_width_us <= 0):
        parser.error("Supply a positive finite --pulse-min-width-us with --pulse-jsonl")
    if args.pulse_jsonl is not None and args.demod_jsonl is not None and args.pulse_jsonl.resolve() == args.demod_jsonl.resolve():
        parser.error("Use separate output files for pulse and demodulation records")
    if args.auto_channelize and args.initial_noise_power is not None:
        parser.error("--auto-channelize requires --quiet-reference or --auto-quiet")
    if (args.standalone_model is None) != (args.demod_jsonl is None):
        parser.error("--standalone-model and --demod-jsonl must be used together")
    if args.soft_bits and args.demod_jsonl is None:
        parser.error("--soft-bits requires --demod-jsonl")
    if args.priority_class is None:
        import sys
        args.priority_class = "high" if args.enforce_acquisition and sys.platform == "win32" else "normal"
    options = dict(
        sample_rate_hz=args.sample_rate,
        block_size=args.block_size,
        initial_noise_power=args.initial_noise_power,
        quiet_reference=args.quiet_reference,
        auto_quiet=args.auto_quiet,
        auto_channelize=args.auto_channelize,
        pulse_window_us=args.pulse_window_us,
        offline=args.offline,
        processing_cpus=args.dsp_cpus,
        acquisition_cpus=args.source_cpus,
        queue_capacity=args.queue_capacity,
        performance_qos=args.cpu_qos == "performance",
        priority_class=args.priority_class,
        dsp_scheduling=args.dsp_scheduling,
        file_backend=args.file_backend,
        dsp_wait=args.dsp_wait,
        dsp_smt=args.dsp_smt,
    )
    with ExitStack() as outputs:
        if args.pulse_jsonl is not None:
            from signal_processing.detection.pulse_metrics import PulseTracker

            tracker = PulseTracker(minimum_width_s=(args.pulse_min_width_us or 0.) / 1e6)
            destination = outputs.enter_context(args.pulse_jsonl.open("x", encoding="utf-8"))
            pulse_count = 0

            def emit_pulse(capture):
                nonlocal pulse_count
                record = tracker.process(capture)
                if record is not None:
                    destination.write(json.dumps(record, allow_nan=False) + "\n")
                    pulse_count += 1

            options.update(capture_sink=emit_pulse, channel_quiet_sink=tracker.calibrate, force_pulse=True)
        result = (run(args.input, **options) if args.standalone_model is None
                  else _run_with_demodulation(args, **options))
        if args.pulse_jsonl is not None:
            result["pulse_measurements"] = dict(output=str(args.pulse_jsonl), count=pulse_count)
    print(json.dumps(result, allow_nan=False))
    return int(
        bool(result["errors"]) or args.enforce_acquisition and not result["acquisition_passed"]
    )


if __name__ == "__main__":
    raise SystemExit(main())
