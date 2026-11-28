"""Score pulse records against independently measured or controlled edges."""

import argparse
import json
from pathlib import Path

import numpy as np

from signal_processing.core import IQBlock, StreamInfo
from signal_processing.detection.profiles import create_ota_capture_pipeline
from signal_processing.detection.pulse_metrics import PulseTracker


def score(reference, observations, tolerance):
    matches = []
    cursor = 0
    for i, (left, right) in enumerate(reference):
        while cursor < len(observations) and observations[cursor]['time_of_arrival_s'] < left - tolerance:
            cursor += 1
        if cursor == len(observations):
            break
        measured = observations[cursor]
        start = measured['time_of_arrival_s']
        if abs(start - left) <= tolerance and not measured['partial']:
            matches.append((i, left, right, measured))
            cursor += 1
    errors = np.asarray([(abs(row['time_of_arrival_s'] - start), abs(row['width_s'] - (stop - start)))
                         for _, start, stop, row in matches]).reshape(-1, 2)
    pri_error = [abs(previous[3]['time_of_arrival_s'] - current[3]['time_of_arrival_s'] + current[1] - previous[1])
                 for previous, current in zip(matches, matches[1:]) if current[0] == previous[0] + 1]
    expected_prf = [1 / (current[0] - previous[0]) for previous, current in zip(reference, reference[1:])]
    matched_prf = [row['prf_hz'] for _, _, _, row in matches if row['prf_hz'] is not None]

    def percentile(values):
        return float(1e6 * np.percentile(values, 95)) if len(values) else None

    return dict(reference=len(reference), detected=len(observations), matched=len(matches),
                misses=len(reference) - len(matches), unmatched=len(observations) - len(matches),
                p95_arrival_error_us=percentile(errors[:, 0]), p95_width_error_us=percentile(errors[:, 1]),
                p95_pri_error_us=percentile(pri_error),
                reference_median_prf_hz=float(np.median(expected_prf)) if expected_prf else None,
                measured_median_prf_hz=float(np.median(matched_prf)) if matched_prf else None)


def rtl_reference(path, start_s):
    intervals = []
    start_us = round(start_s * 1e6)
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip() or line.startswith(';'):
            continue
        width, gap = map(int, line.split())
        intervals.append((start_us / 1e6, (start_us + width) / 1e6))
        start_us += width + gap
    return intervals


def replay(iq, quiet, rate, window_us, minimum_width_us=0.):
    stream = StreamInfo('pulse-check', 'recorded IQ replay', rate)
    tracker = PulseTracker(minimum_width_s=minimum_width_us / 1e6)
    tracker.calibrate(stream, quiet)
    pipeline = create_ota_capture_pipeline(stream, quiet, pulse_window_us=window_us, measure_pulses=True)
    observations = []
    try:
        for sequence, start in enumerate(range(0, len(iq), 4093)):
            captures = pipeline.process_block(IQBlock(stream, sequence, start, None, iq[start:start + 4093]))
            observations.extend(record for item in captures if (record := tracker.process(item)) is not None)
        observations.extend(record for item in pipeline.flush() if (record := tracker.process(item)) is not None)
    finally:
        pipeline.shutdown()
    return observations


def controlled(rate, width_us, window_us, seed):
    """An exact timing fixture for bench sensitivity, independent of OTA qualification."""
    rng = np.random.default_rng(seed)
    width = round(width_us * rate / 1e6)
    period = 5 * width
    starts = 4 * period + np.arange(200) * period
    count = starts[-1] + 5 * period

    def noise(size):
        x = (rng.standard_normal(size) + 1j * rng.standard_normal(size)).astype(np.complex64)
        return x / np.float32(np.sqrt(2))

    quiet = noise(max(32_768, rate // 8))
    iq = noise(count)
    tone = np.exp(2j * np.pi * .12 * np.arange(width)).astype(np.complex64)
    for start in starts:
        iq[start:start + width] += tone
    reference = [(start / rate, (start + width) / rate) for start in starts]
    minimum_width_us = width_us / 2
    rows = replay(iq, quiet, rate, window_us, minimum_width_us)
    result = score(reference, rows, width / (2 * rate))
    quiet_events = replay(noise(rate), quiet, rate, window_us, minimum_width_us)
    return dict(scope='controlled_0db', sample_rate_hz=rate, width_us=width_us, window_us=window_us,
                seed=seed, minimum_width_us=minimum_width_us, quiet_seconds=1, quiet_events=len(quiet_events), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rtl-reference', type=Path)
    parser.add_argument('--first-pulse-s', type=float)
    parser.add_argument('--pulse-jsonl', type=Path)
    parser.add_argument('--tolerance-us', type=float, default=130.)
    args = parser.parse_args()
    supplied = (args.rtl_reference is not None, args.first_pulse_s is not None, args.pulse_jsonl is not None)
    if any(supplied) and not all(supplied):
        parser.error('Supply --rtl-reference, --first-pulse-s, and --pulse-jsonl together')
    if not np.isfinite(args.tolerance_us) or args.tolerance_us <= 0:
        parser.error('--tolerance-us must be positive and finite')
    if args.rtl_reference is not None:
        reference = rtl_reference(args.rtl_reference, args.first_pulse_s)
        with args.pulse_jsonl.open(encoding='utf-8') as handle:
            rows = list(map(json.loads, handle))
        results = [dict(scope='raw_ota', **score(reference, rows, args.tolerance_us / 1e6))]
    else:
        results = [controlled(rate, width, window, seed)
                   for rate, width, window in [(250_000, 256, 256), (250_000, 512, 320),
                                                (1_000_000, 256, 96), (1_000_000, 512, 128)]
                   for seed in (41, 902, 171)]
    args.output.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    for result in results:
        print(result, flush=True)


if __name__ == '__main__':
    main()
