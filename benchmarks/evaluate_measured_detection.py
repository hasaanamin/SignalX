"""Score the measured-quiet detector on the recorded CTTC transmitter on/off intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

from signal_processing.core import IQBlock, StreamInfo
from signal_processing.detection.profiles import create_ota_capture_pipeline


def replay(path, pulse_window_us=None):
    rate = 2_000_000
    iq = np.memmap(path, mode="r", dtype="<c8")
    # Calibration ends before the hold-out quiet lead-in. The transmitter
    # starts near one second, so leave a margin around the transition.
    calibration = slice(300_000, 1_000_000)
    quiet = slice(1_100_000, 1_960_000)
    active = slice(2_100_000, 5_800_000)
    if len(iq) < active.stop:
        raise ValueError(f"Incomplete CTTC recording {path}")
    stream = StreamInfo(path.stem, "recorded OTA", rate)
    detector = create_ota_capture_pipeline(stream, iq[calibration], pulse_window_us=pulse_window_us)
    events = []
    try:
        for sequence, start in enumerate(range(calibration.stop, active.stop, 16_384)):
            block = iq[start:min(start + 16_384, active.stop)]
            events.extend(detector.process_block(IQBlock(stream, sequence, start, None, block)))
        events.extend(detector.flush())
    finally:
        detector.shutdown()
    detected = [(item.event.detected_start_sample, item.event.detected_end_sample) for item in events]
    covered = np.zeros(active.stop - active.start, dtype=bool)
    for start, end in detected:
        if start < active.stop and end > active.start:
            covered[max(0, start - active.start):min(len(covered), end - active.start)] = True
    noise_power = np.mean(np.abs(iq[quiet])**2, dtype=np.float64)
    received_power = np.mean(np.abs(iq[active])**2, dtype=np.float64)
    return dict(recording=path.name, pulse_window_us=pulse_window_us,
                full_band_snr_db=float(10*np.log10(received_power/noise_power-1)),
                events=detected, quiet_false_alarms=sum(a < quiet.stop and b > quiet.start for a, b in detected),
                quiet_seconds=(quiet.stop-quiet.start)/rate,
                covered_50ms_intervals=int((covered.reshape(-1, rate//20).mean(1) > .5).sum()),
                total_50ms_intervals=len(covered)//(rate//20), active_coverage=float(covered.mean()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pulse-window-us", nargs="+", type=float, default=[],
                        help="Compare these pulse windows with the long detector")
    args = parser.parse_args(argv)
    files = ("f708_snr0_QPSK_file_1_prefix.cf32", "f708_snr0_Gaussian_file_1_prefix.cf32",
             "cttc_f708_qpsk_file_2.cf32", "cttc_f708_gaussian_file_2.cf32")
    results = [replay(args.data / name, window) for window in [None, *args.pulse_window_us] for name in files]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
