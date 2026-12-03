"""Compare classifier decisions on exact windows with adaptive detector captures."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly

from benchmarks.train_waveform_classifier import POSITIVE_SNRS, waveform
from generate_torchsig_detector_dataset import import_torchsig_builders, write_json
from signal_processing.classification.capture import create_standalone_capture_pipeline
from signal_processing.classification.receiver import WaveformClassifier
from signal_processing.classification.waveform_features import LABELS, SAMPLE_RATE
from signal_processing.core import IQBlock, StreamInfo

BURST_SAMPLES = 12_288
BACKGROUND_POWER = 1e-4


def evaluate(model, seed, repetitions, *, positive_snr=False):
    import joblib

    rng = np.random.default_rng(seed)
    builders = import_torchsig_builders()
    classifier = WaveformClassifier(model)
    artifact = joblib.load(model)
    routes = LABELS if artifact["qualified"] else artifact.get("qualified_labels", ())
    levels = tuple(level for level in POSITIVE_SNRS if level > 0)
    schedule = levels * repetitions if positive_snr else tuple((10, 15, 20, 25)[rep % 4]
                                                              for rep in range(repetitions))
    rows = []
    for rate in (SAMPLE_RATE, 1_920_000):
        for label in (*LABELS, "256qam", "4fsk", "noise"):
            for rep, snr in enumerate(schedule):
                capture_id = f"{rate}/{label}/{rep}"
                stream = StreamInfo(capture_id, "classification-capture-evaluation", rate)
                burst = None
                if label != "noise":
                    source = "reference" if label != "4fsk" and rep % 2 else "torchsig"
                    bandwidth = int(rng.integers(80_000, 180_001))
                    burst = waveform(label, source, BURST_SAMPLES, bandwidth, int(rng.integers(2**32)), builders)
                    if rate != SAMPLE_RATE:
                        burst = resample_poly(burst, 48, 25)
                    burst *= np.exp(2j * np.pi * rng.uniform(-21_000, 21_000) * np.arange(len(burst)) / rate)
                    amplitude = np.sqrt(BACKGROUND_POWER * 10**(snr / 10) * SAMPLE_RATE / rate)
                    burst *= amplitude / np.sqrt(np.mean(np.abs(burst)**2))
                start = 4096
                stop = start + (len(burst) if burst is not None else int(rate * .012288))
                count = stop + 6144
                iq = (np.sqrt(BACKGROUND_POWER / 2) * (rng.standard_normal(count) +
                                                       1j * rng.standard_normal(count))).astype(np.complex64)
                if burst is not None:
                    iq[start:stop] += burst
                before = perf_counter()
                oracle = classifier.classify_iq(iq[start:stop], rate, start_sample=start,
                                                 capture_id=capture_id, profile="standalone")
                elapsed = perf_counter() - before
                pipe = create_standalone_capture_pipeline(stream, BACKGROUND_POWER)
                captures = []
                try:
                    for seq, offset in enumerate(range(0, len(iq), 1024)):
                        captures.extend(pipe.process_block(IQBlock(stream, seq, offset, None, iq[offset:offset + 1024])))
                    captures.extend(pipe.flush())
                finally:
                    pipe.shutdown()
                results = []
                for sidecar in captures:
                    event = sidecar.event
                    if event.iq.tobytes() != iq[event.event_start_sample:event.event_end_sample].tobytes():
                        raise ValueError("Adaptive detector capture differs from input bytes")
                    results.append(classifier.classify_event(event).to_dict())
                rows.append(dict(capture_id=capture_id, label=label, rate=rate, nominal_snr_db=snr if burst is not None else None,
                                 known=label in LABELS, oracle=oracle.to_dict(), oracle_processing_s=elapsed,
                                 captures=results))
    groups = {}
    for rate in (SAMPLE_RATE, 1_920_000):
        subset = [row for row in rows if row["rate"] == rate]
        in_scope = [row for row in subset if row["known"]]
        other = [row for row in subset if not row["known"]]
        routed_scope = [row for row in subset if row["label"] in routes]
        out_of_scope = [row for row in subset if row["label"] not in routes]
        groups[str(rate)] = dict(known=len(in_scope), other=len(other),
                                 exact_window_accepted_correct=sum(row["oracle"]["modulation"] == row["label"]
                                                                   for row in in_scope),
                                 capture_accepted_correct=sum(any(result["modulation"] == row["label"]
                                                                  for result in row["captures"]) for row in in_scope),
                                 capture_status=dict(Counter(result["status"] for row in subset
                                                             for result in row["captures"])),
                                 challenge_capture_acceptance=sum(any(result["modulation"] in LABELS
                                                                      for result in row["captures"]) for row in other),
                                 qualified_scope=len(routed_scope),
                                 correct_dispatch=sum(any(result["demodulation_route"] == row["label"]
                                                          for result in row["captures"]) for row in routed_scope),
                                 wrong_dispatch=sum(any(result["demodulation_route"] is not None
                                                        and result["demodulation_route"] != row["label"]
                                                        for result in row["captures"]) for row in routed_scope),
                                 out_of_scope=len(out_of_scope),
                                 out_of_scope_dispatch=sum(any(result["demodulation_route"] is not None
                                                               for result in row["captures"]) for row in out_of_scope),
                                 inference_ms_p50_p95=np.percentile([1000 * row["oracle_processing_s"] for row in subset],
                                                                  [50, 95]).tolist())
    return dict(seed=seed, positive_snr=positive_snr, repetitions=repetitions, routes=routes, groups=groups, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20333)
    parser.add_argument("--repetitions", type=int, default=4)
    parser.add_argument("--positive-snr", action="store_true", help="Repeat every measured positive-SNR level")
    args = parser.parse_args()
    if args.output.exists() or args.repetitions < 1:
        parser.error("Choose a fresh output and positive repetition count")
    result = evaluate(args.model, args.seed, args.repetitions, positive_snr=args.positive_snr)
    write_json(args.output, result)
    print(result["groups"], flush=True)


if __name__ == "__main__":
    main()
