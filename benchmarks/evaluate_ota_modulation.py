"""Replay complete public captures against a frozen OTA modulation candidate."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from signal_processing.classification.ota_features import COHERENT_SAMPLES, observation_scores
from signal_processing.classification.receiver import WaveformClassifier


def capture_partition(case):
    if case["source"] == "CTTC":
        frequency = case["group"].split("_")[0]
        return {"f433": "train", "f708": "validation", "f2450": "test"}[frequency]
    if case["source"] == "Villa":
        return {"TX3": "train", "TX4": "validation", "TX5": "test", "TX6": "test"}[case["group"]]
    if case["source"] == "MIGOU-MOD":
        return {"1m": "train", "6m": "validation"}[case["group"]]
    return "test"


def capture_cases(data, prior):
    for folder in (data, prior):
        for path in sorted(folder.glob("f*_file_1_prefix.cf32")):
            match = re.fullmatch(r"(f\d+)_snr(\d+)_(QPSK|Gaussian)_file_1_prefix", path.stem)
            if not match:
                continue
            frequency, nominal, kind = match.groups()
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != meta["sha256"]:
                    raise ValueError(f"Capture hash changed: {path}")
            iq = np.memmap(path, dtype="<c8", mode="r")
            noise = np.mean(np.abs(iq[500_000:1_500_000])**2)
            on = np.mean(np.abs(iq[3_000_000:5_900_000])**2)
            snr = float(10 * np.log10((on - noise) / noise)) if on > noise else None
            yield dict(source="CTTC", group=f"{frequency}_{nominal}", capture=path.stem,
                       expected="qpsk" if kind == "QPSK" else None, sample_rate=2_000_000,
                       nominal_snr_db=int(nominal), measured_full_band_snr_db=snr,
                       start=3_000_000, stop=5_900_000, iq=iq, sha256=meta["sha256"])
    for path in sorted(prior.glob("villa*.cf32")):
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError(f"Capture hash changed: {path}")
        iq = np.memmap(path, dtype="<c8", mode="r")
        yield dict(source="Villa", group=f"TX{meta['transmitter']}", capture=path.stem,
                   expected="bpsk", sample_rate=1_000_000, start=8192, stop=len(iq), iq=iq,
                   measured_full_band_snr_db=None, sha256=meta["sha256"])
    path = prior / "grgsm_6mb.cf32"
    raw = np.fromfile(path, dtype="<c8")
    iq = resample_poly(raw, 87, 50)
    yield dict(source="gr-gsm", group="one capture", capture=path.stem,
               expected="gmsk", sample_rate=1_000_000, start=8192, stop=len(iq) - 8192, iq=iq,
               measured_full_band_snr_db=None, sha256=hashlib.sha256(raw.tobytes()).hexdigest())


def complete_cttc_cases(data):
    rate = 2_000_000
    for index in (1, 2):
        path = data / f"cttc_holdback_file_{index}.cf32"
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        iq = np.memmap(path, dtype="<c8", mode="r")
        noise = np.mean(np.abs(iq[500_000:1_500_000])**2)
        for first, last in ((3.2, 6.7), (7.4, 10.7)):
            start, stop = round(rate * first), round(rate * last)
            if stop > len(iq):
                raise ValueError(f"Incomplete CTTC holdout: {path}")
            active = np.mean(np.abs(iq[start:stop])**2)
            snr = float(10 * np.log10((active - noise) / noise)) if active > noise > 0 else None
            yield dict(source="CTTC", capture=f"cttc_file_{index}_{first}-{last}s", group="f2450_0",
                       expected="qpsk", sample_rate=rate, nominal_snr_db=0, measured_full_band_snr_db=snr,
                       start=start, stop=stop, iq=iq, sha256=digest)


def score(case, classifier, models, count):
    iq = case.pop("iq")
    # The raw standalone OTA classifier uses sample-normalized features.
    rate = case.get("sample_rate", 1_000_000)
    width = classifier.capture_samples(rate, "standalone")
    available = (case["stop"] - case["start"]) // width
    if not available:
        raise ValueError(f"No complete observation in {case['capture']}")
    positions = case["start"] + width * np.linspace(0, available - 1, min(available, count), dtype=int)
    top, issued, routes = Counter(), Counter(), Counter()
    for start in positions:
        window = iq[start:start + width]
        size, _, scores = observation_scores(models, window)
        decision = classifier.classify_iq(window, rate, start_sample=int(start),
                                          capture_id=case["capture"], profile="standalone")
        if scores is not None:
            top[str(models[size]["model"].classes_[scores.argmax()])] += 1
        issued[decision.modulation or "declined"] += 1
        routes[decision.demodulation_route or "declined"] += 1
    return dict(**case, windows=len(positions), top=top, accepted=issued, routes=routes)


def score_selection(case, analyzer, width, count):
    from signal_processing.ui.wideband_data import Capture

    capture = Capture(case["capture"], case["sample_rate"], case["iq"])
    start_ms = case["start"] * 1000 / capture.rate_hz
    stop_ms = (case["stop"] - COHERENT_SAMPLES) * 1000 / capture.rate_hz
    count = min(count, (case["stop"] - case["start"]) // COHERENT_SAMPLES)
    issued, routes = Counter(), Counter()
    for position_ms in np.linspace(start_ms, stop_ms, count):
        outcome = analyzer.analyze(capture, position_ms, -width / 2, width / 2).decision
        issued[outcome.modulation or "declined"] += 1
        routes[outcome.demodulation_route or "declined"] += 1
    return dict(width_hz=width, windows=count, accepted=issued, routes=routes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, help="Use only captures labeled test in this partition report")
    parser.add_argument("--channel-width", type=int,
                        help="Also replay the centered CTTC captures through the Spectrum analyzer")
    parser.add_argument("--windows", type=int, default=24)
    parser.add_argument("--complete-cttc", action="store_true", help="Replay both full near-zero-SNR CTTC recordings")
    parser.add_argument("--field-controls", action="store_true",
                        help="Also replay the held-out CTTC Gaussian, Villa, and SJSU recordings")
    args = parser.parse_args()
    if args.windows < 1:
        parser.error("Use at least one window per recording")
    if args.channel_width is not None and not 100_000 <= args.channel_width <= 1_000_000:
        parser.error("The Spectrum channel width must be between 100 and 1,000 kHz")
    classifier = WaveformClassifier(args.model)
    if not classifier.uses_ota_features:
        parser.error("Use a trained OTA checkpoint")
    artifact = joblib.load(args.model)
    models = artifact.get("recording_models", artifact["models"])
    assignments = None
    if args.holdout:
        assignments = json.loads(args.holdout.read_text(encoding="utf-8"))["capture_partitions"]
    analyzer = None
    if args.channel_width:
        from signal_processing.ui.wideband_data import ChannelAnalyzer

        analyzer = ChannelAnalyzer(args.model)
    results = []
    cases = list(complete_cttc_cases(args.data) if args.complete_cttc else capture_cases(args.data, args.prior))
    if args.field_controls:
        from benchmarks.replay_ota_scale import sjsu_cases

        cases.extend(sjsu_cases(args.data))
        if args.complete_cttc:
            cases.extend(case for case in capture_cases(args.data, args.prior)
                         if capture_partition(case) == "test"
                         and (case["source"] == "Villa" or case["expected"] is None))
    with threadpool_limits(1):
        for case in cases:
            if assignments is not None and assignments.get(case["capture"]) != "test":
                continue
            result = score(case.copy(), classifier, models, args.windows)
            if analyzer and case["source"] == "CTTC":
                result["selection"] = score_selection(case, analyzer, args.channel_width, args.windows)
            results.append(result)
            print(result["capture"], result["measured_full_band_snr_db"], result["top"],
                  result["accepted"], result.get("selection", {}).get("accepted", ""), flush=True)
    with args.model.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    args.output.write_text(json.dumps(dict(model_sha256=digest, captures=results), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
