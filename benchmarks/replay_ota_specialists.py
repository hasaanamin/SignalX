"""Replay independently labeled FSK/GMSK IQ through the packaged receiver."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from signal_processing.classification.receiver import WaveformClassifier
from signal_processing.ui.wideband_data import Capture, ChannelAnalyzer


def rtty_results(path, classifier, spectrum):
    with ZipFile(path) as archive:
        with archive.open("labels.csv") as file:
            labels = list(csv.DictReader(io.TextIOWrapper(file, encoding="utf-8")))
        with archive.open("data_iq.npy") as file:
            rows = np.load(file, allow_pickle=False)
    rate = 4_000
    results = {}
    for level in (-10, -5, 0, 5):
        direct, selected = Counter(), Counter()
        for metadata in labels:
            if metadata["Label"] != "winwarbler" or int(metadata["SNR"]) != level:
                continue
            iq = rows[int(metadata["Idx"])]
            decision = classifier.classify_iq(iq, rate, profile="standalone")
            direct[decision.modulation or "declined"] += 1
            decision = spectrum.analyze(Capture("RTTY recorded IQ", rate, iq), 24., -1_500., 1_500.).decision
            selected[decision.modulation or "declined"] += 1
        results[str(level)] = dict(iq=dict(direct), spectrum=dict(selected))
        print("RTTY", level, results[str(level)], flush=True)
    return results


def ais_results(path, classifier):
    with np.load(path, allow_pickle=False) as data:
        rate = int(data["sample_rate"])
        valid = data["sample"] >= 280 * rate
        iq, levels = data["iq"][valid], data["measured_snr_db"][valid]
    group = Counter()
    low = []
    for row, snr in zip(iq, levels):
        decision = classifier.classify_iq(row, rate, profile="standalone")
        label = decision.modulation or "declined"
        group[label] += 1
        if snr < 8:
            low.append(dict(measured_snr_db=float(snr), predicted=label))
    print("CRC-confirmed AIS holdout", group, "below +8 dB", low, flush=True)
    return dict(labels=dict(group), below_8_db=low)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "rtty", "ais", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    classifier = WaveformClassifier(args.model)
    spectrum = ChannelAnalyzer(args.model)
    with threadpool_limits(1):
        results = dict(rtty=rtty_results(args.rtty, classifier, spectrum), ais=ais_results(args.ais, classifier))
    results["model_sha256"] = hashlib.sha256(args.model.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
