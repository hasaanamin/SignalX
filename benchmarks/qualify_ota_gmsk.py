"""Qualify GMSK with checksum-confirmed AIS bursts and multipath SDR captures."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import h5py
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from benchmarks.evaluate_ota_modulation import capture_cases, capture_partition
from benchmarks.qualify_ota_fsk import MODEMS
from benchmarks.replay_ota_scale import sjsu_cases
from benchmarks.train_ota_capture_verifier import migou_cases
from signal_processing.classification.ota_features import frame_features

SIZE = 1024


def features(iq):
    return np.concatenate([frame_features(iq[i:i + 128]) for i in range(0, len(iq), 128)])


def multipath(path, per_mod, rng):
    result = []
    with h5py.File(path, "r") as source:
        definitions = json.loads(source.attrs["mod2id_json"])
        labels = source["y_mod"][:]
        for name, code in definitions.items():
            selected = np.sort(rng.choice(np.flatnonzero(labels == code), per_mod, replace=False))
            x = source["X"][selected].astype(np.float32)
            result.append((f"multipath_{name}", features(x[..., 0] + 1j * x[..., 1]), name == "GMSK"))
    return result


def rtty(path, rng):
    with ZipFile(path) as archive:
        with archive.open("labels.csv") as meta:
            labels = np.array([row["Label"] for row in csv.DictReader(io.TextIOWrapper(meta, encoding="utf-8"))])
        with archive.open("data_iq.npy") as samples:
            iq = np.load(samples, allow_pickle=False)
    return {mode: features(iq[rng.choice(np.flatnonzero(labels == mode), 1200, replace=False), :SIZE])
            for mode in MODEMS}


def prepare(args, rng):
    subsets = {part: [] for part in ("train", "validation", "test")}
    with np.load(args.ais, allow_pickle=False) as data:
        time = data["sample"] / data["sample_rate"].item()
        groups = {"train": time < 180, "validation": (time >= 200) & (time < 260), "test": time >= 280}
        ais_snr = {}
        for name, mask in groups.items():
            subsets[name].append(("ais", features(data["iq"][mask]), True))
            ais_snr[name] = data["measured_snr_db"][mask]
    for split, file in zip(subsets, ("train", "val", "test")):
        subsets[split].extend(multipath(args.data / f"subset_{file}.h5", 1400 if split == "train" else 420, rng))
    for modem, x in rtty(args.fsk, rng).items():
        subsets[MODEMS[modem]].append((f"rtty_{modem}", x, False))
    cases = [*capture_cases(args.data, args.prior), *sjsu_cases(args.data), *migou_cases(args.migou)]
    for case in cases:
        if case["expected"] in ("cpfsk", "gfsk"):
            continue
        begin, end = case["start"], case["stop"]
        available = (end - begin) // SIZE
        offsets = begin + SIZE * np.linspace(0, available - 1, min(96, available), dtype=int)
        samples = np.stack([case["iq"][offset:offset + SIZE] for offset in offsets])
        subsets[capture_partition(case)].append((case["capture"], features(samples), case["expected"] == "gmsk"))
    return subsets, ais_snr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ais", "fsk", "data", "prior", "migou", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        subsets, ais_snr = prepare(args, np.random.default_rng(783))
        _, train_x, train_y = zip(*subsets["train"])
        labels = np.repeat(train_y, [len(x) for x in train_x]).astype(np.int8)
        model = ExtraTreesClassifier(n_estimators=160, min_samples_leaf=5, max_features=.65,
                                     class_weight="balanced", random_state=593, n_jobs=3)
        model.fit(np.concatenate(train_x), labels)
        model.n_jobs = 1
        backgrounds = [model.predict_proba(x)[:, 1] for _, x, truth in subsets["validation"] if not truth]
        cutoff = next((float(value) for value in np.linspace(.5, 1., 501)
                       if all((p >= value).mean() <= .02 for p in backgrounds)), None)
        if cutoff is None:
            raise ValueError("GMSK scores overlap negative calibration recordings")
        test = {}
        for name, x, truth in subsets["test"]:
            accepted = model.predict_proba(x)[:, 1] >= cutoff
            test[name] = {"windows": len(x), "expected_gmsk": bool(truth), "accepted": int(accepted.sum())}
            if name == "ais":
                for level in np.arange(-4, 14, 2):
                    mask = (ais_snr["test"] >= level) & (ais_snr["test"] < level + 2)
                    test[name][f"{level}_to_{level + 2}_db"] = {"windows": int(mask.sum()),
                                                                "accepted": int((accepted & mask).sum())}
    print("GMSK training windows", len(labels), "validation-selected cutoff", cutoff, flush=True)
    print(test, flush=True)
    joblib.dump(dict(model=model, cutoff=cutoff), args.output / "gmsk_verifier.joblib", compress=3)
    report = {"training_windows": len(labels), "training_positives": int(labels.sum()), "cutoff": cutoff, "test": test}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
