"""Check whether a longer observation resolves the 64/256-QAM routing ambiguity."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.train_waveform_classifier import channel, waveform
from generate_torchsig_detector_dataset import import_torchsig_builders, write_json
from signal_processing.classification.waveform_features import SAMPLE_RATE, WINDOW, extract

FAMILIES = ("64qam", "256qam", "16qam", "4fsk", "ofdm-128", "mixed")


def score_rows(model, parents, seed):
    builders = import_torchsig_builders()
    timing = model["timing"]
    constellation = model.get("constellation", False)
    labels = tuple(model["model"].classes_)
    rows = []
    batch = []
    root = np.random.SeedSequence(seed)
    for split, split_seed in zip(("validation", "test"), root.spawn(2)):
        for label, label_seed in zip(FAMILIES, split_seed.spawn(len(FAMILIES))):
            count = parents if label in ("64qam", "256qam", "16qam") else parents // 2
            for index, parent_seed in enumerate(label_seed.spawn(count)):
                payload_seed, impairment_seed = parent_seed.spawn(2)
                rng = np.random.default_rng(impairment_seed)
                bw = int(rng.integers(80_000, 180_001))
                source = "reference" if label in ("16qam", "64qam", "256qam") and index % 2 else "torchsig"
                parent = waveform(label, source, 3 * (WINDOW + 64) + 512, bw,
                                  int(payload_seed.generate_state(1)[0]), builders)
                # Each descendant has the same clock, CFO and multipath. This
                # keeps systematic mistakes visible across all three windows.
                channel_seed = int(rng.integers(2**63))
                clean = [channel(parent, 224 + i * (WINDOW + 64), np.random.default_rng(channel_seed))
                         for i in range(3)]
                # One different parent per row, balanced over operational SNR.
                snr = (10, 15, 20, 25)[index % 4]
                for part in clean:
                    noise = rng.standard_normal(WINDOW) + 1j * rng.standard_normal(WINDOW)
                    noise /= np.sqrt(np.mean(np.abs(noise)**2))
                    iq = (part + noise * 10**(-snr / 20)).astype(np.complex64)
                    batch.append(extract(iq, timing=timing, constellation=constellation))
                rows.append(dict(split=split, label=label, source=source,
                                 parent=f"{split}/{label}/{index}", snr_db=snr))
            print(f"Measured {split} {label}: {count} fresh parents", flush=True)
    scores = model["model"].predict_proba(np.asarray(batch)).reshape(len(rows), 3, len(labels))
    for row, probability in zip(rows, scores):
        row.update(win_count=int(np.sum(probability.argmax(axis=1) == labels.index("64qam"))),
                   scores=probability[:, labels.index("64qam")].tolist())
    return rows


def choose_rules(rows):
    truth = np.array([row["label"] for row in rows])
    dev = np.array([row["split"] == "validation" for row in rows])
    votes = np.array([row["win_count"] for row in rows])
    score = np.array([row["scores"] for row in rows])
    known = truth == "64qam"
    adjacent = truth == "256qam"

    def metrics(selected, accepted):
        successes = int((selected & known & accepted).sum())
        total_accepted = int((selected & accepted).sum())
        precision = successes / total_accepted if total_accepted else 0.
        coverage = successes / int((selected & known).sum())
        adjacent_rate = float(accepted[selected & adjacent].mean())
        return dict(precision=precision, coverage=coverage, adjacent_false_acceptance=adjacent_rate,
                    true_accepts=successes, all_accepts=total_accepted,
                    passed=precision >= .95 and coverage >= .70 and adjacent_rate <= .10)

    best = None
    for count in (2, 3):
        for aggregation in ("mean", "minimum", "median"):
            aggregate = dict(mean=np.mean, minimum=np.min, median=np.median)[aggregation](score, axis=1)
            for cutoff in np.unique(aggregate[dev]):
                accepted = (votes >= count) & (aggregate >= cutoff)
                values = metrics(dev, accepted)
                # Prefer precision and adjacent rejection over guessing more.
                safe = values["precision"] >= .95 and values["adjacent_false_acceptance"] <= .10
                rank = (safe, values["coverage"], values["precision"]) if safe else (
                        safe, values["precision"], values["coverage"])
                if best is None or rank > best[0]:
                    best = rank, count, aggregation, float(cutoff), accepted, values
    _, count, aggregation, cutoff, accepted, validation = best
    for row, value in zip(rows, accepted):
        row["accepted"] = bool(value)
    return dict(minimum_votes=count, aggregation=aggregation, cutoff=cutoff,
                validation=validation, test=metrics(~dev, accepted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parents", type=int, default=48)
    parser.add_argument("--seed", type=int, default=830972)
    args = parser.parse_args()
    if args.output.exists() or args.parents < 24 or args.parents % 4:
        parser.error("Choose a new output and a parent count divisible by four and at least 24")
    artifact = joblib.load(args.model)
    with threadpool_limits(limits=2):
        rows = score_rows(artifact, args.parents, args.seed)
    result = choose_rules(rows)
    write_json(args.output, dict(seed=args.seed, sample_rate=SAMPLE_RATE,
                                scored_samples=3 * WINDOW, observation_extent_samples=3 * WINDOW + 128,
                                result=result, rows=rows))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
