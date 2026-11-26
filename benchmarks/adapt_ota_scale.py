"""Adapt the indoor short-frame model to additional measured receiver domains."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.evaluate_ota_modulation import capture_cases, capture_partition
from benchmarks.train_ota_scale import atomic_save, confusion, export, read_pool
from benchmarks.train_ota_short_neural import (
    CLASSES,
    KNOWN,
    ShortModulationNet,
    evaluate,
    thresholds_for,
)

LABELS = {label: (i,) for i, label in enumerate(CLASSES)}
OUTSIDE = tuple(i for i in range(len(CLASSES)) if i not in KNOWN.tolist())
LABELS.update({"QAM16": LABELS["16QAM"], "QAM64": LABELS["64QAM"],
               "QAM": tuple(CLASSES.index(name) for name in ("16QAM", "64QAM", "256QAM"))})


def targets(names):
    lookup = np.eye(len(CLASSES), dtype=bool)
    return np.stack([lookup[list(LABELS.get(name, OUTSIDE))].any(axis=0) for name in names])


def multipath(file, quota, rng):
    with h5py.File(file, "r") as source:
        labels = source["y_mod"][:]
        lookup = {value: key for key, value in json.loads(source.attrs["mod2id_json"]).items()}
        ids = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == i), quota, replace=False)
                                      for i in lookup]))
        values = source["X"]
        frames = []
        for start in range(0, len(values), 4096):
            end = min(start + 4096, len(values))
            a, b = ids.searchsorted((start, end))
            if a != b:
                frames.append(values[start:end][ids[a:b] - start].reshape(-1, 128, 2).transpose(0, 2, 1))
    return np.concatenate(frames).astype(np.float32), np.repeat([lookup[i] for i in labels[ids]], 8)


def migou(directory, distance, quota):
    iq, labels = [], []
    for path in sorted(directory.glob(f"ota_{distance}_*.npz")):
        with np.load(path, allow_pickle=False) as pool:
            values = pool["iq"][:quota]
            iq.append(values)
            labels.extend([str(pool["modulation"])] * len(values))
    if len(iq) != 11:
        raise ValueError(f"Missing MIGOU-MOD captures for {distance}")
    return np.concatenate(iq), np.asarray(labels)


def long_capture_pools(data, prior, capture_split, quota, rng):
    iq, labels = [], []
    for case in capture_cases(data, prior):
        if capture_partition(case) != capture_split:
            continue
        start, stop = case["start"], case["stop"]
        frame_count = (stop - start) // 128
        ids = np.sort(rng.choice(frame_count, min(quota, frame_count), replace=False))
        indices = start + 128 * ids[:, None] + np.arange(128)
        values = case["iq"][indices]
        iq.append(np.stack((values.real, values.imag), axis=1).astype(np.float32))
        labels.extend([(case["expected"] or "gaussian").upper()] * len(values))
    return np.concatenate(iq), np.asarray(labels)


def accuracy(model, data, device, batch):
    values, labels = data
    mask = targets(labels)
    with torch.inference_mode():
        winners = np.concatenate([model(iq.to(device)).argmax(1).cpu().numpy()
                                  for iq in torch.from_numpy(values).split(batch)])
    correct = mask[np.arange(len(winners)), winners]
    labels = np.asarray(labels)
    return {str(label): dict(correct=int(correct[labels == label].sum()), count=int((labels == label).sum()))
            for label in np.unique(labels)}


def mean_accuracy(report):
    return float(np.mean([result["correct"] / result["count"] for result in report.values()]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indoor-pool", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--migou", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--mixed-precision", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(12702)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(12702)
    indoor_validation, indoor_test = read_pool(args.validation), read_pool(args.test)
    with np.load(args.indoor_pool / "train_rows.npz") as rows:
        groups = rows["labels"]
    indoor = np.load(args.indoor_pool / "train_iq.npy", mmap_mode="r")
    indoor_ids = np.sort(rng.choice(len(indoor), 120_000, replace=False))
    train = {"indoor": (indoor[indoor_ids], np.asarray(CLASSES)[groups[indoor_ids]]),
             "multipath": multipath(args.data / "subset_train.h5", 850, rng),
             "migou_1m": migou(args.migou, "1m", 7000),
             "field": long_capture_pools(args.data, args.prior, "train", 3000, rng)}
    val = {"multipath": multipath(args.data / "subset_val.h5", 125, rng),
           "field": long_capture_pools(args.data, args.prior, "validation", 400, rng)}
    test = {"multipath": multipath(args.data / "subset_test.h5", 125, rng),
            "migou_6m": migou(args.migou, "6m", 1500)}
    count = {source: len(data[1]) for source, data in train.items()}
    print("Recorded training frames by source", count, "device", device, flush=True)
    iq = np.concatenate([data[0] for data in train.values()])
    masks = targets(np.concatenate([data[1] for data in train.values()]))
    del train
    if not np.isfinite(iq).all():
        raise ValueError("A recorded training frame contains nonfinite IQ")
    scale = np.abs(iq).max(axis=(1, 2), keepdims=True)
    iq /= np.where(scale > 0, scale, 1.)
    model = ShortModulationNet().to(device)
    model.load_state_dict(torch.load(args.state, map_location="cpu", weights_only=True))
    model.eval()
    baseline = {source: accuracy(model, data, device, args.batch) for source, data in test.items()}
    print("Unadapted test accuracy", {name: mean_accuracy(m) for name, m in baseline.items()}, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=.002)
    mixed_precision = args.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)
    best = -1.
    state = args.output / "best_state.pt"
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(iq))
        for step, start in enumerate(range(0, len(order), args.batch), 1):
            rows = order[start:start + args.batch]
            if len(rows) == 1:
                rows = np.repeat(rows, 2)
            frame = torch.from_numpy(iq[rows]).to(device)
            mask = torch.from_numpy(masks[rows]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=mixed_precision):
                logits = model(frame).float()
                log_probs = F.log_softmax(logits, dim=1)
                loss = -torch.logsumexp(log_probs.masked_fill(~mask, -torch.inf), dim=1).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if step == 1 or step % 50 == 0:
                value = loss.item()
                if not np.isfinite(value):
                    raise FloatingPointError(f"Nonfinite loss at epoch {epoch + 1}, batch {step}")
                print(f"epoch {epoch + 1}/{args.epochs} batch {step} loss={value:.4f}", flush=True)
        _, indoor_report = evaluate(model, indoor_validation, device, args.batch)
        report = {source: mean_accuracy(accuracy(model, data, device, args.batch))
                  for source, data in val.items()}
        score = .55 * indoor_report["0"]["accuracy"] + .25 * report["field"] + .20 * report["multipath"]
        print("Validation", epoch + 1, indoor_report["0"], report, flush=True)
        if score > best:
            atomic_save(state, model.state_dict())
            best = score

    model.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
    validation_scores, _ = evaluate(model, indoor_validation, device, args.batch)
    test_scores, indoor_report = evaluate(model, indoor_test, device, args.batch)
    external = {source: accuracy(model, data, device, args.batch) for source, data in test.items()}
    thresholds = thresholds_for(validation_scores, indoor_validation)
    export(model, args.output, thresholds)
    (args.output / "metrics.json").write_text(json.dumps({
        "train_by_source": count, "indoor_test": indoor_report, "indoor_classes": confusion(test_scores, indoor_test),
        "other_test": external, "unadapted_other_test": baseline, "thresholds": thresholds,
    }, indent=2), encoding="utf-8")
    print("Held-out indoor test 0 dB", indoor_report["0"], {name: mean_accuracy(m) for name, m in external.items()},
          flush=True)


if __name__ == "__main__":
    main()
