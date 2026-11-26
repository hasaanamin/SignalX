"""Scale recorded-IQ training against frozen evaluation splits."""

import argparse
import hashlib
import json
from importlib.metadata import version
from itertools import product
from math import cos, pi
from pathlib import Path
from time import perf_counter

import h5py
import joblib
import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.train_ota_short_neural import (
    CLASSES,
    KNOWN,
    ShortModulationNet,
    evaluate,
    thresholds_for,
)
from signal_processing.classification.ota_features import PROFILE
from signal_processing.classification.ota_neural import TorchIQScores

LEVELS = tuple(range(-8, 20, 2))


def materialize(dataset, output, count, seed, snr_levels):
    groups = tuple(product(range(len(CLASSES)), snr_levels))
    iq_file = output / "train_iq.npy"
    row_file = output / "train_rows.npz"
    if row_file.exists():
        with np.load(row_file) as arrays:
            if (len(arrays["labels"]) != count or arrays["seed"].item() != seed
                    or arrays["dataset"].item() != str(dataset.resolve())
                    or tuple(np.unique(arrays["snr"])) != snr_levels):
                raise ValueError("The cached sample pool uses different inputs")
        return iq_file, row_file
    rng = np.random.default_rng(seed)
    with h5py.File(dataset, "r") as source:
        iq = source["train_data"]
        raw_labels = source["train_labels"].asstr()[:]
        levels = source["train_snrs"][:].ravel().astype(np.int8)
        labels = np.searchsorted(CLASSES, raw_labels).astype(np.int8)
        if not np.array_equal(np.asarray(CLASSES)[labels], raw_labels):
            raise ValueError("Unexpected OTA modulation labels")
        del raw_labels
        quota, extra = divmod(count, len(groups))
        selected = []
        for position, (label, level) in enumerate(groups):
            candidates = np.flatnonzero((labels == label) & (levels == level))
            selected.append(rng.choice(candidates, quota + (position < extra), replace=False))
        rows = np.sort(np.concatenate(selected))
        samples = np.lib.format.open_memmap(iq_file, mode="w+", dtype=np.float32,
                                            shape=(count, 2, 128))
        for start in range(0, len(iq), 32768):
            end = min(start + 32768, len(iq))
            lo, hi = rows.searchsorted((start, end))
            if lo != hi:
                block = iq[start:end][rows[lo:hi] - start]
                samples[lo:hi] = block.reshape(-1, 128, 2).transpose(0, 2, 1)
        samples.flush()
        np.savez(row_file, labels=labels[rows], snr=levels[rows], rows=rows, seed=seed,
                 dataset=str(dataset.resolve()))
    return iq_file, row_file


def read_pool(path):
    with np.load(path, allow_pickle=False) as pool:
        return (torch.from_numpy(pool["iq"]), torch.from_numpy(pool["y"]).long(),
                torch.from_numpy(pool["snr"]))


def audit(samples, validation, test):
    def digest(frame):
        return hashlib.blake2b(frame, digest_size=12).digest()

    val = {digest(frame) for frame in validation[0].numpy()}
    held = {digest(frame) for frame in test[0].numpy()}
    if val & held:
        raise ValueError("Validation and test contain the same IQ frame")
    holdout = val | held
    if any(digest(frame) in holdout for frame in samples):
        raise ValueError("A training frame also occurs in the evaluation holdout")


def confusion(scores, pool):
    _, labels, snr = pool
    predictions = scores.argmax(1)
    result = {}
    for level in LEVELS:
        by_class = {}
        for target in KNOWN.tolist():
            mask = (snr == level) & (labels == target)
            counts = torch.bincount(predictions[mask], minlength=len(CLASSES))
            by_class[CLASSES[target]] = {
                "count": int(mask.sum()), "correct": int(counts[target]),
                "predictions": {name: int(n) for name, n in zip(CLASSES, counts) if n},
            }
        result[str(level)] = by_class
    return result


def gated_metrics(scores, pool, thresholds):
    _, labels, snr = pool
    confidence, winner = scores.softmax(1).max(1)
    cutoffs = torch.tensor([thresholds.get(label.lower(), np.inf) for label in CLASSES])
    accept = confidence >= cutoffs[winner]
    eligible = torch.isin(labels, KNOWN)
    result = {}
    for name, scope in (("at_or_above_0", snr >= 0), ("0", snr == 0)):
        known = scope & eligible
        outside = scope & ~eligible
        result[name] = {"known_frames": int(known.sum()), "accepted_known": int((accept & known).sum()),
                        "accepted_correct": int((accept & known & (winner == labels)).sum()),
                        "outside_frames": int(outside.sum()), "false_accepts": int((accept & outside).sum())}
    return result


def atomic_save(path, value):
    temporary = path.with_suffix(".part")
    torch.save(value, temporary)
    temporary.replace(path)


def export(model, output, thresholds):
    model = model.cpu().eval()
    network = output / "short128.pt"
    with torch.inference_mode():
        torch.jit.save(torch.jit.trace(model, torch.zeros(2, 2, 128)), str(network))
    estimator = TorchIQScores(network.read_bytes(), [label.lower() for label in CLASSES])
    checkpoint = {"profile": PROFILE, "sklearn_version": version("scikit-learn"),
                  "models": {128: dict(model=estimator, input="iq", thresholds=thresholds)},
                  "qualified_labels": ()}
    joblib.dump(checkpoint, output / "model.joblib", compress=3)


def train(model, samples, labels, levels, validation, args, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.002)
    mixed_precision = args.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)
    output = args.output
    best_path = output / "best_state.pt"
    last_path = output / "resume.pt"
    best_score, first_epoch = -1., 0
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        first_epoch, best_score = state["epoch"], state["best_score"]
    elif args.init_state:
        model.load_state_dict(torch.load(args.init_state, map_location="cpu", weights_only=True))

    steps = (len(labels) + args.batch - 1) // args.batch
    class_weights = torch.ones(len(CLASSES), device=device)
    for name in args.emphasize:
        class_weights[CLASSES.index(name)] = args.class_weight
    for epoch in range(first_epoch, args.epochs):
        model.train()
        if args.final_lr is not None:
            fraction = epoch / max(args.epochs - 1, 1)
            rate = args.final_lr + (args.lr - args.final_lr) * .5 * (1 + cos(pi * fraction))
            for group in optimizer.param_groups:
                group["lr"] = rate
        begin = perf_counter()
        running_loss = torch.zeros((), device=device)
        order = np.random.default_rng([args.seed, epoch]).permutation(len(labels))
        for step, start in enumerate(range(0, len(labels), args.batch), 1):
            ids = order[start:start + args.batch]
            values = torch.from_numpy(samples[ids]).to(device)
            target = torch.from_numpy(labels[ids]).to(device, dtype=torch.int64)
            snr = torch.from_numpy(levels[ids]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=mixed_precision):
                scores = model(values)
                losses = F.cross_entropy(scores, target, label_smoothing=.02, reduction="none")
                emphasis = (snr >= -6) & (snr <= 4)
                weights = torch.where(emphasis, args.low_snr_weight, 1.) * class_weights[target]
                if args.subzero_weight > 1:
                    weights = weights * torch.where(snr < 0, args.subzero_weight, 1.)
                loss = (losses * weights).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.detach()
            if step == 1 or step % 100 == 0 or step == steps:
                loss_mean = running_loss.item() / step
                if not np.isfinite(loss_mean):
                    raise FloatingPointError(f"Nonfinite loss at epoch {epoch + 1}, batch {step}")
                print(f"epoch {epoch + 1}/{args.epochs} batch {step}/{steps} "
                      f"loss={loss_mean:.4f} elapsed_s={perf_counter() - begin:.1f}",
                      flush=True)
        _, report = evaluate(model, validation, device, args.batch)
        positive = ((1 - args.exact_snr_weight) * report["at_or_above_0"]["accuracy"]
                    + args.exact_snr_weight * report["0"]["accuracy"])
        lower = (report["-6"]["accuracy"] + report["-4"]["accuracy"]) / 2
        score = (1 - args.subzero_selection) * positive + args.subzero_selection * lower
        if score > best_score:
            best_score = score
            atomic_save(best_path, model.state_dict())
        event = dict(epoch=epoch + 1, train_loss=running_loss.item() / steps, validation=report,
                     elapsed_s=perf_counter() - begin, best_score=best_score)
        with (output / "history.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(event) + "\n")
        atomic_save(last_path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                    scaler=scaler.state_dict(), epoch=epoch + 1, best_score=best_score))
        print(json.dumps(event), flush=True)
    return best_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pool-directory", type=Path, help="Reuse an audited IQ cache in a separate output directory")
    parser.add_argument("--state", type=Path, help="Evaluate an existing state with the frozen holdout")
    parser.add_argument("--init-state", type=Path, help="Initial weights trained on recorded IQ only")
    parser.add_argument("--count", type=int, default=500_000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--final-lr", type=float, help="Final rate for cosine decay across the training epochs")
    parser.add_argument("--low-snr-weight", type=float, default=2.)
    parser.add_argument("--emphasize", nargs="*", choices=CLASSES, default=(),
                        help="Recorded modulation classes to emphasize in the training loss")
    parser.add_argument("--class-weight", type=float, default=1.35)
    parser.add_argument("--subzero-weight", type=float, default=1., help="Loss weight for below-zero SNR frames")
    parser.add_argument("--subzero-selection", type=float, default=0.,
                        help="Share of checkpoint selection reserved for the -6 and -4 dB validation bins")
    parser.add_argument("--training-snr-range", type=int, nargs=2, default=(-8, 18), metavar=("MIN", "MAX"))
    parser.add_argument("--exact-snr-weight", type=float, default=.2,
                        help="Weight of the exact 0 dB bin for validation checkpoint selection")
    parser.add_argument("--seed", type=int, default=31097)
    parser.add_argument("--export", action="store_true", help="Package the unqualified estimate for replay")
    parser.add_argument("--mixed-precision", action="store_true", help="Enable optional CUDA mixed precision")
    parser.add_argument("--architecture", choices=("short", "correlation"), default="short")
    args = parser.parse_args()
    low, high = args.training_snr_range
    if low not in LEVELS or high not in LEVELS or low > high:
        parser.error("Select training SNR endpoints on the publisher's even dB bins from -8 to 18")
    snr_levels = tuple(range(low, high + 1, 2))
    if (args.batch < 2 or args.count % args.batch == 1 or args.epochs < 1
            or args.count < len(CLASSES) * len(snr_levels)):
        parser.error("Use a positive epoch count and at least two frames per batch")
    if (not 0 <= args.exact_snr_weight <= 1 or not 0 <= args.subzero_selection <= 1
            or min(args.low_snr_weight, args.subzero_weight, args.class_weight) < 1):
        parser.error("Use selection weights between zero and one and loss weights of at least one")
    if args.lr <= 0 or (args.final_lr is not None and not 0 < args.final_lr <= args.lr):
        parser.error("Learning rates must be positive and the final rate must not exceed the initial rate")
    args.output.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = args.mixed_precision and not args.state
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device} ({torch.__version__})", flush=True)
    validation, test = read_pool(args.validation), read_pool(args.test)
    if args.architecture == "correlation":
        from benchmarks.ota_spectral_model import CorrelationModulationNet

        model = CorrelationModulationNet().to(device)
    else:
        model = ShortModulationNet().to(device)
    if args.state:
        state = args.state
    else:
        pool_directory = args.pool_directory or args.output
        pool_directory.mkdir(parents=True, exist_ok=True)
        iq_file, row_file = materialize(args.dataset, pool_directory, args.count, args.seed, snr_levels)
        print(f"Prepared {args.count:,} distinct recorded train frames", flush=True)
        samples = np.load(iq_file, mmap_mode="r")
        with np.load(row_file) as arrays:
            labels, levels = arrays["labels"], arrays["snr"]
        audit(samples, validation, test)
        print("Exact-IQ split overlap check passed", flush=True)
        state = train(model, samples, labels, levels, validation, args, device)
    model.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
    validation_scores, val_report = evaluate(model, validation, device, args.batch)
    test_scores, test_report = evaluate(model, test, device, args.batch)
    thresholds = thresholds_for(validation_scores, validation)
    report = {
        "source": str(args.dataset), "state": str(state), "training_frames": args.count,
        "architecture": args.architecture,
        "loss_weights": dict(emphasized_classes=args.emphasize, class_weight=args.class_weight,
                             below_zero=args.subzero_weight, near_zero=args.low_snr_weight),
        "training_snr_range_db": [low, high], "initialized_from": str(args.init_state) if args.init_state else None,
        "validation": val_report, "test": test_report,
        "test_by_modulation_and_snr": confusion(test_scores, test),
        "thresholds": thresholds, "gated_test": gated_metrics(test_scores, test, thresholds),
        "validation_pool": str(args.validation), "test_pool": str(args.test),
    }
    if args.export:
        export(model, args.output, thresholds)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(test_report), flush=True)


if __name__ == "__main__":
    main()
