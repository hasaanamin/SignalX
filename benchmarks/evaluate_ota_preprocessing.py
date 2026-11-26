"""Compare raw and channel-filtered views of the same recorded OTA frames."""

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import torch

from benchmarks.train_ota_scale import read_pool
from benchmarks.train_ota_short_neural import CLASSES, KNOWN
from signal_processing.classification.ota_channel import filtered_channel


def probabilities(model, parts, device):
    # Match the deployed TorchIQScores input scaling for low-amplitude captures.
    parts = parts.to(device)
    peak = parts.abs().amax((1, 2), keepdim=True)
    return model(parts / torch.where(peak > 0, peak, 1)).softmax(1).cpu()


def paired_scores(model, iq, batch, device):
    raw_scores, filtered_scores, changed = [], [], []
    with torch.inference_mode():
        for block in iq.split(batch):
            raw = probabilities(model, block, device)
            frames = block.numpy()
            channel, usable = filtered_channel(frames[:, 0] + 1j * frames[:, 1])
            candidate = raw.clone()
            if usable.any():
                parts = np.stack((channel[usable].real, channel[usable].imag), axis=1)
                candidate[usable] = probabilities(model, torch.from_numpy(parts), device)
            raw_scores.append(raw)
            filtered_scores.append(candidate)
            changed.extend(usable)
    return torch.cat(raw_scores), torch.cat(filtered_scores), torch.as_tensor(changed)


def acceptance(scores, entry):
    confidence, winner = scores.max(1)
    cutoffs = torch.tensor([entry["thresholds"].get(label.lower(), np.inf) for label in CLASSES])
    margins = entry.get("outside_margin", {})
    gaps = torch.tensor([margins.get(label.lower(), -np.inf) for label in CLASSES])
    outside = ~torch.isin(torch.arange(len(CLASSES)), KNOWN)
    return winner, (confidence >= cutoffs[winner]) & (confidence - scores[:, outside].amax(1) >= gaps[winner])


def summarize(scores, labels, entry):
    known = torch.isin(labels, KNOWN)
    winner, valid = acceptance(scores, entry)
    correct = winner == labels
    return dict(top1=int((known & correct).sum()), correct_accepted=int((known & correct & valid).sum()),
                known=int(known.sum()), false_accepts=int((~known & valid).sum()), outside=int((~known).sum()))


def field_ablation(model, entry, root, device, batch):
    from benchmarks.evaluate_ota_modulation import complete_cttc_cases
    from benchmarks.fit_ota_weak_retry import weak_test_cases

    cases = [*weak_test_cases(root), *complete_cttc_cases(root)]
    report = []
    size = 4096
    for case in cases:
        count = (case["stop"] - case["start"]) // size
        positions = case["start"] + size * np.linspace(0, count - 1, min(count, 16), dtype=int)
        bursts = np.stack([case["iq"][index:index + size] for index in positions])
        channel, changed = filtered_channel(bursts)
        short_channel, _ = filtered_channel(bursts[:, :128])
        sets = dict(raw_128=bursts[:, :128], filtered_128=short_channel,
                    raw_4096=bursts, filtered_4096=channel)
        stats = dict(capture=case["capture"], expected=case["expected"], windows=len(positions),
                     measured_full_band_snr_db=case["measured_full_band_snr_db"], filtered_bursts=int(changed.sum()))
        with torch.inference_mode():
            for name, values in sets.items():
                blocks = values.reshape(-1, 128)
                parts = torch.from_numpy(np.stack((blocks.real, blocks.imag), axis=1))
                scores = torch.cat([probabilities(model, chunk, device) for chunk in parts.split(batch)])
                scores = scores.reshape(len(positions), -1, len(CLASSES)).mean(1)
                labels, valid = acceptance(scores, entry)
                stats[name] = Counter(CLASSES[label].lower() if keep else "declined"
                                      for label, keep in zip(labels.tolist(), valid.tolist()))
        report.append(stats)
        print(stats, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--field-data", type=Path, help="Replay actual consecutive capture samples")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=(-6, -4, -2, 0, 2))
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    if args.pool is None and args.field_data is None:
        parser.error("Supply a publisher pool, a recorded capture directory, or both")
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    entry = joblib.load(args.checkpoint)["models"][128]
    if args.network.read_bytes() != entry["model"].network:
        raise ValueError("The benchmark network must match the checkpoint")
    model = torch.jit.load(str(args.network), map_location=device).eval()
    report = {}
    if args.pool is not None:
        iq, labels, levels = read_pool(args.pool)
        for level in args.levels:
            mask = levels == level
            y = labels[mask]
            if not len(y):
                raise ValueError(f"No {level} dB observations in the publisher split")
            raw, filtered, changed = paired_scores(model, iq[mask], args.batch, device)
            report[str(level)] = dict(filtered_frames=int(changed.sum()), raw=summarize(raw, y, entry),
                                      filtered=summarize(filtered, y, entry),
                                      blended=summarize(.6 * raw + .4 * filtered, y, entry))
            print(level, report[str(level)], flush=True)
    if args.field_data is not None:
        report["field"] = field_ablation(model, entry, args.field_data, device, args.batch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
