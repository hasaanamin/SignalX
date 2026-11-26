"""Score every eligible publisher test frame at one recorded SNR."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import joblib
import numpy as np
import torch

from benchmarks.train_ota_short_neural import CLASSES, KNOWN


def read_bin(path, level):
    with h5py.File(path, "r") as data:
        labels = np.searchsorted(CLASSES, data["test_labels"].asstr()[:])
        rows = np.flatnonzero(data["test_snrs"][:].ravel() == level)
        iq = data["test_data"]
        frames = np.empty((len(rows), 2, 128), dtype=np.float32)
        for start in range(0, len(iq), 32768):
            stop = min(start + 32768, len(iq))
            lo, hi = rows.searchsorted((start, stop))
            if lo != hi:
                block = iq[start:stop][rows[lo:hi] - start]
                frames[lo:hi] = block.reshape(-1, 128, 2).transpose(0, 2, 1)
    if not len(rows):
        raise ValueError(f"The publisher test split has no frames at {level} dB")
    return torch.from_numpy(frames), torch.from_numpy(labels[rows])


def count_correct(labels, outputs):
    return dict(correct=int((labels == outputs).sum()), frames=len(labels),
                accuracy=float((labels == outputs).float().mean()))


def score(path, iq, labels, batch, device):
    model = torch.jit.load(str(path), map_location=device).eval()
    with torch.inference_mode():
        scores = torch.cat([model(block.to(device)).cpu() for block in iq.split(batch)])
    outputs = scores.argmax(1)
    eligible = torch.isin(labels, KNOWN)
    per_class = {CLASSES[i]: count_correct(labels[labels == i], outputs[labels == i]) for i in KNOWN.tolist()}
    catalog = KNOWN[scores[:, KNOWN].argmax(1)]
    checkpoint = joblib.load(path.with_name("model.joblib"))
    entry = checkpoint["models"][128]
    thresholds = entry["thresholds"]
    margins = entry.get("outside_margin", {})
    probability = scores.softmax(1)
    confidence = probability.amax(1)
    cutoffs = torch.tensor([thresholds.get(label.lower(), np.inf) for label in CLASSES])
    minimum_gap = torch.tensor([margins.get(label.lower(), -np.inf) for label in CLASSES])
    outside_classes = ~torch.isin(torch.arange(len(CLASSES)), KNOWN)
    gap = confidence - probability[:, outside_classes].amax(1)
    accepts = (confidence >= cutoffs[outputs]) & (gap >= minimum_gap[outputs])
    report = count_correct(labels[eligible], outputs[eligible].masked_fill(~accepts[eligible], -1))
    report["accepted_known"] = int((eligible & accepts).sum())
    report["false_accepts"] = int((~eligible & accepts).sum())
    return dict(model=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                publisher_top1=count_correct(labels[eligible], outputs[eligible]),
                gated=report,
                catalog_only=count_correct(labels[eligible], catalog[eligible]),
                outside_predicted_in_catalog=int((~eligible & torch.isin(outputs, KNOWN)).sum()),
                outside_frames=int((~eligible).sum()), per_modulation=per_class)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--snr", type=int, default=0)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    iq, labels = read_bin(args.dataset, args.snr)
    result = dict(snr_db=args.snr, publisher_test_frames=len(labels), models=[])
    for path in args.model:
        result["models"].append(score(path, iq, labels, args.batch, device))
        print(path, result["models"][-1]["publisher_top1"], flush=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
