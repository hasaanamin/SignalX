"""Train a short-frame neural estimator on the Indoor OTA publisher splits."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import h5py
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from signal_processing.classification.ota_features import PROFILE
from signal_processing.classification.ota_neural import TorchIQScores
from signal_processing.classification.waveform_features import LABELS

CLASSES = ("16APSK", "16QAM", "256QAM", "2FSK", "64QAM", "8PSK", "BPSK", "GMSK",
           "LoRa", "OFDM", "OOK", "QPSK")
KNOWN = torch.tensor([index for index, label in enumerate(CLASSES) if label.lower() in LABELS])


class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels), nn.SiLU(),
            nn.Conv1d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm1d(channels),
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


class ShortModulationNet(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.raw = nn.Sequential(
            nn.Conv1d(8, width, 7, padding=3, bias=False), nn.BatchNorm1d(width), nn.SiLU(),
            ResidualBlock(width), nn.AvgPool1d(2), ResidualBlock(width, 2), ResidualBlock(width),
            nn.AvgPool1d(2), nn.Conv1d(width, 2 * width, 5, padding=2, bias=False),
            nn.BatchNorm1d(2 * width), nn.SiLU(), ResidualBlock(2 * width), ResidualBlock(2 * width, 2),
        )
        self.cyclic = nn.Sequential(
            nn.Conv1d(8, 32, 5, padding=2, bias=False), nn.BatchNorm1d(32), nn.SiLU(),
            ResidualBlock(32), nn.AvgPool1d(2),
            nn.Conv1d(32, 48, 5, padding=2, bias=False), nn.BatchNorm1d(48), nn.SiLU(),
            ResidualBlock(48),
        )
        self.head = nn.Sequential(
            nn.Linear(4 * width + 96 + 24, 160), nn.BatchNorm1d(160),
            nn.SiLU(), nn.Dropout(.15), nn.Linear(160, len(CLASSES)),
        )
        self.register_buffer("taper", torch.hann_window(128, periodic=False))

    def forward(self, x):
        x = x.float() - x.float().mean(2, keepdim=True)
        x = x * torch.rsqrt(x.square().sum(1).mean(1)[:, None, None] + 1e-8)
        z = torch.complex(x[:, 0], x[:, 1])
        amplitude = z.abs()
        phase = z / amplitude.clamp_min(.28)
        power = amplitude.square()
        lag1 = phase * torch.roll(phase.conj(), 1, 1)
        lag2 = phase * torch.roll(phase.conj(), 2, 1)
        samples = torch.stack((x[:, 0], x[:, 1], amplitude, power, lag1.real, lag1.imag,
                               lag2.real, lag2.imag), 1)
        squared = phase.square()
        fourth = squared.square()
        derivative = (z - torch.roll(z, 1, 1)).abs().square()
        lines = torch.stack((z, squared, fourth, fourth.square(), power - power.mean(1, keepdim=True),
                             derivative - derivative.mean(1, keepdim=True),
                             lag1 - lag1.mean(1, keepdim=True), lag2 - lag2.mean(1, keepdim=True)), 1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            spectrum = torch.fft.fft(lines * self.taper).abs()
            spectral = (spectrum / (spectrum.square().mean(2, keepdim=True).sqrt() + 1e-5)).log1p()
            peaks = spectral.topk(3, dim=2).values.flatten(1)
        temporal = self.raw(samples)
        cyclic = self.cyclic(spectral)
        features = torch.cat((temporal.mean(2), temporal.amax(2), cyclic.mean(2), cyclic.amax(2), peaks), 1)
        return self.head(features)


def sample_pool(dataset, split, count, seed):
    rng = np.random.default_rng(seed)
    with h5py.File(dataset, "r") as source:
        iq = source[f"{split}_data"]
        labels = source[f"{split}_labels"].asstr()
        levels = source[f"{split}_snrs"]
        starts = (np.linspace(0, len(iq) - 600_000, 31, dtype=int) if split == "train"
                  else np.arange(0, len(iq) - 8192, 22_000))
        rows, modulations, snrs = [], [], []
        for start in starts:
            region = slice(start, start + 8192)
            label = labels[region]
            snr = levels[region].ravel().astype(np.int16)
            valid = (snr >= -8) & (snr <= 18)
            if not np.isin(label[valid], CLASSES).all():
                raise ValueError("Unrecognized public OTA modulation label")
            rows.append(start + np.flatnonzero(valid))
            modulations.append(np.searchsorted(CLASSES, label[valid]))
            snrs.append(snr[valid])
        rows, y, snr = map(np.concatenate, (rows, modulations, snrs))
        selected = []
        for label in range(len(CLASSES)):
            for level in range(-8, 20, 2):
                indices = np.flatnonzero((y == label) & (snr == level))
                selected.extend(rng.choice(indices, min(count, len(indices)), replace=False))
        selected = np.sort(selected)
        indices = rows[selected]
        parts = np.empty((len(indices), 128, 2), np.float32)
        for start in range(0, len(indices), 512):
            read = indices[start:start + 512]
            parts[start:start + len(read)] = iq[read].reshape(-1, 128, 2)
    return parts.transpose(0, 2, 1).copy(), y[selected], snr[selected]


def evaluate(model, data, device, batch_size):
    model.eval()
    iq, y, snr = data
    # Report and calibrate in the same precision used by the CPU replay artifact.
    with torch.inference_mode():
        output = torch.cat([model(batch.to(device)).float().cpu() for batch in iq.split(batch_size)])
    predicted = output.argmax(1)
    eligible = torch.isin(y, KNOWN)
    reports = {}
    bins = [("at_or_above_0", snr >= 0), *[(str(level), snr == level) for level in range(-8, 20, 2)]]
    for key, mask in bins:
        scope = mask & eligible
        wins = (predicted == y) & scope
        reports[key] = dict(correct=int(wins.sum()), windows=int(scope.sum()),
                            accuracy=float(wins.sum() / scope.sum()))
    return output, reports


def train(model, datasets, device, args):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.002)
    iq, y, snr = datasets[0]
    steps = (len(y) + args.batch - 1) // args.batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.003, epochs=args.epochs,
                                                    steps_per_epoch=steps, pct_start=.12)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_score = -1.
    for epoch in range(args.epochs):
        model.train()
        for indices in torch.randperm(len(y)).split(args.batch):
            if len(indices) == 1:
                indices = indices.repeat(2)
            values, target, levels = iq[indices].to(device), y[indices].to(device), snr[indices].to(device)
            phase = torch.rand((len(values), 1), device=device) * 6.283185
            cosine, sine = torch.cos(phase), torch.sin(phase)
            real, imag = values[:, 0], values[:, 1]
            values = torch.stack((real * cosine - imag * sine, real * sine + imag * cosine), 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                scores = model(values)
                losses = F.cross_entropy(scores, target, label_smoothing=.02, reduction="none")
                loss = (losses * torch.where(levels < 0, .75, 1.)).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        _, report = evaluate(model, datasets[1], device, args.batch)
        score = .8 * report["at_or_above_0"]["accuracy"] + .2 * report["0"]["accuracy"]
        if score > best_score + .001:
            best_score = score
            torch.save(model.state_dict(), args.output / "best_state.pt")
        print(epoch, report["at_or_above_0"], report["0"], flush=True)
    return args.output / "best_state.pt"


def thresholds_for(logits, validation):
    _, y, snr = validation
    scores, labels = logits.softmax(1).max(1)
    thresholds = {}
    for index in KNOWN:
        selected = (labels == index) & (snr >= -6)
        for cutoff in np.arange(.35, 1.001, .025):
            accepted = selected & (scores >= cutoff)
            if accepted.sum() >= 20 and (y[accepted] == index).float().mean() >= .90:
                thresholds[CLASSES[index].lower()] = float(cutoff)
                break
    return thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path, help="Optional compatible field checkpoint to extend")
    parser.add_argument("--state", type=Path, help="Calibrate and export an already-fitted state")
    parser.add_argument("--cap", type=int, default=460)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch", type=int, default=192)
    args = parser.parse_args()
    if args.cap < 1 or args.epochs < 1 or args.batch < 2:
        parser.error("Use positive training counts and a batch size of at least two")
    args.output.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(21629)
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pools, digests = [], []
    for index, (split, cap) in enumerate(zip(("train", "val", "test"), (args.cap, 200, 250))):
        pool = sample_pool(args.dataset, split, cap, 1000 + index)
        content = {hashlib.blake2b(frame.tobytes(), digest_size=12).digest() for frame in pool[0]}
        if any(content & previous for previous in digests):
            raise ValueError("Repeated IQ between publisher splits")
        digests.append(content)
        pools.append(tuple(torch.from_numpy(array) for array in pool))
    model = ShortModulationNet().to(device)
    state = args.state or train(model, pools, device, args)
    model.load_state_dict(torch.load(state, weights_only=True, map_location=device))
    validation_scores, validation = evaluate(model, pools[1], device, args.batch)
    test_scores, test = evaluate(model, pools[2], device, args.batch)
    thresholds = thresholds_for(validation_scores, pools[1])
    probabilities, chosen = test_scores.softmax(1).max(1)
    mask = torch.tensor([thresholds.get(label.lower(), np.inf) for label in CLASSES])[chosen]
    accepted = probabilities >= mask
    valid = torch.isin(pools[2][1], KNOWN)
    correct = chosen == pools[2][1]
    for label, cohort in (("at_or_above_0", pools[2][2] >= 0), ("0", pools[2][2] == 0)):
        test[label]["accepted_correct"] = int((accepted & valid & correct & cohort).sum())
        test[label]["false_accepts"] = int((accepted & ~valid & cohort).sum())
    model.cpu().eval()
    stream = BytesIO()
    with torch.inference_mode():
        torch.jit.save(torch.jit.trace(model, torch.zeros(2, 2, 128)), stream)
    network = stream.getvalue()
    (args.output / "short128.pt").write_bytes(network)
    if args.base:
        artifact = joblib.load(args.base)
        if artifact["profile"] != PROFILE:
            raise ValueError("The base checkpoint uses a different feature profile")
        artifact["models"][128] = dict(model=TorchIQScores(network, [label.lower() for label in CLASSES]),
                                       input="iq", thresholds=thresholds)
        artifact["qualified_labels"] = ()
        joblib.dump(artifact, args.output / "model.joblib", compress=3)
    report = dict(torch=torch.__version__, validation=validation, test=test, thresholds=thresholds,
                   sha256=hashlib.sha256(network).hexdigest())
    (args.output / "short_neural_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(test["at_or_above_0"], test["0"], flush=True)


if __name__ == "__main__":
    main()
