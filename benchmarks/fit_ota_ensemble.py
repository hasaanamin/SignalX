"""Calibrate an IQ ensemble using frozen OTA validation and test frames."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

from benchmarks.train_ota_scale import confusion, export, gated_metrics, read_pool
from benchmarks.train_ota_short_neural import CLASSES, KNOWN, evaluate, thresholds_for


class ReferenceViews(nn.Module):
    """Average scores across fixed coordinate references for one acquired frame."""

    def __init__(self, networks, columns=None):
        super().__init__()
        requested = set(range(2 * len(networks))) if columns is None else set(columns)
        self.views = [(2 * i in requested, 2 * i + 1 in requested) for i in range(len(networks))]
        self.networks = nn.ModuleList(model for model, views in zip(networks, self.views) if any(views))
        self.views = [views for views in self.views if any(views)]
        d = 2.**-.5
        self.register_buffer("rotations", torch.tensor([[[1., 0.], [0., 1.]], [[0., -1.], [1., 0.]],
                                                       [[d, -d], [d, d]], [[1., 0.], [0., -1.]]]))

    def forward(self, iq):
        columns = []
        views = torch.einsum("vij,bjt->vbit", self.rotations, iq).flatten(0, 1)
        for model, (native, pooled) in zip(self.networks, self.views):
            if pooled:
                outputs = model(views).reshape(4, -1, len(CLASSES)).log_softmax(2)
                if native:
                    columns.append(outputs[0])
                columns.append(outputs.mean(0))
            else:
                columns.append(model(iq).log_softmax(1))
        return torch.cat(columns, dim=1)


class WeightedScores(nn.Module):
    def __init__(self, references, coefficients, intercepts):
        super().__init__()
        self.references = references
        self.register_buffer("coefficients", torch.as_tensor(coefficients, dtype=torch.float32))
        self.register_buffer("intercepts", torch.as_tensor(intercepts, dtype=torch.float32))

    def forward(self, iq):
        return self.references(iq) @ self.coefficients.T + self.intercepts


def quality(scores, labels, snr, below_weight=0.):
    predictions = scores.argmax(1)
    eligible = torch.isin(labels, KNOWN)
    wins = predictions == labels
    at_zero = eligible & (snr == 0)
    above = eligible & (snr >= 0)
    lower = eligible & (snr >= -6) & (snr < 0)
    positive = .85 * wins[at_zero].float().mean() + .15 * wins[above].float().mean()
    return float((1 - below_weight) * positive + below_weight * wins[lower].float().mean())


def fit(scores, labels, snr, below_weight=0.):
    train, calibrate = train_test_split(np.arange(len(scores)), test_size=.35, random_state=219,
                                       stratify=labels.numpy() * 20 + (snr.numpy() + 20) // 2)
    dim = len(CLASSES)
    blocks = scores.shape[1] // dim
    best = max((quality(scores[calibrate, i * dim:(i + 1) * dim], labels[calibrate], snr[calibrate],
                        below_weight), i)
               for i in range(blocks))
    weights = torch.zeros((dim, scores.shape[1]))
    weights[:, best[1] * dim:(best[1] + 1) * dim] = torch.eye(dim)
    method = dict(method="one model and reference", column=best[1])
    score = best[0]
    check = scores[calibrate].reshape(-1, blocks, dim)
    pairs = [(w, 1. - w) for w in (.15, .3, .4, .5, .6, .7, .85)]
    triples = [(a / 5, b / 5, (5 - a - b) / 5) for a in range(1, 4) for b in range(1, 5 - a)]
    for mixtures in (pairs, triples):
        for selected in combinations(range(blocks), len(mixtures[0])):
            for mixture in mixtures:
                blend = (check[:, selected] * torch.tensor(mixture)[None, :, None]).sum(1)
                result = quality(blend, labels[calibrate], snr[calibrate], below_weight)
                if result > score:
                    score = result
                    weights.zero_()
                    for column, weight in zip(selected, mixture):
                        weights[:, column * dim:(column + 1) * dim] = weight * torch.eye(dim)
                    method = dict(method="weighted log probabilities", columns=list(selected), weights=list(mixture))
    scaler = StandardScaler().fit(scores[train])
    normalized = scaler.transform(scores[train])
    normalized_check = scaler.transform(scores[calibrate])
    choice = None
    weighted_levels = np.asarray(torch.where(snr == 0, 3., torch.where(snr < 0, 1.3, .65)))
    for c in (.015, .06, .25):
        for emphasize in (False, True):
            model = LogisticRegression(C=c, max_iter=800)
            model.fit(normalized, labels[train], sample_weight=weighted_levels[train] if emphasize else None)
            values = torch.from_numpy(model.decision_function(normalized_check))
            result = quality(values, labels[calibrate], snr[calibrate], below_weight)
            if result > score:
                score, choice = result, (c, emphasize)
    if choice is not None:
        strength, emphasize = choice
        scaler = StandardScaler().fit(scores)
        estimator = LogisticRegression(C=strength, max_iter=800)
        estimator.fit(scaler.transform(scores), labels, sample_weight=weighted_levels if emphasize else None)
        coef = estimator.coef_ / scaler.scale_
        return coef, estimator.intercept_ - coef @ scaler.mean_, dict(
            method="regularized logistic", regularization=strength, emphasize_low_snr=emphasize,
            validation_selection=score)
    return weights, torch.zeros(dim), dict(**method, validation_selection=score)


def catalog_scores(scores, test):
    _, labels, snr = test
    mask = torch.isin(labels, KNOWN) & (snr == 0)
    correct = (KNOWN[scores[:, KNOWN].argmax(1)] == labels) & mask
    return dict(correct=int(correct.sum()), windows=int(mask.sum()), accuracy=float(correct.sum() / mask.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, nargs="+")
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", default=192, type=int)
    parser.add_argument("--below-zero-weight", type=float, default=0.)
    args = parser.parse_args()
    if not 0 <= args.below_zero_weight <= 1:
        parser.error("Use a below-zero weight between zero and one")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [torch.jit.load(str(path), map_location="cpu").eval() for path in args.model]
    references = ReferenceViews(models).to(device).eval()
    val, test = read_pool(args.validation), read_pool(args.test)
    with threadpool_limits(2), torch.inference_mode():
        print("Scoring actual validation IQ across coordinate references", flush=True)
        scores = torch.cat([references(batch.to(device)).cpu() for batch in val[0].split(args.batch)])
        by_model = [dict(model=str(path), native=quality(scores[:, 2 * i * len(CLASSES):(2 * i + 1) * len(CLASSES)],
                                                       val[1], val[2]),
                         pooled=quality(scores[:, (2 * i + 1) * len(CLASSES):(2 * i + 2) * len(CLASSES)], val[1], val[2]))
                    for i, path in enumerate(args.model)]
        coef, intercept, selected = fit(scores, val[1], val[2], args.below_zero_weight)
        coef = torch.as_tensor(coef)
        active = coef.reshape(len(CLASSES), -1, len(CLASSES)).abs().sum((0, 2)).nonzero().flatten().tolist()
        coefficients = torch.cat([coef[:, i * len(CLASSES):(i + 1) * len(CLASSES)] for i in active], dim=1)
        model = WeightedScores(ReferenceViews(models, active), coefficients, intercept).to(device).eval()
        val_scores, valid = evaluate(model, val, device, args.batch)
        test_scores, held = evaluate(model, test, device, args.batch)
        thresholds = thresholds_for(val_scores, val)
    report = dict(selected=selected, model_validation=by_model, validation=valid, test=held,
                  catalog_only_0db=catalog_scores(test_scores, test),
                  test_by_modulation_and_snr=confusion(test_scores, test),
                  gated_test=gated_metrics(test_scores, test, thresholds))
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Held-out", held["0"], held["at_or_above_0"], "selected", selected, flush=True)
    export(model, args.output, thresholds)


if __name__ == "__main__":
    main()
