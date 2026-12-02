"""Receiver-dispatch contracts for positioned AMC and LTE observations."""

import numpy as np
import pytest

from signal_processing.classification.receiver import WaveformClassifier
from signal_processing.classification.waveform_features import (
    LABELS,
    PROFILE,
    SAMPLE_RATE,
    WINDOW,
    bpsk_symbol_preview,
    extract,
    frequency_preview,
    symbol_preview,
)
from signal_processing.core import SignalEvent, StreamInfo


def test_packed_numeric_scores_match_sklearn_at_tree_cutoffs():
    sklearn = pytest.importorskip("sklearn.ensemble")
    from threadpoolctl import threadpool_limits

    from signal_processing.classification._tree_scores import NumericHistogramScores

    rng = np.random.default_rng(840)
    data = rng.random((200, 3))
    labels = np.where(data[:, 0] < .3, "a", np.where(data[:, 2] < .6, "b", "c"))
    with threadpool_limits(limits=1):
        model = sklearn.HistGradientBoostingClassifier(max_iter=12, min_samples_leaf=5).fit(data, labels)
        packed = NumericHistogramScores.from_estimator(model)
        thresholds = model._predictors[0][0].nodes
        outside = rng.random((25, 3))
        for row, node in zip(outside, thresholds[~thresholds["is_leaf"].astype(bool)]):
            row[node["feature_idx"]] = node["num_threshold"]
        np.testing.assert_allclose(np.stack([packed.predict(row) for row in outside]),
                                   model.predict_proba(outside), atol=1e-14, rtol=1e-12)


@pytest.mark.parametrize("approved", [(), ("qpsk",)])
def test_checkpoint_dispatch_is_limited_to_qualified_labels(tmp_path, approved):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    from importlib.metadata import version

    from sklearn.dummy import DummyClassifier

    iq = np.exp(2j * np.pi * .04 * np.arange(WINDOW, dtype=float)).astype(np.complex64)
    values = extract(iq, timing=False)
    model = DummyClassifier(strategy="constant", constant="qpsk")
    model.fit(np.stack((values, values)), ["qpsk", "gmsk"])
    artifact = dict(profile=PROFILE, labels=LABELS, sklearn_version=version("scikit-learn"),
                    feature_width=len(values), timing=False, model=model, qualified=False,
                    thresholds={"qpsk": .99}, qualified_labels=approved,
                    route_qualification="test-fixture" if approved else None)
    checkpoint = tmp_path / "model.joblib"
    joblib.dump(artifact, checkpoint)
    stream = StreamInfo("rx", "test", SAMPLE_RATE)
    data = np.r_[np.zeros(16, dtype=np.complex64), iq]
    event = SignalEvent("burst", stream, data, 200, 200 + len(data), 216, 200 + len(data), 216)
    result = WaveformClassifier(checkpoint).classify_event(event)
    assert result.status == ("classified" if approved else "unqualified_model")
    assert result.modulation == "qpsk"
    assert result.demodulation_route == ("qpsk" if approved else None)
    assert (result.start_sample, result.end_sample) == (216, 216 + WINDOW)
    rate = 1_920_000
    wide = np.exp(2j * np.pi * 40_000 / rate * np.arange(rate // 10)).astype(np.complex64)
    result = WaveformClassifier(checkpoint).classify_iq(wide, rate)
    assert result.modulation == "qpsk"
    assert result.demodulation_route == ("qpsk" if approved else None)
    assert result.lte_mib is None
    short = WaveformClassifier(checkpoint).classify_iq(wide[:20_000], rate)
    assert short.modulation == result.modulation
    assert short.demodulation_route == result.demodulation_route
    artifact["minimum_inband_snr"] = {"qpsk": float(values[0]) + 1}
    joblib.dump(artifact, checkpoint)
    rejected = WaveformClassifier(checkpoint).classify_event(event)
    assert rejected.status == "unknown" and rejected.demodulation_route is None


def test_matched_symbol_features_preserve_existing_feature_columns():
    rng = np.random.default_rng(840)
    iq = rng.normal(size=WINDOW) + 1j * rng.normal(size=WINDOW)
    original = extract(iq, constellation=True)
    extended = extract(iq, constellation=True, matched_symbols=True)
    np.testing.assert_array_equal(extended[:len(original)], original)
    assert len(extended) == len(original) + 36
    assert np.isfinite(extended).all()


@pytest.mark.parametrize("sample_rate", [SAMPLE_RATE, 2_000_000])
def test_bpsk_symbol_preview_recovers_a_rotating_constellation(sample_rate):
    rng = np.random.default_rng(77)
    symbol_rate = 100_000
    samples_per_symbol = sample_rate // symbol_rate
    size = WINDOW * sample_rate // SAMPLE_RATE
    signs = rng.choice([-1., 1.], size // samples_per_symbol + 1)
    baseband = np.repeat(signs, samples_per_symbol)[:size]
    pulse_filter = np.hanning(samples_per_symbol + 1)
    shaped = np.convolve(baseband, pulse_filter / pulse_filter.sum(), mode="same")
    carrier = -12_345.6
    noise = .025 * (rng.normal(size=size) + 1j * rng.normal(size=size))
    iq = shaped * np.exp(1j * (.77 + 2 * np.pi * carrier * np.arange(size) / sample_rate)) + noise

    assert abs(np.mean(iq**2)) / np.mean(np.abs(iq)**2) < .05
    preview = bpsk_symbol_preview(iq, sample_rate)
    assert preview is not None
    assert preview.carrier_offset_hz == pytest.approx(carrier, abs=20)
    assert preview.symbol_rate_baud == pytest.approx(symbol_rate, abs=30)
    recovered = preview.symbols
    assert len(recovered) > 700
    assert np.std(recovered.imag) < .08
    assert np.mean(recovered.real[recovered.real > 0]) == pytest.approx(1, abs=.12)
    assert np.mean(recovered.real[recovered.real < 0]) == pytest.approx(-1, abs=.12)
    assert bpsk_symbol_preview(noise, sample_rate) is None


@pytest.mark.parametrize("modulation", ["qpsk", "8psk", "16qam"])
def test_symbol_preview_recovers_other_constellation_geometries(modulation):
    if modulation == "16qam":
        levels = np.array([-3, -1, 1, 3])
        ideal = (levels[:, None] + 1j * levels[None, :]).ravel() / np.sqrt(10)
    else:
        order, phase = (4, np.pi / 4) if modulation == "qpsk" else (8, 0.)
        ideal = np.exp(1j * (phase + 2 * np.pi * np.arange(order) / order))
    rng = np.random.default_rng(74)
    symbols = rng.choice(ideal, WINDOW // 10 + 1)
    pulse_filter = np.hanning(11)
    shaped = np.convolve(np.repeat(symbols, 10)[:WINDOW], pulse_filter / pulse_filter.sum(), mode="same")
    carrier = 14_980.25
    noise = .015 * (rng.normal(size=WINDOW) + 1j * rng.normal(size=WINDOW))
    iq = shaped * np.exp(1j * (1.256 + 2 * np.pi * carrier * np.arange(WINDOW) / SAMPLE_RATE)) + noise

    preview = symbol_preview(iq, SAMPLE_RATE, modulation)
    assert preview is not None
    assert preview.carrier_offset_hz == pytest.approx(carrier, abs=30)
    assert preview.symbol_rate_baud == pytest.approx(100_000, abs=40)
    distances = np.abs(preview.symbols[:, None] - ideal)
    assert np.unique(distances.argmin(axis=1)).size == len(ideal)
    assert np.sqrt(np.mean(distances.min(axis=1)**2)) < .22


def test_frequency_preview_resolves_binary_fsk_levels_and_smooth_transitions():
    from scipy.ndimage import gaussian_filter1d

    levels = np.resize(np.repeat([-25_000., 25_000.], 20), WINDOW)
    gaussian = gaussian_filter1d(levels, sigma=2)
    traces = []
    for frequency in (levels, gaussian):
        iq = np.exp(2j * np.pi * np.cumsum(frequency + 7_500) / SAMPLE_RATE)
        measured = frequency_preview(iq, SAMPLE_RATE)
        assert measured is not None
        low, high = np.quantile(measured, [.1, .9])
        assert high - low == pytest.approx(50_000, abs=5_000)
        traces.append(measured)
    assert np.quantile(np.abs(np.diff(traces[1])), .95) < np.quantile(np.abs(np.diff(traces[0])), .95)


def test_qualification_requires_correct_routes_in_every_positive_snr_cohort():
    pytest.importorskip("joblib")
    pytest.importorskip("threadpoolctl")
    from benchmarks.qualify_waveform_routes import positive_report
    from benchmarks.train_waveform_classifier import POSITIVE_SNRS

    rows = [{"label": "qpsk", "snr_db": snr} for snr in POSITIVE_SNRS if snr > 0 for _ in range(10)]
    rows.append({"label": "noise", "snr_db": None})
    predicted = np.array(["qpsk"] * (len(rows) - 1) + ["other"])
    accepted = predicted == "qpsk"
    assert positive_report(rows, predicted, accepted, ("qpsk",))["passed"]
    accepted[:4] = False
    report = positive_report(rows, predicted, accepted, ("qpsk",))
    assert report["correctly_routed"] / report["windows"] > .95
    assert not report["passed"]


def test_lte_classification_gates_pbch_and_preserves_crc_requirement(monkeypatch):
    from signal_processing.lte import _native
    from signal_processing.lte.pbch import PBCHDecoder
    from tests.lte_pbch_fixture import waveform

    rate = 1_920_000
    receiver = WaveformClassifier()
    decode = PBCHDecoder.decode
    diagnostics = _native.diagnostics
    calls = []

    def check_initialization(*args):
        assert receiver._lte_pci is not None
        return diagnostics(*args)

    def check_gate(decoder, grid, frame):
        assert decoder.pci == receiver._lte_pci
        calls.append(decoder.pci)
        return decode(decoder, grid, frame)

    monkeypatch.setattr(PBCHDecoder, "decode", check_gate)
    monkeypatch.setattr(_native, "diagnostics", check_initialization)
    positive = waveform(42, ports=2, frames=8, rate=rate, snr_db=10.)
    rng = np.random.default_rng(622)
    noise = rng.standard_normal(len(positive)) + 1j * rng.standard_normal(len(positive))
    output = receiver.classify_iq(noise, rate)
    assert output.status == "unknown" and output.demodulation_route is None
    assert not calls

    output = receiver.classify_iq(positive, rate, start_sample=50_000)
    assert output.waveform == output.demodulation_route == "lte"
    assert output.modulation is None
    assert output.pci == 42 and output.lte_mib["crc_valid"]
    assert output.lte_mib["input_frame_start"]["numerator"] >= 50_000
    assert calls and set(calls) == {42}

    calls.clear()
    corrupted = waveform(17, ports=2, frames=8, rate=rate, snr_db=10., corrupt_pbch=True)
    output = receiver.classify_iq(corrupted, rate, start_sample=100_000)
    assert output.status == "classified" and output.demodulation_route == "lte"
    assert output.pci == 17 and output.lte_mib is None
    assert calls and set(calls) == {17}

    assert receiver.classify_iq(positive[:100], rate).status == "insufficient_data"
