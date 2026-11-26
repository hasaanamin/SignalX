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


def test_ota_checkpoint_accepts_short_and_wide_iq_as_estimates(tmp_path):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    from importlib.metadata import version

    from sklearn.dummy import DummyClassifier

    from signal_processing.classification.ota_features import PROFILE as OTA_PROFILE
    from signal_processing.classification.ota_features import frame_features

    rng = np.random.default_rng(193)
    coordinates = np.arange(2048)
    iq = np.exp(2j * np.pi * .22 * coordinates) * rng.choice((-1., 1.), coordinates.size)
    models = {}
    for size in (128, 1024):
        features = frame_features(iq[:2 * size].reshape(2, size))
        estimator = DummyClassifier(strategy="constant", constant="qpsk").fit(
            features, ["qpsk", "gmsk"])
        models[size] = dict(model=estimator, thresholds={"qpsk": .9})
    checkpoint = tmp_path / "ota.joblib"
    joblib.dump(dict(profile=OTA_PROFILE, sklearn_version=version("scikit-learn"),
                     models=models, qualified_labels=()), checkpoint)
    classifier = WaveformClassifier(checkpoint)
    for count, rate in ((128, 2_000_000), (2048, 2_400_000)):
        result = classifier.classify_iq(iq[:count], rate, start_sample=37)
        assert result.status == "unqualified_model"
        assert result.modulation == "qpsk" and result.demodulation_route is None
        assert result.end_sample == 37 + count
    assert classifier.classify_iq(iq[:127], 2_000_000).status == "insufficient_data"
    assert classifier.classify_iq(np.ones(128, dtype=complex), 2_000_000).status == "invalid_window"


@pytest.mark.parametrize(("specialized", "preferred"), [(False, False), (True, False), (False, True)])
def test_ota_checkpoint_uses_contiguous_iq_for_coherent_estimates(tmp_path, specialized, preferred):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    from importlib.metadata import version

    from sklearn.dummy import DummyClassifier

    from signal_processing.classification.ota_features import (
        COHERENT_SAMPLES,
        coherent_features,
        frame_features,
        qpsk_features,
    )
    from signal_processing.classification.ota_features import PROFILE as OTA_PROFILE

    iq = np.random.default_rng(193).normal(size=COHERENT_SAMPLES).astype(np.complex64)
    fast_label = "gmsk" if preferred else "gaussian"
    fast_model = DummyClassifier(strategy="constant", constant=fast_label).fit(
        frame_features(iq[:2048].reshape(2, 1024)), [fast_label, "qpsk"])
    features = coherent_features(np.stack((iq, iq)))
    long_model = DummyClassifier(strategy="constant", constant="gaussian" if specialized else "qpsk").fit(
        features, ["gaussian", "qpsk"])
    checkpoint = tmp_path / "ota_long.joblib"
    artifact = dict(profile=OTA_PROFILE, sklearn_version=version("scikit-learn"),
                    models={1024: dict(model=fast_model, thresholds={"gmsk": .9} if preferred else {})},
                    coherent=dict(model=long_model, thresholds={"qpsk": .9}),
                    qualified_labels=())
    if specialized:
        verifier = DummyClassifier(strategy="constant", constant="qpsk").fit(
            qpsk_features(features), ["other", "qpsk"])
        artifact["coherent_qpsk"] = dict(model=verifier, thresholds={"qpsk": .9})
    if preferred:
        artifact["preferred_coherent_labels"] = ("qpsk",)
    joblib.dump(artifact, checkpoint)
    classifier = WaveformClassifier(checkpoint)
    rate = 2_000_000
    assert classifier.capture_samples(rate, "standalone") == COHERENT_SAMPLES
    short = classifier.classify_iq(iq[:-1], rate, profile="standalone")
    assert short.status == ("unqualified_model" if preferred else "unknown")
    assert short.modulation == ("gmsk" if preferred else None)
    long = classifier.classify_iq(iq, rate, profile="standalone", start_sample=31)
    assert long.status == "unqualified_model"
    assert long.modulation == "qpsk" and long.demodulation_route is None
    assert long.end_sample == 31 + COHERENT_SAMPLES


def test_ota_checkpoint_uses_the_recording_estimator_with_enough_iq(tmp_path):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    from importlib.metadata import version

    from sklearn.dummy import DummyClassifier

    from signal_processing.classification.ota_features import (
        COHERENT_SAMPLES,
        PROFILE,
        frame_features,
    )

    iq = np.random.default_rng(44).normal(size=COHERENT_SAMPLES).astype(np.complex64)
    features = frame_features(iq[:256].reshape(2, 128))
    models = {}
    for label in ("gmsk", "qpsk"):
        estimator = DummyClassifier(strategy="constant", constant=label).fit(features, ["gmsk", "qpsk"])
        models[label] = {128: dict(model=estimator, thresholds={label: .9})}
    checkpoint = tmp_path / "ota_recording.joblib"
    joblib.dump(dict(profile=PROFILE, sklearn_version=version("scikit-learn"), qualified_labels=(),
                     models=models["gmsk"], recording_models=models["qpsk"]), checkpoint)
    classifier = WaveformClassifier(checkpoint)
    assert classifier.capture_samples(SAMPLE_RATE, "standalone") == COHERENT_SAMPLES
    assert classifier.classify_iq(iq[:-1], SAMPLE_RATE).modulation == "gmsk"
    assert classifier.classify_iq(iq, SAMPLE_RATE).modulation == "qpsk"


def test_ota_margin_rejects_a_supported_label_close_to_an_unsupported_one(tmp_path):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    from importlib.metadata import version

    from sklearn.dummy import DummyClassifier

    from signal_processing.classification.ota_features import PROFILE, frame_features

    iq = np.random.default_rng(11).normal(size=128).astype(np.complex64)
    features = np.repeat(frame_features(iq[None, :]), 5, axis=0)
    model = DummyClassifier(strategy="prior").fit(features, ["qpsk"] * 3 + ["ofdm"] * 2)
    path = tmp_path / "ota_margin.joblib"
    entry = dict(model=model, thresholds={"qpsk": .55}, outside_margin={"qpsk": .25})
    artifact = dict(profile=PROFILE, sklearn_version=version("scikit-learn"), qualified_labels=(),
                    models={128: entry})
    joblib.dump(artifact, path)
    assert WaveformClassifier(path).classify_iq(iq, SAMPLE_RATE).status == "unknown"
    entry["outside_margin"]["qpsk"] = .15
    joblib.dump(artifact, path)
    assert WaveformClassifier(path).classify_iq(iq, SAMPLE_RATE).modulation == "qpsk"


def test_ota_raw_rate_verifier_only_handles_short_unchannelized_iq(tmp_path):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    from importlib.metadata import version

    from sklearn.dummy import DummyClassifier

    from signal_processing.classification.ota_features import PROFILE, frame_features

    iq = np.random.default_rng(103).normal(size=1024).astype(np.complex64)
    features = frame_features(iq[:256].reshape(2, 128))
    general = DummyClassifier(strategy="constant", constant="gmsk").fit(features, ["gmsk", "qpsk"])
    specific = DummyClassifier(strategy="constant", constant="bpsk").fit(features, ["bpsk", "other"])
    path = tmp_path / "ota_rate.joblib"
    joblib.dump(dict(profile=PROFILE, sklearn_version=version("scikit-learn"), qualified_labels=(),
                     models={128: dict(model=general, thresholds={"gmsk": .9})},
                     raw_rate_verifiers={10_000_000: dict(model=specific, thresholds={"bpsk": .9})}), path)
    receiver = WaveformClassifier(path)
    assert receiver.classify_iq(iq[:128], 10_000_000).modulation == "bpsk"
    assert receiver.classify_iq(iq[:128], SAMPLE_RATE).modulation == "gmsk"
    assert receiver.classify_iq(iq[:128], 10_000_000, channelized=True).modulation == "gmsk"
    assert receiver.classify_iq(iq, 10_000_000).modulation == "gmsk"


def test_ota_weak_qpsk_retry_requires_uncertain_weak_contiguous_iq(tmp_path, monkeypatch):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    from importlib.metadata import version

    from sklearn.dummy import DummyClassifier

    from signal_processing.classification import receiver
    from signal_processing.classification.ota_channel import WEAK_OBSERVATION_RATE, WEAK_OBSERVATION_SAMPLES
    from signal_processing.classification.ota_features import PROFILE, frame_features

    rate = WEAK_OBSERVATION_RATE
    size = WEAK_OBSERVATION_SAMPLES
    iq = np.arange(size, dtype=np.float32).astype(np.complex64)
    main = DummyClassifier(strategy="constant", constant="gmsk").fit(
        frame_features(iq[:256].reshape(2, 128)), ["gmsk", "qpsk"])
    evidence = np.full(175, 1.9, dtype=np.float32)
    retry = DummyClassifier(strategy="constant", constant=True).fit([evidence, evidence], [False, True])
    entry = dict(model=main, thresholds={})
    artifact = dict(profile=PROFILE, sklearn_version=version("scikit-learn"), qualified_labels=(),
                    models={128: entry}, weak_qpsk_retry=dict(model=retry, filtered=True,
                                                             threshold=.7, radial_floor=1.8))
    path = tmp_path / "weak_qpsk.joblib"
    joblib.dump(artifact, path)
    classifier = WaveformClassifier(path)
    calls = []

    def measure(burst, *, filtered, radial_floor):
        calls.append((len(burst), filtered, radial_floor))
        return evidence

    monkeypatch.setattr(receiver, "weak_burst_features", measure)
    assert classifier.capture_samples(rate, "standalone") == size
    assert classifier.classify_iq(iq[:-1], rate, profile="standalone").status == "unknown"
    assert classifier.classify_iq(iq, SAMPLE_RATE, profile="standalone").status == "unknown"
    assert not calls
    result = classifier.classify_iq(iq, rate, profile="standalone", start_sample=19)
    assert (result.modulation, result.end_sample) == ("qpsk", 19 + size)
    assert calls == [(size, True, 1.8)]
    evidence.fill(1.6)
    assert classifier.classify_iq(iq, rate, profile="standalone").status == "unknown"
    entry["thresholds"] = {"gmsk": .9}
    joblib.dump(artifact, path)
    assert WaveformClassifier(path).classify_iq(iq, rate, profile="standalone").modulation == "gmsk"
    assert calls == [(size, True, 1.8), (size, True, 1.8)]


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


def test_bpsk_json_preserves_soft_decision_sign_and_fade_weight():
    from signal_processing.classification.standalone_demod import pack_psk
    from signal_processing.classification.waveform_features import SymbolPreview

    signs = np.tile([1, -1], 256)
    amplitude = np.r_[np.full(256, 1.), np.full(256, .35)]
    symbols = signs * amplitude + .2j
    demodulation = pack_psk(SymbolPreview(symbols, 0., 10_000.), "bpsk")
    assert "soft_bits" not in demodulation.to_dict()
    record = demodulation.to_dict(soft_bits=True)
    hard = np.unpackbits(np.frombuffer(bytes.fromhex(record["packed_bits_hex"]), dtype=np.uint8))
    soft = np.frombuffer(bytes.fromhex(record["soft_bits"]["data"]), dtype=np.int8)
    assert record["soft_bits"]["positive_bit"] == 0
    np.testing.assert_array_equal(soft < 0, hard.astype(bool))
    assert np.median(abs(soft[:256])) > np.median(abs(soft[256:]))


@pytest.mark.parametrize("modulation, side", [("qpsk", 0), ("8psk", 0), ("16qam", 4), ("64qam", 8)])
def test_linear_soft_decisions_preserve_gray_bit_order(modulation, side):
    from signal_processing.classification.standalone_demod import pack_psk, pack_qam
    from signal_processing.classification.waveform_features import SymbolPreview

    if side:
        amplitude = (2 * np.arange(side) - side + 1) / np.sqrt(2 * (side**2 - 1) / 3)
        symbols = (amplitude[:, None] + 1j * amplitude).ravel()
        pack = pack_qam
    else:
        order = 4 if modulation == "qpsk" else 8
        reference = np.pi / 4 if order == 4 else 0.
        symbols = np.exp(1j * (reference + 2 * np.pi * np.arange(order) / order))
        pack = pack_psk
    demodulation = pack(SymbolPreview(symbols, 0., 10_000.), modulation)
    record = demodulation.to_dict(soft_bits=True)
    hard = np.unpackbits(np.frombuffer(bytes.fromhex(record["packed_bits_hex"]), dtype=np.uint8))
    soft = np.frombuffer(bytes.fromhex(record["soft_bits"]["data"]), dtype=np.int8)
    assert len(soft) == record["bit_count"]
    assert np.all(soft != 0)
    np.testing.assert_array_equal(soft < 0, hard[:len(soft)].astype(bool))


def test_carrier_aided_bpsk_acquires_symbol_clock_under_power_ripple():
    from scipy.signal import firwin

    from signal_processing.classification.bpsk_acquisition import recover_weak_bpsk

    rng = np.random.default_rng(623)
    rate, samples_per_symbol = 48_000, 6
    signs = rng.choice([-1., 1.], 6400)
    samples = np.repeat(signs, samples_per_symbol)
    time = np.arange(len(samples)) / rate
    window = np.hanning(samples_per_symbol + 1)
    shaped = np.convolve(samples, window / window.sum(), mode="same")
    carrier = np.exp(2j * np.pi * (630 * time + 29 * time**2))
    background = .8 * (rng.normal(size=len(time)) + 1j * rng.normal(size=len(time)))
    ripple = 1 + .24 * np.sin(2 * np.pi * 1000 * time)
    lowpass = firwin(193, 6500, fs=rate)
    noise = np.convolve(background * ripple, lowpass, mode="same")
    received = np.convolve((carrier * shaped + background) * ripple, lowpass, mode="same")
    assert recover_weak_bpsk(noise, rate) is None
    preview = recover_weak_bpsk(received, rate)
    assert preview is not None
    assert preview.symbol_rate_baud == pytest.approx(rate / samples_per_symbol, abs=1.)
    ticks = preview.first_symbol_sample + np.arange(len(preview.symbols)) * rate / preview.symbol_rate_baud
    expected = signs[(ticks / samples_per_symbol).astype(int)] > 0
    errors = np.mean((preview.symbols.real > 0) != expected)
    assert min(errors, 1 - errors) < .12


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
