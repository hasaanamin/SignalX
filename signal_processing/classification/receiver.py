"""On-demand classification of a positioned capture for receiver dispatch."""

import hashlib
import io
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from math import gcd
from pathlib import Path

import numpy as np

from signal_processing.core import IQBlock, SignalEvent, StreamInfo

from ._tree_scores import NumericHistogramScores
from .fsk_features import FSK_SAMPLES, FSK_SHORT_SAMPLES, two_tone_features
from .modulation import WindowQualityError
from .ota_channel import (
    WEAK_OBSERVATION_RATE,
    WEAK_OBSERVATION_SAMPLES,
    minimum_clock_radial_fourth,
    weak_burst_features,
)
from .ota_features import (
    COHERENT_SAMPLES,
    FRAME_SIZES,
    MAX_FRAMES,
    coherent_features,
    frame_features,
    match_psk_harmonics,
    observation_scores,
    psk_symbol_harmonics,
    qpsk_features,
    qpsk_fourth_harmonic,
    symbol_clock_strength,
)
from .ota_features import PROFILE as OTA_PROFILE
from .standalone_demod import StandaloneDemodulation, recover_linear
from .waveform_features import (
    LABELS,
    PROFILE,
    SAMPLE_RATE,
    SYMBOL_RECOVERY_SAMPLES,
    WINDOW,
    extract,
)

LTE_RATES = (1_920_000, 2_000_000)
LTE_MIN_MS = 6
LTE_AUTO_MIN_MS = 80
LTE_FAST_MS = 250
LTE_WINDOW_MS = 1000


@dataclass(frozen=True)
class Classification:
    capture_id: str
    start_sample: int
    end_sample: int
    status: str
    waveform: str | None = None
    modulation: str | None = None
    demodulation_route: str | None = None
    confidence: float | None = None
    pci: int | None = None
    reason: str | None = None
    model_sha256: str | None = None
    lte_mib: dict | None = None
    demodulation: StandaloneDemodulation | None = None
    evidence: tuple[tuple[str, str], ...] = ()

    def to_dict(self):
        result = asdict(replace(self, demodulation=None))
        if not self.evidence:
            result.pop("evidence")
        if self.demodulation is not None:
            result["demodulation"] = self.demodulation.to_dict()
        return result


def observation_samples(sample_rate, profile="auto"):
    if profile not in ("auto", "standalone", "lte"):
        raise ValueError("Unknown observation profile")
    if profile in ("standalone", "auto") and sample_rate == SAMPLE_RATE:
        return WINDOW
    if profile in ("lte", "auto") and sample_rate in LTE_RATES:
        return int(sample_rate) * LTE_WINDOW_MS // 1000
    if profile == "standalone" and sample_rate in LTE_RATES:
        return (WINDOW * int(sample_rate) + SAMPLE_RATE - 1) // SAMPLE_RATE
    return None


class WaveformClassifier:
    """One owner for offline or worker-thread use with trusted local artifacts.

    The 1 MS/s profile classifies isolated standalone emitters. The native LTE
    profiles classify from repeated PSS/SSS synchronization evidence and
    only then authorize PBCH decoding for that cell.
    """

    def __init__(self, model_path=None):
        self._artifact = None
        self._model_hash = None
        self._packed_scores = None
        self._ota_models = None
        self._ota_recording_models = None
        self._ota_raw_rate_verifiers = {}
        self._ota_coherent = None
        self._preferred_coherent_labels = ()
        self._ota_qpsk = None
        self._ota_qpsk_channel_harmonic = None
        self._ota_weak_qpsk = None
        self._ota_psk = {}
        self._ota_psk_symbol_gate = None
        self._ota_qam = {}
        self._ota_qam_confirmed = {}
        self._ota_fsk = {}
        self._lte_receivers = {}
        self._lte_pci = None
        if model_path is not None:
            import joblib

            data = Path(model_path).read_bytes()
            artifact = joblib.load(io.BytesIO(data))
            if artifact.get("sklearn_version") != version("scikit-learn"):
                raise ValueError("Classifier requires the scikit-learn version used to train its checkpoint")
            if artifact.get("profile") == OTA_PROFILE:
                self._load_ota(artifact)
                self._model_hash = hashlib.sha256(data).hexdigest()
                return
            if (artifact.get("profile"), artifact.get("labels")) != (PROFILE, LABELS):
                raise ValueError("Classifier checkpoint does not match the waveform feature profile")
            if type(artifact.get("timing")) is not bool or type(artifact.get("qualified")) is not bool:
                raise ValueError("Missing classifier artifact contract")
            approved = artifact.get("qualified_labels", ())
            if (not isinstance(approved, tuple) or not set(approved) <= set(LABELS)
                    or not set(approved) <= artifact["thresholds"].keys()
                    or (approved and not artifact.get("route_qualification"))):
                raise ValueError("Invalid checkpoint route qualification")
            floor = artifact.get("minimum_inband_snr", {})
            if (not isinstance(floor, dict) or not floor.keys() <= artifact["thresholds"].keys()
                    or not all(isinstance(value, (int, float)) and np.isfinite(value) for value in floor.values())):
                raise ValueError("Invalid checkpoint in-band SNR gate")
            self._artifact = artifact
            self._model_hash = hashlib.sha256(data).hexdigest()
            self._packed_scores = NumericHistogramScores.from_estimator(artifact["model"])

    def _load_ota(self, artifact):
        models = artifact.get("models")
        recording_models = artifact.get("recording_models")
        approved = artifact.get("qualified_labels", ())
        if (not isinstance(models, dict) or not models or not models.keys() <= set(FRAME_SIZES)
                or (recording_models is not None and (not isinstance(recording_models, dict)
                    or not recording_models or not recording_models.keys() <= set(FRAME_SIZES)))
                or not isinstance(approved, tuple) or not set(approved) <= set(LABELS)
                or (approved and not artifact.get("route_qualification"))):
            raise ValueError("Invalid OTA checkpoint contract")
        recovery_routes = artifact.get("symbol_recovery_routes", ())
        if (not isinstance(recovery_routes, tuple) or not set(recovery_routes) <= set(approved)
                or not set(recovery_routes) <= {"bpsk", "qpsk", "8psk", "16qam"}):
            raise ValueError("Invalid symbol recovery route qualification")
        coherent = artifact.get("coherent")
        preferred = artifact.get("preferred_coherent_labels", ())
        if (not isinstance(preferred, tuple) or not set(preferred) <= set(LABELS)
                or (preferred and (coherent is None or not set(preferred) <= coherent["thresholds"].keys()))):
            raise ValueError("Invalid preferred coherent labels")
        qpsk = artifact.get("coherent_qpsk")
        qpsk_harmonic = artifact.get("qpsk_channel_minimum_harmonic")
        if (qpsk_harmonic is not None
                and (coherent is None or not isinstance(qpsk_harmonic, (int, float))
                     or not 0 < qpsk_harmonic <= 1)):
            raise ValueError("Invalid QPSK harmonic floor")
        weak_qpsk = artifact.get("weak_qpsk_retry")
        if weak_qpsk is not None and (
            not isinstance(weak_qpsk, dict)
            or weak_qpsk.keys() != {"model", "threshold", "filtered", "radial_floor"}
            or tuple(getattr(weak_qpsk["model"], "classes_", ())) != (False, True)
            or type(weak_qpsk["filtered"]) is not bool
            or not isinstance(weak_qpsk["threshold"], (float, int))
            or not .5 <= weak_qpsk["threshold"] <= 1
            or not isinstance(weak_qpsk["radial_floor"], (float, int))
            or not 1 < weak_qpsk["radial_floor"] < 2
        ):
            raise ValueError("Invalid weak-burst QPSK retry")
        psk = artifact.get("psk_harmonic_gates", {})
        symbol_gate = artifact.get("psk_symbol_gate")
        if (not isinstance(psk, dict) or not psk.keys() <= {"bpsk", "8psk"}
                or ((psk or symbol_gate is not None) and coherent is None)):
            raise ValueError("Invalid PSK harmonic gate")
        psk_limits = list(psk.values())
        if symbol_gate is not None:
            psk_limits.append(symbol_gate)
        if any(not isinstance(limits, dict) or limits.keys() != {"strength", "ratio", "clock"}
               or not all(isinstance(value, (int, float)) and np.isfinite(value) and value > 0
                          for value in limits.values()) for limits in psk_limits):
            raise ValueError("Invalid PSK harmonic gate")
        qam = artifact.get("qam_likelihood", {})
        qam_check_halves = artifact.get("qam_check_halves", False)
        if type(qam_check_halves) is not bool:
            raise ValueError("Invalid QAM consistency check")
        fsk = artifact.get("fsk_verifiers", {})
        if (not isinstance(fsk, dict) or not fsk.keys() <= {"2fsk", "gmsk"}
                or any(not isinstance(entry, dict) or not {"model", "cutoff"} <= entry.keys()
                       or not entry.keys() <= {"model", "cutoff", "samples"}
                       or tuple(entry["model"].classes_) != (0, 1)
                       or not np.isfinite(entry["cutoff"]) or not .5 <= entry["cutoff"] <= 1
                       or ("samples" in entry and (label != "2fsk"
                                                  or entry["samples"] not in (FSK_SHORT_SAMPLES, FSK_SAMPLES)))
                       for label, entry in fsk.items())):
            raise ValueError("Invalid frequency-shift keying verifier")
        if (not isinstance(qam, dict) or not qam.keys() <= {"16qam", "64qam"}
                or any(not isinstance(limits, dict) or not {"margin", "variance", "clock"} <= limits.keys()
                       or not limits.keys() <= {"margin", "variance", "clock", "carrier_min", "carrier_max", "fourth_min"}
                       or not all(np.isfinite(value) and value > 0 for value in limits.values())
                       or limits.get("carrier_min", 0.) > limits.get("carrier_max", 1.)
                       for limits in qam.values())):
            raise ValueError("Invalid QAM likelihood gate")
        confirmed = artifact.get("qam_confirmed_orders", tuple(qam) if qam_check_halves else ())
        if not isinstance(confirmed, tuple) or not set(confirmed) <= qam.keys():
            raise ValueError("Invalid confirmed QAM orders")
        entries = list(models.values())
        if recording_models is not None:
            entries.extend(recording_models.values())
        if coherent is not None:
            entries.append(coherent)
        if qpsk is not None:
            if (coherent is None or set(qpsk["model"].classes_) != {"qpsk", "other"}
                    or qpsk["thresholds"].keys() != {"qpsk"}):
                raise ValueError("Invalid coherent QPSK checkpoint")
            entries.append(qpsk)
        for entry in entries:
            thresholds = entry["thresholds"]
            outside_margin = entry.get("outside_margin", {})
            if (entry.get("input", "features") not in ("features", "iq")
                    or (entry.get("input") == "iq" and not hasattr(entry["model"], "predict_iq_proba"))):
                raise ValueError("Invalid OTA estimator input")
            if (not thresholds.keys() <= set(LABELS)
                    or not thresholds.keys() <= set(entry["model"].classes_)
                    or not all(np.isfinite(value) and 0 <= value <= 1 for value in thresholds.values())):
                raise ValueError("Invalid OTA confidence thresholds")
            if (not isinstance(outside_margin, dict) or not outside_margin.keys() <= thresholds.keys()
                    or not all(isinstance(value, (int, float)) and 0 <= value <= 1
                               for value in outside_margin.values())
                    or (outside_margin and set(entry["model"].classes_) <= set(LABELS))):
                raise ValueError("Invalid OTA margin against unsupported modulations")
        self._ota_models = models
        self._ota_recording_models = recording_models
        raw_rate_verifiers = artifact.get("raw_rate_verifiers", {})
        if (not isinstance(raw_rate_verifiers, dict)
                or any(type(rate) is not int or rate <= 0 or not isinstance(entry, dict)
                       or not {"model", "thresholds"} <= entry.keys()
                       or not isinstance(entry["thresholds"], dict)
                       or not set(entry["model"].classes_) <= {*LABELS, "defer", "other"}
                       or not entry["thresholds"].keys() <= set(entry["model"].classes_) - {"defer"}
                       or not all(isinstance(value, (int, float)) and .5 <= value <= 1
                                  for value in entry["thresholds"].values())
                       for rate, entry in raw_rate_verifiers.items())):
            raise ValueError("Invalid raw sample rate verifier")
        self._ota_raw_rate_verifiers = raw_rate_verifiers
        self._ota_coherent = coherent
        self._preferred_coherent_labels = preferred
        self._ota_qpsk = qpsk
        self._ota_qpsk_channel_harmonic = qpsk_harmonic
        self._ota_weak_qpsk = weak_qpsk
        self._ota_psk = psk
        self._ota_psk_symbol_gate = symbol_gate
        self._ota_qam = {label: limits for label, limits in qam.items() if label not in confirmed}
        self._ota_qam_confirmed = {label: qam[label] for label in confirmed}
        self._ota_fsk = fsk
        self._artifact = artifact

    @property
    def uses_ota_features(self):
        return self._ota_models is not None

    @property
    def uses_standalone_demodulation(self):
        return self.uses_ota_features and bool(self._artifact.get("symbol_recovery_routes"))

    def capture_samples(self, sample_rate, profile="auto"):
        count = observation_samples(sample_rate, profile)
        if (self.uses_ota_features and profile != "lte"
                and isinstance(sample_rate, (int, float, np.integer, np.floating))
                and np.isfinite(sample_rate) and sample_rate > 0
                and (profile == "standalone" or sample_rate not in LTE_RATES)):
            if self._ota_weak_qpsk is not None and sample_rate == WEAK_OBSERVATION_RATE:
                return WEAK_OBSERVATION_SAMPLES
            if self._ota_recording_models or self._ota_coherent or self._ota_qam or self._ota_qam_confirmed:
                return SYMBOL_RECOVERY_SAMPLES if self.uses_standalone_demodulation else COHERENT_SAMPLES
            short = max(self._ota_models) * MAX_FRAMES
            return max(short, self.narrow_fsk_samples)
        return count

    @property
    def minimum_standalone_samples(self):
        return min(self._ota_models) if self.uses_ota_features else WINDOW

    @property
    def narrow_fsk_samples(self):
        fsk = self._ota_fsk.get("2fsk")
        return max(fsk.get("samples", FSK_SAMPLES) if fsk else 0, 1024 if "gmsk" in self._ota_fsk else 0)

    def classify_event(self, event, *, profile="auto"):
        if not isinstance(event, SignalEvent):
            raise TypeError("Expected an immutable SignalEvent capture")
        if not event.complete or event.dropped_samples:
            return Classification(event.event_id, event.event_start_sample, event.event_end_sample,
                                  "invalid_window", reason="Discontinuous or incomplete capture")
        return self.classify_iq(event.signal_iq, event.stream.sample_rate_hz,
                                start_sample=event.detected_start_sample, capture_id=event.event_id,
                                profile=profile)

    def classify_iq(self, iq, sample_rate, *, start_sample=0, capture_id="observation",
                    profile="auto", noise_guard_hz=None, channelized=False, include_evidence=False):
        iq = np.asarray(iq)
        if type(start_sample) is not int or start_sample < 0:
            raise ValueError("start_sample must be a nonnegative integer")
        if noise_guard_hz is not None:
            low, high = noise_guard_hz
            if (profile != "standalone" or sample_rate != SAMPLE_RATE
                    or not 0 < low < high < SAMPLE_RATE / 2 or high - low < SAMPLE_RATE / WINDOW):
                raise ValueError("Noise guard must span a usable FFT interval in a 1 MS/s standalone window")
        count = self.capture_samples(sample_rate, profile)
        if count is None:
            return Classification(capture_id, start_sample, start_sample, "unsupported_profile",
                                  reason="Sample rate is unsupported by this observation profile")
        if iq.ndim != 1 or not np.iscomplexobj(iq):
            return Classification(capture_id, start_sample, start_sample, "invalid_window",
                                  reason="Expected a one-dimensional complex IQ recording")
        row = iq[:count]
        position = (capture_id, start_sample, start_sample + len(row))
        lte = sample_rate in LTE_RATES and profile != "standalone"
        lte_minimum_ms = LTE_MIN_MS if profile == "lte" else LTE_AUTO_MIN_MS
        minimum = (int(sample_rate) * lte_minimum_ms // 1000 if lte else
                   self.minimum_standalone_samples if self.uses_ota_features else count)
        if len(row) < minimum:
            standalone_count = (self.minimum_standalone_samples if self.uses_ota_features else
                                observation_samples(sample_rate, "standalone"))
            if (profile != "auto" or self._artifact is None or not lte
                    or len(row) < standalone_count):
                return Classification(*position, "insufficient_data", reason=f"Requires {minimum} contiguous samples")
            lte = False
        if not np.isfinite(row).all() or not np.any(row):
            return Classification(*position, "invalid_window", reason="Nonfinite or zero-power samples")
        if lte:
            decision = self._classify_lte(row, sample_rate, position)
            if decision.waveform == "lte" or profile == "lte" or self._artifact is None:
                return decision
        if self._artifact is None:
            return Classification(*position, "model_unavailable", reason="Load a standalone AMC checkpoint")
        if self.uses_ota_features:
            return self._classify_ota(row, position, sample_rate=sample_rate, channelized=channelized,
                                      include_evidence=include_evidence)
        if sample_rate != SAMPLE_RATE:
            from scipy.signal import resample_poly

            row = row[:observation_samples(sample_rate, "standalone")]
            position = (*position[:2], start_sample + len(row))
            wide = row.astype(np.complex128)
            wide /= max(np.max(np.abs(wide.real)), np.max(np.abs(wide.imag)))
            spectrum = np.abs(np.fft.fft(wide * np.hanning(len(wide))))**2
            frequencies = np.abs(np.fft.fftfreq(len(wide), d=1 / sample_rate))
            floor = np.median(spectrum[frequencies >= .4 * sample_rate])
            excess = np.maximum(spectrum - 3 * floor, 0)
            if excess[frequencies > 280_000].sum() > .20 * excess.sum():
                return Classification(*position, "unknown", reason="Energy outside the standalone observation band")
            common = gcd(SAMPLE_RATE, int(sample_rate))
            row = resample_poly(wide, SAMPLE_RATE // common, int(sample_rate) // common)[:WINDOW]
        return self._classify_modulation(row, position, noise_guard_hz, include_evidence=include_evidence)

    def _classify_ota(self, iq, position, *, sample_rate, channelized, include_evidence=False):
        fsk = self._fsk_estimate(iq)
        if fsk is not None:
            used, label, confidence = fsk
            result = self._ota_result((*position[:2], position[1] + used), label, confidence, True, iq, sample_rate)
            if include_evidence:
                inputs = "Two-tone spectral and frequency features" if label == "2fsk" else "Spectral, amplitude and phase features"
                result = replace(result, evidence=(("Specialist input", inputs),
                                                   ("Specialist candidate", f"{label.upper()} · {confidence:.1%}"),
                                                   ("Specialist observation", f"{used:,} IQ samples")))
            return result
        verifier = self._ota_raw_rate_verifiers.get(sample_rate) if not channelized and len(iq) < 1024 else None
        if verifier and len(iq) >= 128:
            _, used, scores = observation_scores({128: verifier}, iq)
            label, confidence, accepted = self._ota_decision(verifier, scores)
            if accepted:
                return self._ota_result((*position[:2], position[1] + used), label, confidence,
                                        label != "other", iq, sample_rate)
        models = self._ota_models
        if self._ota_recording_models and len(iq) >= COHERENT_SAMPLES:
            models = self._ota_recording_models
        try:
            size, used, scores = observation_scores(models, iq)
        except ImportError as exc:
            if exc.name != "torch":
                raise
            return Classification(*position, "model_unavailable",
                                  reason="The short-frame neural estimator requires PyTorch")
        entry = models[size]
        label, confidence, accepted = self._ota_decision(entry, scores)
        evidence = [] if include_evidence else None
        if evidence is not None:
            evidence.extend((
                ("Model input", "Normalized I and Q samples" if entry.get("input") == "iq" else
                 "Spectral, amplitude, phase and timing features"),
                ("Frame size", f"{size:,} samples"),
                ("Pooled observation", f"{used:,} IQ samples"),
            ))
            if label is not None:
                evidence.append(("Initial candidate", f"{label.upper()} · {confidence:.1%}"))
                if label in entry["thresholds"]:
                    evidence.append(("Initial score threshold", f"{entry['thresholds'][label]:.1%}"))
        qpsk_floor = self._ota_qpsk_channel_harmonic if channelized else None
        if (self._ota_coherent is not None and len(iq) >= COHERENT_SAMPLES
                and (not accepted or self._preferred_coherent_labels or self._ota_psk or self._ota_psk_symbol_gate
                     or (label == "qpsk" and qpsk_floor is not None))):
            used = COHERENT_SAMPLES
            long_iq = iq[None, :used]
            if np.any(long_iq != long_iq[0, 0]):
                features = coherent_features(long_iq)
                harmonic = self._psk_estimate(long_iq, features)
                if evidence is not None:
                    evidence.append(("Long-window check", f"Coherent spectral and phase structure over {used:,} samples"))
                if harmonic is not None:
                    label, confidence, accepted = harmonic, None, True
                    if evidence is not None:
                        evidence.append(("PSK harmonic check", f"Supported {harmonic.upper()}"))
                else:
                    has_qpsk_line = True
                    if qpsk_floor is not None:
                        fourth = qpsk_fourth_harmonic(features)[0]
                        has_qpsk_line = fourth >= qpsk_floor
                        if evidence is not None:
                            evidence.append(("QPSK fourth-harmonic check", f"{fourth:.3g} · threshold {qpsk_floor:.3g}"))
                    if label == "qpsk" and not has_qpsk_line:
                        accepted = False
                    scores = self._ota_coherent["model"].predict_proba(features)[0]
                    coherent = self._ota_decision(self._ota_coherent, scores)
                    if evidence is not None and coherent[0] is not None:
                        evidence.append(("Coherent model candidate", f"{coherent[0].upper()} · {coherent[1]:.1%}"))
                    if coherent[0] == "qpsk" and not has_qpsk_line:
                        coherent = (*coherent[:2], False)
                    if not accepted or (coherent[2] and coherent[0] in self._preferred_coherent_labels):
                        label, confidence, accepted = coherent
                    if not accepted and self._ota_qpsk is not None and has_qpsk_line:
                        model = self._ota_qpsk["model"]
                        index = np.flatnonzero(model.classes_ == "qpsk")[0]
                        probability = float(model.predict_proba(qpsk_features(features))[0, index])
                        if probability >= self._ota_qpsk["thresholds"]["qpsk"]:
                            label, confidence, accepted = "qpsk", probability, True
        if ((self._ota_qam or self._ota_qam_confirmed) and len(iq) >= COHERENT_SAMPLES
                and (not accepted or label in ("qpsk", "8psk", "16qam", "64qam"))):
            from .qam_likelihood import match_qam_order, qam_evidence

            used = COHERENT_SAMPLES
            order = None
            if self._ota_qam:
                order = match_qam_order(qam_evidence(iq[:used]), self._ota_qam)
            if order is None and self._ota_qam_confirmed:
                order = match_qam_order(qam_evidence(iq[:used], check_halves=True), self._ota_qam_confirmed)
            if order is not None:
                label, confidence, accepted = order, None, True
            if evidence is not None:
                evidence.append(("Square-grid likelihood", f"Supported {order.upper()}" if order else "No order confirmed"))
        retry = self._ota_weak_qpsk
        if (retry is not None and not accepted and label is not None
                and sample_rate == WEAK_OBSERVATION_RATE and len(iq) >= WEAK_OBSERVATION_SAMPLES):
            used = WEAK_OBSERVATION_SAMPLES
            burst = iq[:used]
            floor = retry["radial_floor"]
            features = weak_burst_features(burst, filtered=retry["filtered"], radial_floor=floor)
            if features is not None and minimum_clock_radial_fourth(features) >= floor:
                probability = float(retry["model"].predict_proba(features[None])[0, 1])
                if probability >= retry["threshold"]:
                    label, confidence, accepted = "qpsk", probability, True
                    if evidence is not None:
                        evidence.append(("Weak QPSK verifier score", f"{probability:.1%}"))
        position = (*position[:2], position[1] + used)
        result = self._ota_result(position, label, confidence, accepted, iq, sample_rate)
        return replace(result, evidence=tuple(evidence)) if evidence is not None else result

    def _psk_estimate(self, iq, features):
        gate = self._ota_psk_symbol_gate
        if not self._ota_psk and gate is None:
            return None
        clock = symbol_clock_strength(iq)
        match = match_psk_harmonics(features, clock, self._ota_psk)
        if match is None and gate is not None and clock[0] >= .06:
            strength, eighth, ratio = psk_symbol_harmonics(iq[0])
            if strength >= gate["clock"] and eighth >= gate["strength"] and ratio >= gate["ratio"]:
                return "8psk"
        return match

    def _fsk_estimate(self, iq):
        matches = []
        for label, estimator in self._ota_fsk.items():
            if label == "2fsk":
                size, measure = estimator.get("samples", FSK_SAMPLES), two_tone_features
            else:
                size, measure = 1024, frame_features
            window = iq[:size]
            if len(window) != size or not np.any(window != window[0]):
                continue
            confidence = float(estimator["model"].predict_proba(measure(window[None, :]))[0, 1])
            if confidence >= estimator["cutoff"]:
                matches.append((size, label, confidence))
        return matches[0] if len(matches) == 1 else None

    def _ota_result(self, position, label, confidence, accepted, iq, sample_rate):
        common = dict(confidence=confidence, model_sha256=self._model_hash)
        if self.uses_standalone_demodulation:
            observation = iq[:SYMBOL_RECOVERY_SAMPLES]
            demodulation = None
            if accepted and label in ("bpsk", "qpsk", "8psk", "16qam", "64qam"):
                demodulation = recover_linear(observation, sample_rate, label)
                if label == "qpsk" and demodulation is None:
                    demodulation = recover_linear(observation, sample_rate, "bpsk")
                    if demodulation is not None:
                        label, common["confidence"] = "bpsk", None
            elif len(observation) >= 1024 and (not accepted or label in ("2fsk", "gmsk")):
                from .fsk_demod import recover_fsk

                observation = iq[:WEAK_OBSERVATION_SAMPLES]
                recovered = recover_fsk(observation, sample_rate, label if accepted else None)
                if recovered is not None:
                    resolved_label, demodulation = recovered
                    if not accepted or resolved_label != label:
                        label = resolved_label
                        common["confidence"] = None
            separated_tones = demodulation is not None and demodulation.tone_spacing_hz is not None
            if separated_tones or (demodulation is None and (not accepted or label not in ("bpsk", "qpsk"))):
                from .standalone_demod import recover_carrier_aided_bpsk

                bpsk_observation = iq[:SYMBOL_RECOVERY_SAMPLES]
                bpsk = recover_carrier_aided_bpsk(bpsk_observation, sample_rate)
                # Two lobes can also come from a PSK signal or adjacent
                # interference. A verified BPSK carrier and symbol clock
                # resolve that ambiguity before a route is committed.
                if bpsk is not None:
                    demodulation = bpsk
                    observation = bpsk_observation
                    label, common["confidence"] = "bpsk", None
            if demodulation is not None:
                position = (*position[:2], max(position[2], position[1] + len(observation)))
                return Classification(*position, "classified", waveform="single_carrier", modulation=label,
                                      demodulation_route=label, demodulation=demodulation, **common)
            if accepted and label in LABELS:
                return Classification(*position, "symbol_recovery_failed", waveform="single_carrier", modulation=label,
                                      reason="Insufficient symbol recovery evidence", **common)
        if label is None:
            return Classification(*position, "invalid_window", reason="No variation after DC removal")
        if not accepted:
            return Classification(*position, "unknown", reason="Modulation evidence did not meet the decision gate",
                                  **common)
        if label not in self._artifact["qualified_labels"]:
            return Classification(*position, "unqualified_model", waveform="single_carrier", modulation=label,
                                  reason="OTA checkpoint has no receiver dispatch qualification for this label",
                                  **common)
        return Classification(*position, "classified", waveform="single_carrier", modulation=label,
                              demodulation_route=label, **common)

    @staticmethod
    def _ota_decision(entry, scores):
        if scores is None:
            return None, None, False
        winner = int(scores.argmax())
        label = str(entry["model"].classes_[winner])
        confidence = float(scores[winner])
        accepted = confidence >= entry["thresholds"].get(label, np.inf)
        margin = entry.get("outside_margin", {}).get(label)
        if accepted and margin is not None:
            classes = entry["model"].classes_
            outside = scores[~np.isin(classes, LABELS)].max()
            accepted = confidence - outside >= margin
        return label, confidence, accepted

    def _classify_modulation(self, iq, position, noise_guard_hz=None, *, include_evidence=False):
        artifact = self._artifact
        try:
            features = extract(iq, timing=artifact["timing"], constellation=artifact.get("constellation", False),
                               matched_symbols=artifact.get("matched_symbols", False),
                               noise_guard_hz=noise_guard_hz)
        except WindowQualityError as exc:
            return Classification(*position, "invalid_window", reason=str(exc))
        if features.size != artifact["feature_width"]:
            raise ValueError("Feature width differs from the trained artifact")
        if self._packed_scores is not None and np.isfinite(features).all():
            scores = self._packed_scores.predict(features)
            winner = int(scores.argmax())
            cutoff = artifact["thresholds"].get(str(artifact["model"].classes_[winner]))
            # Preserve the estimator's exact decision when last-bit score
            # differences could affect a tie or the acceptance threshold.
            top_two = np.partition(scores, -2)[-2:]
            if (top_two[1] - top_two[0] <= 1e-12
                    or (cutoff is not None and abs(scores[winner] - cutoff) <= 1e-12)):
                scores = artifact["model"].predict_proba(features[None, :])[0]
        else:
            scores = artifact["model"].predict_proba(features[None, :])[0]
        winner = int(scores.argmax())
        label = str(artifact["model"].classes_[winner])
        confidence = float(scores[winner])
        common = dict(confidence=confidence, model_sha256=self._model_hash)
        if include_evidence:
            common["evidence"] = (
                ("Model input", "Spectral, amplitude, phase and correlation features" +
                 (", with timing features" if artifact["timing"] else "")),
                ("Estimated in-band SNR", f"{features[0]:.1f} dB"),
                ("Out-of-band excess power fraction", f"{features[1]:.1%}"),
                ("Spectral peak fraction", f"{features[2]:.1%}"),
                ("RMS-normalized median amplitude", f"{features[18]:.3g}"),
                ("Candidate", label.upper()),
            )
        cutoff = artifact["thresholds"].get(label)
        minimum_snr = artifact.get("minimum_inband_snr", {}).get(label, -np.inf)
        if cutoff is None or confidence < cutoff or features[0] < minimum_snr:
            return Classification(*position, "unknown", reason="Modulation evidence did not meet the decision gate", **common)
        if not (artifact["qualified"] or label in artifact.get("qualified_labels", ())):
            return Classification(*position, "unqualified_model", waveform="single_carrier", modulation=label,
                                  reason="Checkpoint failed held-out dispatch qualification", **common)
        return Classification(*position, "classified", waveform="single_carrier", modulation=label,
                              demodulation_route=label, **common)

    def _classify_lte(self, iq, sample_rate, position):
        self._lte_pci = None
        short_size = int(sample_rate) * LTE_FAST_MS // 1000
        fast = iq[:short_size]
        short_capture = len(iq) < int(sample_rate) * LTE_AUTO_MIN_MS // 1000
        mibs = self._lte_mibs(fast, sample_rate, position[1], extended=short_capture)
        if not mibs and not short_capture:
            # Short integrations can work better on changing channels. Keep
            # the same received samples and require the same CRC evidence.
            mibs = self._lte_mibs(iq, sample_rate, position[1], extended=True)
        else:
            position = (*position[:2], position[1] + len(fast))
        if self._lte_pci is None:
            return Classification(*position, "unknown", reason="No repeated LTE synchronization evidence")
        if short_capture and not mibs:
            return Classification(*position, "unknown", reason="No CRC-verified PBCH in the short capture")
        mib = mibs[0].to_dict() if mibs else None
        return Classification(*position, "classified", waveform="lte", demodulation_route="lte",
                              pci=self._lte_pci, lte_mib=mib,
                              reason=None if mib else "No CRC-verified PBCH in the observation")

    def _accept_lte_sync(self, observation):
        # The broadcast receiver calls this only for repeated, timing/CFO
        # consistent PSS/SSS confirmations. Select one cell for the entire
        # observation, including the compatibility pass.
        if self._lte_pci is None:
            self._lte_pci = observation.pci
        return observation.pci == self._lte_pci

    def _lte_mibs(self, iq, sample_rate, start_sample, *, extended):
        from signal_processing.lte import LTEBroadcastReceiver, LTESyncConfig

        key = (sample_rate, extended)
        if key not in self._lte_receivers:
            stream = StreamInfo("classification-lte", "positioned-capture", sample_rate)
            if extended:
                config = LTESyncConfig.field(sample_rate)
            else:
                config = replace(LTESyncConfig.low_snr(sample_rate), max_frequency_offset_hz=45_000.)
            self._lte_receivers[key] = stream, LTEBroadcastReceiver(
                stream, config, decode_cadence="bch_block", pbch_gate=self._accept_lte_sync)
        else:
            self._lte_receivers[key][1].reset()
        stream, receiver = self._lte_receivers[key]
        available = []
        for sequence, offset in enumerate(range(0, len(iq), 16384)):
            block = IQBlock(stream, sequence, start_sample + offset, None,
                            iq[offset:offset + 16384].astype(np.complex64, copy=False))
            available.extend(receiver.process_block(block).mibs)
        available.extend(receiver.flush().mibs)
        return available
