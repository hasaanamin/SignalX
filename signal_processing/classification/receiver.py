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
from .modulation import WindowQualityError
from .waveform_features import LABELS, PROFILE, SAMPLE_RATE, WINDOW, extract

LTE_RATES = (1_920_000, 2_000_000)
LTE_MIN_MS = 80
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

    def to_dict(self):
        return asdict(self)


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
        self._lte_receivers = {}
        self._lte_pci = None
        if model_path is not None:
            import joblib

            data = Path(model_path).read_bytes()
            artifact = joblib.load(io.BytesIO(data))
            if (artifact.get("profile"), artifact.get("labels")) != (PROFILE, LABELS):
                raise ValueError("Classifier checkpoint does not match the waveform feature profile")
            if artifact.get("sklearn_version") != version("scikit-learn"):
                raise ValueError("Classifier requires the scikit-learn version used to train its checkpoint")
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
                    profile="auto", noise_guard_hz=None):
        iq = np.asarray(iq)
        if type(start_sample) is not int or start_sample < 0:
            raise ValueError("start_sample must be a nonnegative integer")
        if noise_guard_hz is not None:
            low, high = noise_guard_hz
            if (profile != "standalone" or sample_rate != SAMPLE_RATE
                    or not 0 < low < high < SAMPLE_RATE / 2 or high - low < SAMPLE_RATE / WINDOW):
                raise ValueError("Noise guard must span a usable FFT interval in a 1 MS/s standalone window")
        count = observation_samples(sample_rate, profile)
        if count is None:
            return Classification(capture_id, start_sample, start_sample, "unsupported_profile",
                                  reason="Standalone requires 1, 1.92 or 2 MS/s. LTE requires 1.92 or 2 MS/s")
        if iq.ndim != 1 or not np.iscomplexobj(iq):
            return Classification(capture_id, start_sample, start_sample, "invalid_window",
                                  reason="Expected a one-dimensional complex IQ recording")
        row = iq[:count]
        position = (capture_id, start_sample, start_sample + len(row))
        lte = sample_rate in LTE_RATES and profile != "standalone"
        minimum = int(sample_rate) * LTE_MIN_MS // 1000 if lte else count
        if len(row) < minimum:
            standalone_count = observation_samples(sample_rate, "standalone")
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
        return self._classify_modulation(row, position, noise_guard_hz)

    def _classify_modulation(self, iq, position, noise_guard_hz=None):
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
        short_position = (*position[:2], position[1] + len(fast))
        mibs = self._lte_mibs(fast, sample_rate, position[1], extended=False)
        if not mibs and len(iq) >= short_size:
            # Short integrations can work better on changing channels. Keep
            # the same received samples and require the same CRC evidence.
            mibs = self._lte_mibs(iq, sample_rate, position[1], extended=True)
        else:
            position = short_position
        if self._lte_pci is None:
            return Classification(*position, "unknown", reason="No repeated LTE synchronization evidence")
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
                config = LTESyncConfig(input_sample_rate_hz=sample_rate, max_frequency_offset_hz=52_500.,
                                       frequency_step_hz=3750.)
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
