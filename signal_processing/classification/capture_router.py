"""Keep one modulation route across contiguous chunks of a detected signal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from signal_processing.capture.sidecar import CaptureSidecar
from signal_processing.core.contracts import StreamInfo

from .fsk_demod import SeparatedFskTracker, recover_fsk
from .ota_channel import WEAK_OBSERVATION_SAMPLES
from .ota_features import COHERENT_SAMPLES
from .psk_tracking import PskTracker, QamTracker, quiet_noise_spectrum
from .receiver import WaveformClassifier
from .standalone_demod import StandaloneDemodulation, recover_linear
from .waveform_features import SYMBOL_RECOVERY_SAMPLES


@dataclass(frozen=True)
class RoutedObservation:
    signal_id: str
    capture_id: str
    start_sample: int
    end_sample: int
    route: str | None
    classifier_used: bool
    status: str
    demodulation: StandaloneDemodulation | None = None

    def to_dict(self, *, soft_bits=False) -> dict:
        return {
            "signal_id": self.signal_id,
            "capture_id": self.capture_id,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "route": self.route,
            "classifier_used": self.classifier_used,
            "status": self.status,
            "demodulation": self.demodulation.to_dict(soft_bits=soft_bits) if self.demodulation else None,
        }


@dataclass
class _ActiveSignal:
    signal_id: str
    stream: StreamInfo
    epoch: int
    capture_id: str
    received_end: int
    acquisition_samples: int
    route: str | None = None
    pending: np.ndarray | None = None
    tracker: PskTracker | QamTracker | SeparatedFskTracker | None = None


class CaptureDemodulationRouter:
    """One owner processes a capture chain in order and reuses an acquired route."""

    def __init__(self, classifier: WaveformClassifier, *, quiet_iq: np.ndarray | None = None, quiet_spectrum=None):
        if not classifier.uses_standalone_demodulation:
            raise ValueError("A standalone demodulation checkpoint is required")
        self._classifier = classifier
        self._quiet_spectrum = quiet_noise_spectrum(quiet_iq) if quiet_iq is not None else quiet_spectrum
        self._signal: _ActiveSignal | None = None

    def process(self, sidecar: CaptureSidecar) -> list[RoutedObservation]:
        event = sidecar.event
        clean = not (sidecar.known_lost_samples or sidecar.unknown_loss or event.dropped_samples)
        usable = clean and (event.complete or sidecar.termination_reason == "eof")
        signal = self._signal
        linked = (
            usable and signal is not None and sidecar.continuation_of == signal.capture_id
            and sidecar.stream_epoch == signal.epoch and event.stream == signal.stream
            and event.detected_start_sample == signal.received_end
        )
        output = [] if linked else self.finish()
        if not usable:
            output.append(RoutedObservation(event.event_id, event.event_id, event.detected_start_sample,
                                            event.detected_end_sample, None, False, "capture_discontinuity"))
            return output

        if not linked:
            acquisition_samples = self._classifier.capture_samples(event.stream.sample_rate_hz, "standalone")
            if acquisition_samples is None:
                raise ValueError("Unsupported sample rate for standalone routing")
            signal = _ActiveSignal(event.event_id, event.stream, sidecar.stream_epoch, event.event_id,
                                   event.detected_start_sample, acquisition_samples)
            self._signal = signal
        assert signal is not None
        signal.capture_id = event.event_id
        final = sidecar.termination_reason != "continuation"
        output.extend(self._process_iq(signal, event.signal_iq, final))
        if final:
            self._signal = None
        return output

    def finish(self) -> list[RoutedObservation]:
        """Drain a final partial window and clear any saved route."""
        signal, self._signal = self._signal, None
        if signal is None or signal.pending is None:
            return []
        return self._process_iq(signal, np.empty(0, dtype=np.complex64), final=True)

    @staticmethod
    def _route_samples(route: str) -> int:
        if route in ("16qam", "64qam"):
            return COHERENT_SAMPLES
        if route in ("2fsk", "gmsk"):
            return WEAK_OBSERVATION_SAMPLES
        return SYMBOL_RECOVERY_SAMPLES

    def _process_iq(self, signal: _ActiveSignal, new_iq: np.ndarray, final: bool) -> list[RoutedObservation]:
        pending = signal.pending
        prefix = 0 if pending is None else len(pending)
        origin = signal.received_end - prefix
        available = prefix + len(new_iq)
        signal.received_end += len(new_iq)
        rate = signal.stream.sample_rate_hz

        def read(start: int, end: int) -> np.ndarray:
            if pending is None or start >= prefix:
                return new_iq[start - prefix : end - prefix]
            if end <= prefix:
                return pending[start:end]
            return np.concatenate((pending[start:], new_iq[: end - prefix]))

        records = []
        offset = 0
        while offset < available:
            needed = self._route_samples(signal.route) if signal.route else signal.acquisition_samples
            if available - offset < needed and not final:
                break
            end = min(offset + needed, available)
            window = read(offset, end)
            classified = signal.route is None and len(window) >= self._classifier.minimum_standalone_samples
            status = "insufficient_data"
            demodulation = None
            acquired = None
            if classified:
                decision = self._classifier.classify_iq(window, rate, start_sample=origin + offset,
                                                       capture_id=signal.capture_id, profile="standalone")
                if decision.demodulation is not None:
                    signal.route = decision.demodulation_route
                    acquired = decision.demodulation
                else:
                    status = decision.status
            if signal.route is not None:
                # The acquisition lookahead can be longer than one demodulation
                # window. Keep the rest available for the same route.
                size = self._route_samples(signal.route)
                end = min(offset + size, available)
                window = read(offset, end)
                if signal.route in ("2fsk", "gmsk"):
                    if signal.tracker is not None:
                        demodulation = signal.tracker.recover(window, final=final and end == available)
                    else:
                        recovered = recover_fsk(window, rate, signal.route)
                        if recovered is not None and recovered[0] == signal.route:
                            demodulation = recovered[1]
                            if demodulation.tone_spacing_hz is not None:
                                signal.tracker = SeparatedFskTracker(window, rate, demodulation)
                else:
                    if signal.tracker is not None:
                        if isinstance(signal.tracker, PskTracker):
                            demodulation = signal.tracker.recover(window, final=final and end == available)
                        else:
                            demodulation = signal.tracker.recover(window)
                    if demodulation is None:
                        # The native verifier already recovered the first
                        # data window while the classifier acquired the route.
                        if acquired is not None and acquired.first_symbol_sample is not None:
                            demodulation = acquired
                        else:
                            demodulation = recover_linear(window, rate, signal.route)
                        if demodulation is not None and demodulation.clock_source == "carrier_aided":
                            # Carrier-aided acquisition can end before its input
                            # window. Let the tracker see that remaining IQ.
                            next_tick = (demodulation.first_symbol_sample
                                         + demodulation.symbol_count * rate / demodulation.symbol_rate_baud)
                            end = min(end, offset + int(np.ceil(next_tick)))
                            window = window[:end - offset]
                        tracker = QamTracker if signal.route in QamTracker.modulations else PskTracker
                        signal.tracker = (tracker.from_acquisition(window, rate, signal.route, demodulation,
                                                                   self._quiet_spectrum)
                                          if demodulation is not None else None)
                status = "demodulated" if demodulation is not None else "symbol_recovery_failed"
            records.append(RoutedObservation(signal.signal_id, signal.capture_id, origin + offset, origin + end,
                                             signal.route, classified, status, demodulation))
            offset = end
        signal.pending = read(offset, available).copy() if offset < available else None
        return records
