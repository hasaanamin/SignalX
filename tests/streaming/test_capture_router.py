from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from signal_processing.classification import capture_router
from signal_processing.classification.standalone_demod import StandaloneDemodulation
from signal_processing.core import StreamInfo

_DEMODULATION = StandaloneDemodulation(500_000., 0., 1, 2, "00", 2, "phase_gray_msb_first", 4)


def _capture(stream, event_id, start, end, *, reason, previous=None, epoch=0, lost=0):
    event = SimpleNamespace(
        event_id=event_id,
        stream=stream,
        signal_iq=np.arange(start, end, dtype=np.complex64),
        detected_start_sample=start,
        detected_end_sample=end,
        dropped_samples=lost,
        complete=not lost and reason != "eof",
    )
    return SimpleNamespace(event=event, termination_reason=reason, continuation_of=previous,
                           stream_epoch=epoch, known_lost_samples=lost, unknown_loss=False)


class _Classifier:
    uses_standalone_demodulation = True
    minimum_standalone_samples = 4

    def __init__(self):
        self.calls = []

    def capture_samples(self, sample_rate, profile):
        return 12

    def classify_iq(self, iq, rate, *, start_sample, capture_id, profile):
        self.calls.append((capture_id, start_sample, len(iq)))
        return SimpleNamespace(demodulation=_DEMODULATION, demodulation_route="qpsk")


@pytest.fixture
def routing(monkeypatch):
    classifier = _Classifier()
    recovered = []

    def recover(iq, rate, route):
        recovered.extend(iq.real.astype(int))
        assert route == "qpsk"
        return None if iq[0] == 8 else _DEMODULATION

    monkeypatch.setattr(capture_router, "SYMBOL_RECOVERY_SAMPLES", 8)
    monkeypatch.setattr(capture_router, "recover_linear", recover)
    return capture_router.CaptureDemodulationRouter(classifier), classifier.calls, recovered


def test_route_reused_across_capture_boundary_and_cleared_at_end(routing):
    router, calls, recovered = routing
    stream = StreamInfo(stream_id="replay", source_id="recording", sample_rate_hz=2_000_000)
    records = router.process(_capture(stream, "a", 0, 13, reason="continuation"))
    records += router.process(_capture(stream, "b", 13, 29, reason="eof", previous="a"))

    assert calls == [("a", 0, 12)]
    assert recovered == list(range(29))
    assert [(r.start_sample, r.end_sample) for r in records] == [(0, 8), (8, 16), (16, 24), (24, 29)]
    assert {r.signal_id for r in records} == {"a"}
    assert {r.route for r in records} == {"qpsk"}
    assert [r.classifier_used for r in records] == [True, False, False, False]
    assert [r.status for r in records] == ["demodulated", "symbol_recovery_failed", "demodulated", "demodulated"]
    assert router.finish() == []

    new = router.process(_capture(stream, "c", 29, 45, reason="normal", previous="b"))
    assert new[0].signal_id == "c"
    assert calls[-1] == ("c", 29, 12)


@pytest.mark.parametrize("start, epoch, previous", [(17, 0, "a"), (16, 1, "a"), (16, 0, None)])
def test_noncontiguous_capture_acquires_a_new_route(routing, start, epoch, previous):
    router, calls, _ = routing
    stream = StreamInfo(stream_id="replay", source_id="recording", sample_rate_hz=2_000_000)
    router.process(_capture(stream, "a", 0, 16, reason="continuation"))
    new = router.process(_capture(stream, "b", start, start + 16, reason="normal", previous=previous, epoch=epoch))

    assert new[0].signal_id == "b"
    assert calls == [("a", 0, 12), ("b", start, 12)]


def test_input_loss_clears_route_and_reports_unusable_chunk(routing):
    router, calls, recovered = routing
    stream = StreamInfo(stream_id="replay", source_id="recording", sample_rate_hz=2_000_000)
    router.process(_capture(stream, "a", 0, 16, reason="continuation"))
    lost = router.process(_capture(stream, "b", 16, 32, reason="gap", previous="a", lost=1))
    router.process(_capture(stream, "c", 32, 48, reason="normal", previous="b"))

    assert lost[0].status == "capture_discontinuity"
    assert calls == [("a", 0, 12), ("c", 32, 12)]
    assert recovered == [*range(16), *range(32, 48)]


def test_psk_tracking_reacquires_without_rerunning_classifier(routing, monkeypatch):
    router, calls, _ = routing
    acquisitions = []
    tracked = replace(_DEMODULATION, clock_source="tracked")

    class Tracker:
        def recover(self, iq):
            return None if iq[0] == 16 else tracked

    def acquire(iq, rate, route):
        acquisitions.append(int(iq[0].real))
        return _DEMODULATION

    monkeypatch.setattr(capture_router, "recover_linear", acquire)
    monkeypatch.setattr(capture_router.PskTracker, "from_acquisition", lambda *args: Tracker())
    stream = StreamInfo(stream_id="replay", source_id="recording", sample_rate_hz=2_000_000)
    records = router.process(_capture(stream, "a", 0, 13, reason="continuation"))
    records += router.process(_capture(stream, "b", 13, 32, reason="normal", previous="a"))

    assert calls == [("a", 0, 12)]
    assert acquisitions == [0, 16]
    assert [item.demodulation.clock_source for item in records] == ["blind", "tracked", "blind", "tracked"]


def test_tracker_receives_unused_iq_after_carrier_aided_acquisition(monkeypatch):
    stream = StreamInfo(stream_id="replay", source_id="recording", sample_rate_hz=48_000)
    classifier = _Classifier()
    acquired = replace(_DEMODULATION, symbol_rate_baud=12_000, first_symbol_sample=1.,
                       clock_source="carrier_aided")
    classifier.classify_iq = lambda *args, **kwargs: SimpleNamespace(demodulation=acquired, demodulation_route="bpsk")
    observed = []

    class Tracker:
        def recover(self, iq):
            observed.extend(iq.real.astype(int))
            return _DEMODULATION

    def start_tracker(iq, *args):
        np.testing.assert_array_equal(iq.real, np.arange(5))
        return Tracker()

    monkeypatch.setattr(capture_router, "SYMBOL_RECOVERY_SAMPLES", 12)
    monkeypatch.setattr(capture_router.PskTracker, "from_acquisition", start_tracker)
    router = capture_router.CaptureDemodulationRouter(classifier)
    records = router.process(_capture(stream, "a", 0, 13, reason="normal"))
    assert observed == list(range(5, 13))
    assert [(row.start_sample, row.end_sample, row.route) for row in records] == [(0, 5, "bpsk"), (5, 13, "bpsk")]
