from types import SimpleNamespace

import numpy as np
import pytest

from signal_processing.core import SignalEvent, StreamInfo
from signal_processing.detection.pulse_metrics import PulseTracker


def test_pulse_intervals_reset_after_capture_epoch_changes():
    stream = StreamInfo('pulse', 'fixture', 1_000_000.)
    tracker = PulseTracker(minimum_width_s=.000100)
    tracker.calibrate(stream, np.ones(4096, dtype=np.complex64))
    iq = np.ones(320, dtype=np.complex64)
    iq[64:192] = np.sqrt(2)

    def capture(start, epoch):
        event = SignalEvent(str(start), stream, iq, start - 64, start + 256, start, start + 128, start + 32)
        return SimpleNamespace(event=event, known_lost_samples=0, unknown_loss=False, stream_epoch=epoch,
                               detection_profile_id='measured_quiet_ota_pulse_1000000_64_v3',
                               boundary_uncertainty_samples=64, is_truncated=False)

    first = tracker.process(capture(1000, 0))
    second = tracker.process(capture(1500, 0))
    after_gap = tracker.process(capture(2500, 1))
    assert first['width_s'] == pytest.approx(128e-6)
    assert first['prf_hz'] is None
    assert second['pri_s'] == pytest.approx(.0005)
    assert second['prf_hz'] == pytest.approx(2000.)
    assert second['previous_cycle_duty_percent'] == pytest.approx(25.6)
    assert after_gap['prf_hz'] is None and after_gap['interval_count'] == 0
