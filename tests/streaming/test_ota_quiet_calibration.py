import numpy as np

from signal_processing.core import IQBlock, StreamInfo
from signal_processing.detection.profiles import create_ota_capture_pipeline
from signal_processing.runtime.adaptive_cli import run


def test_quiet_calibration_excludes_startup_spikes_at_native_rate():
    stream = StreamInfo("recording", "ota", 250_000)
    width = 2_048
    quiet = np.ones(40 * width, dtype=np.complex64)
    quiet[:width] *= 100
    quiet[-7 * width:] *= 10

    pipeline = create_ota_capture_pipeline(stream, quiet)
    try:
        policy = pipeline.detector.threshold_policy
        assert policy.training_windows == 32
        assert policy.training_samples == 32 * width
        assert policy.mean_power_linear == 1.0
        assert policy.t_on_linear < 1.1
    finally:
        pipeline.shutdown()


def test_unpaced_recording_delivers_every_sample_through_detector(tmp_path):
    rate = 48_000
    iq = np.ones(rate * 2 + 19, dtype='<c8')
    iq[rate:rate + 6000] *= 5
    path = tmp_path / 'recording.cf32'
    iq.tofile(path)
    captures = []
    result = run(path, sample_rate_hz=rate, block_size=4096, auto_quiet=True, offline=True,
                 capture_sink=captures.append, performance_qos=False)

    assert result['acquisition_passed']
    assert result['scheduled_lossless_passed'] is None
    assert result['processed_samples'] == result['total_samples'] == len(iq)
    assert any(c.event.detected_start_sample <= rate < c.event.detected_end_sample for c in captures)


def test_sustained_capture_keeps_its_event_through_a_short_fade():
    rate = 48_000
    stream = StreamInfo('capture', 'recording', rate)
    quiet = np.ones(rate, dtype=np.complex64)
    record = quiet.copy()
    record[10_000:20_000] *= 5
    record[20_960:30_000] *= 5

    def events(minimum_off_us=None):
        pipeline = create_ota_capture_pipeline(stream, quiet, minimum_off_us=minimum_off_us)
        try:
            found = []
            for sequence, start in enumerate(range(0, len(record), 4096)):
                found.extend(pipeline.process_block(IQBlock(stream, sequence, start, None, record[start:start+4096])))
            return found + pipeline.flush()
        finally:
            pipeline.shutdown()

    assert len(events()) == 2
    held = events(minimum_off_us=24_000)
    assert len(held) == 1
    assert held[0].event.detected_start_sample <= 20_000 < 20_960 < held[0].event.detected_end_sample
