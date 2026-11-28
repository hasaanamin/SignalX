import numpy as np
from scipy.signal import firwin, lfilter

from signal_processing.channelization import discover_weak_bands, measure_discovery_noise
from signal_processing.core import IQBlock, StreamInfo
from signal_processing.runtime import narrowband_capture


class _CaptureRecorder:
    def __init__(self):
        self.blocks = []

    def process_block(self, block):
        self.blocks.append(block)
        return []

    def flush(self):
        return []

    def shutdown(self):
        pass


def test_weak_discovery_uses_sustained_excess_and_excludes_stationary_neighbor():
    rng = np.random.default_rng(857)
    rate = 192_000
    size = rate // 2
    time = np.arange(size) / rate

    def noise():
        return (rng.standard_normal(size) + 1j * rng.standard_normal(size)) / np.sqrt(2)

    neighbor = 3 * np.exp(2j * np.pi * 58_500 * time)
    quiet = noise() + neighbor
    signal = lfilter(firwin(193, 4600, fs=rate), [1.], noise())
    signal *= np.exp(2j * np.pi * 48_000 * time)
    signal[:size // 4] = 0
    noise_floor = measure_discovery_noise(quiet)
    assert discover_weak_bands(noise() + neighbor, rate, noise_floor) == []
    bands = discover_weak_bands(noise() + neighbor + 1.3 * signal, rate, noise_floor)
    matched = [band for band in bands if band.lower_hz <= 48_000 <= band.upper_hz]
    assert len(matched) == 1
    assert matched[0].upper_hz < 57_000 or any(lo <= 58_500 <= hi for lo, hi in matched[0].stopbands_hz)


def test_band_keeps_sample_grid_across_raw_block_splits_and_gaps(monkeypatch):
    monkeypatch.setattr(narrowband_capture, 'create_ota_capture_pipeline', lambda *args, **kwargs: _CaptureRecorder())
    raw = StreamInfo('input', 'test', 250_000)
    iq = np.exp(1j * np.arange(10_000) * .61).astype(np.complex64)
    quiet = np.tile(iq, 5)
    whole = narrowband_capture._Band(raw, 1, 15_000, 35_000, quiet, None)
    split = narrowband_capture._Band(raw, 1, 15_000, 35_000, quiet, None)
    whole.process(IQBlock(raw, 0, 0, None, iq))
    whole.flush()
    split.process(IQBlock(raw, 0, 0, None, iq[:4097]))
    split.process(IQBlock(raw, 1, 4097, None, iq[4097:]))
    split.flush()

    blocks = split.pipeline.blocks
    assert split.stream.sample_rate_hz == 50_000
    assert blocks[0].start_sample == 0
    assert blocks[-1].end_sample == 2_000
    assert [b.end_sample for b in blocks[:-1]] == [b.start_sample for b in blocks[1:]]
    np.testing.assert_allclose(np.concatenate([b.iq for b in blocks]),
                               np.concatenate([b.iq for b in whole.pipeline.blocks]), atol=1e-6)

    gap = narrowband_capture._Band(raw, 1, 15_000, 35_000, quiet, None)
    gap.process(IQBlock(raw, 0, 0, None, iq[:4_000]))
    gap.process(IQBlock(raw, 1, 5_003, None, iq[5_003:], dropped_samples_before=1_003))
    before, after = gap.pipeline.blocks
    assert after.start_sample == 1_001
    assert after.dropped_samples_before == after.start_sample - before.end_sample


def test_notched_band_keeps_signal_next_to_a_strong_carrier(monkeypatch):
    monkeypatch.setattr(narrowband_capture, 'create_ota_capture_pipeline', lambda *args, **kwargs: _CaptureRecorder())
    rate = 192_000
    raw = StreamInfo('input', 'test', rate)
    time = np.arange(rate // 10) / rate
    signal = np.exp(2j * np.pi * 48_000 * time)
    blocker = 10 * np.exp(2j * np.pi * 53_000 * time)
    iq = (signal + blocker).astype(np.complex64)
    band = narrowband_capture._Band(raw, 1, 41_500, 55_500, iq, None, sustained=True,
                                   stopbands=((52_350, 53_650),))
    band.process(IQBlock(raw, 0, 0, None, iq))
    band.flush()
    output = np.concatenate([block.iq for block in band.pipeline.blocks])[1000:-1000]
    times = np.arange(len(output)) / band.stream.sample_rate_hz
    wanted = abs(np.mean(output * np.exp(-2j * np.pi * (48_000 - band.center) * times)))
    rejected = abs(np.mean(output * np.exp(-2j * np.pi * (53_000 - band.center) * times)))
    assert .98 < wanted < 1.02
    assert rejected < .01


def test_late_band_gets_buffered_iq_without_restarting_existing_band(monkeypatch):
    monkeypatch.setattr(narrowband_capture, 'create_ota_capture_pipeline', lambda *args, **kwargs: _CaptureRecorder())
    first = (-35_000, -15_000)
    second = (15_000, 35_000)
    monkeypatch.setattr(narrowband_capture, 'discover_bands',
                        lambda probe, rate: [first, second] if np.any(probe.imag) else [first])
    raw = StreamInfo('input', 'test', 250_000)
    prefix = np.ones(187_500, dtype=np.complex64)
    active = np.full(25_000, 1j, dtype=np.complex64)
    quiet_references = {}
    capture = narrowband_capture.NarrowbandCapture(raw, prefix, prefix, quiet_sink=quiet_references.__setitem__)
    for i in range(12):
        capture.process_block(IQBlock(raw, i, i * len(active), None,
                                     active if i >= 8 else prefix[:len(active)]))
    capture.flush()

    established, discovered = capture.bands
    assert set(quiet_references) == {established.stream, discovered.stream}
    for band in capture.bands:
        guard = (band.delay + band.factor - 1) // band.factor
        assert len(quiet_references[band.stream]) == len(prefix) // band.factor - 2 * guard
    assert established.pipeline.blocks[0].start_sample == 0
    assert 0 < discovered.pipeline.blocks[0].start_sample < 8 * len(active) // discovered.factor
    for band in capture.bands:
        blocks = band.pipeline.blocks
        assert blocks[-1].end_sample == 12 * len(active) // band.factor
        assert [block.end_sample for block in blocks[:-1]] == [block.start_sample for block in blocks[1:]]
    capture.shutdown()
