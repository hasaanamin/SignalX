from queue import Queue
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest

from signal_processing.capture.iq_recording import IQRecorder, open_sigmf
from signal_processing.core import IQBlock, StreamInfo
from signal_processing.ui import wideband_data
from signal_processing.ui.signal_analysis import (
    analyze_pulses,
    analyze_selection,
    pulse_demo,
    pulse_traces,
    waterfall_view,
)
from signal_processing.ui.wideband_data import Capture


def test_sigmf_recording_round_trips_the_incoming_blocks_and_stop(tmp_path):
    stream = StreamInfo("test", "synthetic", 1_000_000, 915_000_000)
    iq = (np.arange(64) / 100 + .2j).astype(np.complex64)
    recorder = IQRecorder(tmp_path / "example.sigmf-meta", 1_000_000, 915_000_000, "test", 50,
                            queue_blocks=8)
    recorder.offer(IQBlock(stream, 0, 200, None, iq[:32]))
    recorder.offer(IQBlock(stream, 1, 232, None, iq[32:]))
    assert recorder.done.wait(5)
    assert recorder.error is None
    mapped, rate, origin, center = open_sigmf(recorder.path)
    assert isinstance(mapped, np.memmap)
    assert (rate, origin, center) == (1_000_000, 200, 915_000_000)
    np.testing.assert_array_equal(mapped, iq[:50])
    replay = wideband_data.recording(recorder.path, None, .000012)
    assert (replay.rate_hz, replay.start_sample, replay.center_hz) == (rate, origin + 12, center)
    np.testing.assert_array_equal(replay.iq, iq[12:50])

    early = IQRecorder(tmp_path / "early.sigmf-meta", 1_000_000, None, "test", 500,
                       queue_blocks=8)
    early.offer(IQBlock(stream, 2, 264, None, iq))
    early.finish()
    assert early.done.wait(5)
    assert early.error is None
    np.testing.assert_array_equal(open_sigmf(early.path)[0], iq)

    collision = IQRecorder(recorder.path, 1_000_000, None, "test", 10, queue_blocks=8)
    assert collision.done.wait(5)
    assert "already exists" in collision.error
    np.testing.assert_array_equal(open_sigmf(recorder.path)[0], iq[:50])


def test_recording_publishes_no_metadata_or_partial_iq_after_a_gap(tmp_path):
    stream = StreamInfo("test", "synthetic", 1_000_000)
    iq = np.ones(32, dtype=np.complex64)
    target = tmp_path / "broken.sigmf-meta"
    recorder = IQRecorder(target, 1_000_000, None, "test", 100, queue_blocks=8)
    recorder.offer(IQBlock(stream, 0, 200, None, iq))
    recorder.offer(IQBlock(stream, 1, 240, None, iq))
    assert recorder.done.wait(5)
    assert "discontinuity" in recorder.error
    assert not target.exists()
    assert not target.with_suffix(".sigmf-data").exists()


def test_pluto_monitor_records_new_source_blocks_independently_of_snapshots(tmp_path, monkeypatch):
    envelopes = Queue()

    class FakePluto:
        def __init__(self, _uri, stream, **_):
            self.stream = stream
            self.block_size = 64

        def __call__(self):
            return self

        def snapshot(self):
            return SimpleNamespace(rf_bandwidth_hz=800_000)

        def read_envelope(self):
            return envelopes.get(timeout=5)

        def close(self):
            pass

    monkeypatch.setattr(wideband_data, "PlutoSourceFactory", FakePluto)
    monitor = wideband_data.PlutoMonitor("fake", 915_000_000, 1_000_000, 800_000, 10)
    stream = monitor.factory.stream
    iq = np.arange(64, dtype=np.complex64) / 100

    def enqueue(index):
        block = IQBlock(stream, index, index * 64, None, iq + index)
        envelopes.put(SimpleNamespace(block=block))

    try:
        enqueue(0)
        deadline = monotonic() + 5
        while monitor.snapshot(-1) is None and monotonic() < deadline:
            sleep(.01)
        assert monitor.snapshot(-1) is not None
        recorder = monitor.start_recording(tmp_path / "pluto.sigmf-meta", .0001)
        enqueue(1)
        enqueue(2)
        assert recorder.done.wait(5)
        samples, _, origin, center = open_sigmf(recorder.path)
        assert (origin, center) == (64, 915_000_000)
        np.testing.assert_array_equal(samples, np.r_[iq + 1, (iq + 2)[:36]])
    finally:
        monitor.stop()
        envelopes.put(None)


def test_waterfall_zoom_recomputes_time_and_frequency_resolution():
    capture = pulse_demo()
    full = waterfall_view(capture, 0, .06, -500_000, 500_000)
    time_zoom = waterfall_view(capture, .002, .0035, -500_000, 500_000)
    band_zoom = waterfall_view(capture, .002, .042, 45_000, 155_000)
    assert (time_zoom.stop_s - time_zoom.start_s) / len(time_zoom.power_db) < .0001
    assert (full.stop_s - full.start_s) / len(full.power_db) > .0002
    assert band_zoom.bin_hz < full.bin_hz
    assert band_zoom.frequencies_hz[0] == pytest.approx(45_000, abs=band_zoom.bin_hz)
    assert band_zoom.power_db.shape[1] == len(band_zoom.frequencies_hz) == len(band_zoom.spectrum_db)


def test_selection_gates_the_chosen_tone_and_preserves_source_time():
    rate = 1_000_000
    time = np.arange(60_000) / rate
    two_tones = (.25 * np.exp(2j * np.pi * 125_000 * time) +
                 .8 * np.exp(-2j * np.pi * 250_000 * time)).astype(np.complex64)
    capture = Capture("two tones", rate, two_tones, start_sample=3000)
    selected = analyze_selection(capture, .01, .042, 100_000, 150_000)
    assert selected.capture.start_sample == 13_000
    assert len(selected.capture.iq) == 32_000
    np.testing.assert_allclose(selected.capture.iq, .25 * np.exp(2j * np.pi * 125_000 * time[10_000:42_000]),
                               atol=1e-6)
    assert selected.mean_dbfs == pytest.approx(-12.0412, abs=.001)


def test_pulse_width_pri_edges_and_chirp_traces():
    capture = pulse_demo()
    result = analyze_pulses(capture, 20, -27)
    assert result.count == 12
    pulse = result.pulses[0]
    assert pulse.pri_s == pytest.approx(.005, abs=3e-6)
    assert (pulse.stop - pulse.start) / capture.rate_hz == pytest.approx(.00134, abs=.00004)
    assert 25e-6 < pulse.rise_s < 70e-6
    assert 25e-6 < pulse.fall_s < 70e-6
    assert result.pulses[-1].pri_s is None
    traces = pulse_traces(result, pulse)
    assert traces.frequency_hz[-100:].mean() > traces.frequency_hz[100:200].mean() + 50_000
    assert analyze_pulses(capture, 1500, -27).count == 0
    silence = Capture("silence", capture.rate_hz, np.zeros(1000, dtype=np.complex64))
    assert analyze_pulses(silence, 20).count == 0
    partial = Capture("partial", capture.rate_hz, np.r_[np.ones(100), np.zeros(200)].astype(np.complex64))
    assert analyze_pulses(partial, 20, -10).pulses[0].truncated


def test_desktop_record_reopen_zoom_and_send_to_pulse_tab(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PyQt6.QtWidgets")
    pytest.importorskip("pyqtgraph")
    from signal_processing.ui.demo_app import SignalXDemo

    app = qt.QApplication.instance() or qt.QApplication([])
    window = SignalXDemo()
    window.run_example = lambda page: None
    window.show()
    deep, pulses = window.deep_analysis, window.pulse_analysis
    window.tabs.setCurrentWidget(deep)
    destination = tmp_path / "desktop.sigmf-meta"
    monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", lambda *_: (str(destination), ""))

    def wait_for(condition):
        deadline = monotonic() + 15
        while not condition() and monotonic() < deadline:
            app.processEvents()
            sleep(.01)
        assert condition(), (deep.status.text(), pulses.status.text())

    try:
        deep.record_source.setCurrentIndex(deep.record_source.findData("demo"))
        deep.seconds.setValue(.12)
        deep.record.click()
        wait_for(lambda: deep._selection is not None)
        assert destination.exists()
        assert len(deep._capture.iq) == 120_000
        assert deep.image.image.size > 0
        initial_resolution = deep.resolution.text()
        deep.waterfall.setRange(xRange=(.04, .18), yRange=(0, 35), padding=0)
        wait_for(lambda: deep.resolution.text() != initial_resolution)
        deep.select_view.click()
        wait_for(lambda: deep.inspect_pulses.isEnabled())
        assert deep.selected_spectrum.yData.size > 0
        deep.inspect_pulses.click()
        wait_for(lambda: pulses.table.rowCount() > 0 and pulses.detail_curves[1].yData is not None)
        assert window.tabs.currentWidget() is pulses
        assert pulses._capture.start_sample == 0
    finally:
        window.close()
