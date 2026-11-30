import csv
from dataclasses import replace

import numpy as np
import pytest

from signal_processing.ui.wideband_data import FFT_SIZE, Capture, preview
from signal_processing.ui.wideband_measurements import measure_band, peak_index, write_trace_csv

RATE = FFT_SIZE * 1000


def tone(offset_hz, amplitude):
    time = np.arange(FFT_SIZE) / RATE
    return (amplitude * np.exp(2j * np.pi * offset_hz * time)).astype(np.complex64)


def test_preview_averages_in_power_and_holds_the_peak():
    offset = 150_000
    iq = np.concatenate((tone(offset, .1), tone(offset, 1)))
    history = preview(Capture("stepped tone", RATE, iq))
    peak = peak_index(history.frequency_hz, history.max_hold_db, -200_000, 200_000)

    assert history.frequency_hz[peak] == offset
    high_db = history.power_db[1, peak]
    assert high_db - history.power_db[0, peak] == pytest.approx(20, abs=1e-4)
    assert history.average_db[peak] == pytest.approx(high_db + 10 * np.log10(.505), abs=1e-4)
    assert history.max_hold_db[peak] == pytest.approx(high_db)
    measured = measure_band(history, 0, offset - 10_000, offset + 10_000)
    assert measured.power_dbfs == pytest.approx(-20, abs=.001)
    assert measured.occupied_hz == pytest.approx(3000)


def test_band_measurements_handle_flat_silent_and_empty_bands():
    history = preview(Capture("silence", RATE, np.zeros(FFT_SIZE, dtype=np.complex64)))
    assert np.isneginf(measure_band(history, 0, -5_000, 5_000).power_dbfs)
    assert measure_band(history, 0, -5_000, 5_000).occupied_hz is None
    assert measure_band(history, 0, 1, 999) is None

    density = np.full_like(history.power_linear, 1e-7)
    flat = replace(history, power_linear=density, power_db=10 * np.log10(density))
    assert measure_band(flat, 0, 0, 0).occupied_hz is None
    measured = measure_band(flat, 0, -49_000, 50_000)
    assert measured.power_dbfs == pytest.approx(-20, abs=1e-5)
    assert measured.occupied_hz == pytest.approx(100_000)


def test_preview_rejects_iq_that_cannot_produce_finite_power():
    capture = Capture("invalid scale", RATE, np.full(FFT_SIZE, 1e30, dtype=np.complex64))
    with pytest.raises(ValueError, match="numeric range"):
        preview(capture)


def test_failed_export_preserves_the_previous_file(tmp_path):
    capture = Capture("tone", RATE, tone(100_000, .5))
    history = preview(capture)
    destination = tmp_path / "trace.csv"
    destination.write_bytes(b"previous export")

    with pytest.raises(ValueError):
        write_trace_csv(destination, capture, history, "max_hold", history.max_hold_db[:-1])

    assert destination.read_bytes() == b"previous export"
    assert list(tmp_path.iterdir()) == [destination]


def test_wideband_controls_share_the_displayed_trace(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PyQt6.QtWidgets")
    pytest.importorskip("pyqtgraph")
    from signal_processing.ui.demo_app import plot_widget
    from signal_processing.ui.wideband_page import WidebandPage

    app = qt.QApplication.instance() or qt.QApplication([])
    page = WidebandPage(plot_widget)
    page.show()
    app.processEvents()

    try:
        first = Capture("two tones", RATE, tone(-125_000, .25) + tone(125_000, .5), start_sample=100)
        first_spectrum = preview(first)
        page._display(first, first_spectrum, reset=True, demo=False)
        page.find_peak.click()
        assert page.marker.value() == pytest.approx(.125)
        page.set_reference.click()
        page.marker.setValue(-.125)
        assert "-250.000 kHz / -6.0 dB" in page.marker_readout.text()
        assert page.region.getRegion() == pytest.approx((-.18, .18))

        page.enable_limit.setChecked(True)
        page.limit_level.setValue(-35)
        assert "Pass" in page.limit_readout.text()
        page.limit_level.setValue(-40)
        assert "Fail" in page.limit_readout.text()
        page.region.setRegion((-.135, -.115))
        assert "Pass" in page.limit_readout.text()
        assert "-12.04 dBFS" in page.band_readout.text()

        page.trace_mode.setCurrentIndex(page.trace_mode.findData("max_hold"))
        second = Capture("later", RATE, tone(-125_000, .25), start_sample=10_000)
        second_spectrum = preview(second)
        page._display(second, second_spectrum, reset=False, demo=False)
        np.testing.assert_array_equal(page.curve.yData, np.maximum(first_spectrum.max_hold_db,
                                                                  second_spectrum.max_hold_db))
        page.reset_hold.click()
        np.testing.assert_array_equal(page.curve.yData, second_spectrum.max_hold_db)

        destination = tmp_path / "trace.csv"

        def choose_path(*_):
            page._display(first, first_spectrum, reset=True, demo=False)
            return str(destination), "CSV (*.csv)"

        monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", choose_path)
        page.export.click()
        with destination.open(newline="", encoding="utf-8") as file:
            records = list(csv.DictReader(file))
        assert len(records) == FFT_SIZE
        assert records[0]["rf_frequency_hz"] == ""
        assert records[0]["trace_mode"] == "max_hold"
        assert records[0]["hold_start_sample"] == "10000"
        np.testing.assert_array_equal([float(record["psd_dbfs_per_hz"]) for record in records],
                                      second_spectrum.max_hold_db)
        assert not page.marker.isVisible()
        assert not page.reference_marker.isVisible()
    finally:
        page.shutdown()
        page.close()
