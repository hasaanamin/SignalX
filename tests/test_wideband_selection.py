import numpy as np
import pytest

from signal_processing.channelization import isolate_band
from signal_processing.classification.waveform_features import extract
from signal_processing.ui.wideband_data import ChannelAnalyzer, example, preview


def test_channelization_preserves_selected_signal_and_rejects_adjacent_signal():
    source_rate = 5_000_000
    target_rate = 1_000_000
    time = np.arange(50_000) / source_rate
    wanted = np.exp(2j * np.pi * 850_000 * time)
    interferer = 20 * np.exp(2j * np.pi * 1_600_000 * time)
    isolated, leading = isolate_band(wanted + interferer, source_rate, 620_000, 980_000, target_rate)
    expected = np.exp(2j * np.pi * 50_000 * (leading + np.arange(len(isolated))) / target_rate)
    np.testing.assert_allclose(isolated, expected, atol=.005, rtol=0)


def test_channelized_noise_uses_unattenuated_guard_for_noise_floor():
    rng = np.random.default_rng(73)
    iq = rng.standard_normal(50_000) + 1j * rng.standard_normal(50_000)
    isolated, _ = isolate_band(iq, 5_000_000, -180_000, 180_000, 1_000_000)
    guarded = extract(isolated[:8192], timing=False, noise_guard_hz=(133_200, 165_600))
    assert guarded[0] < 0


def test_selecting_lte_out_of_simultaneous_signals_yields_crc_verified_mib():
    capture = example()
    spectrum = preview(capture)
    time_row = np.searchsorted(spectrum.row_times_ms, 70) - 1
    powers = spectrum.power_db[time_row]
    for center in (-1_450_000, -650_000, 1_100_000):
        in_band = np.abs(spectrum.frequency_hz - center) < 60_000
        assert np.median(powers[in_band]) > np.median(powers) + 15
    result = ChannelAnalyzer().analyze(capture, 70, 450_000, 1_750_000)
    assert result.rate_hz == 1_920_000
    assert result.decision.demodulation_route == "lte"
    assert result.decision.pci == 42
    assert result.decision.lte_mib["crc_valid"]
    with pytest.raises(ValueError, match="earlier time"):
        ChannelAnalyzer().analyze(capture, 298, 450_000, 1_750_000)
