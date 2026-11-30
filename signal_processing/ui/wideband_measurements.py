"""Measurements and export of the spectra displayed in Wideband."""

import csv
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from signal_processing.core import PSDResult
from signal_processing.features.bandwidth import BandwidthFeatureExtractor
from signal_processing.ui.wideband_data import Capture, Spectrum

_BANDWIDTH = BandwidthFeatureExtractor()


@dataclass(frozen=True)
class _PSDObservation:
    spectrum: PSDResult

    def psd(self):
        return self.spectrum


@dataclass(frozen=True)
class BandMeasurement:
    power_dbfs: float
    occupied_hz: float | None


def _bins_in_span(frequency_hz, lower_hz, upper_hz):
    start = int(np.searchsorted(frequency_hz, lower_hz))
    stop = int(np.searchsorted(frequency_hz, upper_hz, side="right"))
    return slice(start, stop)


def peak_index(frequency_hz, power_db, lower_hz, upper_hz):
    """Find the strongest plotted bin in the requested span."""
    bins = _bins_in_span(frequency_hz, lower_hz, upper_hz)
    levels = power_db[bins]
    return bins.start + int(np.argmax(levels)) if levels.size else None


def measure_band(history: Spectrum, row, lower_hz, upper_hz):
    """Integrate the selected row at the centers of bins within the band."""
    frequency_hz = history.frequency_hz
    bins = _bins_in_span(frequency_hz, lower_hz, upper_hz)
    density = history.power_linear[row, bins]
    if not density.size:
        return None

    bin_width = frequency_hz[1] - frequency_hz[0]
    power = float(density.sum(dtype=np.float64) * bin_width)
    if power == 0:
        return BandMeasurement(float("-inf"), None)

    psd = PSDResult(frequency_hz[bins], density, history.power_db[row, bins])
    occupied = _BANDWIDTH.extract(_PSDObservation(psd)).features["bandwidth.occupied_99_hz"]
    return BandMeasurement(10 * np.log10(power), occupied.value if occupied.valid else None)


def write_trace_csv(path: Path, capture: Capture, history: Spectrum, mode, power_db, *,
                    row=None, hold_start_sample=None):
    """Write one row per bin with the trace's source and time coordinates."""
    snapshot_end = capture.start_sample + round(history.row_times_ms[-1] * capture.rate_hz / 1000)
    row_start = None if row is None else capture.start_sample + round(
        history.row_times_ms[row] * capture.rate_hz / 1000)
    metadata = (f"Capture: {capture.name}", mode, capture.rate_hz, capture.start_sample,
                snapshot_end, row_start, hold_start_sample)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "trace.csv"
        with temporary.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(("frequency_offset_hz", "rf_frequency_hz", "psd_dbfs_per_hz",
                             "source", "trace_mode", "sample_rate_hz", "snapshot_start_sample",
                             "snapshot_end_sample_exclusive", "row_start_sample", "hold_start_sample"))
            for offset, level in zip(history.frequency_hz, power_db, strict=True):
                rf_hz = None if capture.center_hz is None else capture.center_hz + offset
                writer.writerow((offset, rf_hz, float(level), *metadata))
        temporary.replace(path)
