"""Run the recorded and synthetic examples used by the SignalX demo console."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from fractions import Fraction
from os import environ
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.fft import fft, fftfreq, fftshift

from signal_processing.classification.receiver import (
    LTE_MIN_MS,
    LTE_RATES,
    Classification,
    WaveformClassifier,
)
from signal_processing.classification.waveform_features import SAMPLE_RATE, WINDOW
from signal_processing.core import IQBlock, StreamInfo
from signal_processing.detection.profiles import create_ota_capture_pipeline
from signal_processing.lte.sib1_ota import SIB1Decode, central_lte_iq, decode_sib1
from signal_processing.lte.synth import waveform
from signal_processing.lte.turbo import is_srsran_available
from signal_processing.ui.lte_pipeline_inspector import LTEStepInspector, Step3Result, Step8Result
from signal_processing.ui.smoke_runner import SmokeConfig, inspect_smoke_dataset, run_smoke_record

if TYPE_CHECKING:
    from signal_processing.ui.wideband_data import Capture

ROOT = Path(__file__).resolve().parents[2]
LTE_FILE = ROOT / "data/lte_samples/f1860_s1.92_1s_strong.cf32"
WAVEFORMS = ROOT / "output/waveform_classifier"
MODULATION_RATES = (SAMPLE_RATE, *LTE_RATES)
LTE_FILE_RATES = (*LTE_RATES, 3_840_000, 7_680_000, 15_360_000, 23_040_000, 30_720_000)
DETECTOR_RECORDS = (
    ("Sequential bursts", "sequential"),
    ("Overlapping emitters", "overlap_separated"),
    ("Bursts in correlated noise", "correlated_noise"),
    ("Short bursts", "short_bursts"),
    ("Noise-only control", "noise_only"),
)
MODULATIONS = (
    ("BPSK", "bpsk"),
    ("QPSK", "qpsk"),
    ("8-PSK", "8psk"),
    ("Binary FSK", "2fsk"),
    ("GMSK", "gmsk"),
    ("16-QAM (legacy model)", "16qam"),
    ("Noise-only control", "noise"),
)


@dataclass(frozen=True)
class SpectrumHistory:
    frequency_mhz: np.ndarray
    time_edges_ms: np.ndarray
    power_db: np.ndarray
    color_levels: tuple[float, float] | None = None
    initial_row: int | None = None
    initial_trace: np.ndarray | None = None
    trace_name: str = "Selected row"
    display_source: str = "Channel FFT"


@dataclass(frozen=True)
class LTEExample:
    source_name: str
    rate: int
    history: SpectrumHistory
    pss: Step3Result | None
    constellation: tuple[np.ndarray, np.ndarray] | None
    decision: Classification | None = None
    sib: Step8Result | None = None
    center_mhz: float | None = None
    ota_sib1: tuple[SIB1Decode, ...] = ()
    capture: Capture | None = None
    sib1_status: str = "A CRC-verified PBCH and MIB are required before SIB1 decoding."


def _spectrum_history(iq, rate):
    size = min(512, len(iq))
    if size < 4:
        raise ValueError("Select a window containing at least four IQ samples.")
    frames = len(iq) // size
    frames_per_row = max(1, (frames + 249) // 250)
    rows = frames // frames_per_row
    row_samples = frames_per_row * size
    window = np.hanning(size).astype(np.float32)
    spectra = fft(iq[:rows * row_samples].reshape(rows, frames_per_row, size) * window, axis=-1)
    power = np.square(np.abs(spectra)) / (rate * np.square(window).sum())
    decibels = 10 * np.log10(np.maximum(fftshift(power.mean(axis=1), axes=-1), 1e-20))
    frequencies = fftshift(fftfreq(size, d=1 / rate)) / 1e6
    edges = np.arange(rows + 1) * row_samples * (1000 / rate)
    return SpectrumHistory(frequencies, edges, decibels)


def aligned_spectrum(selection):
    """Reuse the precise FFT bins, colors, and time grid the operator selected."""
    from signal_processing.ui.wideband_data import inspect_selection, waterfall_levels

    source = selection.history
    if source is None:
        return None
    bins = (source.frequency_hz >= selection.lower_hz) & (source.frequency_hz <= selection.upper_hz)
    if np.count_nonzero(bins) >= 2:
        row = int(np.searchsorted(source.row_times_ms, selection.time_ms, side="right") - 1)
        trace = selection.trace_db[bins] if selection.trace_db is not None else None
        return SpectrumHistory(source.frequency_hz[bins] / 1e6, source.row_times_ms, source.power_db[:, bins],
                               waterfall_levels(source), row, trace, selection.trace_name, "Wideband FFT")

    # A sub-bin selection needs its own FFT to show frequency detail. Keep
    # its coordinates relative to the original source and show the lookback.
    channel = inspect_selection(replace(selection, time_ms=0.0))
    original_ms = selection.source.start_sample * 1000 / selection.source.rate_hz
    channel_ms = channel.start_sample * 1000 / channel.rate_hz
    history = _spectrum_history(channel.iq, channel.rate_hz)
    times = history.time_edges_ms + channel_ms - original_ms
    row = int(np.searchsorted(times, selection.time_ms, side="right") - 1)
    center_mhz = (selection.lower_hz + selection.upper_hz) / 2e6
    return replace(history, frequency_mhz=history.frequency_mhz + center_mhz, time_edges_ms=times,
                   initial_row=row, display_source="Narrow-band FFT")


def _read_iq(path, count, *, start_sample=0):
    if path.suffix.lower() == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.ndim != 1 or not np.iscomplexobj(array):
            raise ValueError("Choose a one-dimensional NumPy file containing complex IQ samples.")
        iq = np.asarray(array[start_sample:start_sample + count], dtype=np.complex64)
    elif path.suffix.lower() == ".cf32":
        dtype = np.dtype("<c8")
        if path.stat().st_size % dtype.itemsize:
            raise ValueError("The file does not contain complete little-endian complex64 samples.")
        iq = np.fromfile(path, dtype=dtype, offset=start_sample * dtype.itemsize, count=count)
    else:
        raise ValueError("Choose a .cf32 or .npy recording.")
    if not np.isfinite(iq).all():
        raise ValueError("The selected IQ window contains NaN or infinite samples.")
    return iq


def lte_example(path=LTE_FILE, rate=1_920_000, *, center_mhz=None):
    """Analyze at most one second of an LTE recording."""
    if rate not in LTE_FILE_RATES:
        raise ValueError("Choose a supported LTE file sample rate.")
    wide = rate not in LTE_RATES
    iq = _read_iq(path, rate // 4 if wide else rate)
    return _analyze_lte_iq(iq, rate, path.name, center_mhz)


def spectrum_selection(capture, *, try_lte, history=None, bandwidth_hz=None):
    """Inspect just the selected IQ, using LTE synchronization when its band fits."""
    center_mhz = None if capture.center_hz is None else capture.center_hz / 1e6
    if try_lte and capture.rate_hz >= 1_920_000 and len(capture.iq) >= capture.rate_hz * LTE_MIN_MS // 1000:
        iq = capture.iq[:capture.rate_hz // 4] if capture.rate_hz not in LTE_RATES else capture.iq
        result = _analyze_lte_iq(iq, capture.rate_hz, capture.name, center_mhz,
                                 history=history, bandwidth_hz=bandwidth_hz)
        return replace(result, capture=capture)
    return LTEExample(capture.name, capture.rate_hz, history or _spectrum_history(capture.iq, capture.rate_hz),
                      None, None, center_mhz=center_mhz, capture=capture)


def _analyze_lte_iq(iq, rate, source_name, center_mhz, *, history=None, bandwidth_hz=None):
    if len(iq) < rate * LTE_MIN_MS // 1000:
        raise ValueError(f"LTE analysis requires at least {LTE_MIN_MS} ms of IQ samples.")
    wide = rate not in LTE_RATES
    center_rate = 1_920_000 if wide else rate
    center_iq = central_lte_iq(iq, rate) if wide else iq
    decision = WaveformClassifier().classify_iq(center_iq, center_rate, capture_id=source_name, profile="lte")
    inspector = LTEStepInspector(center_rate)
    # Align diagnostic views to the production receiver's verified PBCH epoch.
    mib = decision.lte_mib
    diagnostic_start = 0
    if mib:
        position = mib["input_frame_start"]
        diagnostic_start = max(0, position["numerator"] // position["denominator"] - 1920)
    prepared = inspector.inspect_step2_preprocessing(center_iq[diagnostic_start:diagnostic_start + 80_000])
    pss = inspector.inspect_step3_pss(prepared.raw_iq_filtered)
    sss = inspector.inspect_step4_sss(prepared.raw_iq_filtered, pss)
    constellation = None
    if mib and sss.detected_pci == mib["pci"]:
        slot = inspector.inspect_step5_slot_grid(prepared.raw_iq_filtered, pss, sss)
        channel = inspector.inspect_step6_channel(slot, sss)
        constellation = (channel.soft_symbols_i, channel.soft_symbols_q)
    sib1 = ()
    sib1_status = "A CRC-verified PBCH and MIB are required before SIB1 decoding."
    if mib:
        mib_fields = mib["mib"]
        occupied = mib_fields["downlink_resource_blocks"] * 180_000
        if rate < mib_fields["downlink_bandwidth_hz"] or (bandwidth_hz is not None and bandwidth_hz < occupied):
            sib1_status = (f"This selection lacks the full {mib_fields['downlink_resource_blocks']}-RB downlink. "
                           "SIB1 needs wideband IQ covering the cell's control and data channels.")
        elif mib["antenna_ports"] not in (1, 2) or mib_fields["phich_duration"] != "normal":
            sib1_status = "The SIB1 decoder requires normal PHICH and one or two LTE transmit ports."
        else:
            sib1_status = "No CRC-verified SIB1 decoded in the selected IQ window."
            sib1_mib = mib
            if center_rate != 1_920_000:
                # The full-band decoder expects the PBCH anchor on a 1.92 MS/s grid.
                start = Fraction(**mib["input_frame_start"]) * Fraction(1_920_000, center_rate)
                sib1_mib = {**mib, "input_frame_start": {"numerator": start.numerator,
                                                       "denominator": start.denominator}}
            try:
                sib1 = decode_sib1(iq, rate, sib1_mib)
            except ModuleNotFoundError as exc:
                if not (exc.name or "").startswith("pycrate"):
                    raise
                sib1_status = "SIB1 parsing requires pycrate. Install the sib1 extra to enable it."
            if sib1:
                sib1_status = "CRC-24A passed. SIB1 fields decoded from this selection."
    return LTEExample(source_name, rate, history or _spectrum_history(iq, rate), pss, constellation,
                      decision=decision, center_mhz=center_mhz, ota_sib1=sib1, sib1_status=sib1_status)


@dataclass(frozen=True)
class ChannelDetection:
    source: Capture
    captures: tuple
    noise_power: float | None
    display_samples: np.ndarray
    display_magnitude: np.ndarray
    reference_error: str | None = None
    snapshot_offset_ms: float = 0.0


def detect_channel(capture):
    """Detect bursts against a measured reference from the isolated snapshot."""
    stream = StreamInfo("selected-channel", capture.name, capture.rate_hz, capture.center_hz)
    step = max(1, (len(capture.iq) + 4095) // 4096)
    indices = np.arange(0, len(capture.iq), step, dtype=np.int64)
    magnitude = np.maximum.reduceat(np.abs(capture.iq), indices)
    window_us = max(400, 16e6 / capture.rate_hz)
    window = round(capture.rate_hz * (window_us / 1e6))
    count = len(capture.iq) // window
    if count < 20:
        return ChannelDetection(capture, (), None, indices, magnitude,
                                "The snapshot is too short to estimate the channel background.")

    frames = capture.iq[:count * window].reshape(count, window)
    powers = (np.einsum("ij,ij->i", frames.real, frames.real, dtype=np.float64)
              + np.einsum("ij,ij->i", frames.imag, frames.imag, dtype=np.float64))
    # A contiguous quiet stretch preserves filter-colored noise and avoids
    # biasing the reference by cherry-picking individual low-power windows.
    reference_windows = min(64, max(20, count // 8))
    running = np.convolve(powers, np.ones(reference_windows), mode="valid")
    first = int(np.argmin(running)) * window
    quiet = capture.iq[first:first + reference_windows * window]
    try:
        pipeline = create_ota_capture_pipeline(stream, quiet, pulse_window_us=window_us,
                                               enable_feature_analysis=True)
    except ValueError as error:
        return ChannelDetection(capture, (), None, indices, magnitude,
                                f"The channel background could not be estimated. {error}")

    captures = []
    try:
        for sequence, start in enumerate(range(0, len(capture.iq), 4096)):
            block = IQBlock(stream, sequence, start, None, capture.iq[start:start + 4096])
            captures.extend(pipeline.process_block(block))
        captures.extend(pipeline.flush())
        noise = pipeline.noise_estimator.noise_power_linear
    finally:
        pipeline.shutdown(drain=True, timeout=10)
    return ChannelDetection(capture, tuple(captures), noise, indices, magnitude)


def detector_example(scenario):
    if scenario == "correlated_noise":
        records = inspect_smoke_dataset(ROOT / "detector_dataset_complete")
        record = next(record for record in records if record.record_id == "rec_000410")
        profile = "online_ar1"
    else:
        records = inspect_smoke_dataset(ROOT / "detector_smoke314")
        record = next(record for record in records if record.scenario == scenario)
        profile = "online_gaussian"
    return run_smoke_record(record, SmokeConfig(detector_profile=profile))


def sib1_example():
    """Exercise native FEC and parsing on the inspector's synthetic payload."""
    if not is_srsran_available():
        raise RuntimeError("The srsRAN native FEC library is unavailable")
    iq = waveform(pci=42, ports=2, frames=4, rate=2_000_000.0,
                  onset=400, cfo=0, snr_db=20)
    inspection = LTEStepInspector().process_full_inspection(iq, sample_rate_hz=2_000_000.0, synthetic_sib1=True)
    result = inspection.step8
    if result is None or not result.has_sib1 or not result.crc24a_valid:
        raise RuntimeError("The synthetic SIB1 round trip did not pass CRC-24A")
    channel = inspection.step6
    return LTEExample("Synthetic SIB1 payload", 2_000_000, _spectrum_history(iq, 2_000_000),
                      inspection.step3, (channel.soft_symbols_i, channel.soft_symbols_q), sib=result)


def modulation_example(label):
    """Run a saved checkpoint on a synthetic reference window."""
    corpus = WAVEFORMS / "qualified_routes"
    checkpoint = "qualified_routes" if label == "16qam" else "positive_snr_release"
    if label == "noise":
        rng = np.random.default_rng(42)
        iq = (rng.standard_normal(WINDOW) + 1j * rng.standard_normal(WINDOW)).astype(np.complex64)
        start = 0
        row = dict(label=label, source="Seeded Gaussian noise", parent="noise-control")
    else:
        with (corpus / "manifest.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if row["label"] == label and row["snr_db"] == 15:
                    break
            else:
                raise ValueError(f"No demo window for {label}")
        dtype = np.dtype("<c8")
        start = row["index"] * WINDOW
        iq = np.fromfile(corpus / "iq.cf32", dtype=dtype, offset=start * dtype.itemsize, count=WINDOW)
    classifier = WaveformClassifier(WAVEFORMS / checkpoint / "model.joblib")
    decision = classifier.classify_iq(
        iq, 1_000_000, start_sample=start, capture_id=row["parent"], profile="standalone",
    )
    row.update(checkpoint=checkpoint, rate=SAMPLE_RATE)
    return row, iq, decision


def classify_recording(path, rate):
    """Classify the first supported standalone window in a local recording."""
    configured = environ.get("SIGNALX_AMC_CHECKPOINT")
    checkpoint = Path(configured) if configured else WAVEFORMS / "positive_snr_release" / "model.joblib"
    classifier = WaveformClassifier(checkpoint)
    count = classifier.capture_samples(rate, profile="standalone")
    if count is None:
        raise ValueError("Choose a recording sampled at 1, 1.92 or 2 MS/s.")
    iq = _read_iq(path, count)
    minimum = classifier.minimum_standalone_samples if classifier.uses_ota_features else count
    if len(iq) < minimum:
        raise ValueError(f"Modulation analysis needs at least {minimum:,} contiguous IQ samples.")
    decision = classifier.classify_iq(iq, rate, capture_id=path.name, profile="standalone")
    return dict(label=None, source="Local recording", parent=path.name, checkpoint=checkpoint.parent.name, rate=rate), iq, decision


def qualification_evidence():
    """Read measured replay results from the corresponding local run artifacts."""
    base = ROOT / "output/realtime_targets_20261118/idle_host"
    rows = []
    for filename, label in (("lte", "LTE decoding"), ("adaptive", "Adaptive capture"),
                            ("no_cell", "LTE no-cell search")):
        path = base / f"{filename}.json"
        if not path.is_file():
            rows.append((label, "Artifact unavailable", "", "", "", ""))
            continue
        evidence = json.loads(path.read_text(encoding="utf-8"))
        if filename == "no_cell":
            p99 = evidence["latency_ms_p99"]
            maximum = evidence["maximum_latency_ms"]
            samples = evidence["processed_samples"]
            expired = evidence["replay_expired_samples"]
            dropped = evidence["queue_dropped_samples"]
        else:
            p99 = evidence["latency_ms_percentiles"][-1]
            samples = evidence["runner"]["processed_samples"]
            dropped = evidence["runner"]["queue_dropped_samples"]
            if filename == "lte":
                expired = evidence["replay"]["expired_samples"]
                maximum = evidence["max_latency_ms"]
            else:
                expired = evidence["source"]["expired_samples"]
                maximum = evidence["maximum_latency_ms"]
        rows.append((label, f"{samples:,}", f"{expired:,} / {dropped:,}",
                     f"{p99:.2f} ms", f"{maximum:.2f} ms",
                     f'{evidence["eof_tail_latency_ms"]:.2f} ms'))
    return rows
