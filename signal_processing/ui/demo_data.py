"""Run the recorded and synthetic examples used by the SignalX demo console."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.fft import fft, fftfreq, fftshift

from signal_processing.classification.receiver import (
    LTE_RATES,
    Classification,
    WaveformClassifier,
    observation_samples,
)
from signal_processing.classification.waveform_features import SAMPLE_RATE, WINDOW
from signal_processing.lte.synth import waveform
from signal_processing.lte.turbo import is_srsran_available
from signal_processing.ui.lte_pipeline_inspector import LTEStepInspector, Step3Result, Step8Result
from signal_processing.ui.smoke_runner import SmokeConfig, inspect_smoke_dataset, run_smoke_record

ROOT = Path(__file__).resolve().parents[2]
LTE_FILE = ROOT / "data/lte_samples/f1860_s1.92_1s_strong.cf32"
WAVEFORMS = ROOT / "output/waveform_classifier"
MODULATION_RATES = (SAMPLE_RATE, *LTE_RATES)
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


@dataclass(frozen=True)
class LTEExample:
    source_name: str
    rate: int
    history: SpectrumHistory
    pss: Step3Result
    constellation: tuple[np.ndarray, np.ndarray] | None
    decision: Classification | None = None
    sib: Step8Result | None = None
    center_mhz: float | None = None


def _spectrum_history(iq, rate):
    size = 512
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
    if rate not in LTE_RATES:
        raise ValueError("Choose a recording sampled at 1.92 or 2 MS/s.")
    iq = _read_iq(path, rate)
    if len(iq) < rate * 80 // 1000:
        raise ValueError("LTE analysis requires at least 80 ms of IQ samples.")
    decision = WaveformClassifier().classify_iq(iq, rate, capture_id=path.name, profile="lte")
    inspector = LTEStepInspector(rate)
    # Align diagnostic views to the production receiver's verified PBCH epoch.
    mib = decision.lte_mib
    diagnostic_start = 0
    if mib:
        position = mib["input_frame_start"]
        diagnostic_start = max(0, position["numerator"] // position["denominator"] - 1920)
    prepared = inspector.inspect_step2_preprocessing(iq[diagnostic_start:diagnostic_start + 80_000])
    pss = inspector.inspect_step3_pss(prepared.raw_iq_filtered)
    sss = inspector.inspect_step4_sss(prepared.raw_iq_filtered, pss)
    constellation = None
    if mib and sss.detected_pci == mib["pci"]:
        slot = inspector.inspect_step5_slot_grid(prepared.raw_iq_filtered, pss, sss)
        channel = inspector.inspect_step6_channel(slot, sss)
        constellation = (channel.soft_symbols_i, channel.soft_symbols_q)
    return LTEExample(path.name, rate, _spectrum_history(iq, rate), pss, constellation,
                      decision=decision, center_mhz=center_mhz)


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
    inspection = LTEStepInspector().process_full_inspection(iq, sample_rate_hz=2_000_000.0)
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
    count = observation_samples(rate, profile="standalone")
    if count is None:
        raise ValueError("Choose a recording sampled at 1, 1.92 or 2 MS/s.")
    iq = _read_iq(path, count)
    if len(iq) != count:
        raise ValueError(f"Modulation analysis needs at least {count:,} contiguous IQ samples.")
    checkpoint = "positive_snr_release"
    classifier = WaveformClassifier(WAVEFORMS / checkpoint / "model.joblib")
    decision = classifier.classify_iq(iq, rate, capture_id=path.name, profile="standalone")
    return dict(label=None, source="Local recording", parent=path.name, checkpoint=checkpoint, rate=rate), iq, decision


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
