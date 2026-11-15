"""Evaluate LTE classification, decode authorization, and MIB CRC separately."""

import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly

from generate_torchsig_detector_dataset import write_json
from signal_processing.classification.receiver import WaveformClassifier
from signal_processing.lte.pbch import PBCHDecoder
from tests.lte_pbch_fixture import waveform


def evaluate(path, seed):
    rng = np.random.default_rng(seed)
    classifier = WaveformClassifier()
    rows = []

    def assess(name, iq, rate, expected, *, expect_mib=False, **metadata):
        attempted_cells = []
        decode = PBCHDecoder.decode

        def track(decoder, grid, frame):
            attempted_cells.append(decoder.pci)
            return decode(decoder, grid, frame)

        origin = int(rng.integers(50_000, 500_000))
        before = perf_counter()
        with patch.object(PBCHDecoder, "decode", track):
            result = classifier.classify_iq(iq, rate, start_sample=origin, capture_id=name)
        elapsed = perf_counter() - before
        recovered = result.pci if result.waveform == "lte" else None
        crc_valid = bool(result.lte_mib and result.lte_mib["crc_valid"])
        gate_match = (not attempted_cells if expected is None else set(attempted_cells) == {expected})
        rows.append(dict(case=name, rate=rate, expected_pci=expected, recovered_pci=recovered,
                         crc_valid=crc_valid, pbch_attempts=len(attempted_cells), gate_match=gate_match,
                         match=(recovered == expected and gate_match and crc_valid == expect_mib),
                         elapsed_seconds=elapsed, decision=result.to_dict(), **metadata))

    for rate in (1_920_000, 2_000_000):
        for snr in (-5, 0, .5, 1, 2, 3, 5, 10):
            for rep in range(4):
                pci = int(rng.integers(0, 504))
                ports = (1, 2, 4, 2)[rep]
                cfo = float(rng.uniform(-35_000, 35_000))
                iq = waveform(pci, ports=ports, frames=10, rate=rate, onset=int(rng.integers(256, 6000)),
                              cfo=cfo, snr_db=snr, seed=int(rng.integers(2**32)))
                assess("lte_fixture", iq, rate, pci, expect_mib=True, snr_db=snr, ports=ports, cfo_hz=cfo)
        count = rate // 10
        for rep in range(4):
            white_noise = rng.standard_normal(count) + 1j * rng.standard_normal(count)
            assess("noise", white_noise.astype(np.complex64), rate, None)
            symbols = np.exp(1j * np.pi / 2 * rng.integers(4, size=(count // 140 + 3, 128)))
            symbols[:, :28] = symbols[:, -28:] = 0
            ofdm = np.fft.ifft(symbols, axis=1)
            with_prefix = np.column_stack((ofdm[:, -12:], ofdm)).ravel()[:count]
            assess("generic_ofdm", with_prefix.astype(np.complex64), rate, None)
            bits = np.exp(1j * np.pi / 2 * rng.integers(4, size=count // 16 + 1))
            qpsk = resample_poly(bits, 16, 1)[:count]
            assess("standalone_qpsk", qpsk.astype(np.complex64), rate, None)
            invalid = waveform(200 + rep, ports=2, frames=10, rate=rate, snr_db=15.,
                               seed=int(rng.integers(2**32)), corrupt_pbch=True)
            assess("corrupted_pbch", invalid, rate, 200 + rep)
    if path is not None:
        with path.open("rb") as record:
            iq = np.fromfile(record, dtype="<c8", count=1_920_000)
        assess("recorded_1860_mhz", iq, 1_920_000, 142, expect_mib=True, path=str(path))
    groups = {}
    for name in sorted({row["case"] for row in rows}):
        subset = [row for row in rows if row["case"] == name]
        groups[name] = {"cases": len(subset), "matches": sum(bool(row["match"]) for row in subset)}
    return dict(seed=seed, groups=groups, passed=all(row["match"] for row in rows), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--seed", type=int, default=11964)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    result = evaluate(args.recording, args.seed)
    write_json(args.output, result)
    print(result["groups"], flush=True)
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
