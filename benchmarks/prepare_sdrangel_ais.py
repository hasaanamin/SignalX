"""Extract CRC-confirmed GMSK bursts and measured SNR from the SDRangel AIS recording."""

import argparse
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from zlib import crc32

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import firwin, resample_poly

SOURCE_RATE = 250_000
RATE = 50_000
BAUD = 9600
OBSERVATION = 1024
FLAG = np.array([0, 1, 1, 1, 1, 1, 1, 0], dtype=bool)


def checksum(bits):
    dest = []
    ones = 0
    for bit in bits:
        if ones == 5:
            if bit:
                return False
            ones = 0
            continue
        ones = ones + 1 if bit else 0
        dest.append(bit)
    if len(dest) < 104 or len(dest) % 8:
        return False
    state = 0xFFFF
    for byte in np.packbits(dest, bitorder="little"):
        state ^= int(byte)
        for _ in range(8):
            state = (state >> 1) ^ (0x8408 if state & 1 else 0)
    return state == 0xF0B8


def confirm_packet(iq, onset, end):
    begin, stop = max(0, onset - 210), min(len(iq), end + 210)
    phase = np.angle(iq[begin + 1:stop] * iq[begin:stop - 1].conj())
    if len(phase) < 620:
        return None
    phase = uniform_filter1d(phase, 3)
    ticks = np.arange(0, len(phase) - 6, RATE / BAUD)
    time = np.arange(len(phase))
    offsets = np.arange(16)[:, None] * (RATE / BAUD / 16)
    aligned = np.interp((ticks + offsets).ravel(), time, phase).reshape(len(offsets), -1)
    centers = np.mean(aligned, axis=1, keepdims=True)
    signs = aligned >= centers
    nrzi = signs[:, 1:] == signs[:, :-1]
    flags = np.all(np.lib.stride_tricks.sliding_window_view(nrzi, 8, axis=1) == FLAG, axis=2)
    for bits, found, offset in zip(nrzi, flags, offsets[:, 0]):
        locations = np.flatnonzero(found)
        for a, b in zip(locations[:-1], locations[1:]):
            if checksum(bits[a + 8:b]):
                packet_start = begin + int(ticks[max(0, a - 21)] + offset)
                packet_end = begin + int(ticks[b + 7] + offset)
                return packet_start, packet_end
    return None


def detections(iq):
    width = 64
    blocks = iq[:len(iq) // width * width].reshape(-1, width)
    power = np.square(np.abs(blocks)).mean(axis=1)
    noise = float(np.quantile(power, .40))
    if noise <= 0:
        return
    active = uniform_filter1d(power, 5) >= 1.37 * noise
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    seen = set()
    for start, end in edges.reshape(-1, 2):
        if not 11 <= end - start <= 115:
            continue
        confirmed = confirm_packet(iq, start * width, end * width)
        if confirmed is None:
            continue
        first, last = confirmed
        if (first // 128, last // 128) in seen or last - first < OBSERVATION:
            continue
        seen.add((first // 128, last // 128))
        local = power[max(0, start - 20):max(0, start - 4)]
        floor = float(np.median(local)) if len(local) >= 8 else noise
        total = float(np.square(np.abs(iq[first:last])).mean())
        if total > floor > 0:
            middle = (first + last - OBSERVATION) // 2
            yield iq[middle:middle + OBSERVATION].copy(), middle, 10 * np.log10((total - floor) / floor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seconds", default=450, type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bins = np.arange(SOURCE_RATE)
    shifters = [np.exp(-2j * np.pi * direction * 25_000 / SOURCE_RATE * bins).astype(np.complex64)
                for direction in (-1, 1)]
    lowpass = firwin(121, 12_000, fs=SOURCE_RATE).astype(np.float32)
    out, times, levels, channels = [], [], [], []
    with ZipFile(args.archive) as archive:
        entries = [item for item in archive.namelist() if item.lower().endswith(".sdriq")]
        if len(entries) != 1:
            raise ValueError("Expected one published SDRangel AIS recording")
        with archive.open(entries[0]) as file:
            header = file.read(32)
            rate, frequency, timestamp, bits, _, crc = struct.unpack("<IQQIII", header)
            if (rate, frequency, bits) != (SOURCE_RATE, 162_000_000, 24) or crc32(header[:28]) != crc:
                raise ValueError("Unexpected AIS capture metadata or header checksum")
            print("Recorded sample rate", rate, "center", frequency, "timestamp", timestamp, flush=True)
            for second in range(args.seconds):
                raw = file.read(SOURCE_RATE * 8)
                if len(raw) < SOURCE_RATE * 8:
                    break
                values = np.frombuffer(raw, dtype="<i4").reshape(-1, 2).astype(np.float32)
                iq = (values[:, 0] + 1j * values[:, 1]) / 2.**23
                for channel, rotation in enumerate(shifters):
                    filtered = resample_poly(iq * rotation, up=1, down=5, window=lowpass)
                    for burst, offset, snr in detections(filtered):
                        out.append(burst)
                        times.append(second * RATE + offset)
                        levels.append(snr)
                        channels.append(channel)
                if second % 30 == 29:
                    print(second + 1, "seconds inspected", len(out), "CRC-confirmed observations", flush=True)
    if not out:
        raise ValueError("The filter and packet check did not find an AIS observation")
    np.savez(args.output / "ais_gmsk.npz", iq=np.stack(out), sample=times, measured_snr_db=levels,
             channel=channels, sample_rate=RATE)
    with args.archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(archive_sha256=digest, capture=entries[0], seconds=second + 1, measured_snr_db={
        str(int(k)): v for k, v in sorted(Counter(2 * np.round(np.array(levels) / 2).astype(int)).items())})
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
