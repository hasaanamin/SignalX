"""Generate a central-six-resource-block LTE test signal with PSS, SSS and PBCH."""

from __future__ import annotations

import math
import threading

import numpy as np
from scipy.fft import ifft
from scipy.signal import resample_poly

from .bch import crc16, gold_sequence, rate_match_indices
from .pbch import CENTRAL_BINS, _crs, pbch_resources
from .sequences import SYNC_BINS, pss_sequence, sss_sequence

LTE_SAMPLE_RATES = (1_920_000, 2_000_000)
_DEFAULT_CHANNEL = np.array([1, .6 + .3j, -.2 + .7j, .5 - .4j])


def _pbch_slot(pci, ports, frame):
    # Preserve the reference demo's MIB fields while advancing SFN.
    sfn_msb = (234 + frame // 4) % 256
    payload = (1, 0, 0, 0, 0, 0, *((sfn_msb >> bit) & 1 for bit in range(7, -1, -1)),
               1, 1, 0, 1, 1, 0, 0, 0, 0, 1)
    checksum = crc16(payload)
    mask = {1: 0, 2: 0xFFFF, 4: 0x5555}[ports]
    bits = (*payload, *(((checksum ^ mask) >> bit) & 1 for bit in range(15, -1, -1)))
    register = sum(bits[-1 - index] << index for index in range(6))
    encoded = []
    for bit in bits:
        register = ((register << 1) | bit) & 0x7F
        encoded.extend((register & taps).bit_count() % 2 for taps in (0x6D, 0x4F, 0x57))
    matched = np.asarray(encoded, dtype=np.uint8)[rate_match_indices()] ^ gold_sequence(pci, 1920)
    quarter = frame % 4
    symbols = (1 - 2 * matched[quarter * 480:(quarter + 1) * 480].astype(float)).reshape(240, 2)
    qpsk = (symbols[:, 0] + 1j * symbols[:, 1]) / np.sqrt(2)

    grid = np.zeros((ports, 7, 72), dtype=complex)
    coordinates = tuple(pbch_resources(pci))
    if ports == 1:
        grid[0][coordinates] = qpsk
    else:
        pairs = ((0, 1, 0),) if ports == 2 else ((0, 2, 0), (1, 3, 2))
        for a, b, offset in pairs:
            first = np.arange(offset, 240, ports)
            diversity = np.zeros((2, 240), dtype=complex)
            diversity[0, first] = qpsk[first]
            diversity[0, first + 1] = qpsk[first + 1]
            diversity[1, first] = -qpsk[first + 1].conj()
            diversity[1, first + 1] = qpsk[first].conj()
            grid[a][coordinates], grid[b][coordinates] = diversity / np.sqrt(2)
    for port in range(ports):
        pilots = (((0, 0), (4, 3)), ((0, 3), (4, 0)), ((1, 3),), ((1, 0),))[port]
        for symbol, shift in pilots:
            grid[port, symbol, (pci + shift) % 6::6] = _crs(pci, symbol)
    return np.einsum("p,plk->lk", _DEFAULT_CHANNEL[:ports], grid)


def waveform(pci=42, *, ports=1, frames=4, rate=2_000_000, onset=431,
             cfo=0.0, snr_db=None, seed=771, first_frame=0):
    """Synthesize normal-CP FDD baseband for bench and loopback tests."""
    if not 0 <= pci <= 503 or ports not in (1, 2, 4):
        raise ValueError("LTE PCI must be within 0–503, with 1, 2 or 4 transmit ports")
    if rate not in LTE_SAMPLE_RATES or frames < 1 or onset < 0 or first_frame < 0:
        raise ValueError("Invalid LTE synthesis rate, frame count or position")
    if not math.isfinite(cfo) or (snr_db is not None and not math.isfinite(snr_db)):
        raise ValueError("SNR and carrier offset must be finite")

    rng = np.random.default_rng(seed)
    grid = np.zeros((frames, 140, 128), dtype=complex)
    shape = (frames, 140, 72)
    grid[:, :, CENTRAL_BINS] = ((2 * rng.integers(0, 2, shape) - 1) +
                                 1j * (2 * rng.integers(0, 2, shape) - 1)) / np.sqrt(2)
    grid[:, [5, 6, 75, 76], :] = 0
    pss = pss_sequence(pci % 3)
    for symbol, sequence in ((5, sss_sequence(pci, 0)), (6, pss),
                             (75, sss_sequence(pci, 1)), (76, pss)):
        grid[:, symbol, SYNC_BINS] = sequence
    for index in range(frames):
        grid[index, 7:14, :][:, CENTRAL_BINS] = _pbch_slot(pci, ports, first_frame + index)
    useful = ifft(grid, axis=-1) * np.sqrt(128)
    # Every seven OFDM symbols have one 10-sample CP and six 9-sample CPs.
    slots = useful.reshape(-1, 7, 128)
    first = np.concatenate((slots[:, 0, -10:], slots[:, 0, :]), axis=1)
    others = np.concatenate((slots[:, 1:, -9:], slots[:, 1:, :]), axis=-1)
    iq = np.concatenate((first, others.reshape(len(slots), -1)), axis=1).ravel()
    if rate == 2_000_000:
        iq = resample_poly(iq, 25, 24)
    power = float(np.mean(np.abs(iq) ** 2))
    iq = np.pad(iq, (onset, 0))
    if cfo:
        phase = (cfo * first_frame / 100) % 1.0
        iq *= np.exp(2j * np.pi * (phase + cfo * np.arange(len(iq)) / rate))
    if snr_db is not None:
        noise = np.sqrt(power / 2) * 10 ** (-snr_db / 20)
        iq += noise * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq)))
    return iq.astype(np.complex64)


class SyntheticLTEStreamSource:
    """Produce continuous test IQ in blocks independently of any receiver."""

    def __init__(self, pci=42, ports=2, snr_db=20.0, cfo_hz=0.0, block_size=16_384,
                 *, rate=2_000_000):
        if type(block_size) is not int or block_size < 1:
            raise ValueError("Synthesis block size must be a positive integer")
        self.pci, self.ports, self.snr_db, self.cfo_hz = pci, ports, snr_db, cfo_hz
        self.block_size, self.rate = block_size, rate
        self.current_frame = 0
        self._buffer = np.empty(0, dtype=np.complex64)
        self._lock = threading.Lock()

    def update_params(self, pci=None, ports=None, snr_db=None, cfo_hz=None):
        with self._lock:
            if pci is not None:
                self.pci = int(pci)
            if ports is not None:
                self.ports = int(ports)
            if snr_db is not None:
                self.snr_db = float(snr_db) if snr_db > -90 else None
            if cfo_hz is not None:
                self.cfo_hz = float(cfo_hz)

    def read_block(self):
        with self._lock:
            while len(self._buffer) < self.block_size:
                chunk = waveform(pci=self.pci, ports=self.ports, frames=4, rate=self.rate, onset=0,
                                 cfo=self.cfo_hz, snr_db=self.snr_db,
                                 seed=771 + self.current_frame, first_frame=self.current_frame)
                self.current_frame += 4
                self._buffer = np.concatenate((self._buffer, chunk))
            block = self._buffer[:self.block_size].copy()
            self._buffer = self._buffer[self.block_size:]
            return block
