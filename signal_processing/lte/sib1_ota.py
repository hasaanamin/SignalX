"""Recover LTE FDD SIB1 from full-band IQ using a CRC-verified MIB.

Supports normal CP and PHICH, one or two CRS ports, and localized SI-RNTI
DCI 1A with the supported QPSK transport sizes.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, gcd
from pathlib import Path

import numpy as np
from scipy.fft import fft
from scipy.signal import resample_poly

from .bch import crc16, gold_sequence
from .pcfich import CFI_CODEWORDS, pcfich_reg_indices, pcfich_scrambling_sequence
from .pdcch import PERMUTATION, SI_RNTI, TBS_TABLE, dci_1a_riv_bits, decode_riv, viterbi_tail_biting
from .turbo import decode_pdsch_transport_block

_FFT_BY_RB = {6: 128, 15: 256, 25: 512, 50: 1024, 75: 1536, 100: 2048}
_PHICH_FACTOR = {"1/6": 1/6, "1/2": .5, "1": 1., "2": 2.}
_DCI_PAD_LENGTHS = {12, 14, 16, 20, 24, 26, 32, 40, 44, 56}


@dataclass(frozen=True)
class SIB1Decode:
    sfn: int
    cfi: int
    start_rb: int
    num_rbs: int
    rv: int
    payload_hex: str
    plmn_ids: tuple[str, ...]
    tracking_area_code: int
    cell_identity: int
    frequency_band: int
    crc_valid: bool = True


def _grid(iq, frame_start, sf, nfft, nrb, cfo):
    subframe_samples = 15 * nfft
    first = frame_start + sf * subframe_samples
    if first < 0 or first + subframe_samples > len(iq):
        return None
    positions = np.array([0, 138, 275, 412, 549, 686, 823] * 2) * nfft // 128
    positions[7:] += subframe_samples // 2
    cp = np.tile([10, *([9] * 6)], 2) * nfft // 128
    # Place the FFT inside the CP, allowing a narrowband-derived timing error.
    grid_index = positions[:, None] + cp[:, None] - max(1, nfft // 64) + np.arange(nfft)
    samples = iq[first + grid_index] * np.exp(-2j * np.pi * cfo * grid_index / (15_000 * nfft))
    carriers = np.r_[np.arange(-6*nrb, 0), np.arange(1, 6*nrb+1)] % nfft
    return fft(samples, axis=1)[:, carriers] / np.sqrt(nfft)


def _crs_channels(grid, pci, nrb, sf, ports):
    bins = np.arange(12 * nrb)
    symbols = (0, 4, 7, 11)
    x = np.arange(14)
    responses = []
    for port in range(ports):
        pilots = []
        for symbol in symbols:
            l = symbol % 7
            slot = 2 * sf + symbol // 7
            shift = (pci + 3 * (port ^ int(l == 4))) % 6
            indices = bins[shift::6]
            seed = (1 << 10) * (7 * (slot + 1) + l + 1) * (2 * pci + 1) + 2 * pci + 1
            gold = gold_sequence(seed, 440).reshape(-1, 2)[110-nrb:110+nrb].astype(float)
            reference = ((1-2*gold[:, 0]) + 1j*(1-2*gold[:, 1])) / np.sqrt(2.)
            pilots.append(np.interp(bins, indices, grid[symbol, indices] / reference))
        pilots = np.asarray(pilots)
        responses.append(np.stack([np.interp(x, symbols, h) for h in pilots.T], axis=1))
    return np.asarray(responses)


def _soft(grid, channels, symbols, bins):
    received = grid[symbols, bins]
    h = channels[:, symbols, bins]
    if len(h) == 1:
        estimated = received * h[0].conj()
    else:
        # Two-port transmit diversity couples neighboring resource elements.
        a, b = h[0, ::2], -h[1, ::2]
        c, d = h[1, 1::2].conj(), h[0, 1::2].conj()
        u, v = received[::2], received[1::2].conj()
        weight = (a*d - b*c).conj()
        estimated = np.empty(len(received), dtype=np.complex128)
        estimated[::2] = (d*u - b*v) * weight / np.maximum(np.abs(b)**2 + np.abs(d)**2, 1e-20)
        estimated[1::2] = ((a*v - c*u) * weight / np.maximum(np.abs(a)**2 + np.abs(c)**2, 1e-20)).conj()
    return np.stack((estimated.real, estimated.imag), axis=1).ravel()


def _control(grid, channels, pci, nrb, phich_scale, sf):
    pilots = {pci % 6, (pci+3) % 6}
    reg0 = [tuple(k+i for i in range(6) if i not in pilots) for k in range(0, 12*nrb, 6)]
    cfi_regs = pcfich_reg_indices(pci, nrb)
    cfi_bins = np.asarray([reg0[reg] for reg in cfi_regs]).ravel()
    cfi_llr = _soft(grid, channels, np.zeros(16, dtype=int), cfi_bins)
    cfi_llr *= 1. - 2. * pcfich_scrambling_sequence(sf, pci)
    cfi = max(range(1, 4), key=lambda c: cfi_llr @ (1. - 2. * np.asarray(CFI_CODEWORDS[c])))
    zero_regs = [i for i in range(len(reg0)) if i not in cfi_regs]
    n = len(zero_regs)
    reserved = {zero_regs[(pci + group + k*n//3) % n]
                for group in range(ceil(phich_scale*nrb/8)) for k in range(3)}
    reserved.update(cfi_regs)
    symbols = cfi + int(nrb <= 10)
    unmapped = []
    for rb in range(nrb):
        for third in range(3):
            if third != 1:
                r = 2 * rb + (third == 2)
                if r not in reserved:
                    unmapped.append((0, reg0[r]))
            k = rb*12 + third*4
            unmapped.extend((l, tuple(range(k, k+4))) for l in range(1, symbols))
    count = len(unmapped)
    rows = ceil(count / len(PERMUTATION))
    permutation = np.arange(rows*len(PERMUTATION)).reshape(rows, -1)[:, PERMUTATION].T.ravel()
    permutation -= len(permutation) - count
    permutation = permutation[permutation >= 0]
    indices = (np.argsort(permutation) - pci) % count
    indices = indices[:count // 9 * 9]
    reg_symbols, reg_bins = zip(*(unmapped[i] for i in indices))
    llr = _soft(grid, channels, np.repeat(reg_symbols, 4), np.asarray(reg_bins).ravel())
    return cfi, llr * (1. - 2. * gold_sequence(sf*512+pci, len(llr)))


def _grant_candidates(llr, nrb):
    riv_length = dci_1a_riv_bits(nrb)
    length = 15 + riv_length
    length += length in _DCI_PAD_LENGTHS
    code_length = length + 16
    rows = ceil(code_length / 32)
    padded = np.arange(rows*32) - (rows*32 - code_length)
    perm = padded.reshape(rows, 32)[:, PERMUTATION].T.ravel()
    perm = perm[perm >= 0]
    # Tail-biting convolutional rate matching concatenates the three streams.
    mapping = np.concatenate([3 * perm + stream for stream in range(3)])
    for level in (4, 8):
        for start in range(0, min(len(llr)//72, 16)-level+1, level):
            soft = np.zeros(3 * code_length)
            np.add.at(soft, np.resize(mapping, 72*level), llr[72*start:72*(start+level)])
            word = viterbi_tail_biting(soft, code_length)
            bits = tuple(map(int, word[:length]))
            fields = "".join(map(str, word))
            if (int(fields[length:], 2) ^ crc16(bits)) != SI_RNTI or bits[:2] != (1, 0):
                continue
            after_riv = 2 + riv_length
            rb, count = decode_riv(int(fields[2:after_riv], 2), nrb)
            mcs = int(fields[after_riv:after_riv+5], 2)
            rv = int(fields[after_riv+9:after_riv+11], 2)
            tbs_rbs = 2 + bits[after_riv+12]
            if mcs in TBS_TABLE and 0 <= rb < rb+count <= nrb:
                yield rb, count, rv, TBS_TABLE[mcs][tbs_rbs]


def _payload(grid, channels, pci, nrb, cfi, sf, grant):
    rb, count, rv, tbs = grant
    start = cfi + int(nrb <= 10)
    bins = np.arange(12*rb, 12*(rb+count))
    data_bins = []
    data_symbols = []
    for l in range(start, 14):
        keep = np.ones(len(bins), dtype=bool)
        if l in (4, 7, 11):
            shift = pci + 3*int(l % 7 == 4)
            keep &= (bins-shift) % (3 if len(channels) == 2 else 6) != 0
        if sf == 5 and l in (5, 6):
            keep &= np.abs(bins + .5 - nrb*6) > 36
        data_bins.extend(bins[keep])
        data_symbols.extend([l] * int(keep.sum()))
    if not data_bins or len(data_bins) % len(channels):
        return None
    llr = _soft(grid, channels, np.asarray(data_symbols), np.asarray(data_bins))
    llr *= 1. - 2. * gold_sequence((SI_RNTI << 14) + (sf << 9) + pci, len(llr))
    decoded, crc = decode_pdsch_transport_block(llr, tbs, rv)
    return np.packbits(decoded).tobytes() if crc else None


def decode_sib1(iq, sample_rate, observation):
    """Return decoded FDD SIB1 messages from full-band IQ positioned at sample zero."""
    mib = observation["mib"]
    nrb = mib["downlink_resource_blocks"]
    ports = observation["antenna_ports"]
    if (observation["crc_valid"] is not True or ports not in (1, 2)
            or mib["phich_duration"] != "normal" or sample_rate < mib["downlink_bandwidth_hz"]):
        return ()
    nfft = _FFT_BY_RB[nrb]
    rate = 15_000 * nfft
    sr = int(sample_rate)
    if sr != sample_rate:
        raise ValueError("Expected an integer sample rate")
    factor = gcd(rate, sr)
    raw = np.asarray(iq)
    if raw.ndim != 1 or not np.iscomplexobj(raw) or not np.isfinite(raw).all():
        raise ValueError("Expected finite one-dimensional complex IQ")
    raw = resample_poly(raw, rate//factor, sr//factor) if sr != rate else raw
    # The MIB observation comes from the central channel at 1.92 MS/s.
    first = round(Fraction(**observation["input_frame_start"]) * rate / 1_920_000)
    frame_samples = rate // 100
    frame = (0-first) // frame_samples
    pci = observation["pci"]
    cfo = observation["frequency_offset_hz"]
    output = []
    for start in range(first + frame*frame_samples, len(raw), frame_samples):
        sfn = (observation["system_frame_number"] + frame) % 1024
        frame += 1
        if sfn % 2:
            continue
        sf = 5
        grid = _grid(raw, start, sf, nfft, nrb, cfo)
        if grid is None:
            continue
        response = _crs_channels(grid, pci, nrb, sf, ports)
        cfi, control = _control(grid, response, pci, nrb, _PHICH_FACTOR[mib["phich_resource"]], sf)
        for grant in dict.fromkeys(_grant_candidates(control, nrb)):
            decoded = _payload(grid, response, pci, nrb, cfi, sf, grant)
            if decoded:
                item = _parse(decoded, sfn, cfi, grant)
                if item is not None:
                    output.append(item)
                    break
    return tuple(output)


def parse_sib1_payload(payload):
    """Parse the ASN.1 UPER BCCH-DL-SCH payload and return SIB1 fields."""
    from copy import deepcopy

    from pycrate_asn1dir import RRCLTE
    from pycrate_asn1rt.err import ASN1Err

    message = deepcopy(RRCLTE.EUTRA_RRC_Definitions.BCCH_DL_SCH_Message)
    try:
        message.from_uper(payload)
        name, sib = message.get_val()["message"][1]
    except (ASN1Err, KeyError, ValueError, TypeError):
        return None
    if name != "systemInformationBlockType1":
        return None
    access = sib["cellAccessRelatedInfo"]
    plmns = []
    country = ()
    for row in access["plmn-IdentityList"]:
        plmn = row["plmn-Identity"]
        country = plmn.get("mcc", country)
        plmns.append("".join(map(str, country)) + "-" + "".join(map(str, plmn["mnc"])))
    return dict(plmn_ids=tuple(plmns), tracking_area_code=access["trackingAreaCode"][0],
                cell_identity=access["cellIdentity"][0], frequency_band=sib["freqBandIndicator"],
                q_rx_lev_min_dbm=2*sib["cellSelectionInfo"]["q-RxLevMin"])


def _parse(payload, sfn, cfi, grant):
    fields = parse_sib1_payload(payload)
    if fields is None:
        return None
    fields.pop("q_rx_lev_min_dbm")
    rb, count, rv, _ = grant
    return SIB1Decode(sfn, cfi, rb, count, rv, payload.hex(), **fields)


def central_lte_iq(iq, sample_rate):
    """Resample centered downlink IQ for the synchronization and MIB receiver."""
    rate = 1_920_000
    if sample_rate < rate or int(sample_rate) != sample_rate:
        raise ValueError("LTE downlink input needs at least 1.92 MS/s at an integer rate")
    factor = gcd(rate, int(sample_rate))
    return resample_poly(iq, rate//factor, int(sample_rate)//factor) if factor != sample_rate else iq


def main(argv=None):
    """Decode SIB1 from a positioned, centered full-band CF32 LTE recording."""
    import argparse
    from dataclasses import asdict
    import json

    from signal_processing.classification.receiver import WaveformClassifier

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Little-endian complex64 IQ")
    parser.add_argument("--sample-rate", type=int, required=True)
    parser.add_argument("--start", type=int, default=0, help="Start at this complex sample")
    args = parser.parse_args(argv)
    if args.sample_rate < 1_920_000 or args.start < 0 or args.input.stat().st_size % 8:
        parser.error("Supply aligned CF32, a sample rate of at least 1.92 MS/s, and a nonnegative start")
    with args.input.open("rb") as f:
        f.seek(args.start * 8)
        raw = np.fromfile(f, dtype="<c8", count=args.sample_rate // 4)
    center = central_lte_iq(raw, args.sample_rate)
    received = WaveformClassifier().classify_iq(center, 1_920_000, profile="lte")
    mib = received.lte_mib
    try:
        values = decode_sib1(raw, args.sample_rate, mib) if mib else ()
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("pycrate"):
            raise
        parser.error("Install the sib1 extra to parse CRC-verified LTE broadcast payloads")
    print(json.dumps(dict(mib=mib, sib1=[asdict(item) for item in values]), allow_nan=False))
    return 0 if values else 2


if __name__ == "__main__":
    raise SystemExit(main())
