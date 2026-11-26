"""Select recorded IQ from the publisher's MIGOU-MOD archive in bounded memory."""

import argparse
import hashlib
import pickle
import struct
import zipfile
from pathlib import Path

import numpy as np

ARCHIVE_SHA256 = "cdee7b1c01c639829a4917e7da3870b0c77ea8d752fa5053be8626c356e16b58"
RECORDED_ROWS = 400_000
FRAME_SHAPE = (2, 128)
FRAME_BYTES = np.prod(FRAME_SHAPE).item() * 4
CHUNK_ROWS = 4096


class SampledArray:
    def __setstate__(self, state):
        _, shape, dtype, fortran_order, sampled = state
        if shape != (RECORDED_ROWS, *FRAME_SHAPE) or dtype != np.dtype("<f4") or fortran_order:
            raise ValueError("Unexpected layout in the published MIGOU-MOD array")
        rows, data = sampled
        self.rows = rows
        self.iq = data.reshape(-1, *FRAME_SHAPE)


def reconstruct(array_class, shape, dtype):
    if array_class is not SampledArray or shape != (0,) or dtype != b"b":
        raise ValueError("Unexpected MIGOU-MOD array reconstruction")
    return array_class()


class MigouReader(pickle._Unpickler):
    # The archive uses protocol 3 with a single 400 MB BINBYTES per array.
    # Intercept those payloads before pickle reads and retains them in its memo.
    dispatch = pickle._Unpickler.dispatch.copy()

    def __init__(self, stream, count, seed, observation_rows):
        super().__init__(stream)
        self.count = count
        self.rng = np.random.default_rng(seed)
        self.observation_rows = observation_rows

    def find_class(self, module, name):
        if module == "numpy.core.multiarray" and name == "scalar":
            return np._core.multiarray.scalar
        if module == "numpy.core.multiarray" and name == "_reconstruct":
            return reconstruct
        if module == "numpy" and name == "ndarray":
            return SampledArray
        if module == "numpy" and name == "dtype":
            return np.dtype
        raise pickle.UnpicklingError(f"Unexpected object {module}.{name}")

    def load_binbytes(self):
        length = struct.unpack("<I", self.read(4))[0]
        if length != RECORDED_ROWS * FRAME_BYTES:
            raise ValueError("Unexpected byte payload in the published MIGOU-MOD archive")
        length_in_rows = self.observation_rows
        blocks = self.rng.choice(RECORDED_ROWS // length_in_rows, self.count // length_in_rows, replace=False)
        selected = (np.sort(blocks)[:, None] * length_in_rows + np.arange(length_in_rows)).ravel()
        result = np.empty((self.count, *FRAME_SHAPE), np.float32)
        for start in range(0, RECORDED_ROWS, CHUNK_ROWS):
            stop = min(start + CHUNK_ROWS, RECORDED_ROWS)
            size = (stop - start) * FRAME_BYTES
            payload = self.read(size)
            if len(payload) != size:
                raise EOFError("Incomplete MIGOU-MOD IQ payload")
            a, b = selected.searchsorted((start, stop))
            values = np.frombuffer(payload, dtype="<f4").reshape(-1, *FRAME_SHAPE)
            result[a:b] = values[selected[a:b] - start]
        self.append((selected, result))
        print(f"Selected {self.count:,} frames from one MIGOU-MOD capture group", flush=True)

    dispatch[pickle.BINBYTES[0]] = load_binbytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=929)
    parser.add_argument("--observation-rows", type=int, default=1,
                        help="Preserve blocks of consecutive publisher rows after auditing their continuity")
    args = parser.parse_args()
    width = args.observation_rows
    if not (1 <= width <= args.per_group <= RECORDED_ROWS // width * width) or args.per_group % width:
        parser.error("Choose a positive whole number of consecutive blocks within each capture group")
    with args.archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Archive does not match the publisher's SHA-256")
    with zipfile.ZipFile(args.archive) as archive:
        with archive.open("migou_dataset_19.08_400000x128.pkl") as stream:
            groups = MigouReader(stream, args.per_group, args.seed, width).load()
            if stream.read(1):
                raise ValueError("Unexpected bytes following the MIGOU-MOD data")
    if len(groups) != 22 or {str(distance) for _, distance in groups} != {"ota_1m", "ota_6m"}:
        raise ValueError("Unexpected MIGOU-MOD capture groups")
    args.output.mkdir(parents=True, exist_ok=True)
    for (modulation, distance), group in groups.items():
        if not modulation.replace("-", "").isalnum() or not np.isfinite(group.iq).all():
            raise ValueError(f"Invalid samples or label for capture {modulation} at {distance}")
        np.savez(args.output / f"{distance}_{modulation.lower()}.npz", iq=group.iq, rows=group.rows,
                 modulation=str(modulation), distance=str(distance), archive_sha256=ARCHIVE_SHA256)


if __name__ == "__main__":
    main()
