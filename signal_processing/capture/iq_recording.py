"""Write and recall contiguous, single-channel SigMF IQ recordings."""

import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

import numpy as np

_IQ_DTYPE = np.dtype("<c8")


class IQRecorder:
    """Receive positioned immutable blocks without waiting for disk writes."""

    def __init__(self, path: Path, rate_hz: int, center_hz, source: str, sample_limit: int,
                 *, queue_blocks: int):
        if min(rate_hz, sample_limit, queue_blocks) < 1:
            raise ValueError("Recording requires a positive sample rate, length, and queue capacity.")
        self.path = path if path.suffix.lower() == ".sigmf-meta" else path.with_suffix(".sigmf-meta")
        self.rate_hz = rate_hz
        self.center_hz = center_hz
        self.source = source
        self.sample_limit = sample_limit
        self.accepted_samples = 0
        self.error = None
        self.input_done = Event()
        self.done = Event()
        self._first_sample = None
        self._lock = Lock()
        self._queue = Queue(maxsize=queue_blocks)
        Thread(target=self._write, name="signalx-iq-recorder", daemon=True).start()

    def offer(self, block):
        with self._lock:
            if self.input_done.is_set():
                return
            first = block.start_sample if self._first_sample is None else self._first_sample
            if (block.start_sample != first + self.accepted_samples
                    or block.dropped_samples_before or block.overflow):
                self.error = "The recording encountered a discontinuity in the IQ stream."
                self.input_done.set()
                return
            count = min(len(block.iq), self.sample_limit - self.accepted_samples)
            try:
                self._queue.put_nowait(block.iq[:count])
            except Full:
                self.error = "The recording could not keep up with the input. Try a faster drive or lower sample rate."
                self.input_done.set()
                return
            self._first_sample = first
            self.accepted_samples += count
            if self.accepted_samples == self.sample_limit:
                self.input_done.set()

    def finish(self, error=None):
        with self._lock:
            if not self.input_done.is_set():
                self.error = error
                self.input_done.set()

    def _write(self):
        data_path = self.path.with_suffix(".sigmf-data")
        created = []
        try:
            if self.path.exists():
                raise FileExistsError(f"A recording already exists at {self.path}.")
            with data_path.open("xb") as output:
                created.append(data_path)
                while not self.input_done.is_set() or not self._queue.empty():
                    if self.error:
                        break
                    try:
                        samples = self._queue.get(timeout=.05)
                    except Empty:
                        continue
                    output.write(memoryview(samples.astype(_IQ_DTYPE, copy=False)).cast("B"))
                if self.error:
                    raise ValueError(self.error)
                if not self.accepted_samples:
                    raise ValueError("The recording stopped before receiving IQ samples.")
                output.flush()
                os.fsync(output.fileno())

            capture = {"core:sample_start": 0, "core:global_index": self._first_sample}
            if self.center_hz is not None:
                capture["core:frequency"] = self.center_hz
            metadata = {"global": {"core:datatype": "cf32_le", "core:version": "1.2.5",
                                   "core:sample_rate": self.rate_hz, "core:recorder": "SignalX",
                                   "core:description": self.source},
                        "captures": [capture], "annotations": []}
            with self.path.open("x", encoding="utf-8") as output:
                created.append(self.path)
                json.dump(metadata, output, indent=2)
        except Exception as exc:
            with self._lock:
                self.error = str(exc)
                self.input_done.set()
            for path in reversed(created):
                try:
                    path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    self.error = f"{self.error} Cleanup failed for {path.name}: {cleanup_error}"
        finally:
            while not self._queue.empty():
                self._queue.get_nowait()
            self.done.set()


def map_cf32(path: Path):
    size = path.stat().st_size
    if not size or size % _IQ_DTYPE.itemsize:
        raise ValueError("The file must contain complete little-endian complex64 samples.")
    return np.memmap(path, mode="r", dtype=_IQ_DTYPE)


def open_sigmf(path: Path):
    """Return the mapped IQ, integer sample rate, stream origin, and RF center."""
    metadata = json.loads(path.read_text(encoding="utf-8"))
    try:
        config = metadata["global"]
        captures = metadata["captures"] or [{"core:sample_start": 0}]
        capture = captures[0]
        rate = config["core:sample_rate"]
        origin = capture.get("core:global_index", config.get("core:offset", 0))
        center = capture.get("core:frequency")
        if (config["core:datatype"] != "cf32_le" or config.get("core:num_channels", 1) != 1
                or config.get("core:trailing_bytes", 0) or capture.get("core:header_bytes", 0)
                or len(captures) != 1 or capture["core:sample_start"] != 0):
            raise ValueError("Open a contiguous, single-channel cf32_le SigMF recording with one tuning.")
        if (type(rate) not in (int, float) or not np.isfinite(rate) or rate <= 0 or int(rate) != rate
                or type(origin) is not int or origin < 0
                or (center is not None and (type(center) not in (int, float) or not np.isfinite(center)))):
            raise ValueError("The SigMF recording has invalid sample or frequency coordinates.")
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("The SigMF metadata is missing recording information.") from exc
    return map_cf32(path.with_suffix(".sigmf-data")), int(rate), origin, center
