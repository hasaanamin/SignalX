"""Receive complex64 IQ over IPv4 UDP with optional sample positioning."""

from __future__ import annotations

import socket
import struct
import threading
import time
from ipaddress import IPv4Address

import numpy as np

from signal_processing.core.contracts import IQBlock, StreamInfo
from signal_processing.sources.streaming import (
    SourceCancelled,
    SourceEnvelope,
    SourceReadTimeout,
    read_timeout,
)

DEFAULT_UDP_HOST = "127.0.0.1"
DEFAULT_UDP_PORT = 5510
IQ_DTYPE = np.dtype("<c8")
# A framed packet is four bytes longer modulo the complex64 sample size.
# This keeps framed and raw datagrams unambiguous without examining raw IQ.
IQ_HEADER = struct.Struct("<4sQ")
IQ_MAGIC = b"SXU1"
PACKET_SAMPLES = 180


class UDPIQSource:
    """Assemble bounded, positioned blocks from a single UDP sender.

    A SignalX packet carries an absolute sample offset. Raw little-endian
    complex64 packets are also accepted, with offsets assigned on arrival.
    """

    def __init__(self, host=DEFAULT_UDP_HOST, port=DEFAULT_UDP_PORT, *,
                 sample_rate_hz=2_000_000, block_size=16_384):
        if type(block_size) is not int or block_size < 1:
            raise ValueError("UDP block size must be a positive integer")
        host = str(IPv4Address(host))
        self.stream = StreamInfo("live-lte", "udp-rx", sample_rate_hz)
        self.block_size = block_size
        self._cancelled = threading.Event()
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
            self._socket.bind((host, port))
            self._socket.settimeout(0.05)
            self.address = self._socket.getsockname()
        except OSError:
            self._socket.close()
            raise
        self._peer = None
        self._mode = None
        self._next_sample = None
        self._pending = None
        self._buffer = bytearray()
        self._buffer_start = 0
        self._emitted_end = None
        self._sequence = 0
        # Published together for status displays in other threads.
        self.status = (None, None, 0.0, 0)

    def close(self):
        self._socket.close()

    @property
    def stream_info(self):
        return self.stream

    def cancel(self):
        self._cancelled.set()

    def read_envelope(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + read_timeout(timeout)
        while not self._cancelled.is_set():
            remaining = 0.05 if deadline is None else min(0.05, deadline - time.monotonic())
            if remaining <= 0:
                raise SourceReadTimeout("Waiting for UDP IQ")
            try:
                block = self.read_block(remaining)
            except OSError:
                if self._cancelled.is_set():
                    break
                raise
            if block is not None and not self._cancelled.is_set():
                return SourceEnvelope(block, received_monotonic_ns=time.monotonic_ns())
        raise SourceCancelled("UDP reception stopped")

    def _receive(self, deadline):
        while not self._cancelled.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                self._socket.settimeout(remaining)
                packet, peer = self._socket.recvfrom(65_535)
            except TimeoutError:
                return None
            if self._peer is not None and peer != self._peer:
                continue
            mode = "Raw IQ"
            start = self._next_sample or 0
            payload = packet
            if len(packet) % IQ_DTYPE.itemsize:
                if len(packet) <= IQ_HEADER.size or not packet.startswith(IQ_MAGIC):
                    continue
                mode = "SignalX IQ"
                _, start = IQ_HEADER.unpack_from(packet)
                payload = packet[IQ_HEADER.size:]
            if not payload or len(payload) % IQ_DTYPE.itemsize:
                continue
            if self._mode is not None and mode != self._mode:
                continue
            if self._next_sample is not None and start < self._next_sample:
                continue

            lost = start - self._next_sample if self._next_sample is not None else 0
            self._peer, self._mode = peer, mode
            self._next_sample = start + len(payload) // IQ_DTYPE.itemsize
            self.status = (peer, mode, time.monotonic(), self.status[3] + lost)
            return start, payload
        return None

    def read_block(self, timeout=0.05):
        """Read an IQBlock, or return None after a short idle poll."""
        target = self.block_size * IQ_DTYPE.itemsize
        deadline = time.monotonic() + timeout
        while len(self._buffer) < target:
            packet, self._pending = self._pending, None
            if packet is None:
                packet = self._receive(deadline)
            if packet is None:
                break
            start, payload = packet
            if self._buffer:
                if start != self._buffer_start + len(self._buffer) // IQ_DTYPE.itemsize:
                    self._pending = packet
                    break
            else:
                self._buffer_start = start
            self._buffer.extend(payload)

        if not self._buffer:
            return None
        payload = bytes(self._buffer[:target])
        del self._buffer[:target]
        iq = np.frombuffer(payload, dtype=IQ_DTYPE).astype(np.complex64, copy=False)
        start = self._buffer_start
        lost = start - self._emitted_end if self._emitted_end is not None else 0
        block = IQBlock(self.stream, self._sequence, start, None, iq, dropped_samples_before=lost)
        self._sequence += 1
        self._buffer_start = self._emitted_end = block.end_sample
        return block
