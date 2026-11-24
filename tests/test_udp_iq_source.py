"""Loopback coverage for the live IQ input's wire formats and loss markers."""

import socket
from contextlib import closing

import numpy as np
import pytest

from signal_processing.sources.streaming import SourceCancelled, SourceReadTimeout
from signal_processing.sources.udp_source import IQ_DTYPE, IQ_HEADER, IQ_MAGIC, UDPIQSource


def test_framed_udp_gap_preserves_sample_positions():
    iq = np.arange(10, dtype=np.float32).astype(IQ_DTYPE) * (1 - 2j)
    with closing(UDPIQSource(port=0, block_size=5)) as source:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for start, samples in ((100, iq[:3]), (100, iq[:3]), (105, iq[5:])):
                packet = IQ_HEADER.pack(IQ_MAGIC, start) + samples.tobytes()
                sender.sendto(packet, source.address)

        first, second = source.read_block(), source.read_block()
        assert (first.start_sample, first.end_sample, first.dropped_samples_before) == (100, 103, 0)
        assert (second.start_sample, second.end_sample, second.dropped_samples_before) == (105, 110, 2)
        assert second.sequence_number == first.sequence_number + 1
        np.testing.assert_array_equal(first.iq, iq[:3])
        np.testing.assert_array_equal(second.iq, iq[5:])
        assert source.status[1] == "SignalX IQ"
        assert source.status[3] == 2
        assert source.read_block() is None


def test_raw_udp_blocks_preserve_iq_and_ignore_other_senders():
    iq = np.array([1 + 2j, -3 - 4j, 5 - 6j, 7 + 8j], dtype=IQ_DTYPE)
    with closing(UDPIQSource(port=0, block_size=2, sample_rate_hz=1_920_000)) as source:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as unrelated:
                sender.sendto(b"bad", source.address)
                sender.sendto(iq[:2].tobytes(), source.address)
                first = source.read_block()
                unrelated.sendto(iq[:2].tobytes(), source.address)
                sender.sendto(iq[2:].tobytes(), source.address)
                second = source.read_block()

        np.testing.assert_array_equal(first.iq, iq[:2])
        np.testing.assert_array_equal(second.iq, iq[2:])
        assert first.stream.sample_rate_hz == 1_920_000
        assert second.start_sample == first.end_sample == 2
        assert second.dropped_samples_before == 0
        assert source.status[1] == "Raw IQ"


def test_udp_wait_distinguishes_timeout_and_cancellation():
    with closing(UDPIQSource(port=0)) as source:
        with pytest.raises(SourceReadTimeout):
            source.read_envelope(timeout=0.01)
        source.cancel()
        with pytest.raises(SourceCancelled):
            source.read_envelope(timeout=0.5)
