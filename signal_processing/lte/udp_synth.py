"""Standalone, paced LTE test-signal sender."""

from __future__ import annotations

import argparse
import math
import socket
import time
from ipaddress import IPv4Address

from signal_processing.lte.synth import LTE_SAMPLE_RATES, SyntheticLTEStreamSource
from signal_processing.sources.udp_source import (
    DEFAULT_UDP_HOST,
    DEFAULT_UDP_PORT,
    IQ_DTYPE,
    IQ_HEADER,
    IQ_MAGIC,
    PACKET_SAMPLES,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_UDP_HOST, help="Destination IPv4 address or hostname")
    parser.add_argument("--port", type=int, default=DEFAULT_UDP_PORT, help="Destination UDP port")
    parser.add_argument("--sample-rate", type=int, choices=LTE_SAMPLE_RATES, default=2_000_000)
    parser.add_argument("--pci", type=int, default=42)
    parser.add_argument("--antenna-ports", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--snr-db", type=float, default=20)
    parser.add_argument("--cfo-hz", type=float, default=0)
    parser.add_argument("--raw", action="store_true", help="Send headerless little-endian complex64 IQ")
    parser.add_argument("--speed", type=float, default=1.0, help="Delivery speed as a fraction of real time")
    parser.add_argument("--duration", type=float, help="Stop after this many seconds of generated IQ")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65_535 or not 0 <= args.pci <= 503:
        parser.error("Port must be 1–65535 and PCI must be 0–503.")
    if not (-60 <= args.snr_db <= 100 and -30_000 <= args.cfo_hz <= 30_000):
        parser.error("Choose an SNR of -60 to 100 dB and a CFO within ±30000 Hz.")
    if not 0 < args.speed <= 1:
        parser.error("--speed must be greater than 0 and at most 1.")
    if args.duration is not None and not (math.isfinite(args.duration * args.sample_rate) and args.duration > 0):
        parser.error("--duration must be positive and finite.")
    try:
        host = socket.gethostbyname(args.host)
    except OSError as exc:
        parser.error(str(exc))
    endpoint = (host, args.port)
    # Loopback has no Ethernet MTU, so it can use fewer socket calls per second.
    packet_samples = 1024 if IPv4Address(host).is_loopback else PACKET_SAMPLES
    limit = round(args.duration * args.sample_rate) if args.duration is not None else None
    source = SyntheticLTEStreamSource(
        args.pci, args.antenna_ports, args.snr_db, args.cfo_hz, 16 * packet_samples,
        rate=args.sample_rate,
    )
    mode = "raw complex64" if args.raw else "SignalX IQ"
    delivery_rate = args.sample_rate * args.speed
    print(f"Sending {mode} to {host}:{args.port} (PCI {args.pci}, {args.sample_rate:,} IQ samples/s,"
          f" {delivery_rate:,.0f} samples/s delivery).", flush=True)
    sent = 0
    started = time.perf_counter()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            while limit is None or sent < limit:
                block = source.read_block()
                if limit is not None:
                    block = block[:limit - sent]
                for offset in range(0, len(block), packet_samples):
                    samples = block[offset:offset + packet_samples]
                    wait = started + sent / delivery_rate - time.perf_counter()
                    # Send short batches with one sleep per millisecond or so.
                    if wait > 0.001:
                        time.sleep(wait)
                    elif wait < -0.02:
                        started -= wait
                    payload = samples.astype(IQ_DTYPE, copy=False).tobytes()
                    if not args.raw:
                        payload = IQ_HEADER.pack(IQ_MAGIC, sent) + payload
                    udp.sendto(payload, endpoint)
                    sent += len(samples)
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        parser.exit(1, f"UDP send failed: {exc}\n")
    print(f"Sent {sent:,} IQ samples.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
