"""Evaluate a frozen SignalX checkpoint on downloaded, labeled public IQ."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from struct import unpack_from
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import joblib
from scipy.signal import resample_poly

from signal_processing.classification.receiver import WaveformClassifier
from signal_processing.classification.waveform_features import SAMPLE_RATE, WINDOW
from signal_processing.lte.pbch import PBCHDecoder

CSPB_SOURCE = 'https://cyclostationary.blog/2023/09/25/cspb-ml-2018r2-correcting-an-rng-flaw-in-cspb-ml-2018/'
SIGMF_SOURCE = 'https://github.com/tegridydev/rf-stego-dataset'
LTE_SOURCE = 'https://github.com/JiaoXianjun/LTE-Cell-Scanner/tree/e7f71cbd4fa9f5ee5b97a58b2fb236ac13e4b8b1/regression_test_signal_file'


def classify(classifier, iq, rate, capture_id, *, start=0, profile='standalone'):
    pbch_cells = []
    decode = PBCHDecoder.decode

    def track(decoder, grid, frame):
        pbch_cells.append(decoder.pci)
        return decode(decoder, grid, frame)

    started = perf_counter()
    with patch.object(PBCHDecoder, 'decode', track):
        result = classifier.classify_iq(iq, rate, start_sample=start, capture_id=capture_id, profile=profile)
    return dict(decision=result.to_dict(), pbch_attempted_cells=pbch_cells,
                elapsed_ms=1000 * (perf_counter() - started))


def cspb_rows(classifier, archive, truth):
    metadata = {int(fields[0]): fields[1:] for line in truth.read_text().splitlines() if (fields := line.split())}
    rows = []
    with ZipFile(archive) as dataset:
        for info in sorted(dataset.infolist(), key=lambda member: member.filename):
            name = Path(info.filename).name
            if not name.endswith('.tim'):
                continue
            record = int(Path(name).stem.split('_')[-1])
            label, period, offset, rolloff, up, down, inband_snr, _ = metadata[record]
            data = dataset.read(info)
            layout, samples = unpack_from('<ii', data)
            if (layout, samples, len(data)) != (2, 32_768, 8 + 8 * 32_768):
                raise ValueError(f'Unexpected TIM header or length for record {record}')
            start = 4096
            iq = np.frombuffer(data, dtype='<c8', count=WINDOW, offset=8 + 8 * start)
            symbol_fraction = (int(down) / int(up) if int(down) else 1.) / int(period)
            # The source uses normalized frequencies. The receiver gets a 1 MHz
            # equivalent sample-rate axis, preserving the original IQ and cycles/sample.
            bandwidth = None if label == 'msk' else symbol_fraction * (1 + float(rolloff))
            full_snr = None if bandwidth is None else float(inband_snr) + 10 * np.log10(bandwidth)
            decision = classify(classifier, iq, SAMPLE_RATE, name, start=start)
            rows.append(dict(label=label, record=record, input_sha256=hashlib.sha256(data).hexdigest(),
                             source_snr_db=float(inband_snr), equivalent_full_band_snr_db=full_snr,
                             normalized_symbol_rate=symbol_fraction, normalized_carrier_offset=float(offset),
                             equivalent_bandwidth_hz=None if bandwidth is None else SAMPLE_RATE * bandwidth,
                             **decision))
    return rows


def sigmf_rows(classifier, directory):
    labels = {'psk8': '8psk', 'qam16': '16qam'}
    manifest = directory / 'sigmf_corrected_download.json'
    prefixes = {item['file']: item for item in json.loads(manifest.read_text())}
    rows = []
    with (directory / 'sigmf_metadata.csv').open(newline='', encoding='utf-8-sig') as stream:
        for item in csv.DictReader(stream):
            name = item['file']
            rate = int(item['core:sample_rate'])
            download = prefixes[f'sigmf_{name}.sigmf-data']
            file = directory / download.get('local_file', download['file'])
            data = file.read_bytes()
            metadata = json.loads((directory / f'sigmf_{name}.sigmf-meta').read_text())
            details = metadata['global']
            count = metadata['annotations'][0]['core:sample_count']
            dtype = np.dtype(download['dtype'])
            if (hashlib.sha256(data).hexdigest() != download['sha256']
                    or len(data) != rate * 80 // 1000 * dtype.itemsize
                    or download['published_bytes'] != count * dtype.itemsize
                    or details['core:sample_rate'] != rate or details['modulation'] != item['modulation']):
                raise ValueError(f'SigMF prefix check failed for {name}')
            label = labels.get(item['modulation'], item['modulation'])
            decision = classify(classifier, np.frombuffer(data, dtype=dtype), rate, name, profile='auto')
            # The publisher independently redraws the number stored in snr_db.
            rows.append(dict(label=label, published_snr_db_unverified=float(item['snr_db']), stego=item['stego'],
                             payload_dtype=dtype.str,
                             input_sha256=download['sha256'], input_url=download['url'], **decision))
    return rows


def lte_rows(classifier, directory):
    file = directory / 'lte_f1815.3_s19.2_bw20_0.08s_hackrf-1.bin'
    data = file.read_bytes()
    if len(data) != 3_072_000:
        raise ValueError('Unexpected LTE HackRF capture length')
    raw = np.frombuffer(data, dtype=np.int8).reshape(-1, 2).astype(np.float32)
    iq = resample_poly(raw[:, 0] + 1j * raw[:, 1], 1, 10)
    result = classify(classifier, iq, 1_920_000, file.stem, profile='auto')
    return [dict(label='lte', center_frequency_hz=1_815_300_000, original_rate=19_200_000,
                 input_sha256=hashlib.sha256(data).hexdigest(), **result)]


def summarize(rows, scope):
    by_label = {}
    for label in sorted({row['label'] for row in rows}):
        cases = [row['decision'] for row in rows if row['label'] == label]
        routes = Counter(case['demodulation_route'] for case in cases)
        by_label[label] = dict(windows=len(cases), correct=routes.get(label, 0),
                               misrouted=sum(count for route, count in routes.items()
                                             if route is not None and route != label),
                               declined=routes.get(None, 0),
                               correct_unqualified=sum(case['status'] == 'unqualified_model'
                                                       and case['modulation'] == label for case in cases),
                               routes={route or 'declined': count for route, count in routes.items()})
    supported = [report for label, report in by_label.items() if label in scope]
    controls = [report for label, report in by_label.items() if label not in scope]
    accepted = sum(report['correct'] + report['misrouted'] for report in by_label.values())
    hits = sum(report['correct'] for report in supported)
    return dict(supported=dict(windows=sum(report['windows'] for report in supported), correct=hits,
                               misrouted=sum(report['misrouted'] for report in supported)),
                controls=dict(windows=sum(report['windows'] for report in controls),
                              false_routes=sum(report['misrouted'] for report in controls)),
                precision_among_routes=hits / accepted if accepted else None,
                pbch_attempts=sum(len(row['pbch_attempted_cells']) for row in rows), by_label=by_label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cspb', type=Path, help='ZIP archive containing original labeled .tim members')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    classifier = WaveformClassifier(args.model)
    artifact = joblib.load(args.model)
    scope = artifact['labels'] if artifact['qualified'] else artifact.get('qualified_labels', ())
    result = dict(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), scope=scope)
    sigmf = sigmf_rows(classifier, args.data)
    result['sigmf'] = dict(source=SIGMF_SOURCE, summary=summarize(sigmf, scope), rows=sigmf)
    result['lte'] = dict(source=LTE_SOURCE, rows=lte_rows(classifier, args.data))
    if args.cspb is not None:
        rows = cspb_rows(classifier, args.cspb, args.data / 'cspb_truth.txt')
        compatible = [row for row in rows if row['equivalent_bandwidth_hz'] is not None
                      and 80_000 <= row['equivalent_bandwidth_hz'] <= 180_000
                      and row['equivalent_full_band_snr_db'] > 0]
        cohorts = {}
        for label, low, high in (('above_0_to_3', 0, 3), ('above_3_to_6', 3, 6), ('above_6', 6, np.inf)):
            subset = [row for row in compatible if low < row['equivalent_full_band_snr_db'] <= high]
            cohorts[label] = summarize(subset, scope)
        result['cspb'] = dict(source=CSPB_SOURCE, summary=summarize(rows, scope), rows=rows,
                              matching_bandwidth_and_positive_full_band_snr=summarize(compatible, scope),
                              matching_bandwidth_by_full_band_snr=cohorts)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    for name in ('sigmf', 'cspb'):
        if name in result:
            print(name, result[name]['summary'], flush=True)


if __name__ == '__main__':
    main()
