"""Native PSS FFT parity and CRC-verified acquisition with the local adapter."""
import numpy as np
import pytest


@pytest.fixture(scope='module', autouse=True)
def native_adapter():
    pytest.importorskip('numba')
    pytest.importorskip('pyfftw')
    from signal_processing.lte._srsran_fft import _libraries
    try:
        _libraries()
    except RuntimeError as exc:
        pytest.skip(str(exc))


def test_native_folded_fft_matches_direct_full_sample_correlations():
    from signal_processing.lte._srsran_fft import SrsranFFTBank

    rng = np.random.default_rng(19)
    iq = rng.normal(size=3998) + 1j*rng.normal(size=3998)
    templates = rng.normal(size=(3, 128)) + 1j*rng.normal(size=(3, 128))
    capacity, first, mirror = 2000, 1538, 500
    actual = np.zeros((len(templates), capacity+mirror))
    SrsranFFTBank(templates).write_powers(iq, first, actual, capacity, mirror)
    expected = np.array([np.abs(np.convolve(iq,h[::-1],'valid')[::2])**2 for h in templates])
    positions = (first+np.arange(expected.shape[1])) % capacity
    np.testing.assert_allclose(actual[:, positions], expected, rtol=1e-4, atol=1e-3)
    np.testing.assert_array_equal(actual[:, :mirror], actual[:, capacity:capacity+mirror])


def test_repetition_check_accepts_carrier_rotation_across_half_frames():
    from signal_processing.lte._coarse_pss import _has_repeated_symbol
    from signal_processing.lte.sequences import pss_sequence, sync_symbol

    rng = np.random.default_rng(511)
    iq = rng.normal(size=30000) + 1j*rng.normal(size=30000)
    start = 3*9600 + 417
    assert not _has_repeated_symbol(iq, start-20, start+20)
    symbol = sync_symbol(pss_sequence(1))
    for repeat in range(4):
        origin = start - repeat*9600
        iq[origin:origin+128] += 2*symbol*np.exp(1.2j*repeat)
    assert _has_repeated_symbol(iq, start-20, start+20)


@pytest.mark.parametrize('pci,onset,cfo',[(42,431,12345.),(251,432,-29800.),(92,817,29600.)])
def test_srsran_search_acquires_same_weak_cells_and_valid_mib(pci, onset, cfo):
    from signal_processing.core import IQBlock, StreamInfo
    from signal_processing.lte import LTEBroadcastReceiver, LTESyncConfig
    from tests.lte_pbch_fixture import waveform

    iq = waveform(pci, ports=2, rate=2_000_000., frames=12, onset=onset,
                  cfo=cfo, snr_db=-5., seed=771)
    stream = StreamInfo('srsran-test','encoded-iq',2_000_000.)
    results = []
    for search in (False,'srsran'):
        receiver = LTEBroadcastReceiver(stream, LTESyncConfig.low_snr(),
            fft_workers=2, sync_backend='numba', decode_cadence='bch_block', blind_prefilter=search)
        batches = [receiver.process_block(IQBlock(stream,seq,start,None,iq[start:start+16384]))
                   for seq,start in enumerate(range(0,len(iq),16384))]
        batches.append(receiver.flush())
        mibs = [m for batch in batches for m in batch.mibs]
        assert mibs and all(m.pci == pci and m.antenna_ports == 2 and m.to_dict()['crc_valid'] for m in mibs)
        results.append({(m.input_frame_start, m.mib.payload_bits) for m in mibs})
        if search == 'srsran':
            assert receiver.execution['blind_fft_dispatch'].startswith('srsran_conv_fft_cc_run_opt')
            assert receiver.profile_id != receiver.config.profile_id
            summary = receiver.snapshot()
            assert summary['srsran_refined_proposals'] + summary['srsran_exact_promotions'] > 0
    assert results[0] == results[1]


def test_srsran_channel_preserves_reference_positions_across_input_partitions():
    from signal_processing.lte.channel import LTEChannel

    rng = np.random.default_rng(16023)
    iq = (rng.normal(size=35017) + 1j*rng.normal(size=35017)).astype(np.complex64)
    reference = LTEChannel(2_000_000., native=True)
    accelerated = LTEChannel(2_000_000., native=True, single_precision=True)
    points = (0, 896, 897, 28183, len(iq))
    for first,last in zip(points[:-1],points[1:]):
        index, expected = reference.process(iq[first:last])
        actual_index, actual = accelerated.process(iq[first:last])
        assert index == actual_index
        assert reference.input_position(index) == accelerated.input_position(actual_index)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=8e-7)
    assert accelerated.execution == 'numba-f32'
