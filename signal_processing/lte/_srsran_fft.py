"""Bind the local srsRAN FFT adapter to FFTW and preallocate its scratch."""
import ctypes
import os
from pathlib import Path
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache

import numpy as np
from scipy.fft import fft

from ._fft_bank import _planner_lock


@lru_cache(maxsize=1)
def _libraries():
    if sys.platform != 'win32' or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError('The srsRAN FFT adapter build currently targets Windows x64')
    # PF_AVX2_INSTRUCTIONS_AVAILABLE in the Windows SDK.
    if not ctypes.windll.kernel32.IsProcessorFeaturePresent(40):
        raise RuntimeError('The local srsRAN FFT adapter requires AVX2')
    try:
        import pyfftw
    except ImportError as exc:
        raise RuntimeError('The srsRAN FFT adapter requires the Windows pyFFTW wheel') from exc
    default = Path(__file__).resolve().parents[2]/'output/srsran-pss/srsran_pss.dll'
    path = Path(os.environ.get('SIGNALX_SRSRAN_PSS_LIBRARY', default))
    try:
        adapter = ctypes.CDLL(str(path))
        fftw = ctypes.CDLL(str(Path(pyfftw.__file__).parent/'libfftw3f-3.dll'))
        kernel = adapter.signalx_srsran_pss_fft_v1
    except (OSError,AttributeError) as exc:
        raise RuntimeError('Build the local srsRAN adapter with python -m benchmarks.build_srsran_pss') from exc
    pointer, size, uint = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
    fftw.fftwf_plan_dft_1d.argtypes = [ctypes.c_int,pointer,pointer,ctypes.c_int,uint]
    fftw.fftwf_plan_dft_1d.restype = pointer
    for fn in (fftw.fftwf_execute,fftw.fftwf_destroy_plan):
        fn.argtypes = [pointer]
        fn.restype = None
    kernel.argtypes = [pointer]*2+[size]*6+[uint]*2+[pointer]*11
    kernel.restype = None
    return kernel, fftw


def _destroy(fftw, handle):
    with _planner_lock:
        fftw.fftwf_destroy_plan(handle)


class SrsranFFTBank:
    dispatch = 'srsran_conv_fft_cc_run_opt'

    def __init__(self, templates, *, size=768):
        self._write, fftw = _libraries()
        import pyfftw

        self.size = size
        self.overlap = 63
        self.branches = len(templates)
        folded_kernels = np.stack((templates[:, ::2][:, ::-1], templates[:, 1::2][:, ::-1]),axis=1)
        self.kernels = np.ascontiguousarray(fft(folded_kernels,n=self.size,axis=-1)/self.size,
                                            dtype=np.complex64)
        self.buffers = tuple(pyfftw.empty_aligned(self.size,'complex64') for _ in range(6))
        even, odd, spectrum, odd_spectrum, product, correlation = self.buffers
        handles = []
        with _planner_lock:
            for source, output, sign in ((even,spectrum,-1),(odd,odd_spectrum,-1),(product,correlation,1)):
                plan = fftw.fftwf_plan_dft_1d(self.size,source.ctypes.data,output.ctypes.data,sign,1)
                if not plan:
                    for handle in handles:
                        fftw.fftwf_destroy_plan(handle)
                    raise RuntimeError('Unable to initialize the srsRAN FFT plans')
                handles.append(plan)
        self._finalizers = [weakref.finalize(self,_destroy,fftw,plan) for plan in handles]
        self._pointers = (self.kernels.ctypes.data,*(a.ctypes.data for a in self.buffers),
                          *handles,ctypes.cast(fftw.fftwf_execute,ctypes.c_void_p))

    def write_powers(self, iq, start, powers, capacity, mirror):
        self._write(iq.ctypes.data,powers.ctypes.data,len(iq)//2-self.overlap,start,capacity,mirror,
                    powers.shape[1],self.branches,self.size,self.overlap,*self._pointers)


class ParallelSrsranFFTBank:
    dispatch = SrsranFFTBank.dispatch + '-parallel'

    def __init__(self, templates, workers=2, *, size=768):
        from signal_processing.runtime._performance import place_owned_helper_thread

        workers = min(workers, len(templates))
        weights = np.array([4,4]+[2.5]*(workers-2))
        limits = np.ceil(np.cumsum(weights)/weights.sum()*(len(templates)-workers)).astype(int)
        limits += np.arange(1,workers+1)
        boundaries = np.r_[0,limits]
        self.groups = [(slice(start,stop), SrsranFFTBank(templates[start:stop],size=size))
                       for start,stop in zip(boundaries[:-1],boundaries[1:])]
        self.executors = [ThreadPoolExecutor(max_workers=1, thread_name_prefix='srsran-pss',
                                             initializer=place_owned_helper_thread, initargs=(worker,))
                          for worker in range(workers-1)]
        jobs = [executor.submit(lambda: None) for executor in self.executors]
        for job in jobs:
            job.result()

    def write_powers(self, iq, start, powers, capacity, mirror):
        jobs = []
        try:
            for executor, (rows,bank) in zip(self.executors,self.groups[1:]):
                jobs.append(executor.submit(bank.write_powers,iq,start,powers[rows],capacity,mirror))
            rows, bank = self.groups[0]
            bank.write_powers(iq,start,powers[rows],capacity,mirror)
        finally:
            wait(jobs)
        for job in jobs:
            job.result()
