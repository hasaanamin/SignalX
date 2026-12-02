"""Half-rate PSS proposals with full-rate, received-IQ refinement."""
import numba
import numpy as np
from ._native import _window_energy
from ._srsran_fft import ParallelSrsranFFTBank, SrsranFFTBank


@numba.njit(cache=True, inline='always')
def _power(value):
    return value.real*value.real + value.imag*value.imag


@numba.njit(cache=True, inline='always')
def _adjacent_half_frames(iq, k):
    a,b,c,d = iq[k],iq[k-9600],iq[k-19200],iq[k-28800]
    lag = a*b.conjugate() + b*c.conjugate() + c*d.conjugate()
    return lag, _power(a) + 2*(_power(b)+_power(c)) + _power(d)


@numba.njit(cache=True, nogil=True)
def _has_repeated_symbol(iq, start, stop):
    # Equal half-frame offsets share a carrier phase rotation. Combine three
    # adjacent pairs before taking the magnitude, without ranking any PCI.
    cutoff_squared = .21**2
    for origin in range(start,stop,128):
        lag = 0j
        energy = 0.
        for k in range(origin,origin+128):
            value,power = _adjacent_half_frames(iq,k)
            lag += value
            energy += power
        end = min(stop,origin+128)
        for k in range(origin,end):
            if energy > 0 and 4*_power(lag) >= cutoff_squared*energy*energy:
                return True
            if k+1 < end:
                old,old_energy = _adjacent_half_frames(iq,k)
                new,new_energy = _adjacent_half_frames(iq,k+128)
                lag += new-old
                energy += new_energy-old_energy
    return False


@numba.njit(cache=True, nogil=True)
def _select(powers, energies, coarse_start, coarse_stop, capacity, threshold):
    width = coarse_stop - coarse_start
    a,b,c,d = coarse_start % capacity, (coarse_start-4800) % capacity, (
        coarse_start-9600) % capacity, (coarse_start-14400) % capacity
    cutoff = np.empty(width)
    for point in range(width):
        energy = energies[a+point]+energies[b+point]+energies[c+point]+energies[d+point]
        cutoff[point] = 62*threshold*energy if energy > 0 else np.inf
    limit = max(64, width // 8)
    selected = np.empty((limit, 2), np.int64)
    eligible = np.empty(width, np.bool_)
    count = 0
    for branch in range(len(powers)):
        row = powers[branch]
        any_eligible = False
        for point in range(width):
            power = row[a+point]+row[b+point]+row[c+point]+row[d+point]
            eligible[point] = power >= cutoff[point]
            any_eligible |= eligible[point]
        if not any_eligible:
            continue
        for point in range(width):
            if eligible[point]:
                if count == limit:
                    return None
                selected[count, 0] = branch
                selected[count, 1] = 2 * (coarse_start + point)
                count += 1
    return selected[:count]


@numba.njit(cache=True, nogil=True, fastmath={'reassoc','contract'})
def _refine_scores(iq, templates, coarse_rows, selected, base, start, stop, repeats, threshold):
    scores = np.empty((0,0))
    previous_branch = -1
    previous_position = start-1
    for coarse_row, center in selected:
        branch = coarse_rows[coarse_row]
        first = max(start, center-1)
        if branch == previous_branch:
            first = max(first, previous_position+1)
        last = min(stop-1, center+1)
        for position in range(first, last+1):
            energy = 0.
            for repeat in range(repeats):
                origin = position-base-9600*repeat
                for k in range(128):
                    value = iq[origin+k]
                    energy += value.real*value.real + value.imag*value.imag
            if energy <= 0:
                continue
            normalization = 1./(62*energy)
            for exact in range(max(branch%3,branch-3),min(len(templates),branch+4),3):
                power = 0.
                template = templates[exact]
                for repeat in range(repeats):
                    origin = position-base-9600*repeat
                    real = imag = 0.
                    for k in range(128):
                        value, coefficient = iq[origin+k], template[k]
                        real += value.real*coefficient.real - value.imag*coefficient.imag
                        imag += value.real*coefficient.imag + value.imag*coefficient.real
                    power += real*real + imag*imag
                score = power*normalization
                if score >= threshold:
                    if scores.size == 0:
                        scores = np.zeros((len(templates),stop-start))
                    scores[exact,position-start] = score
        previous_branch, previous_position = branch, last
    return scores


class CoarsePSSSearch:
    def __init__(self, templates, capacity, query_width, repeats, threshold, workers):
        self.capacity = (capacity+1)//2
        self.mirror = (query_width+1)//2
        self.repeats = repeats
        self.coarse_threshold = .45 * threshold
        self.fine_threshold = threshold
        self.templates = templates
        groups = list(range(0,len(templates)//3,2))
        if groups[-1] != len(templates)//3-1:
            groups.append(len(templates)//3-1)
        self.coarse_rows = np.array([3*group+identity for group in groups for identity in range(3)])
        coarse_templates = templates[self.coarse_rows]
        self.bank = ParallelSrsranFFTBank(coarse_templates,workers) if workers > 1 else SrsranFFTBank(coarse_templates)
        self.powers = np.zeros((len(coarse_templates), self.capacity+self.mirror))
        self.energies = np.zeros(self.capacity+self.mirror)
        self.refinements = 0
        self.repetition_rejections = 0
        self.reset()
        iq = np.frombuffer(bytes(256*16), np.complex128)
        _window_energy(iq)
        _select(self.powers,self.energies,0,1,self.capacity,self.coarse_threshold)
        _refine_scores(iq,self.templates,self.coarse_rows,np.array([[0,0]]),0,0,1,1,threshold)
        _has_repeated_symbol(np.frombuffer(bytes((28800+128)*16),np.complex128),28800,28801)
        # The first weak-cell decision can need the whole retained half-frame
        # history. Commit the reusable buffers and execute the bound FFT plans
        # before the acquisition clock starts.
        width = min(self.capacity, 2*self.mirror + (repeats-1)*4800)
        scratch = np.zeros(2*(width+63), np.complex128)
        scratch.flags.writeable = False
        self.prepare(scratch,0,2*width)
        self.reset()

    def reset(self):
        self.start = self.end = 0

    def prepare(self, region, start, stop):
        first, last = (start+1)//2, (stop+1)//2
        if last <= first:
            return
        width = last-first
        # The output grid is half rate. Both phases of the received IQ and
        # templates contribute to each score through the folded FFT.
        phase = 2*first-start
        iq = np.ascontiguousarray(region[phase:phase+2*(width+63)])
        energy = _window_energy(iq)[::2]
        self.bank.write_powers(iq,first,self.powers,self.capacity,self.mirror)
        dest = first % self.capacity
        length = min(width,self.capacity-dest)
        for src,pos,n in ((0,dest,length),(length,0,width-length)):
            self.energies[pos:pos+n] = energy[src:src+n]
            mirror = min(n,max(0,self.mirror-pos))
            self.energies[pos+self.capacity:pos+self.capacity+mirror] = energy[src:src+mirror]
        if first != self.end:
            self.start = first
        self.start = max(self.start,last-self.capacity)
        self.end = last

    def has_coverage(self, start, stop):
        first, last = (start+1)//2, (stop+1)//2
        return (first < last and first-(self.repeats-1)*4800 >= self.start
                and last <= self.end and last-first <= self.mirror)

    def passes_repetition_check(self, iq, start, stop):
        if start >= 28800 and not _has_repeated_symbol(iq,start,stop):
            self.repetition_rejections += 1
            return False
        return True

    def scores(self, iq, base, start, stop):
        if not self.has_coverage(start,stop):
            return None
        first, last = (start+1)//2, (stop+1)//2
        selected = _select(self.powers,self.energies,first,last,self.capacity,self.coarse_threshold)
        if selected is None:
            return None
        self.refinements += len(selected)
        return _refine_scores(
            iq,self.templates,self.coarse_rows,selected,base,start,stop,self.repeats,self.fine_threshold)
