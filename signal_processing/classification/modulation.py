"""Model input contract shared by training and offline IQ prediction."""

import numpy as np

from signal_processing.context import SignalContext
from signal_processing.core import SignalEvent, StreamInfo
from signal_processing.features.aggregation import FeatureAggregator, FeatureRegistry
from signal_processing.features.amplitude import AmplitudeFeatureExtractor
from signal_processing.features.correlation import CorrelationFeatureExtractor
from signal_processing.features.higher_order import HigherOrderFeatureExtractor
from signal_processing.features.phase import PhaseFeatureExtractor
from signal_processing.features.statistics import StatisticsFeatureExtractor

LABELS = ("bpsk", "qpsk", "16qam", "64qam")
SAMPLE_RATE = 1_000_000
WINDOW = 4096
PROFILE = "amc_1msps_4096_dc_joint_rms_v1"

FEATURES = (
    "amplitude.mean", "amplitude.std", "amplitude.crest_factor",
    "stats.amplitude.skewness", "stats.amplitude.excess_kurtosis",
    "stats.amplitude.q05", "stats.amplitude.q25", "stats.amplitude.q75", "stats.amplitude.q95",
    "phase.circular_resultant_length", "phase.increment_std_rad", "phase.increment_abs_mean_rad",
    "higher_order.normalized_abs_c20", "higher_order.normalized_abs_c40",
    "higher_order.normalized_abs_c41", "higher_order.normalized_abs_c42",
    "higher_order.normalized_abs_c60", "higher_order.normalized_abs_c63",
    "correlation.nonzero_peak_magnitude", "correlation.mean_nonzero_magnitude",
    "correlation.rms_nonzero_magnitude",
)


class WindowQualityError(ValueError):
    """The supplied IQ does not meet the classification window contract."""


class ModulationFeatures:
    def __init__(self):
        self.aggregator = FeatureAggregator(FeatureRegistry([
            AmplitudeFeatureExtractor(), StatisticsFeatureExtractor(), PhaseFeatureExtractor(),
            HigherOrderFeatureExtractor(), CorrelationFeatureExtractor(),
        ]))
        self.stream = StreamInfo("amc-window", PROFILE, SAMPLE_RATE)

    def extract(self, iq, sample_rate):
        iq = np.asarray(iq)
        if sample_rate != SAMPLE_RATE or iq.shape != (WINDOW,) or not np.iscomplexobj(iq):
            raise WindowQualityError(f"Expected {WINDOW} complex samples at {SAMPLE_RATE} samples/s")
        z = iq.astype(np.complex128)
        if not np.isfinite(z).all():
            raise WindowQualityError("IQ contains nonfinite samples")
        scale = max(float(np.max(np.abs(z.real))), float(np.max(np.abs(z.imag))))
        if scale == 0:
            raise WindowQualityError("IQ has no signal variation")
        z /= scale
        z -= z.mean()
        rms = np.sqrt(np.mean(np.abs(z)**2))
        if rms == 0:
            raise WindowQualityError("IQ has no signal variation")
        event = SignalEvent("amc-window", self.stream, (z/rms).astype(np.complex64),
                            event_start_sample=0, event_end_sample=WINDOW,
                            detected_start_sample=0, detected_end_sample=WINDOW, trigger_sample=0)
        vector = self.aggregator.extract(SignalContext(event))
        return np.array([vector.features[key].value if vector.features[key].valid else np.nan
                         for key in FEATURES], dtype=np.float64)
