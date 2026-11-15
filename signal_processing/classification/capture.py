"""Explicit detector capture profile for on-demand standalone classification."""

from dataclasses import replace

from signal_processing.detection import POSITIVE_SNR_IID, POSITIVE_SNR_IID_1920


def create_standalone_capture_pipeline(stream, calibrated_mean_power):
    """Retain enough contiguous IQ for the classifier's 8.192 ms observation.

    Callers own the pipeline and can submit completed events to a separate
    classification worker. The resulting profile has its own identity.
    """
    profiles = {1_000_000: POSITIVE_SNR_IID, 1_920_000: POSITIVE_SNR_IID_1920}
    if stream.sample_rate_hz not in profiles:
        raise ValueError("Standalone adaptive capture supports 1 or 1.92 MS/s")
    profile = replace(profiles[stream.sample_rate_hz], name="standalone_amc_capture",
                      ring_capacity=65_536, max_event_samples=32_768)
    return profile.create_pipeline(stream, calibrated_mean_power, enable_feature_analysis=False)
