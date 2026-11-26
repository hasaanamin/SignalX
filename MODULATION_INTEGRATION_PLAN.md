# Modulation classification for SignalX

1. Train an offline baseline for BPSK, QPSK, 8-PSK, 16-QAM, 64-QAM, binary FSK
   and GMSK. Use 8,192-sample windows at 1 MS/s with matched bandwidth and
   independent TorchSig and reference waveform parents. Split before cropping
   or augmentation. Keep low SNR, interfering emitters and unseen modulation
   families in the evaluation.
2. Compare a band-limited feature model with a model that adds blind symbol
   timing and phase features. Select the variant and operating thresholds on
   development parents. Evaluate the frozen selection on test parents. Retain
   window-level predictions and log how many inputs the model declines.
3. Give the demodulator a concrete label only when classification passes the
   confidence and signal-evidence gates. Report `unknown`, `insufficient_data`
   or `invalid_window` otherwise. Classify LTE from repeated PSS/SSS matches,
   then authorize PBCH for that cell. The MIB requires a passing BCH CRC.
   LTE data-channel modulation is determined by the LTE receiver.
4. Expose file prediction and an API for immutable `SignalEvent` captures.
   Keep inference outside the acquisition callback so it can run on demand.
   Standalone captures at native acquisition rates use anti-alias filtering
   before conversion to 1 MS/s. Auto mode checks for LTE on observations of at
   least 80 ms and can use the standalone model for shorter narrowband captures.
   The classification capture factory uses a separate bounded ring and event
   profile to retain observations longer than the current 4,096-sample cap.
5. Use these initial synthetic evaluation gates for known parents at SNR ≥10 dB:
   at least 95% precision among accepted decisions for each modulation, at
   least 70% coverage for each modulation, and no more than 5% false acceptance
   on the held-out challenge set. Report overall accuracy, by-SNR confusion,
   and per-family challenge acceptance. For LTE report CRC-confirmed recall,
   false labels, and coverage on the available synthetic and recorded inputs.
   A failure triggers diagnosis and another development attempt where the
   evidence supports a change. Keep test cohorts separate across attempts.
6. Repeat qualification at +0.5, +1, +2, +3, +5, +10, +15, +20 and +25 dB.
   Require at least 70% correct routes per class at each measured positive-SNR
   level and at least 95% precision. Include challenge signals when measuring
   false routes. Measure LTE classification and MIB CRC outcomes separately,
   and count PBCH decoder calls on non-LTE observations.

The first holdout identified 256-QAM and 4-FSK as the main unsupported inputs
that could be sent to the wrong demodulator. The retry also requires at most
10% false acceptance on each of those two families individually.

The initial operating profile is one isolated emitter with roughly 80–180 kHz
nominal occupied bandwidth for standalone AMC, or FDD normal-CP LTE monitored
at 1.92/2 MS/s. Evaluate these profiles before demodulator dispatch is enabled
by default. An over-the-air claim also needs independent radio sessions.

The executed runs, restricted checkpoint and unresolved 64-QAM route are
documented in [the evaluation report](MODULATION_INTEGRATION_RESULTS.md).

The timing features use periodicity in nonlinear transforms of the received
signal, as described in [Gardner's timing survey](https://faculty.engineering.ucdavis.edu/gardner/wp-content/uploads/sites/146/2014/05/Cyclostationarity.pdf).
The LTE evidence path uses the physical channels in
[3GPP TS 36.211](https://www.etsi.org/deliver/etsi_ts/136200_136299/136211/18.00.01_60/ts_136211v180001p.pdf).
