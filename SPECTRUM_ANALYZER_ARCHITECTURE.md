# SignalX spectrum analyzer benchmark and architecture

## Commercial benchmark

| Capability | Vendor reference | Fit for SignalX |
| --- | --- | --- |
| Spectrum traces and live display | Aaronia RTSA-Suite PRO documents trace rules including max hold, a waterfall, and a separate histogram. Keysight FieldFox documents spectrum traces and averaging. [Aaronia traces](https://rtsa-manual.aaronia.com/en/Content/C_Operation/WrappedSpectrum/Traces.htm), [Aaronia RF measurements](https://rtsa-manual.aaronia.com/en/Content/C_Operation/Directories/RF%20Measurements.htm), [Keysight FieldFox SA mode](https://helpfiles.keysight.com/csg/A_Series_FieldFox_WebHelp/Chapter_7_SA_(Spectrum_Analyzer)_Mode_(Option_233_Mixed_Analyzers).htm) | Reuse the spectrum and waterfall. Add a snapshot power average and max hold. A density view is feasible over sampled spectra with a declared observation count. |
| Markers and upper limits | Keysight RTSA supports peak searches, fixed delta references, and limit lines. Aaronia exposes spectral conditions and a separate trigger block. [Keysight RTSA commands](https://helpfiles.keysight.com/csg/FFProgrammingHelpWebHelp/A_RTSA_Mode_Commands.htm), [Aaronia RF measurements](https://rtsa-manual.aaronia.com/en/Content/C_Operation/Directories/RF%20Measurements.htm) | Add a peak search and fixed delta reference on the displayed trace, plus a flat upper limit inside the selected band. |
| Band measurements | Aaronia has a Channel Power block. Keysight's analyzer modes include channel power, occupied bandwidth, adjacent channel power, and spectrum emission mask. [Aaronia RF measurements](https://rtsa-manual.aaronia.com/en/Content/C_Operation/Directories/RF%20Measurements.htm), [Keysight channel measurements](https://helpfiles.keysight.com/csg/FFProgrammingHelpWebHelp/SENSe_MEASurement_CHANnel.htm) | Add channel power and 99% occupied bandwidth. Adjacent-channel ratios and zero-span power versus time can build on the resulting band measurements. |
| Measurement export and capture replay | Keysight RTSA can save a trace to CSV. Aaronia RTSA-Suite PRO supports IQ recording and replay. [Keysight RTSA commands](https://helpfiles.keysight.com/csg/FFProgrammingHelpWebHelp/A_RTSA_Mode_Commands.htm), [Aaronia RTSA-Suite PRO](https://aaronia.com/en/solutions/rtsa-suite-pro-software) | Add trace CSV export and reuse Wideband's existing IQ file input. Continuous recording with pre/post-trigger IQ needs a source-side capture integration. |
| FFT settings and hardware capabilities | Aaronia exposes FFT size and RBW settings and documents model-specific real-time bandwidth. Keysight documents frequency-mask triggering on overlapped FFTs and instrument-specific probability of intercept. [Aaronia FFT quick guide](https://downloads.aaronia.com/manuals/V6-RTSA_Suite-PRO_Quick-Guide.pdf#page=10), [Aaronia SPECTRAN V6 PLUS](https://aaronia.com/en/produkte/spectrum-analyzer/spectran-v6-x), [Keysight frequency-mask triggering](https://helpfiles.keysight.com/csg/89600B/Webhelp/Subsystems/gui/content/fmt-style.htm), [Keysight RTSA overview](https://www.keysight.com/ch/de/products/spectrum-analyzers-signal-analyzers/real-time-spectrum-analyzers.war.html) | FFT size and equivalent noise bandwidth controls are feasible after measuring latency and trace reset behavior. Guaranteed intercept, calibrated RF levels, and wide swept coverage require separate hardware work. |

## Placement in the current pipeline

```mermaid
flowchart LR
    Sources[Demo, IQ recording, PlutoMonitor] --> Capture[Capture IQ and metadata]
    Capture --> Preview[Wideband preview worker<br/>Hann FFT and linear PSD]
    Preview --> Display[Wideband waterfall and trace]
    Display --> Diagnostics[Markers, upper limit and CSV export]
    Preview --> Band[Selected row and band measurements]
    Capture --> Channel[Existing selected-channel isolation]
    Display --> Channel
    Channel --> Receiver[AMC or LTE receiver]
```

The demo console's `WidebandPage` owns the active source, selected time and band, and GUI state. Its existing executor builds preview spectra while Pluto acquisition drains independently. The preview uses 1024-point two-sided Hann periodograms and samples a bounded number of FFT frames per waterfall row. All new analyzer calculations use that display branch. The selected-channel path continues to use the capture IQ, `isolate_band`, and `ChannelAnalyzer`. The runtime detector and LTE processing operate on their existing inputs.

The digital reference is a complex sinusoid with magnitude 1. PSD uses dBFS/Hz. Power integrated across frequency uses dBFS. File values depend on how the capture was scaled, and RF input power in dBm requires an applicable receiver and path calibration.

## Feature designs

### 1. Trace modes

- **Placement and reuse.** Reduce the same linear periodograms inside `wideband_data.preview`. Preserve the current waterfall rows and selected-row trace. Add a linear power average over the sampled snapshot and a per-bin maximum across its retained FFT frames. The same FFT supplies all three results.
- **Changes.** Extend `Spectrum` with the per-row linear PSD and two precomputed traces. `WidebandPage` switches the visible curve among Selected row, Snapshot average, and Max hold. Max hold also accumulates per-bin maxima across displayed live snapshots. Opening a source starts a new hold. Reset seeds it with the current snapshot. The existing freeze control freezes the displayed data and hold updates. Live polling and FFT subsampling define the observation coverage.
- **Check.** Use unequal-amplitude tones and verify that averaging happens before the logarithm, a short retained tone survives in max hold, and a new source resets the old hold.

### 2. Peak and delta markers

- **Placement and reuse.** Search the active spectrum curve and use its FFT bin grid. Limit the peak search to the configured usable span and visible x-range. Use the capture's RF center when known and show baseband offset otherwise.
- **Changes.** Add a peak button and movable marker. Marker frequency stays fixed when the trace updates and its amplitude follows that trace. A reference button saves the current frequency and PSD for signed frequency and level differences. A new source clears the reference and marker.
- **Check.** Measure tones at known offsets and levels, check the sign of the delta, and verify that waterfall selections still set the channel independently.

### 3. Channel power and occupied bandwidth

- **Placement and reuse.** Measure the selected waterfall row's linear PSD within the existing draggable channel band. Sum the selected bin densities times `sample_rate / FFT_SIZE` for channel power. Pass the same bins to `BandwidthFeatureExtractor` in its existing raw PSD mode for equal-tail 99% occupied bandwidth.
- **Changes.** Add a readout for dBFS and bandwidth. Both measurements use bin centers inside the band, include noise, and update with time and selection. A band with no bins has no measurement, and occupied bandwidth requires at least two bins with positive total power. Max hold and snapshot average affect the displayed curve while the time-selected measurement retains its own row scope.
- **Check.** Integrate a known complex tone and use a known flat spectrum to verify occupied bandwidth. Check empty and silent bands.

### 4. Upper limit check

- **Placement and reuse.** Compare the active trace's PSD bins with one user-entered upper level within the draggable band. Reuse the trace selector and band geometry. The maximum determines the worst frequency and remaining headroom or overage.
- **Changes.** Add a toggle and numeric threshold in dBFS/Hz. Draw the limit over the tested band and show Pass, Fail, or no bins. An equal value passes. This is a display-based limit check. A future trigger would require continuous spectrum observation and integration with the existing sample-retention and capture modules.
- **Check.** Verify fail, pass, exact equality, and exclusion of a larger peak outside the band.

### 5. Trace CSV export

- **Placement and reuse.** Export the same trace displayed in Wideband with one row per FFT bin. Capture the arrays and source metadata before the save dialog so live updates cannot mix preview revisions in one export.
- **Changes.** Add a save action using the standard CSV writer. Include offset and optional RF frequency, PSD, source, trace type, rate, snapshot sample range, selected row timing when applicable, and hold start when applicable. Preserve the precision of the stored data and replace the destination only after the CSV has been written successfully.
- **Check.** Read the CSV back and verify column units, one row per bin, agreement with rendered values, and blank RF frequency for an IQ file with no RF center.
