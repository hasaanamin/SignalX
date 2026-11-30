# SignalX pulse and deep analysis

## Vendor workflows

| Reference | SignalX feature |
| --- | --- |
| Aaronia IQ Pulse Inspector records IQ, displays a waterfall, and lets the operator mark a signal of interest. Its IQ Vector Scope displays I and Q together. [Aaronia RTSA-Suite PRO blocks](https://downloads.aaronia.com/manuals/RTSA-Suite_PRO_Software-Blocks.pdf#page=10) | Deep Analysis records and recalls IQ, recomputes a zoomed waterfall, and sends a rectangular time-frequency selection to a spectrum, power trace, and IQ scatter plot. |
| Keysight VSA Pulse Analysis links amplitude, phase, and frequency traces with a per-pulse table. Its time metrics include width, PRI, PRF, duty cycle, and edge times. [Keysight Pulse Analysis](https://helpfiles.keysight.com/csg/89600B/Webhelp/Subsystems/pulse/content/mnu_meassetup_pulse.htm), [Keysight pulse time metrics](https://helpfiles.keysight.com/csg/89600B/Webhelp/Subsystems/advancedradar/content/metric_all_time.htm) | Pulse Analysis links a thresholded power overview and selectable pulse table to envelope, instantaneous frequency, relative phase, and pulse spectrum. An adjustable minimum width and threshold control detection. |
| Keysight's record player exposes a selectable time region, and the VSA can download part of a recording at the measurement span. [Keysight recordings](https://helpfiles.keysight.com/csg/89600B/Webhelp/Subsystems/gui/content/record_about_recordings.htm), [Keysight recording region controls](https://helpfiles.keysight.com/csg/89600B/Webhelp/Subsystems/gui/content/source_control_tab.htm) | Deep Analysis supports viewport zoom and pan, zoom to selection, reset zoom, and transfer of band-filtered IQ to Pulse Analysis. |

## Pipeline

```mermaid
flowchart LR
    Pluto[PlutoSourceFactory / IQBlock] --> Monitor[Existing Wideband PlutoMonitor]
    Monitor --> Wideband[Existing rolling Wideband preview]
    Monitor --> Writer[Bounded live recorder]
    Demo[Pulsed IQ demo] --> Writer
    Writer --> File[SigMF data and metadata]
    File --> Capture[Memory-mapped Capture]
    Raw[Complex NPY or CF32] --> Capture
    Capture --> View[Viewport FFTs, spectrum and waterfall]
    Capture --> Gate[Time-frequency selection and IQ gate]
    View --> Gate
    Gate --> Results[Selected power, spectrum and IQ scatter]
    Gate --> Pulse[Pulse detection and per-pulse analysis]
    Wideband --> Pulse
    Capture --> Pulse
```

### Pulse Analysis

- **Placement and reuse.** Use the Wideband `Capture` IQ and sample coordinates, including a Pluto snapshot, an IQ file, the pulse demo, or a Deep Analysis selection. Reuse the app's plot widgets and two-sided Hann PSD normalization. Pulse detection runs in the analysis worker on the selected observation.
- **Changes.** Compute a short smoothed power envelope, sample runs over an adjustable dBFS threshold, and minimum-width detection. Report threshold-crossing width, PRI/PRF from successive detected starts, duty cycle, and peak power. Measure 10–90% amplitude edges where both crossings are available. The pulse table selects the synchronized envelope, adjacent-sample frequency, relative phase, and spectrum plots. Pulses touching the capture boundary are flagged, and timing displays identify the detection threshold. Automatic threshold uses an estimate of low-level power and can be replaced by a manual value.
- **Check.** Use known chirps with fixed width and PRI, silence, boundary pulses, and the minimum-width control. Confirm table selection changes the plots.

### Live recording and recall

- **Placement and reuse.** Add a recorder tap to the existing `PlutoMonitor` at contiguous `IQBlock` delivery. The monitor's immutable blocks can be queued by reference before its display snapshot decimation. Disk writes run on a separate thread. The demo feeds the same recorder using positioned IQ blocks.
- **Changes.** Provide timed recording with early stop. Record little-endian complex64 IQ and source sample index, sample rate, and available center frequency. Publish the metadata after the IQ is written and clean up a partial recording on a handled write failure, continuity fault, or queue overrun. Reopen the `.sigmf-meta` / `.sigmf-data` pair or a raw `.cf32` / complex `.npy` file as a memory map, giving raw files a user-entered rate. The initial SigMF reader accepts contiguous single-channel `cf32_le` with a single tuning. [SigMF specification](https://sigmf.org/)
- **Check.** Verify exact saved IQ and coordinates with a simulated live source, early stop, gaps, write collision, and reopening a file at its recorded rate.

### Deep Analysis waterfall and selection

- **Placement and reuse.** Apply Wideband's Hann, two-sided PSD convention to bounded groups of windows over the original IQ. Maintain analysis and display work outside the GUI thread. Waterfall time is relative to the recording and frequency is offset from the recording center.
- **Changes.** Compute a fresh spectrogram for the visible viewport after each settled zoom or pan. Use closer frame centers as time narrows and longer FFT windows for narrower frequency spans, subject to the samples available and the time-frequency tradeoff. Show frame spacing and FFT bin width. A draggable, resizable rectangle selects time and frequency, with commands to fit the viewport to it and to select the viewport again. Read the selected time samples and apply an explicit FFT band gate before computing selected power, spectrum and centered IQ scatter. Use an interval of up to 2 million samples for waveform graphs and keep the overview available for the entire recording. An action transfers the gated observation to Pulse Analysis, with the original frequency offset and time origin preserved.
- **Check.** Narrow the time and frequency extents and verify that the FFT grid changes. Gate one of two tones and verify that only the chosen component contributes to the selected waveform. Exercise file recall, zoom, and cross-tab pulse inspection in Qt.
