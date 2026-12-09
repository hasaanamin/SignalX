"""Interactive spectrum and waterfall with one selectable analysis band."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from signal_processing.ui import wideband_data as data
from signal_processing.ui.wideband_measurements import measure_band, peak_index, write_trace_csv


class WidebandPage(QWidget):
    completed = pyqtSignal(str, object, str)
    channel_selected = pyqtSignal(object)
    recording_opened = pyqtSignal(object)

    def __init__(self, make_plot):
        super().__init__()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wideband-analysis")
        self._capture = self._history = self._monitor = None
        self._recorder = self._last_recording = None
        self._analysis_pending = False
        self._max_hold_db = self._hold_start_sample = None
        self._reference = None
        self._row = 0
        self._frozen = self._busy = self._preview_pending = self._closed = False
        self.completed.connect(self._complete)

        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.demo = QPushButton("Simultaneous-signal demo")
        self.open_file = QPushButton("Open IQ file…")
        self.pluto = QPushButton("Start Pluto…")
        self.freeze = QPushButton("Freeze view")
        self.record = QPushButton("Record IQ…")
        self.open_saved = QPushButton("Open saved recording in Deep Analysis")
        self.open_saved.hide()
        self.analyze = QPushButton("Analyze selected channel")
        self.analyze.setProperty("role", "primary")
        for button in (self.demo, self.open_file, self.pluto, self.freeze, self.record):
            controls.addWidget(button)
        controls.addStretch()
        controls.addWidget(self.analyze)
        layout.addLayout(controls)
        self.demo_channels = QWidget()
        demo_controls = QHBoxLayout(self.demo_channels)
        demo_controls.setContentsMargins(0, 0, 0, 0)
        demo_controls.addWidget(QLabel("Synthetic channels"))
        self.demo_selectors = {}
        for channel in data.DEMO_CHANNELS:
            button = QPushButton(f"{channel.name}  {channel.center_hz / 1e6:+.2f} MHz")
            button.clicked.connect(lambda _, selected=channel: self._select_demo_channel(selected))
            demo_controls.addWidget(button)
            self.demo_selectors[channel.name] = button
        demo_controls.addStretch()
        self.demo_channels.hide()
        layout.addWidget(self.demo_channels)
        self.status = QLabel("Open a recording, connect a Pluto, or try the simultaneous-signal demo.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        measurements = QHBoxLayout()
        self.trace_mode = QComboBox()
        self.trace_mode.setAccessibleName("Spectrum trace mode")
        self.trace_mode.addItem("Selected row", "selected_row")
        self.trace_mode.addItem("Snapshot average", "snapshot_average")
        self.trace_mode.addItem("Max hold", "max_hold")
        self.reset_hold = QPushButton("Reset hold")
        self.reset_hold.setToolTip("Restart max hold from the displayed snapshot.")
        self.find_peak = QPushButton("Peak search")
        self.find_peak.setToolTip("Find the strongest bin in the visible, usable spectrum. Drag the marker to move it.")
        self.set_reference = QPushButton("Set delta ref")
        self.set_reference.setToolTip("Save the marker's frequency and level as a fixed reference.")
        self.enable_limit = QCheckBox("Upper limit")
        self.enable_limit.setToolTip("Test the displayed trace inside the selected band.")
        self.limit_level = QDoubleSpinBox()
        self.limit_level.setAccessibleName("Upper limit level")
        self.limit_level.setRange(-200, 100)
        self.limit_level.setDecimals(1)
        self.limit_level.setValue(-70)
        self.limit_level.setSuffix(" dBFS/Hz")
        self.export = QPushButton("Export CSV…")
        for widget in (self.trace_mode, self.reset_hold, self.find_peak, self.set_reference):
            measurements.addWidget(widget)
        measurements.addStretch()
        for widget in (self.enable_limit, self.limit_level, self.export):
            measurements.addWidget(widget)
        layout.addLayout(measurements)

        self.spectrum = make_plot()
        self.spectrum.setLabel("left", "dBFS/Hz", color="#9fb1c4")
        self.spectrum.getAxis("bottom").setStyle(showValues=False)
        self.spectrum.setMouseEnabled(x=True, y=False)
        self.curve = self.spectrum.plot(pen=pg.mkPen("#5ddedf", width=1.5))
        self.region = pg.LinearRegionItem(brush=(93, 222, 223, 45), pen="#5ddedf")
        self.region.setZValue(10)
        self.region.hide()
        self.spectrum.addItem(self.region, ignoreBounds=True)
        self.marker = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("#f7c674", width=2))
        self.marker.setZValue(12)
        self.marker.hide()
        self.spectrum.addItem(self.marker, ignoreBounds=True)
        self.reference_marker = pg.InfiniteLine(angle=90, pen=pg.mkPen("#aeb4fa", style=Qt.PenStyle.DashLine))
        self.reference_marker.setZValue(11)
        self.reference_marker.hide()
        self.spectrum.addItem(self.reference_marker, ignoreBounds=True)
        self.limit_curve = pg.PlotCurveItem(pen=pg.mkPen("#f79396", width=2, style=Qt.PenStyle.DashLine))
        self.spectrum.addItem(self.limit_curve, ignoreBounds=True)
        layout.addWidget(self.spectrum, 2)

        trace_readouts = QHBoxLayout()
        self.marker_readout = QLabel()
        self.marker_readout.setWordWrap(True)
        self.limit_readout = QLabel()
        trace_readouts.addWidget(self.marker_readout, 1)
        trace_readouts.addWidget(self.limit_readout)
        layout.addLayout(trace_readouts)

        self.waterfall = make_plot()
        self.waterfall.setLabel("bottom", "Frequency offset (MHz)", color="#9fb1c4")
        self.waterfall.setLabel("left", "Time (ms)", color="#9fb1c4")
        self.waterfall.setMouseEnabled(x=False, y=False)
        self.waterfall.invertY(True)
        self.waterfall.setXLink(self.spectrum)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setColorMap(pg.colormap.get("inferno"))
        self.waterfall.addItem(self.image)
        self.band_overlay = pg.LinearRegionItem(movable=False, brush=(93, 222, 223, 28), pen="#5ddedf")
        self.band_overlay.setZValue(10)
        self.band_overlay.hide()
        self.waterfall.addItem(self.band_overlay, ignoreBounds=True)
        self.cursor = pg.InfiniteLine(angle=0, pen=pg.mkPen("#a5edee", width=1.4))
        self.cursor.setZValue(11)
        self.cursor.hide()
        self.waterfall.addItem(self.cursor, ignoreBounds=True)
        self.demo_labels = []
        for channel in data.DEMO_CHANNELS:
            tag = pg.TextItem(channel.name, color="#e9f0f7", anchor=(.5, 0),
                              fill=pg.mkBrush(11, 20, 30, 220), border=pg.mkPen("#456478"))
            tag.setPos(channel.center_hz / 1e6, 5)
            tag.setZValue(12)
            tag.hide()
            self.waterfall.addItem(tag, ignoreBounds=True)
            self.demo_labels.append(tag)
        self.waterfall.scene().sigMouseClicked.connect(self._pick_time_and_frequency)
        layout.addWidget(self.waterfall, 3)

        self.selection = QLabel("Drag the spectrum band edges to select a channel. Click the waterfall to choose frequency and time.")
        self.selection.setWordWrap(True)
        self.selection.setToolTip(self.selection.text())
        layout.addWidget(self.selection)
        self.band_readout = QLabel()
        self.band_readout.setWordWrap(True)
        self.band_readout.setToolTip("Measurements use the waterfall row and FFT bins centered inside the selected band.")
        layout.addWidget(self.band_readout)
        self.result = QLabel()
        self.result.setTextFormat(Qt.TextFormat.PlainText)
        self.result.setWordWrap(True)
        self.result.setMinimumHeight(35)
        layout.addWidget(self.result)
        layout.addWidget(self.open_saved, alignment=Qt.AlignmentFlag.AlignLeft)
        self.region.sigRegionChanged.connect(self._describe_selection)
        self.region.sigRegionChanged.connect(self._update_limit)
        self.demo.clicked.connect(lambda: self._load(data.example, demo=True))
        self.open_file.clicked.connect(self._choose_recording)
        self.pluto.clicked.connect(self.choose_pluto)
        self.freeze.clicked.connect(self._toggle_freeze)
        self.record.clicked.connect(self._record_iq)
        self.open_saved.clicked.connect(lambda: self.recording_opened.emit(self._last_recording))
        self.analyze.clicked.connect(self._analyze)
        self.trace_mode.currentIndexChanged.connect(self._update_trace)
        self.reset_hold.clicked.connect(self._reset_max_hold)
        self.find_peak.clicked.connect(self._find_peak)
        self.set_reference.clicked.connect(self._set_delta_reference)
        self.marker.sigPositionChanged.connect(self._update_marker)
        self.marker.sigPositionChangeFinished.connect(self._snap_marker)
        self.enable_limit.toggled.connect(self._limit_changed)
        self.limit_level.valueChanged.connect(self._update_limit)
        self.export.clicked.connect(self._export_trace)

        self._timer = QTimer(self)
        self._timer.setInterval(180)
        self._timer.timeout.connect(self._poll_live)
        self._record_timer = QTimer(self, interval=150)
        self._record_timer.timeout.connect(self._update_recording)
        self._update_controls()

    def _update_controls(self):
        running = self._monitor is not None
        recording = self.recording_in_progress
        self.demo.setEnabled(not running and not self._busy and not recording)
        self.open_file.setEnabled(not running and not self._busy and not recording)
        self.pluto.setEnabled(not self._busy and not recording)
        self.pluto.setText("Stop Pluto" if running else "Start Pluto…")
        self.freeze.setText("Resume live view" if self._frozen else "Freeze view")
        self.freeze.setEnabled(running and not self._busy and self._capture is not None)
        self.analyze.setEnabled(not self._busy and not self._analysis_pending and self._capture is not None)
        saving = recording and self._recorder.input_done.is_set()
        self.record.setText("Saving IQ…" if saving else "Stop recording" if recording else "Record IQ…")
        self.record.setEnabled((recording and not saving) or
                               (not recording and not self._busy and (running or self._capture is not None)))
        self.open_saved.setVisible(self._last_recording is not None)
        has_spectrum = self._history is not None
        self.trace_mode.setEnabled(has_spectrum)
        self.reset_hold.setEnabled(has_spectrum and self.trace_mode.currentData() == "max_hold")
        self.find_peak.setEnabled(has_spectrum)
        self.set_reference.setEnabled(has_spectrum and self.marker.isVisible())
        self.enable_limit.setEnabled(has_spectrum)
        self.limit_level.setEnabled(has_spectrum and self.enable_limit.isChecked())
        self.export.setEnabled(has_spectrum and not self._busy)

    def _submit(self, kind, task):
        if kind == "live":
            self._preview_pending = True
        else:
            self._busy = True
            self._update_controls()

        def deliver(future):
            if self._closed:
                return
            try:
                result = future.result()
            except Exception as exc:
                self.completed.emit(kind, None, str(exc))
            else:
                self.completed.emit(kind, result, "")

        self._executor.submit(task).add_done_callback(deliver)

    def _load(self, source, *, demo=False):
        def task():
            capture = source()
            return capture, data.preview(capture), demo

        self.result.setText("Reading IQ and building the spectrum…")
        self._submit("load", task)

    def _choose_rate(self, rates, parent=None):
        options = {f"{rate / 1e6:g} MS/s": rate for rate in rates}
        selected, ok = QInputDialog.getItem(parent or self, "Complex sample rate", "Sample rate",
                                            list(options), editable=False)
        return options[selected] if ok else None

    def _choose_recording(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Open a wideband IQ recording", "",
                                                 "Complex IQ recordings (*.sigmf-meta *.cf32 *.npy)")
        if not filename:
            return
        path = Path(filename)
        rate = None
        if path.suffix.lower() != ".sigmf-meta":
            rate = self._choose_rate(data.CAPTURE_RATES)
            if rate is None:
                return
        time, ok = QInputDialog.getDouble(self, "Recording position", "Start time in seconds (one-second view)",
                                         0, 0, 1e9, decimals=3)
        if ok:
            self._load(lambda: data.recording(path, rate, time))

    @property
    def live_monitor(self):
        return self._monitor

    def analysis_capture(self):
        monitor = self._monitor
        if monitor is not None and not self._frozen:
            return monitor.snapshot(-1)
        return self._capture

    @property
    def recording_in_progress(self):
        return self._recorder is not None and not self._recorder.done.is_set()

    def set_analysis_pending(self, pending):
        self._analysis_pending = pending
        self._update_controls()

    def _record_iq(self):
        if self.recording_in_progress:
            self._recorder.finish()
            self._update_recording()
            return
        monitor, capture = self._monitor, self._capture
        if monitor is None and capture is None:
            return
        if monitor is not None:
            seconds, accepted = QInputDialog.getDouble(self, "Record live IQ", "Duration (seconds)",
                                                        1, .05, 300, decimals=2)
            if not accepted:
                return
        filename, _ = QFileDialog.getSaveFileName(self, "Save raw IQ", "recording.sigmf-meta",
                                                  "SigMF recordings (*.sigmf-meta)")
        if not filename:
            return
        path = Path(filename)
        try:
            self._recorder = (monitor.start_recording(path, seconds) if monitor is not None
                              else data.record_snapshot(path, capture))
        except (OSError, ValueError) as error:
            self.result.setText(str(error))
            return
        self._record_timer.start()
        self._update_recording()

    def _update_recording(self):
        recorder = self._recorder
        if recorder.done.is_set():
            self._record_timer.stop()
            self._recorder = None
            if recorder.error:
                self.result.setText(f"Recording failed · {recorder.error}")
            else:
                self._last_recording = recorder.path
                self.result.setText(f"Saved {recorder.accepted_samples:,} raw IQ samples · {recorder.path.name}")
        else:
            state = "Saving IQ" if recorder.input_done.is_set() else "Recording IQ"
            self.result.setText(f"{state} · {recorder.accepted_samples / recorder.rate_hz:.2f} s")
        self._update_controls()

    def choose_pluto(self, *, dialog_parent=None):
        if self._monitor is not None:
            self._monitor.stop()
            self._frozen = True
            self.status.setText("Stopping Pluto…")
            self.pluto.setEnabled(False)
            return
        parent = dialog_parent or self
        uri, ok = QInputDialog.getText(parent, "Pluto SDR", "IIO URI", text="ip:192.168.2.1")
        if not ok:
            return
        frequency, ok = QInputDialog.getDouble(parent, "Pluto SDR", "RF center frequency (MHz)",
                                               1860, 325, 3800, decimals=6)
        if not ok:
            return
        rate = self._choose_rate(data.LIVE_RATES, parent)
        if rate is None:
            return
        bandwidth, ok = QInputDialog.getDouble(parent, "Pluto SDR", "Analog RF bandwidth (MHz)",
                                               round(.78 * rate / 1e6, 2), .2, rate / 1e6, decimals=3)
        if not ok:
            return
        gain, ok = QInputDialog.getDouble(parent, "Pluto SDR", "Manual receive gain (dB)",
                                          30, -3, 71, decimals=1)
        if not ok:
            return
        try:
            self._monitor = data.PlutoMonitor(uri, round(frequency * 1e6), rate, round(bandwidth * 1e6), gain)
        except ValueError as exc:
            self.result.setText(str(exc))
            return
        self._reset_plot()
        self._frozen = False
        self.status.setText(f"Connecting to Pluto at {rate / 1e6:g} MS/s…")
        self.result.clear()
        self._timer.start()
        self._update_controls()

    def _reset_plot(self):
        self._capture = self._history = None
        self._clear_markers()
        self._max_hold_db = self._hold_start_sample = None
        self.curve.clear()
        self.limit_curve.clear()
        self.limit_readout.clear()
        self.band_readout.clear()
        self.image.clear()
        self.region.hide()
        self.band_overlay.hide()
        self.cursor.hide()
        self.selection.setText("Drag the spectrum band edges to select a channel. Click the waterfall to choose frequency and time.")
        self._show_demo_channels(False)

    def _poll_live(self):
        monitor = self._monitor
        if monitor is None:
            return
        if monitor.stopped:
            self._timer.stop()
            self._monitor = None
            self._frozen = True
            if monitor.error:
                self.status.setText(f"Pluto stopped · {monitor.error}")
            else:
                self.status.setText("Pluto stopped. The last displayed snapshot is available for analysis.")
            self._update_controls()
            return
        if self._busy or self._preview_pending or self._frozen or not self.isVisible():
            return
        capture = self._capture
        last = capture.start_sample + len(capture.iq) if capture is not None else 0

        def task():
            new_capture = monitor.snapshot(last)
            if new_capture is not None:
                return monitor, new_capture, data.preview(new_capture)
            return None

        self._submit("live", task)

    def _toggle_freeze(self):
        self._frozen = not self._frozen
        self._describe_capture()
        self._update_controls()

    def _analyze(self):
        capture, history = self._capture, self._history
        if capture is None or history is None:
            return
        if self._monitor is not None:
            self._frozen = True
            self._describe_capture()
        lo, hi = (edge * 1e6 for edge in self.region.getRegion())
        time_ms = float(history.row_times_ms[self._row])
        self.channel_selected.emit(data.ChannelSelection(capture, time_ms, lo, hi, history,
                                                         self.trace_mode.currentText(), self._trace_db()))

    def _show_demo_channels(self, visible):
        self.demo_channels.setVisible(visible)
        for tag in self.demo_labels:
            tag.setVisible(visible)

    def _select_demo_channel(self, channel):
        lo = (channel.center_hz - channel.width_hz / 2) / 1e6
        hi = (channel.center_hz + channel.width_hz / 2) / 1e6
        self.region.setRegion((lo, hi))
        self._show_row(int(np.searchsorted(self._history.row_times_ms, 70, side="right") - 1))

    def _complete(self, kind, result, error):
        if self._closed:
            return
        if kind == "live":
            self._preview_pending = False
            if error and self._monitor is not None and not self._frozen:
                self.result.setText(error)
            elif result is not None and result[0] is self._monitor and not self._frozen:
                _, capture, history = result
                self._display(capture, history, reset=self._capture is None, demo=False)
                self._update_controls()
            return
        self._busy = False
        if error:
            self.result.setText(error)
        elif kind == "load":
            capture, history, demo = result
            self._display(capture, history, reset=True, demo=demo)
            self.result.clear()
        self._update_controls()

    def _display(self, capture, history, *, reset, demo):
        self._capture, self._history = capture, history
        if reset:
            self._clear_markers()
            self._row = 0
            self._max_hold_db = history.max_hold_db
            self._hold_start_sample = capture.start_sample
        else:
            self._max_hold_db = np.maximum(self._max_hold_db, history.max_hold_db)
        rate = capture.rate_hz
        step = rate / len(history.frequency_hz)
        left = (-rate / 2 - step / 2) / 1e6
        right = (rate / 2 - step / 2) / 1e6
        end_ms = float(history.row_times_ms[-1])
        self.image.setImage(history.power_db, autoLevels=False, levels=data.waterfall_levels(history))
        self.image.setRect(QRectF(left, 0, right - left, end_ms))
        self.waterfall.setYRange(0, end_ms, padding=0)
        if reset:
            self.spectrum.setXRange(left, right, padding=0)
            limit = self._selection_limit_mhz()
            self.marker.setBounds((-limit, limit))
            self.region.setBounds((-limit, limit))
            self._show_demo_channels(demo)
            if demo:
                self._select_demo_channel(data.DEMO_CHANNELS[0])
            else:
                half = min(.18, limit)
                self.region.setRegion((-half, half))
            self.region.show()
            self.band_overlay.show()
            self.cursor.show()
        time_ms = 70 if demo else (min(50, end_ms / 4) if self._monitor is not None else 0)
        self._show_row(int(np.searchsorted(history.row_times_ms, time_ms, side="right") - 1))
        self._describe_capture()

    def _show_row(self, row):
        history = self._history
        self._row = min(max(0, row), len(history.power_db) - 1)
        self.cursor.setValue(float(history.row_times_ms[self._row]))
        self._update_trace()
        self._describe_selection()

    def _trace_db(self):
        mode = self.trace_mode.currentData()
        if mode == "max_hold":
            return self._max_hold_db
        if mode == "snapshot_average":
            return self._history.average_db
        return self._history.power_db[self._row]

    def _update_trace(self):
        if self._history is None:
            return
        self.curve.setData(self._history.frequency_hz / 1e6, self._trace_db())
        self._update_marker()
        self._update_limit()
        self._update_controls()

    def _reset_max_hold(self):
        self._max_hold_db = self._history.max_hold_db
        self._hold_start_sample = self._capture.start_sample
        self._update_trace()

    def _clear_markers(self):
        self._reference = None
        self.marker.hide()
        self.reference_marker.hide()
        self.marker_readout.clear()

    def _find_peak(self):
        lower, upper = self.spectrum.viewRange()[0]
        limit = self._selection_limit_mhz()
        frequencies = self._history.frequency_hz
        index = peak_index(frequencies, self._trace_db(), max(lower, -limit) * 1e6,
                           min(upper, limit) * 1e6)
        if index is None:
            self.marker_readout.setText("No FFT bins in the visible usable span.")
            return
        self.marker.setValue(frequencies[index] / 1e6)
        self.marker.show()
        self._update_marker()
        self._update_controls()

    def _marker_value(self):
        frequencies = self._history.frequency_hz
        limit = self._selection_limit_mhz() * 1e6
        start = np.searchsorted(frequencies, -limit)
        stop = np.searchsorted(frequencies, limit, side="right")
        index = start + int(np.argmin(np.abs(frequencies[start:stop] - self.marker.value() * 1e6)))
        return float(frequencies[index]), float(self._trace_db()[index])

    def _snap_marker(self):
        frequency, _ = self._marker_value()
        self.marker.setValue(frequency / 1e6)

    def _frequency_text(self, offset_hz):
        center = self._capture.center_hz
        if center is not None:
            return f"{(center + offset_hz) / 1e6:.6f} MHz RF"
        return f"{offset_hz / 1e6:+.6f} MHz offset"

    def _update_marker(self):
        if not self.marker.isVisible():
            return
        frequency, level = self._marker_value()
        text = f"Marker {self._frequency_text(frequency)} · {level:.1f} dBFS/Hz"
        if self._reference is not None:
            ref_frequency, ref_level = self._reference
            text += f" · Δ {(frequency - ref_frequency) / 1e3:+.3f} kHz / {level - ref_level:+.1f} dB"
        self.marker_readout.setText(text)

    def _set_delta_reference(self):
        self._reference = self._marker_value()
        self.reference_marker.setValue(self._reference[0] / 1e6)
        self.reference_marker.show()
        self._update_marker()

    def _limit_changed(self):
        self._update_controls()
        self._update_limit()

    def _update_limit(self):
        if self._history is None or not self.enable_limit.isChecked():
            self.limit_curve.clear()
            self.limit_readout.clear()
            return
        lower, upper = self.region.getRegion()
        limit = self.limit_level.value()
        self.limit_curve.setData([lower, upper], [limit, limit])
        frequencies = self._history.frequency_hz
        trace = self._trace_db()
        index = peak_index(frequencies, trace, lower * 1e6, upper * 1e6)
        if index is None:
            self.limit_readout.setText("Limit · no FFT bins in selected band")
            return
        margin = limit - float(trace[index])
        outcome = f"Pass · {margin:.1f} dB headroom" if margin >= 0 else f"Fail · {-margin:.1f} dB over"
        self.limit_readout.setText(f"{outcome} at {self._frequency_text(frequencies[index])}")

    def _export_trace(self):
        capture, history, trace = self._capture, self._history, self._trace_db()
        mode = self.trace_mode.currentData()
        row = self._row if mode == "selected_row" else None
        hold_start = self._hold_start_sample if mode == "max_hold" else None
        filename, _ = QFileDialog.getSaveFileName(self, "Export spectrum trace", "spectrum.csv", "CSV (*.csv)")
        if not filename:
            return
        path = Path(filename)
        try:
            write_trace_csv(path, capture, history, mode, trace, row=row, hold_start_sample=hold_start)
        except OSError as exc:
            self.result.setText(f"Could not export spectrum trace · {exc}")
        else:
            self.result.setText(f"Exported {len(trace):,} bins to {path.name}")

    def _pick_time_and_frequency(self, event):
        if self._history is None or event.button() != Qt.MouseButton.LeftButton:
            return
        view = self.waterfall.getViewBox()
        if not view.sceneBoundingRect().contains(event.scenePos()):
            return
        if self._monitor is not None and not self._frozen:
            self._toggle_freeze()
        point = view.mapSceneToView(event.scenePos())
        times = self._history.row_times_ms
        lo, hi = self.region.getRegion()
        half = (hi - lo) / 2
        limit = self._selection_limit_mhz()
        center = float(np.clip(point.x(), -limit + half, limit - half))
        self.region.setRegion((center - half, center + half))
        self._show_row(int(np.searchsorted(times, point.y(), side="right") - 1))

    def _selection_limit_mhz(self):
        capture = self._capture
        guard = min(80_000, capture.rate_hz / 4)
        return min(capture.rf_bandwidth_hz or capture.rate_hz, capture.rate_hz - guard) / 2e6

    def _describe_selection(self):
        if self._history is None:
            return
        lo, hi = self.region.getRegion()
        self.band_overlay.setRegion((lo, hi))
        width = (hi - lo) * 1000
        row = min(self._row, len(self._history.power_db) - 1)
        time_ms = self._history.row_times_ms[row]
        self.selection.setText(
            f"Selected {lo:+.3f} to {hi:+.3f} MHz · {width:.0f} kHz · {time_ms:.1f} ms into snapshot"
        )
        band = measure_band(self._history, row, lo * 1e6, hi * 1e6)
        if band is None:
            self.band_readout.setText("Selected-row measurements · no FFT bins in selected band")
            return
        bandwidth = "unavailable" if band.occupied_hz is None else f"{band.occupied_hz / 1e3:.2f} kHz"
        power = "−∞" if np.isneginf(band.power_dbfs) else f"{band.power_dbfs:.2f}"
        self.band_readout.setText(f"Selected row · Channel power {power} dBFS · 99% occupied BW {bandwidth}")

    def _describe_capture(self):
        capture = self._capture
        if capture is None:
            return
        details = f"{capture.name} · {capture.rate_hz / 1e6:g} MS/s"
        if capture.center_hz is not None:
            details += f" · {capture.center_hz / 1e6:g} MHz RF center"
        if capture.rf_bandwidth_hz is not None:
            details += (f" · {capture.rf_bandwidth_hz / 1e6:g} MHz RF bandwidth"
                        f" · {'Frozen' if self._frozen else 'Live'}")
        self.status.setText(details + f" · starts at sample {capture.start_sample:,}")

    def shutdown(self):
        self._closed = True
        self._timer.stop()
        self._record_timer.stop()
        if self._monitor is not None:
            self._monitor.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)
