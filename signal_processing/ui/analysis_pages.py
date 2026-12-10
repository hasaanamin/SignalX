"""Pulse inspection and recording review in the SignalX desktop workspace."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLayout,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from signal_processing.ui import signal_analysis as analysis

_CYAN = "#58dddc"
_GOLD = "#f7c674"
_MUTED = "#9fb1c4"


def _plot(make_plot, title, x, y):
    plot = make_plot()
    plot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
    plot.setTitle(title, color="#cdddec", size="10pt")
    for side, text in (("bottom", x), ("left", y)):
        plot.getAxis(side).enableAutoSIPrefix(False)
        plot.setLabel(side, text, color=_MUTED)
    return plot


def _curve(plot, color=_CYAN):
    return plot.plot(pen=pg.mkPen(color, width=1.4), autoDownsample=True, downsampleMethod="peak")


class _AnalysisPage(QWidget):
    completed = pyqtSignal(str, object)

    def __init__(self):
        super().__init__()
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self._jobs = {}
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="signal-analysis")
        self.completed.connect(self._complete)

    def _body(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        scroll.setWidget(content)
        root.addWidget(scroll)
        return layout

    def _submit(self, key, function, apply_result):
        self._discard(key)
        future = self._executor.submit(function)
        self._jobs[key] = (future, apply_result)

        def finished(result):
            if not self._closed:
                self.completed.emit(key, result)

        future.add_done_callback(finished)

    def _discard(self, *keys):
        for key in keys:
            job = self._jobs.pop(key, None)
            if job is not None:
                job[0].cancel()

    def _complete(self, key, future):
        job = self._jobs.get(key)
        if self._closed or job is None or job[0] is not future:
            return
        del self._jobs[key]
        try:
            job[1](future.result())
        except Exception as exc:
            self.status.setText(str(exc))

    def _choose_file(self, load):
        filename, _ = QFileDialog.getOpenFileName(self, "Open an IQ recording", "",
                                                 "IQ recordings (*.sigmf-meta *.cf32 *.npy)")
        if filename:
            path = Path(filename)
            rate = None
            if path.suffix.lower() != ".sigmf-meta":
                rate, ok = QInputDialog.getInt(self, "Complex sample rate", "Samples per second",
                                               1_920_000, 1, 200_000_000)
                if not ok:
                    return
            load(lambda: analysis.open_capture(path, rate))

    def shutdown(self):
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)


class PulseAnalysisPage(_AnalysisPage):
    def __init__(self, make_plot):
        super().__init__()
        self._capture = self._analysis = None
        layout = self._body()
        inputs = QHBoxLayout()
        self.auto = QCheckBox("Auto threshold")
        self.auto.setChecked(True)
        self.threshold = QDoubleSpinBox()
        self.threshold.setAccessibleName("Pulse detection threshold")
        self.threshold.setRange(-140, 30)
        self.threshold.setValue(-35)
        self.threshold.setSuffix(" dBFS")
        self.threshold.setEnabled(False)
        self.minimum = QDoubleSpinBox()
        self.minimum.setAccessibleName("Minimum pulse width")
        self.minimum.setRange(.1, 1_000_000)
        self.minimum.setValue(20)
        self.minimum.setSuffix(" µs")
        self.minimum.setToolTip("Minimum detected pulse width in microseconds")
        self.run = QPushButton("Detect pulses")
        self.run.setEnabled(False)
        inputs.addStretch()
        for widget in (self.auto, self.threshold, QLabel("Min width"), self.minimum, self.run):
            inputs.addWidget(widget)
        layout.addLayout(inputs)
        self.status.setText("Send a waterfall selection from Deep Analysis to measure its pulses.")
        layout.addWidget(self.status)

        overview = _plot(make_plot, "Detection envelope", "Time in observation (ms)", "dBFS")
        overview.setMinimumHeight(105)
        self.overview = _curve(overview)
        self.threshold_line = pg.InfiniteLine(angle=0, pen=pg.mkPen(_GOLD, style=Qt.PenStyle.DashLine))
        self.highlight = pg.LinearRegionItem(movable=False, brush=(247, 198, 116, 43), pen=_GOLD)
        for item in self.threshold_line, self.highlight:
            item.hide()
            overview.addItem(item, ignoreBounds=True)
        layout.addWidget(overview, 2)

        detail = QGridLayout()
        self.time_plots = (
            _plot(make_plot, "Pulse power", "Pulse time (µs)", "dBFS"),
            _plot(make_plot, "Instantaneous frequency", "Pulse time (µs)", "Offset (kHz)"),
            _plot(make_plot, "Relative phase", "Pulse time (µs)", "Radians"),
        )
        spectrum = _plot(make_plot, "Pulse spectrum", "Offset (kHz)", "dBFS/Hz")
        self.detail_curves = [_curve(plot) for plot in (*self.time_plots, spectrum)]
        for index, plot in enumerate((*self.time_plots, spectrum)):
            plot.setMinimumHeight(108)
            detail.addWidget(plot, index // 2, index % 2)
        for plot in self.time_plots[1:]:
            plot.setXLink(self.time_plots[0])
        layout.addLayout(detail, 5)

        self.table = QTableWidget(0, 9)
        self.table.setAccessibleName("Pulse measurements")
        self.table.setHorizontalHeaderLabels(("Start (ms)", "Width (µs)", "PRI (ms)", "PRF (Hz)",
                                             "Duty (%)", "Peak (dBFS)", "Rise (µs)", "Fall (µs)", "Edges"))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setMinimumHeight(100)
        layout.addWidget(self.table, 2)

        self.auto.toggled.connect(lambda checked: self.threshold.setEnabled(not checked))
        self.run.clicked.connect(lambda: self.show_capture(self._capture))
        self.table.currentCellChanged.connect(self._pick_pulse)

    def show_capture(self, capture):
        self._discard("pulse")
        self._capture = capture
        self._analysis = None
        self.run.setEnabled(True)
        self.table.setRowCount(0)
        self.overview.clear()
        self.threshold_line.hide()
        self.highlight.hide()
        for curve in self.detail_curves:
            curve.clear()
        threshold = None if self.auto.isChecked() else self.threshold.value()
        minimum = self.minimum.value()
        self.status.setText("Measuring pulse envelope and timing…")
        self._submit("detection", lambda: analysis.analyze_pulses(capture, minimum, threshold), self._display)

    def _display(self, result):
        self._discard("pulse")
        self._analysis, self._capture = result, result.capture
        rate = result.capture.rate_hz
        self.run.setEnabled(True)
        duration_ms = len(result.envelope_db) * 1000 / rate
        self.overview.setData(np.arange(len(result.envelope_db)) * (1000 / rate), result.envelope_db)
        self.threshold_line.setValue(result.threshold_dbfs)
        self.threshold_line.show()
        self.highlight.hide()
        for curve in self.detail_curves:
            curve.clear()
        self.table.blockSignals(True)
        self.table.clearContents()
        self.table.setRowCount(len(result.pulses))
        for row, pulse in enumerate(result.pulses):
            width = (pulse.stop - pulse.start) / rate
            pri = pulse.pri_s
            values = (f"{pulse.start * 1000 / rate:.3f}", f"{width * 1e6:.2f}",
                      self._format(pri, 1000), self._format(None if pri is None else 1 / pri),
                      self._format(None if pri is None else width / pri, 100),
                      f"{pulse.peak_dbfs:.2f}", self._format(pulse.rise_s, 1e6),
                      self._format(pulse.fall_s, 1e6), "Partial" if pulse.truncated else "Complete")
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(value))
        if result.pulses:
            self.table.setCurrentCell(0, 0)
        self.table.blockSignals(False)
        count = str(result.count) if result.count == len(result.pulses) else f"{len(result.pulses)} of {result.count}"
        intervals = [p.pri_s for p in result.pulses if p.pri_s is not None and not p.truncated]
        rate_text = f" · Median PRF {1 / np.median(intervals):.2f} Hz" if intervals else ""
        self.status.setText(f"{result.capture.name} · {duration_ms:.2f} ms from sample "
                            f"{result.capture.start_sample:,} · {count} pulses{rate_text} · "
                            f"threshold {result.threshold_dbfs:.1f} dBFS")
        if result.pulses:
            self._pick_pulse(0)

    @staticmethod
    def _format(value, scale=1):
        return "—" if value is None else f"{value * scale:.2f}"

    def _pick_pulse(self, row, *_):
        result = self._analysis
        if result is None or not 0 <= row < len(result.pulses):
            return
        pulse = result.pulses[row]
        scale = 1000 / result.capture.rate_hz
        self.highlight.setRegion((pulse.start * scale, pulse.stop * scale))
        self.highlight.show()
        self._submit("pulse", lambda: analysis.pulse_traces(result, pulse), self._display_pulse)

    def _display_pulse(self, traces):
        time_us = traces.time_s * 1e6
        values = ((time_us, traces.power_db), (time_us[:-1], traces.frequency_hz / 1000),
                  (time_us, traces.phase_rad), (traces.spectrum_hz / 1000, traces.spectrum_db))
        for curve, (x, y) in zip(self.detail_curves, values, strict=True):
            curve.setData(x, y)
        self.time_plots[0].setXRange(0, time_us[-1], padding=.02)


class DeepAnalysisPage(_AnalysisPage):
    selectionReady = pyqtSignal(object)

    def __init__(self, make_plot):
        super().__init__()
        self._capture = self._selection = None
        self._viewport = None
        layout = self._body()
        files = QHBoxLayout()
        self.open_recording = QPushButton("Select recording…")
        self.open_demo = QPushButton("Open pulse demo recording")
        files.addWidget(self.open_recording)
        files.addWidget(self.open_demo)
        files.addStretch()
        self.zoom_selection = QPushButton("Zoom to selection")
        self.reset_zoom = QPushButton("Reset zoom")
        self.select_view = QPushButton("Select visible area")
        for button in (self.zoom_selection, self.reset_zoom, self.select_view):
            files.addWidget(button)
        layout.addLayout(files)

        self.status.setText("Select a recording, then click the waterfall or drag the selection to inspect the IQ.")
        layout.addWidget(self.status)

        plots = QSplitter(Qt.Orientation.Horizontal)
        plots.setChildrenCollapsible(False)
        overview = QWidget()
        left = QVBoxLayout(overview)
        left.setContentsMargins(0, 0, 0, 0)
        spectrum = _plot(make_plot, "Viewport spectrum", "", "dBFS/Hz")
        spectrum.setMinimumHeight(105)
        spectrum.getAxis("bottom").setStyle(showValues=False)
        spectrum.setMouseEnabled(x=False, y=False)
        self.spectrum = _curve(spectrum)
        left.addWidget(spectrum, 2)
        self.waterfall = _plot(make_plot, "Recording waterfall", "Frequency offset (MHz)", "Time (ms)")
        self.waterfall.setMinimumHeight(205)
        self.waterfall.invertY(True)
        self.waterfall.disableAutoRange()
        spectrum.setXLink(self.waterfall)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setColorMap(pg.colormap.get("inferno"))
        self.waterfall.addItem(self.image, ignoreBounds=True)
        self.roi = pg.RectROI((0, 0), (1, 1), pen=pg.mkPen(_GOLD, width=2), sideScalers=True)
        self.roi.addScaleHandle([0, 0], [1, 1])
        self.roi.setZValue(10)
        self.roi.hide()
        self.waterfall.addItem(self.roi, ignoreBounds=True)
        left.addWidget(self.waterfall, 5)
        self.resolution = QLabel()
        left.addWidget(self.resolution)
        plots.addWidget(overview)

        details = QWidget()
        right = QVBoxLayout(details)
        right.setContentsMargins(0, 0, 0, 0)
        selected_spectrum = _plot(make_plot, "Selected spectrum", "Offset (MHz)", "dBFS/Hz")
        selected_power = _plot(make_plot, "Selected power", "Recording time (ms)", "dBFS")
        self.selected_spectrum = _curve(selected_spectrum)
        self.selected_power = _curve(selected_power, _GOLD)
        scatter = _plot(make_plot, "Centered IQ scatter", "I", "Q")
        scatter.setAspectLocked(True)
        self.scatter = scatter.plot(pen=None, symbol="o", symbolSize=4, symbolPen=None,
                                    symbolBrush=pg.mkBrush(88, 221, 220, 110))
        for plot in (selected_spectrum, selected_power, scatter):
            plot.setMinimumHeight(112)
            right.addWidget(plot, 1)
        self.inspect_pulses = QPushButton("Send selection to Pulse Analysis")
        right.addWidget(self.inspect_pulses)
        plots.addWidget(details)
        plots.setStretchFactor(0, 2)
        plots.setStretchFactor(1, 1)
        plots.setSizes([650, 360])
        layout.addWidget(plots, 1)
        self.selection_readout = QLabel()
        self.selection_readout.setWordWrap(True)
        layout.addWidget(self.selection_readout)

        self._zoom_timer = QTimer(self, singleShot=True, interval=140)
        self._zoom_timer.timeout.connect(self._refresh_view)
        self.waterfall.getViewBox().sigRangeChanged.connect(self._view_changed)
        self.waterfall.scene().sigMouseClicked.connect(self._select_waterfall_point)
        self.roi.sigRegionChangeFinished.connect(self._analyze_region)

        self.open_recording.clicked.connect(lambda: self._choose_file(self._load))
        self.open_demo.clicked.connect(lambda: self.open_saved_recording(analysis.PULSE_DEMO_RECORDING))
        self.zoom_selection.clicked.connect(self._zoom_to_region)
        self.select_view.clicked.connect(self._select_visible)
        self.reset_zoom.clicked.connect(self._reset_view)
        self.inspect_pulses.clicked.connect(lambda: self.selectionReady.emit(self._selection.capture))
        self._update_controls()

    def open_saved_recording(self, path):
        self._load(lambda: analysis.open_capture(path))

    def _update_controls(self):
        has_source = self._capture is not None
        for button in (self.zoom_selection, self.select_view, self.reset_zoom):
            button.setEnabled(has_source)
        self.inspect_pulses.setEnabled(self._selection is not None)

    def _load(self, source):
        self._zoom_timer.stop()
        self._discard("view", "selection")
        self._capture = self._selection = self._viewport = None
        self.roi.hide()
        self.image.clear()
        for curve in (self.spectrum, self.selected_spectrum, self.selected_power, self.scatter):
            curve.clear()
        self.selection_readout.clear()
        self.resolution.clear()
        self._update_controls()

        def task():
            capture = source()
            return capture, analysis.waterfall_view(capture, 0, len(capture.iq) / capture.rate_hz,
                                                    -capture.rate_hz / 2, capture.rate_hz / 2)

        self.status.setText("Opening IQ and building its waterfall…")
        self._submit("load", task, self._show_capture)

    def _show_capture(self, result):
        self._discard("view", "selection")
        capture, view = result
        self._capture = capture
        half = capture.rate_hz / 2e6
        duration = len(capture.iq) * 1000 / capture.rate_hz
        self.roi.maxBounds = QRectF(-half, 0, half * 2, duration)
        self.waterfall.setLimits(xMin=-half, xMax=half, yMin=0, yMax=duration,
                                 minXRange=min(half, capture.rate_hz / analysis.MAX_FFT / 1e6),
                                 minYRange=min(duration, analysis.MIN_FFT * 1000 / capture.rate_hz))
        self._reset_view()
        self._zoom_timer.stop()
        self._show_view(view, self._view_bounds())
        length = min(duration * .35, analysis.MAX_ANALYSIS_SAMPLES * 900 / capture.rate_hz)
        self._set_region(-half * .25, half * .65, duration * .12, duration * .12 + length)
        frequency = "" if capture.center_hz is None else f" · RF center {capture.center_hz / 1e6:g} MHz"
        self.status.setText(f"{capture.name} · {capture.rate_hz / 1e6:g} MS/s · {duration:.2f} ms "
                            f"· starts at sample {capture.start_sample:,}{frequency}")
        self._update_controls()

    def _view_bounds(self):
        (lower, upper), (start, stop) = self.waterfall.viewRange()
        return start / 1000, stop / 1000, lower * 1e6, upper * 1e6

    def _view_changed(self, *_):
        if self._capture is not None and "load" not in self._jobs:
            self._discard("view")
            self._zoom_timer.start()

    def _refresh_view(self):
        capture = self._capture
        bounds = self._view_bounds()
        if bounds != self._viewport:
            self._submit("view", lambda: analysis.waterfall_view(capture, *bounds),
                         lambda view: self._show_view(view, bounds))

    def _show_view(self, view, bounds):
        self._viewport = bounds
        lower = (view.frequencies_hz[0] - view.bin_hz / 2) / 1e6
        width = len(view.frequencies_hz) * view.bin_hz / 1e6
        span_ms = (view.stop_s - view.start_s) * 1000
        # Levels follow the visible record, while the axes retain digital full-scale units.
        low, high = np.percentile(view.power_db, (8, 99.5))
        self.image.setImage(view.power_db, autoLevels=False, levels=(low, max(high, low + 1)))
        self.image.setRect(QRectF(lower, view.start_s * 1000, width, span_ms))
        self.spectrum.setData(view.frequencies_hz / 1e6, view.spectrum_db)
        self.resolution.setText(f"{view.fft_size:,}-point FFT · {view.bin_hz:,.0f} Hz/bin "
                                f"· {span_ms * 1000 / len(view.power_db):,.1f} µs/row")

    def _reset_view(self):
        capture = self._capture
        half = capture.rate_hz / 2e6
        duration = len(capture.iq) * 1000 / capture.rate_hz
        self.waterfall.setRange(xRange=(-half, half), yRange=(0, duration), padding=0)

    def _set_region(self, lower, upper, start, stop):
        self.roi.blockSignals(True)
        self.roi.setPos((lower, start), update=False)
        self.roi.setSize((upper - lower, stop - start))
        self.roi.blockSignals(False)
        self.roi.show()
        self._analyze_region()

    def _select_waterfall_point(self, event):
        if self._capture is None or event.button() != Qt.MouseButton.LeftButton:
            return
        view = self.waterfall.getViewBox()
        if not view.sceneBoundingRect().contains(event.scenePos()):
            return
        point = view.mapSceneToView(event.scenePos())
        capture = self._capture
        half = capture.rate_hz / 2e6
        duration = len(capture.iq) * 1000 / capture.rate_hz
        width = min(self.roi.size().x(), 2 * half)
        length = min(self.roi.size().y(), duration)
        lower = float(np.clip(point.x() - width / 2, -half, half - width))
        start = float(np.clip(point.y() - length / 2, 0, duration - length))
        self._set_region(lower, lower + width, start, start + length)

    def _select_visible(self):
        capture = self._capture
        (lower, upper), (start, stop) = self.waterfall.viewRange()
        half = capture.rate_hz / 2e6
        duration = len(capture.iq) * 1000 / capture.rate_hz
        self._set_region(max(-half, lower), min(half, upper), max(0, start), min(duration, stop))

    def _region_bounds(self):
        lower, start = self.roi.pos()
        width, length = self.roi.size()
        return lower, lower + width, start, start + length

    def _zoom_to_region(self):
        lower, upper, start, stop = self._region_bounds()
        self.waterfall.setRange(xRange=(lower, upper), yRange=(start, stop), padding=.04)

    def _analyze_region(self):
        capture = self._capture
        if capture is None or not self.roi.isVisible():
            return
        lower, upper, start, stop = self._region_bounds()
        self._selection = None
        for curve in (self.selected_power, self.selected_spectrum, self.scatter):
            curve.clear()
        self._update_controls()
        self.selection_readout.setText(f"Selection {start:.3f}–{stop:.3f} ms · "
                                       f"{lower:+.6f} to {upper:+.6f} MHz offset")
        self._submit("selection", lambda: analysis.analyze_selection(capture, start / 1000, stop / 1000,
                                                                      lower * 1e6, upper * 1e6),
                     self._show_selection)

    def _show_selection(self, selected):
        self._selection = selected
        self.selected_spectrum.setData(selected.frequencies_hz / 1e6, selected.spectrum_db)
        self.selected_power.setData(selected.time_s * 1000, selected.power_db)
        self.scatter.setData(selected.baseband_iq.real, selected.baseband_iq.imag)
        self.selection_readout.setText(self.selection_readout.text() + f" · mean power {selected.mean_dbfs:.2f} dBFS")
        self._update_controls()

    def shutdown(self):
        self._zoom_timer.stop()
        super().shutdown()
