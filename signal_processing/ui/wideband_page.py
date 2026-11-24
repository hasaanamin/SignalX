"""Interactive spectrum and waterfall with one selectable analysis band."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from signal_processing.ui import wideband_data as data


class WidebandPage(QWidget):
    completed = pyqtSignal(str, object, str)

    def __init__(self, make_plot):
        super().__init__()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wideband-analysis")
        self._analyzer = data.ChannelAnalyzer()
        self._capture = self._history = self._monitor = None
        self._row = 0
        self._frozen = self._busy = self._preview_pending = self._closed = False
        self.completed.connect(self._complete)

        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.demo = QPushButton("Simultaneous-signal demo")
        self.open_file = QPushButton("Open IQ file…")
        self.pluto = QPushButton("Start Pluto…")
        self.freeze = QPushButton("Freeze view")
        self.analyze = QPushButton("Analyze selected channel")
        self.analyze.setProperty("role", "primary")
        for button in (self.demo, self.open_file, self.pluto, self.freeze):
            controls.addWidget(button)
        controls.addStretch()
        controls.addWidget(self.analyze)
        layout.addLayout(controls)
        self.status = QLabel("Open a recording, connect a Pluto, or try the simultaneous-signal demo.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.spectrum = make_plot()
        self.spectrum.setLabel("left", "PSD (dBFS/Hz)", color="#9fb1c4")
        self.spectrum.setMouseEnabled(x=True, y=False)
        self.curve = self.spectrum.plot(pen=pg.mkPen("#5ddedf", width=1.5))
        self.region = pg.LinearRegionItem(brush=(93, 222, 223, 45), pen="#5ddedf")
        self.region.setZValue(10)
        self.region.hide()
        self.spectrum.addItem(self.region, ignoreBounds=True)
        layout.addWidget(self.spectrum, 2)

        self.waterfall = make_plot()
        self.waterfall.setLabel("bottom", "Frequency offset (MHz)", color="#9fb1c4")
        self.waterfall.setLabel("left", "Snapshot time (ms)", color="#9fb1c4")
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
        self.waterfall.scene().sigMouseClicked.connect(self._pick_time_and_frequency)
        layout.addWidget(self.waterfall, 3)

        self.selection = QLabel("Drag the spectrum band edges to select a channel. Click the waterfall to choose frequency and time.")
        self.selection.setWordWrap(True)
        self.selection.setMinimumHeight(2 * self.selection.fontMetrics().lineSpacing() + 4)
        layout.addWidget(self.selection)
        self.result = QLabel()
        self.result.setTextFormat(Qt.TextFormat.PlainText)
        self.result.setWordWrap(True)
        self.result.setMinimumHeight(35)
        layout.addWidget(self.result)
        self.region.sigRegionChanged.connect(self._describe_selection)
        self.demo.clicked.connect(lambda: self._load(data.example, demo=True))
        self.open_file.clicked.connect(self._choose_recording)
        self.pluto.clicked.connect(self._choose_pluto)
        self.freeze.clicked.connect(self._toggle_freeze)
        self.analyze.clicked.connect(self._analyze)

        self._timer = QTimer(self)
        self._timer.setInterval(180)
        self._timer.timeout.connect(self._poll_live)
        self._update_controls()

    def _update_controls(self):
        running = self._monitor is not None
        self.demo.setEnabled(not running and not self._busy)
        self.open_file.setEnabled(not running and not self._busy)
        self.pluto.setEnabled(not self._busy)
        self.pluto.setText("Stop Pluto" if running else "Start Pluto…")
        self.freeze.setText("Resume live view" if self._frozen else "Freeze view")
        self.freeze.setEnabled(running and not self._busy and self._capture is not None)
        self.analyze.setEnabled(not self._busy and self._capture is not None)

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

    def _choose_rate(self, rates):
        options = {f"{rate / 1e6:g} MS/s": rate for rate in rates}
        selected, ok = QInputDialog.getItem(self, "Complex sample rate", "Sample rate",
                                            list(options), editable=False)
        return options[selected] if ok else None

    def _choose_recording(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Open a wideband IQ recording", "",
                                                 "Complex IQ recordings (*.cf32 *.npy)")
        if not filename:
            return
        rate = self._choose_rate(data.CAPTURE_RATES)
        if rate is None:
            return
        time, ok = QInputDialog.getDouble(self, "Recording position", "Start time in seconds (one-second view)",
                                         0, 0, 1e9, decimals=3)
        if ok:
            self._load(lambda: data.recording(Path(filename), rate, time))

    def _choose_pluto(self):
        if self._monitor is not None:
            self._monitor.stop()
            self._frozen = True
            self.status.setText("Stopping Pluto…")
            self.pluto.setEnabled(False)
            return
        uri, ok = QInputDialog.getText(self, "Pluto SDR", "IIO URI", text="ip:192.168.2.1")
        if not ok:
            return
        frequency, ok = QInputDialog.getDouble(self, "Pluto SDR", "RF center frequency (MHz)",
                                               1860, 325, 3800, decimals=6)
        if not ok:
            return
        rate = self._choose_rate(data.LIVE_RATES)
        if rate is None:
            return
        bandwidth, ok = QInputDialog.getDouble(self, "Pluto SDR", "Analog RF bandwidth (MHz)",
                                               round(.78 * rate / 1e6, 2), .2, rate / 1e6, decimals=3)
        if not ok:
            return
        gain, ok = QInputDialog.getDouble(self, "Pluto SDR", "Manual receive gain (dB)",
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
        self.curve.clear()
        self.image.clear()
        self.region.hide()
        self.band_overlay.hide()
        self.cursor.hide()
        self.selection.setText("Drag the spectrum band edges to select a channel. Click the waterfall to choose frequency and time.")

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
        self.result.setText("Isolating the selected channel and running receiver analysis…")
        self._submit("analysis", lambda: (lo, hi, self._analyzer.analyze(capture, time_ms, lo, hi)))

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
        elif kind == "analysis":
            lo, hi, output = result
            decision = output.decision
            prefix = (f"{(lo + hi) / 2e6:+.3f} MHz · {(hi - lo) / 1e3:.0f} kHz · "
                      f"source time {output.source_time_ms:.1f} ms · {output.rate_hz / 1e6:g} MS/s isolated IQ")
            if decision.lte_mib:
                mib = decision.lte_mib
                outcome = (f"LTE · PCI {decision.pci} · PBCH CRC passed · SFN {mib['system_frame_number']} · "
                           f"MIB downlink bandwidth {mib['mib']['downlink_bandwidth_hz'] / 1e6:g} MHz")
            elif decision.waveform == "lte":
                outcome = f"LTE · PCI {decision.pci} · {decision.reason}"
            elif decision.demodulation_route:
                outcome = f"Modulation route · {decision.demodulation_route.upper()} · score {decision.confidence:.0%}"
            else:
                outcome = decision.reason or decision.status
            self.result.setText(f"{prefix}\n{outcome}")
        self._update_controls()

    def _display(self, capture, history, *, reset, demo):
        self._capture, self._history = capture, history
        rate = capture.rate_hz
        step = rate / len(history.frequency_hz)
        left = (-rate / 2 - step / 2) / 1e6
        right = (rate / 2 - step / 2) / 1e6
        end_ms = float(history.row_times_ms[-1])
        low, high = np.percentile(history.power_db, (10, 99.7))
        self.image.setImage(history.power_db, autoLevels=False, levels=(low, max(high, low + 1)))
        self.image.setRect(QRectF(left, 0, right - left, end_ms))
        self.waterfall.setYRange(0, end_ms, padding=0)
        if reset:
            self.spectrum.setXRange(left, right, padding=0)
            limit = self._selection_limit_mhz()
            self.region.setBounds((-limit, limit))
            center = -1.45 if demo else 0
            half = min(.18, limit)
            self.region.setRegion((center - half, center + half))
            self.region.show()
            self.band_overlay.show()
            self.cursor.show()
        time_ms = 70 if demo else (min(50, end_ms / 4) if self._monitor is not None else 0)
        self._show_row(int(np.searchsorted(history.row_times_ms, time_ms, side="right") - 1))
        self._describe_capture()

    def _show_row(self, row):
        history = self._history
        self._row = min(max(0, row), len(history.power_db) - 1)
        self.curve.setData(history.frequency_hz / 1e6, history.power_db[self._row])
        self.cursor.setValue(float(history.row_times_ms[self._row]))
        self._describe_selection()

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
        return min(capture.rf_bandwidth_hz or capture.rate_hz, capture.rate_hz - 80_000) / 2e6

    def _describe_selection(self):
        if self._history is None:
            return
        lo, hi = self.region.getRegion()
        self.band_overlay.setRegion((lo, hi))
        width = (hi - lo) * 1000
        time_ms = self._history.row_times_ms[min(self._row, len(self._history.power_db) - 1)]
        self.selection.setText(
            f"Selected {lo:+.3f} to {hi:+.3f} MHz · {width:.0f} kHz · {time_ms:.1f} ms into snapshot\n"
            "Drag the band edges or click the waterfall. Select 220–500 kHz for modulation or 1.20–1.80 MHz for LTE."
        )

    def _describe_capture(self):
        capture = self._capture
        if capture is None:
            return
        details = f"{capture.name} · {capture.rate_hz / 1e6:g} MS/s"
        if capture.center_hz is not None:
            details += (f" · {capture.center_hz / 1e6:g} MHz RF center · {capture.rf_bandwidth_hz / 1e6:g} MHz RF bandwidth"
                        f" · {'Frozen' if self._frozen else 'Live'}")
        self.status.setText(details + f" · starts at sample {capture.start_sample:,}")

    def shutdown(self):
        self._closed = True
        self._timer.stop()
        if self._monitor is not None:
            self._monitor.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)
