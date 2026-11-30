"""Presentation console for SignalX's recorded and synthetic reference cases."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QProcess, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QStyleFactory,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from scipy.signal import welch

from signal_processing.classification.waveform_features import (
    SymbolPreview,
    frequency_preview,
    symbol_preview,
)
from signal_processing.ui import demo_data as data
from signal_processing.ui.analysis_pages import DeepAnalysisPage, PulseAnalysisPage
from signal_processing.ui.wideband_page import WidebandPage

MUTED = "#9fb1c4"
CYAN = "#58dddc"
GOLD = "#f7c674"
LILAC = "#aeb4fa"
GREEN = "#80dfae"
ROUTE_NAMES = {value: title for title, value in data.MODULATIONS}
ROUTE_NAMES.update({"noise": "Noise", "16qam": "16-QAM", "64qam": "64-QAM"})

STYLE = """
QWidget { background: #0b141e; color: #e9f0f7; font: 14px "Segoe UI"; }
QFrame#panel, QFrame#metric { background: #101e2c; border: 1px solid #28394b; border-radius: 10px; }
QFrame#stage { background: #132335; border-top: 2px solid #436478; border-radius: 4px; }
QLabel { background: transparent; }
QLabel[role="title"] { font-size: 26px; font-weight: 700; }
QLabel[role="section"] { font-size: 18px; font-weight: 650; }
QLabel[role="caption"] { color: #9fb1c4; font-size: 13px; }
QLabel[role="mono"] { color: #9fb1c4; font: 12px "Consolas"; }
QLabel[role="value"] { font: 700 22px "Segoe UI"; }
QLabel[role="stage"] { color: #ceecf1; font-size: 13px; font-weight: 600; }
QLabel[role="eyebrow"] { color: #58dddc; font: 700 14px "Consolas"; }
QLabel[role="finding"] { color: #e9f0f7; font-size: 18px; font-weight: 650; }
QLabel[role="badge"] { color: #9cdadd; background: #132c38; border: 1px solid #284754;
                      border-radius: 5px; padding: 5px 9px; font: 12px "Consolas"; }
QPushButton, QComboBox { background: #172839; border: 1px solid #344b5e;
                         border-radius: 6px; padding: 7px 11px; }
QPushButton:hover, QComboBox:hover { background: #223a4d; }
QPushButton:focus, QComboBox:focus { border: 1px solid #58dddc; }
QPushButton#run { background: #58dddc; color: #09151c; font-weight: 700; padding: 7px 16px; }
QPushButton#run:hover { background: #97eeee; }
QPushButton:disabled, QPushButton#run:disabled, QComboBox:disabled {
    color: #8293a7; background: #192633; border: 1px solid #2a3947;
}
QComboBox::drop-down { width: 21px; }
QComboBox QAbstractItemView { background: #172839; selection-background-color: #294b5d; }
QSlider::groove:horizontal { height: 4px; background: #0b141e; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #2b858c; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; background: #a1eeee; border-radius: 6px; margin: -4px 0; }
QSlider::handle:horizontal:focus { background: #e9ffff; }
QTabWidget::pane { border: 0; border-top: 1px solid #293a4b; }
QTabBar::tab { color: #aabccf; padding: 9px 21px; border-bottom: 3px solid transparent; }
QTabBar::tab:selected { color: #71e5e4; border-bottom: 3px solid #58dddc; font-weight: 700; }
QTabBar::tab:hover { color: #e9f0f7; }
QPlainTextEdit { background: #0d1925; border: 1px solid #26384a; border-radius: 5px;
                 color: #c9d9e8; font: 12px "Consolas"; padding: 7px; }
QTableWidget { background: #101e2c; alternate-background-color: #132335;
               border: 0; gridline-color: #26384a; selection-background-color: #285064; }
QTableWidget::item:selected { background: #285064; color: #f0fafa; }
QHeaderView::section { background: #172839; color: #aebed0; padding: 6px; border: 0; }
QScrollArea { border: 0; }
QScrollBar:vertical { background: #101e2c; width: 10px; }
QScrollBar:horizontal { background: #101e2c; height: 10px; }
QScrollBar::handle { background: #355064; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: #101e2c; }
"""


def label(text="", role=None, *, wrap=False):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    if role:
        widget.setProperty("role", role)
    return widget


def panel(name="panel"):
    widget = QFrame()
    widget.setObjectName(name)
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(14, 11, 14, 11)
    layout.setSpacing(5)
    return widget, layout


def plot_widget():
    plot = pg.PlotWidget(background="#101e2c")
    plot.setMinimumHeight(64)
    plot.showGrid(x=True, y=True, alpha=0.22)
    plot.setMenuEnabled(False)
    plot.hideButtons()
    for name in ("left", "bottom"):
        axis = plot.getAxis(name)
        axis.setPen("#4b6379")
        axis.setTextPen(MUTED)
        if name == "bottom":
            axis.enableAutoSIPrefix(False)
    return plot


def setup_plot(plot, x, y, *, aspect=False):
    plot.clear()
    old_legend = plot.plotItem.legend
    if old_legend is not None:
        old_legend.scene().removeItem(old_legend)
        plot.plotItem.legend = None
    plot.setLabel("bottom", x, color=MUTED)
    plot.setLabel("left", y, color=MUTED)
    plot.setAspectLocked(aspect)
    plot.enableAutoRange()


class ScenarioPage(QWidget):
    """Common controls, plot, and readout for a runnable scenario."""

    def __init__(self, choices, action, stages, plot_views, detail_title):
        super().__init__()
        self.result = None
        self.pending = False
        self.file_button = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(11)

        self.controls = QHBoxLayout()
        self.source = QComboBox()
        self.source.setAccessibleName("Input source")
        self.source.setMinimumContentsLength(24)
        self.source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for name, value in choices:
            self.source.addItem(name, value)
        self.run = QPushButton(action)
        self.run.setObjectName("run")
        self.status = label("Ready", "caption")
        self.controls.addWidget(label("Input", "caption"))
        self.controls.addWidget(self.source)
        self.controls.addWidget(self.run)
        self.controls.addSpacing(5)
        self.controls.addWidget(self.status, 1)
        layout.addLayout(self.controls)

        work = QHBoxLayout()
        work.setSpacing(10)
        chart, chart_layout = panel()
        chart_header = QHBoxLayout()
        self.chart_title = label("Analysis", "section")
        self.view = QComboBox()
        self.view.setAccessibleName("Chart view")
        self.view.addItems(plot_views)
        self.view.setVisible(len(plot_views) > 1)
        chart_header.addWidget(self.chart_title, 1)
        chart_header.addWidget(self.view)
        chart_layout.addLayout(chart_header)
        self.plot = plot_widget()
        self.chart_layout = chart_layout
        chart_layout.addWidget(self.plot, 3)
        self.chart_note = label("", "caption", wrap=True)
        chart_layout.addWidget(self.chart_note)
        work.addWidget(chart, 8)

        details, details_layout = panel()
        details_header = QHBoxLayout()
        details_header.addWidget(label(detail_title, "section"), 1)
        details_layout.addLayout(details_header)

        self.detail_tabs = QTabWidget()
        self.detail_tabs.setDocumentMode(True)
        details_layout.addWidget(self.detail_tabs, 1)
        findings = QWidget()
        self.findings_layout = QVBoxLayout(findings)
        self.findings_layout.setContentsMargins(0, 10, 0, 0)
        self.findings_layout.setSpacing(9)
        self.summary = label("Choose an input to begin.", "finding", wrap=True)
        self.findings_layout.addWidget(self.summary)
        self.context = label("", "caption", wrap=True)
        self.findings_layout.addWidget(self.context)

        metric_grid = QGridLayout()
        metric_grid.setSpacing(7)
        self.metrics = []
        for index in range(4):
            card, card_layout = panel("metric")
            card_layout.setContentsMargins(11, 7, 11, 7)
            caption = label("", "caption", wrap=True)
            value = label("—", "value", wrap=True)
            note = label("", "caption", wrap=True)
            for item in (caption, value, note):
                card_layout.addWidget(item)
            metric_grid.addWidget(card, index // 2, index % 2)
            self.metrics.append((caption, value, note))
        metric_grid.setColumnStretch(0, 1)
        metric_grid.setColumnStretch(1, 1)
        self.findings_layout.addLayout(metric_grid)
        self.findings_layout.addStretch(1)
        self.detail_tabs.addTab(findings, "Findings")

        engineering = QWidget()
        engineering_layout = QVBoxLayout(engineering)
        engineering_layout.setContentsMargins(0, 9, 0, 0)
        engineering_layout.addWidget(label(" → ".join(stages), "caption", wrap=True))
        self.detail_select = QComboBox()
        self.detail_select.setAccessibleName("Capture to inspect")
        self.detail_select.hide()
        engineering_layout.addWidget(self.detail_select)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setPlaceholderText("Analysis details appear here after the run.")
        engineering_layout.addWidget(self.detail, 1)
        self.detail_tabs.addTab(engineering, "Technical")
        work.addWidget(details, 5)
        layout.addLayout(work, 1)

    def set_metrics(self, metrics):
        for (caption, value, note), (title, reading, description) in zip(self.metrics, metrics):
            caption.setText(title)
            value.setText(str(reading))
            note.setText(description)


class SignalXDemo(QMainWindow):
    analysis_finished = pyqtSignal(object, object, object, float)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("SignalX | RF Workspace")
        self.resize(1330, 810)
        self.setMinimumSize(960, 600)
        self.setStyleSheet(STYLE)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="signalx-demo")
        self.analysis_finished.connect(self._receive)
        self.closing = False
        self.studio = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(20, 12, 20, 12)
        layout.setSpacing(10)
        top = QHBoxLayout()
        top.addWidget(label("SIGNALX", "eyebrow"))
        top.addSpacing(13)
        top.addWidget(label("RF Workspace", "title"), 1)
        top.addWidget(label("RECEIVE ONLY", "badge"), alignment=Qt.AlignmentFlag.AlignVCenter)
        fullscreen = QPushButton("Full screen  F11")
        fullscreen.clicked.connect(self.toggle_fullscreen)
        top.addWidget(fullscreen, alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(top)
        QShortcut(QKeySequence("F11"), self, activated=self.toggle_fullscreen)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.lte = ScenarioPage(
            (("LTE recording · 1860 MHz", "ota"), ("Synthetic SIB1 test", "sib1")),
            "Analyze LTE",
            ("IQ / resampling", "PSS / SSS", "PBCH / CRS", "Viterbi / CRC-16", "Synthetic SIB1 / Turbo"),
            ("Spectrum & waterfall", "Sync correlation (PSS)", "PBCH constellation"), "LTE results",
        )
        self._add_waterfall()
        self._add_file_picker(self.lte, data.LTE_FILE_RATES)
        self.detector = ScenarioPage(
            data.DETECTOR_RECORDS, "Detect bursts",
            ("Buffer IQ", "Track noise", "Detect energy", "Segment bursts", "Extract features"),
            ("Burst timeline",), "Burst results",
        )
        self._add_burst_list()
        self.modulation = ScenarioPage(
            data.MODULATIONS, "Identify signal",
            ("8.192 ms IQ window", "Spectral / phase features", "Score classes", "Apply routing gate"),
            ("Spectrum", "Raw IQ samples", "Recovered symbols"), "Modulation results",
        )
        self.modulation.view.setMinimumWidth(210)
        self.modulation.plot.getAxis("left").enableAutoSIPrefix(False)
        self._add_file_picker(self.modulation, data.MODULATION_RATES)
        self.pages = {
            self.lte: (self._lte_task, self._render_lte, self._lte_metrics),
            self.detector: (data.detector_example, self._render_detector, self._detector_metrics),
            self.modulation: (self._modulation_task, self._render_modulation, self._modulation_metrics),
        }
        for page, name in ((self.lte, "Spectrum && LTE"), (self.detector, "Find bursts"),
                           (self.modulation, "Identify modulation")):
            self.tabs.addTab(page, name)
            page.run.clicked.connect(lambda checked=False, p=page: self.run_example(p))
            page.source.currentIndexChanged.connect(lambda _, p=page: self.reset_page(p))
            page.view.currentIndexChanged.connect(lambda _, p=page: self.render_page(p))
            self.reset_page(page)
        self.detector.detail_select.currentIndexChanged.connect(self._render_capture)
        self.wideband = WidebandPage(plot_widget)
        self.tabs.insertTab(0, self.wideband, "Wideband")
        self.pulse_analysis = PulseAnalysisPage(plot_widget, self.wideband)
        self.deep_analysis = DeepAnalysisPage(plot_widget, self.wideband)
        self.tabs.insertTab(1, self.pulse_analysis, "Pulse Analysis")
        self.tabs.insertTab(2, self.deep_analysis, "Deep Analysis")
        self.deep_analysis.selectionReady.connect(self._inspect_selection_pulses)
        self.tabs.setCurrentWidget(self.lte)
        self.tabs.addTab(self._qualification_page(), "Validation")
        self.tabs.currentChanged.connect(self._open_tab)
        layout.addWidget(self.tabs, 1)

        footer = QHBoxLayout()
        self.footer_status = label("FAST-NUCES · Final Year Project", "caption")
        footer.addWidget(self.footer_status, 1)
        studio = QPushButton("Live UDP / replay")
        studio.clicked.connect(self._open_studio)
        footer.addWidget(studio)
        bench = QPushButton("Dataset testbench")
        bench.clicked.connect(self._open_testbench)
        footer.addWidget(bench)
        layout.addLayout(footer)
        QTimer.singleShot(0, lambda: self.run_example(self.lte))

    def _add_waterfall(self):
        page = self.lte
        self.waterfall = plot_widget()
        self.waterfall.setMouseEnabled(x=True, y=False)
        self.waterfall.invertY(True)
        self.waterfall.setLabel("bottom", "Frequency offset (MHz)", color=MUTED)
        self.waterfall.setLabel("left", "Time (ms)", color=MUTED)
        for plot in (page.plot, self.waterfall):
            plot.getAxis("left").setWidth(64)
            plot.getAxis("left").enableAutoSIPrefix(False)
        image = pg.ImageItem(axisOrder="row-major")
        image.setColorMap(pg.colormap.get("inferno"))
        self.waterfall_image = image
        self.waterfall.addItem(image)
        self.time_cursor = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("#e4efef", width=1))
        self.waterfall.addItem(self.time_cursor, ignoreBounds=True)
        self.time_cursor.hide()
        self.waterfall.scene().sigMouseClicked.connect(self._pick_waterfall_time)
        page.chart_layout.insertWidget(2, self.waterfall, 4)

        time_bar = QHBoxLayout()
        self.time_bar = QWidget()
        self.time_bar.setLayout(time_bar)
        time_bar.setContentsMargins(0, 2, 0, 1)
        time_bar.addWidget(label("Inspect time", "caption"))
        self.time_slider = QSlider(Qt.Orientation.Horizontal)
        self.time_slider.setAccessibleName("Time in recording")
        self.time_slider.setEnabled(False)
        self.time_slider.valueChanged.connect(self._update_time_slice)
        time_bar.addWidget(self.time_slider, 1)
        self.time_label = label("—", "mono")
        self.time_label.setMinimumWidth(85)
        time_bar.addWidget(self.time_label)
        page.chart_layout.insertWidget(3, self.time_bar)
        self.spectrum_curve = None

    def _add_burst_list(self):
        table = QTableWidget(0, 3)
        table.setAccessibleName("Detected bursts")
        table.setHorizontalHeaderLabels(("Burst", "Start (ms)", "Length (ms)"))
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setDefaultSectionSize(27)
        table.setMinimumHeight(85)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        table.currentCellChanged.connect(self._select_burst_row)
        self.burst_list = table
        self.detector.findings_layout.insertWidget(self.detector.findings_layout.count() - 1, table, 1)
        self.detector.findings_layout.setStretch(self.detector.findings_layout.count() - 1, 0)
        self.burst_list.hide()
        self.inspect_burst = QPushButton("Inspect selected burst")
        self.inspect_burst.clicked.connect(lambda: self.detector.detail_tabs.setCurrentIndex(1))
        self.detector.findings_layout.insertWidget(self.detector.findings_layout.count() - 1, self.inspect_burst)
        self.inspect_burst.hide()
        self.detector.plot.scene().sigMouseClicked.connect(self._pick_burst)
        self.burst_focus = None

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _open_tab(self):
        page = self.tabs.currentWidget()
        if page in self.pages and page.result is None and not page.pending:
            self.run_example(page)

    def _inspect_selection_pulses(self, capture):
        self.tabs.setCurrentWidget(self.pulse_analysis)
        self.pulse_analysis.show_capture(capture)

    def _add_file_picker(self, page, rates):
        page.file_index = page.source.count()
        page.file_button = QPushButton("Open IQ file…")
        page.file_button.setToolTip("Open a recording containing complex samples in .cf32 or .npy format")
        page.file_button.clicked.connect(lambda: self._open_iq_file(page, rates))
        page.controls.insertWidget(2, page.file_button)

    def _open_iq_file(self, page, rates):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open an IQ recording", str(data.LTE_FILE.parent),
            "Complex IQ recordings (*.cf32 *.npy)",
        )
        if not filename:
            return
        options = {f"{rate / 1e6:g} MS/s": rate for rate in rates}
        preview = ("LTE analyzes up to the first second of the recording."
                   if page is self.lte else "Modulation analysis uses the first 8.192 ms of IQ.")
        selection, accepted = QInputDialog.getItem(
            self, "Recording sample rate", f"Choose the sample rate used to record this file.\n{preview}",
            list(options), editable=False,
        )
        if accepted:
            self._analyze_iq_file(page, Path(filename), options[selection])

    def _analyze_iq_file(self, page, path, rate):
        index = page.file_index
        page.source.blockSignals(True)
        if page.source.count() > index:
            page.source.removeItem(index)
        page.source.addItem(path.name, (path, rate))
        page.source.setItemData(index, str(path), Qt.ItemDataRole.ToolTipRole)
        page.source.setCurrentIndex(index)
        page.source.blockSignals(False)
        page.view.setCurrentIndex(0)
        self.run_example(page)

    def _open_studio(self):
        from signal_processing.ui.lte_app import LTEStudioApp

        if self.studio is None:
            self.studio = LTEStudioApp()
            self.studio.setWindowTitle("SignalX | Live IQ and LTE Tools")
            self.studio.tabs.setTabText(1, "Protocol data (SIB1 fixture)")
        self.studio.tabs.setCurrentIndex(2)
        self.studio.show()
        self.studio.raise_()

    def _open_testbench(self):
        ok, _ = QProcess.startDetached(
            sys.executable,
            ["-m", "signal_processing.ui.hdf5_app", "--smoke-dataset",
             str(data.ROOT / "detector_dataset_complete")],
            str(data.ROOT),
        )
        if not ok:
            self.footer_status.setText("Could not open the dataset testbench")

    @staticmethod
    def _qualification_page():
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page = QWidget()
        scroll.setWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(10)

        replay, replay_layout = panel()
        replay_layout.addWidget(label("Sustained replay at 1.92 MS/s", "section"))
        replay_layout.addWidget(label(
            "Three 10-minute idle-host software replay runs  ·  18 Nov 2026  ·  Feature analysis disabled", "caption",
        ))
        columns = ("Run", "Processed samples", "Expired / dropped", "Whole-run p99", "Maximum", "EOF latency")
        rows = data.qualification_evidence()
        table = QTableWidget(len(rows), len(columns))
        table.setHorizontalHeaderLabels(columns)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setFixedHeight(30)
        table.verticalHeader().setDefaultSectionSize(27)
        table.setFixedHeight(30 + 27 * len(rows))
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for row_index, row in enumerate(rows):
            for column_index, value in enumerate(row):
                item = QTableWidgetItem(value)
                if column_index:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                table.setItem(row_index, column_index, item)
        replay_layout.addWidget(table)
        if all(row[1] != "Artifact unavailable" for row in rows):
            replay_layout.addWidget(label(
                "15,000 / 15,000 LTE BCH codewords verified  ·  Adaptive replay detected all 281,250 labeled bursts",
                "caption", wrap=True,
            ))
        layout.addWidget(replay)

        evidence = QHBoxLayout()
        for heading, summary, note in (
            ("LTE reference recordings", "RTL-SDR 1860 MHz  ·  PCI 142  ·  20 MHz",
             "Independent HackRF capture at 1815.3 MHz also returned PCI 301 and a CRC-valid 20 MHz MIB."),
            ("Standalone classification", "1,766 / 1,800 released-profile windows routed correctly",
             "Synthetic holdout across +0.5 to +25 dB. The public CSPB sample routed 97 / 120 supported windows "
             "correctly and falsely routed 24 / 200 challenge windows. The legacy ≥10 dB checkpoint also qualified 16-QAM."),
        ):
            card, card_layout = panel()
            card_layout.addWidget(label(heading, "stage"))
            card_layout.addWidget(label(summary, wrap=True))
            card_layout.addWidget(label(note, "caption", wrap=True))
            evidence.addWidget(card, 1)
        layout.addLayout(evidence)

        architecture = QHBoxLayout()
        for heading, description in (
            ("Ingestion & transport", "PlutoSDR adapter, file replay, complex64 IQ, gap tracking, "
             "shared-memory slots and a ring buffer."),
            ("Adaptive signal analysis", "Gaussian and AR(1) noise tracking, energy detection, pre/post-trigger "
             "IQ, and spectral, phase, power and cumulant features."),
            ("LTE protocol & tooling", "Kaiser resampling, CFO correction, PSS/SSS, PBCH, CRS/SFBC, "
             "MIB, control-channel components and a synthetic SIB1 lab."),
        ):
            card, card_layout = panel("stage")
            card_layout.addWidget(label(heading, "stage"))
            card_layout.addWidget(label(description, "caption", wrap=True))
            architecture.addWidget(card, 1)
        layout.addLayout(architecture)
        layout.addWidget(label(
            "Evidence  ·  REALTIME_TARGETS_20261118.md  ·  MODULATION_INTEGRATION_RESULTS.md", "mono",
        ))
        layout.addStretch(1)
        return scroll

    def reset_page(self, page):
        page.result = None
        page.status.setText("Ready")
        page.summary.setText("Ready to analyze the selected input")
        page.context.clear()
        page.detail.clear()
        page.detail_select.hide()
        page.set_metrics(self.pages[page][2](None))
        if page is self.detector:
            self.burst_list.setRowCount(0)
            self.burst_list.hide()
            self.inspect_burst.hide()
        self.render_page(page)

    @staticmethod
    def _lte_task(source):
        if source == "ota":
            return data.lte_example(center_mhz=1860)
        if source == "sib1":
            return data.sib1_example()
        return data.lte_example(*source)

    @staticmethod
    def _modulation_task(source):
        if isinstance(source, str):
            result = data.modulation_example(source)
        else:
            result = data.classify_recording(*source)
        row, iq, decision = result
        route = decision.demodulation_route
        demod = decision.demodulation
        if route in ("2fsk", "gmsk"):
            row["frequency_preview"] = frequency_preview(iq, row["rate"])
        elif demod is not None and demod.symbols is not None:
            row["symbol_preview"] = SymbolPreview(demod.symbols, demod.carrier_offset_hz, demod.symbol_rate_baud)
        elif route:
            row["symbol_preview"] = symbol_preview(iq, row["rate"], route)
        return result

    def run_example(self, page):
        if self.closing or page.pending:
            return
        self.reset_page(page)
        page.pending = True
        page.run.setEnabled(False)
        page.source.setEnabled(False)
        if page.file_button is not None:
            page.file_button.setEnabled(False)
        page.status.setText("Analyzing…")
        page.summary.setText("Analysis in progress")
        task = self.pages[page][0]

        def run(selection):
            started = perf_counter()
            return task(selection), perf_counter() - started

        def finished(future):
            try:
                result, elapsed = future.result()
            except Exception as error:
                self.analysis_finished.emit(page, None, str(error), 0)
            else:
                self.analysis_finished.emit(page, result, None, elapsed)

        future = self.executor.submit(run, page.source.currentData())
        future.add_done_callback(finished)

    def _receive(self, page, result, error, elapsed):
        page.pending = False
        if self.closing:
            if not any(other.pending for other in self.pages):
                self.close()
            return
        page.run.setEnabled(True)
        page.source.setEnabled(True)
        if page.file_button is not None:
            page.file_button.setEnabled(True)
        if error:
            self.reset_page(page)
            page.status.setText("Analysis failed")
            page.summary.setText("Could not analyze this input")
            page.context.setText(error)
            page.detail.setPlainText(error)
            return
        page.result = result
        page.status.setText(f"Analysis complete · {elapsed:.2f} s")
        page.set_metrics(self.pages[page][2](result))
        if page is self.detector:
            self._list_bursts(result)
        self.render_page(page)

    def render_page(self, page):
        self.pages[page][1](page.result)

    def _lte_metrics(self, result):
        if self.lte.source.currentData() == "sib1":
            rows = (("CRC-24A", "Native FEC round trip"), ("PLMN", "Synthetic network"),
                    ("TAC", "Tracking area code"), ("Band", "Fixture configuration"))
            values = ("—",) * 4
            if result:
                sib = result.sib
                values = ("Passed", sib.plmn_id, f"0x{sib.tracking_area_code:04X}", sib.freq_band)
        else:
            rows = (("Physical cell ID", "PSS + SSS"), ("Downlink bandwidth", "Broadcast MIB"),
                    ("Transmit ports", "PBCH antenna mask"), ("PBCH CRC-16", "Verified BCH payload"))
            values = ("—",) * 4
            if result:
                decision = result.decision
                mib = decision.lte_mib
                values = (decision.pci if decision.pci is not None else "No lock",
                          f'{mib["mib"]["downlink_bandwidth_hz"] / 1e6:g} MHz' if mib else "—",
                          mib["antenna_ports"] if mib else "—", "Passed" if mib else "No MIB")
        return [(title, value, note) for (title, note), value in zip(rows, values)]

    def _render_lte(self, result):
        page = self.lte
        page.chart_title.setText("RF & synchronization")
        view = page.view.currentIndex()
        self.spectrum_curve = None
        self.waterfall.setVisible(view == 0)
        self.time_bar.setVisible(view == 0)
        self.waterfall.setXLink(None)
        if view == 0:
            setup_plot(page.plot, "", "Power (dBFS/Hz)")
            page.plot.hideAxis("bottom")
        elif view == 1:
            page.plot.showAxis("bottom")
            setup_plot(page.plot, "Sample offset in diagnostic window", "Normalized correlation")
        else:
            page.plot.showAxis("bottom")
            setup_plot(page.plot, "In-phase", "Quadrature", aspect=True)
        if result is None:
            self.waterfall_image.clear()
            self.time_cursor.hide()
            self.time_slider.setEnabled(False)
            self.time_label.setText("—")
            page.chart_note.clear()
            return

        page.chart_note.clear()
        if result.decision:
            decision = result.decision
            mib = decision.lte_mib
            page.summary.setText("LTE cell found and broadcast verified" if mib else
                                 "LTE cell found" if decision.pci is not None else "No LTE cell confirmed")
            source_context = f"{result.rate / 1e6:g} MS/s"
            if result.center_mhz is not None:
                source_context += f" · Tuned to {result.center_mhz:g} MHz"
            page.context.setText(source_context if mib else f"{source_context}\n{decision.reason or ''}".rstrip())
            lines = [f"File            {result.source_name}", f"Sample rate     {result.rate:,} IQ/s"]
            if result.center_mhz is not None:
                lines.append(f"Center          {result.center_mhz:g} MHz")
            lines.append("")
            if decision.pci is not None:
                nid1, nid2 = divmod(decision.pci, 3)
                lines += [f"PCI             {decision.pci} (NID1 {nid1}, NID2 {nid2})"]
            if mib:
                fields = mib["mib"]
                position = mib["input_frame_start"]
                lines += [f'SFN             {mib["system_frame_number"]}',
                          f'CFO             {mib["frequency_offset_hz"] / 1000:+.2f} kHz',
                          f'Bandwidth       {fields["downlink_resource_blocks"]} resource blocks',
                          f'PHICH           {fields["phich_duration"]} / {fields["phich_resource"]}',
                          f'Frame start     {position["numerator"] / position["denominator"]:,.1f} samples',
                          f'Combined frames {mib["combined_frames"]}',
                          "MIB bits        " + "".join(map(str, fields["payload_bits"]))]
                if result.ota_sib1:
                    sib = result.ota_sib1[0]
                    lines += ["", "SIB1            CRC-24A passed", f"PLMN            {', '.join(sib.plmn_ids)}",
                              f"TAC             0x{sib.tracking_area_code:04X}",
                              f"ECI             0x{sib.cell_identity:07X}", f"Band            {sib.frequency_band}"]
                else:
                    lines += ["", "SIB1            No CRC-valid full-band message"]
            elif decision.reason:
                lines += [decision.reason]
            page.detail.setPlainText("\n".join(lines))
        else:
            sib = result.sib
            page.summary.setText("Synthetic SIB1 decoded and verified")
            page.context.setText("The plots show generated LTE IQ. The SIB1 payload was tested separately with srsRAN Turbo.")
            page.detail.setPlainText("\n".join((
                "Source          Synthetic SIB1 payload",
                "Native FEC      srsRAN Turbo round trip",
                "CRC-24A         Passed", "",
                f"PLMN            {sib.plmn_id}",
                f"Operator        {sib.operator_name}",
                f"TAC             0x{sib.tracking_area_code:04X}",
                f"ECI             0x{sib.cell_identity:07X}",
                f"eNodeB / sector {sib.enodeb_id} / {sib.sector_id}",
                f"Band            {sib.freq_band}",
                f"Q-RxLevMin      {sib.q_rx_lev_min_dbm} dBm",
                f"Payload         {len(sib.raw_bits)} bits", "",
                "Control fields  Configured in fixture",
            )))
        if view == 0:
            self._render_waterfall(result)
        elif view == 1:
            pss = result.pss
            page.plot.addLegend(offset=(-12, 12))
            for index, (series, color) in enumerate(zip(
                (pss.corr_root0, pss.corr_root1, pss.corr_root2), (LILAC, CYAN, GOLD),
            )):
                page.plot.plot(pss.correlation_sample_indices, series, pen=pg.mkPen(color),
                               name=f"NID2 {index}")
        elif result.constellation is not None:
            self._scatter(page.plot, *result.constellation)
        else:
            page.chart_note.setText("Equalized symbols unavailable for the verified cell in this window.")

    def _render_waterfall(self, result):
        page = self.lte
        history = result.history
        frequency = history.frequency_mhz
        edges = history.time_edges_ms
        step = frequency[1] - frequency[0]
        lower, upper = float(frequency[0] - step / 2), float(frequency[-1] + step / 2)
        low_power, high_power = np.percentile(history.power_db, (10, 99.5))
        high_power = max(high_power, low_power + 1)
        self.waterfall_image.setImage(history.power_db, autoLevels=False, levels=(low_power, high_power))
        self.waterfall_image.setRect(QRectF(lower, 0.0, upper - lower, edges[-1]))
        self.waterfall.setYRange(0.0, float(edges[-1]), padding=0)
        page.plot.setXRange(lower, upper, padding=0)
        self.waterfall.setXLink(page.plot)
        self.spectrum_curve = page.plot.plot(pen=pg.mkPen(CYAN, width=1.6))
        previous = self.time_slider.value() if self.time_slider.isEnabled() else 0
        if not self.time_slider.isEnabled() and result.decision and result.decision.lte_mib:
            position = result.decision.lte_mib["input_frame_start"]
            time_ms = 1000 * position["numerator"] / (position["denominator"] * result.rate)
            previous = int(np.searchsorted(edges, time_ms, side="right") - 1)
        self.time_slider.blockSignals(True)
        self.time_slider.setRange(0, len(edges) - 2)
        self.time_slider.setValue(previous)
        self.time_slider.blockSignals(False)
        self.time_slider.setEnabled(True)
        self.time_cursor.show()
        self._update_time_slice(self.time_slider.value())
        page.chart_note.setText(
            f"Click the waterfall to inspect that time · Dark to bright  {low_power:.0f} to {high_power:.0f} dBFS/Hz"
        )

    def _update_time_slice(self, index):
        if self.spectrum_curve is None:
            return
        history = self.lte.result.history
        time = (history.time_edges_ms[index] + history.time_edges_ms[index + 1]) / 2
        self.spectrum_curve.setData(history.frequency_mhz, history.power_db[index])
        self.time_cursor.setPos(time)
        self.time_label.setText(f"{time:7.1f} ms")

    def _pick_waterfall_time(self, event):
        if not self.time_slider.isEnabled() or event.button() != Qt.MouseButton.LeftButton:
            return
        view = self.waterfall.getViewBox()
        if not view.sceneBoundingRect().contains(event.scenePos()):
            return
        time = view.mapSceneToView(event.scenePos()).y()
        edges = self.lte.result.history.time_edges_ms
        self.time_slider.setValue(int(np.searchsorted(edges, time, side="right") - 1))

    @staticmethod
    def _percent(value):
        return f"{value:.0%}" if value is not None else "—"

    def _detector_metrics(self, result):
        metrics = result.metrics if result is not None else {}
        captures = result.captures if result is not None else ()
        counts = [len(c.features.features) for c in captures if c.features]
        return (
            ("Detected bursts", metrics.get("captures", "—"), "From the input"),
            ("Matched activities", f'{metrics["matched"]} / {metrics["truth_activities"]}' if metrics else "—",
             "Fixture activity matching"),
            ("Captured samples", ("Exact" if metrics["exact_capture_iq"] else "Mismatch") if captures else "—",
             "Compared with input"),
            ("Features per burst", max(counts, default="—"), "Available in Technical"),
        )

    def _list_bursts(self, result):
        page = self.detector
        captures = result.captures
        ms = 1000 / result.annotations["sample_rate_hz"]
        self.burst_list.blockSignals(True)
        self.burst_list.setRowCount(len(captures))
        page.detail_select.blockSignals(True)
        page.detail_select.clear()
        page.detail_select.addItem("All bursts")
        for index, capture in enumerate(captures):
            event = capture.event
            name = f"Burst {index + 1}"
            duration = event.detected_end_sample - event.detected_start_sample
            for column, value in enumerate((name, f"{event.detected_start_sample * ms:.2f}", f"{duration * ms:.2f}")):
                item = QTableWidgetItem(value)
                if column:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.burst_list.setItem(index, column, item)
            page.detail_select.addItem(name)
        self.burst_list.setCurrentCell(-1, -1)
        self.burst_list.blockSignals(False)
        page.detail_select.blockSignals(False)
        self.burst_list.setVisible(bool(captures))
        self.inspect_burst.setVisible(bool(captures))
        self.inspect_burst.setEnabled(False)
        page.detail_select.setVisible(bool(captures))

    def _select_burst_row(self, row, _column, _previous_row, _previous_column):
        self.detector.detail_select.setCurrentIndex(row + 1)

    def _pick_burst(self, event):
        page = self.detector
        result = page.result
        if result is None or event.button() != Qt.MouseButton.LeftButton:
            return
        view = page.plot.getViewBox()
        if not view.sceneBoundingRect().contains(event.scenePos()):
            return
        sample = view.mapSceneToView(event.scenePos()).x() * result.annotations["sample_rate_hz"] / 1000
        index = next((index for index, capture in enumerate(result.captures)
                      if capture.event.detected_start_sample <= sample < capture.event.detected_end_sample), -1)
        page.detail_select.setCurrentIndex(index + 1)

    def _render_detector(self, result):
        page = self.detector
        page.chart_title.setText("Burst timeline")
        page.chart_note.setText("Cyan  signal level    ·    Amber  labeled activity    ·    Green  detected burst")
        setup_plot(page.plot, "Elapsed time (ms)", "IQ magnitude")
        self.burst_focus = None
        if result is None:
            return
        total = len(result.captures)
        page.summary.setText(f"{total} {'burst' if total == 1 else 'bursts'} detected" if total else "No bursts detected")
        page.context.setText("Select a burst in the list or timeline to highlight it." if total else
                             "The detector found no activity above its threshold.")
        annotations = result.annotations
        ms = 1000 / annotations["sample_rate_hz"]
        top = float(result.display_magnitude.max()) * 1.07
        for row in annotations["fullband_activity_intervals"]:
            band = pg.LinearRegionItem((row["start_sample"] * ms, row["end_sample"] * ms),
                                       movable=False, brush=pg.mkBrush(247, 198, 116, 32),
                                       pen=pg.mkPen(None))
            band.setZValue(-10)
            page.plot.addItem(band)
        page.plot.plot(result.display_samples * ms, result.display_magnitude, pen=pg.mkPen(CYAN))
        for capture in result.captures:
            event = capture.event
            page.plot.plot([event.detected_start_sample * ms, event.detected_end_sample * ms],
                           [top, top], pen=pg.mkPen(GREEN, width=4))
        self.burst_focus = pg.LinearRegionItem((0, 0), movable=False, brush=pg.mkBrush(88, 221, 220, 52),
                                               pen=pg.mkPen(CYAN, width=1))
        page.plot.addItem(self.burst_focus, ignoreBounds=True)
        self._render_capture()

    def _render_capture(self):
        page = self.detector
        result = page.result
        if result is None:
            return
        index = page.detail_select.currentIndex() - 1
        if self.burst_list.currentRow() != index:
            self.burst_list.setCurrentCell(index, 0 if index >= 0 else -1)
        self.inspect_burst.setEnabled(index >= 0)
        if self.burst_focus is not None:
            self.burst_focus.setVisible(index >= 0)
        if index < 0:
            ann, m = result.annotations, result.metrics
            estimator = "AR(1)" if result.config.detector_profile == "online_ar1" else "Gaussian"
            noise = m["calibrated_noise_power"]
            lines = [
                f"Record       {result.record.record_id}",
                f"Scenario     {result.record.scenario.replace('_', ' ')}",
                f'Sample rate  {ann["sample_rate_hz"] / 1e6:g} MS/s',
                f'Background   {m["noise_model"]}',
                f"Estimator    Causal online {estimator}",
                f"Noise power  {noise:.3g}" if noise is not None else "Noise power  unavailable",
            ]
            if estimator == "AR(1)" and m["online_noise"]["coefficient"] is not None:
                real, imaginary = m["online_noise"]["coefficient"]
                lines.append(f"AR(1) coeff  {real:.3f}{imaginary:+.3f}j")
            lines += [
                "", f'Truth        {m["truth_activities"]} activities / {m["truth_emitters"]} emitters',
                f'Matched      {m["matched"]} (IoU ≥ {result.config.minimum_iou:g})',
                f'Missed/extra {m["misses"]} / {m["extras"]}',
                f'Recall       {self._percent(m["event_recall"])}',
                f'Precision    {self._percent(m["event_precision"])}',
                f'Pre / post   {result.config.pre_trigger_samples} / {result.config.post_trigger_samples} samples',
                "", "Choose a burst to inspect its features.",
            ]
            page.detail.setPlainText("\n".join(lines))
            return
        capture = result.captures[index]
        event = capture.event
        if self.burst_focus is not None:
            ms = 1000 / result.annotations["sample_rate_hz"]
            self.burst_focus.setRegion((event.detected_start_sample * ms, event.detected_end_sample * ms))
        features = capture.features.features if capture.features else {}
        lines = [f"IQ range       [{event.event_start_sample:,}, {event.event_end_sample:,})",
                 f"Detected range [{event.detected_start_sample:,}, {event.detected_end_sample:,})",
                 f"Trigger        {event.trigger_sample:,}",
                 f"Complete       {event.complete}",
                 f"Feature status {capture.feature_status}", ""]
        lines += [f'{name:<32} {f"{item.value:.5g}" if item.valid else "unavailable"}'
                  for name, item in sorted(features.items())]
        page.detail.setPlainText("\n".join(lines))

    def _modulation_metrics(self, result):
        truth, route, confidence, status = ("—",) * 4
        input_type = "Reference label"
        if result:
            row, _, decision = result
            input_type = "Synthetic reference" if row["label"] is not None else "Local recording"
            truth = ROUTE_NAMES.get(row["label"], "Unlabeled")
            route = ROUTE_NAMES.get(decision.demodulation_route, "Declined")
            confidence = f"{decision.confidence:.3%}" if decision.confidence is not None else "—"
            status = "Accepted" if decision.status == "classified" else decision.status.replace("_", " ").capitalize()
        return (("Known input", truth, input_type), ("Receiver route", route, "Classifier output"),
                ("Top score", confidence, "Model score"), ("Decision", status, "Routing gate"))

    def _render_modulation(self, result):
        page = self.modulation
        page.chart_title.setText("Waveform analysis")
        row = result[0] if result is not None else {}
        constellation = row.get("symbol_preview")
        frequency = row.get("frequency_preview")
        has_preview = constellation is not None or frequency is not None
        page.view.model().item(2).setEnabled(has_preview)
        if constellation is not None:
            route = ROUTE_NAMES[result[2].demodulation_route]
            page.view.setItemText(2, f"Recovered {route} symbols")
        else:
            page.view.setItemText(2, "Frequency over time" if frequency is not None else "Recovered symbols")
        page.view.setItemData(2, "" if has_preview else "A reliable signal preview is unavailable.",
                              Qt.ItemDataRole.ToolTipRole)
        view = page.view.currentIndex()
        if view == 2 and not has_preview and result is not None:
            page.view.blockSignals(True)
            page.view.setCurrentIndex(1)
            page.view.blockSignals(False)
            view = 1
        if view == 0:
            setup_plot(page.plot, "Baseband frequency (kHz)", "PSD (dB/Hz)")
        elif view == 1:
            setup_plot(page.plot, "Raw in-phase", "Raw quadrature", aspect=True)
        elif frequency is not None:
            setup_plot(page.plot, "Elapsed time (ms)", "Frequency relative to signal center (kHz)")
        else:
            setup_plot(page.plot, "In-phase (normalized)", "Quadrature (normalized)", aspect=True)
        page.chart_note.clear()
        if result is None:
            return
        row, iq, decision = result
        rate = row["rate"]
        page.chart_note.setText(f"{iq.size:,} contiguous IQ samples at {rate / 1e6:g} MS/s")
        if row["label"] is None:
            snr = "Unavailable"
            source = f"Local recording · {rate / 1e6:g} MS/s"
        else:
            snr = "Noise-only control" if row["label"] == "noise" else f'+{row["snr_db"]:g} dB nominal'
            source = f"Synthetic input · {snr}"
        route = ROUTE_NAMES.get(decision.demodulation_route)
        demod = decision.demodulation
        page.summary.setText(f"Signal identified as {route}" if route else "No receiver route selected")
        page.context.setText(source if route else f"{source}\n{decision.reason or ''}".rstrip())
        page.detail.setPlainText("\n".join((
            f'Corpus       {row["source"]}',
            f'Parent       {row["parent"]}',
            f'SNR          {snr}',
            f'Window       [{decision.start_sample:,}, {decision.end_sample:,})', "",
            f"Waveform     {decision.waveform or '—'}",
            f"Modulation   {decision.modulation or '—'}",
            f"Route        {decision.demodulation_route or '—'}",
            f"Status       {decision.status}",
            *((f"Symbol rate  {demod.symbol_rate_baud:g} Bd", f"Bits         {demod.bit_count:,}",
               f"Packets      {len(demod.packets)} CRC-valid") if demod else ()),
            f'Checkpoint   {row["checkpoint"]}',
            f"Model SHA    {decision.model_sha256[:16]}…" if decision.model_sha256 else "",
            "", decision.reason or "Decision met the checkpoint route gate.",
        )))
        if view == 0:
            hz, psd = welch(iq, fs=rate, nperseg=512, return_onesided=False)
            page.plot.plot(np.fft.fftshift(hz) / 1000,
                           10 * np.log10(np.maximum(np.fft.fftshift(psd), 1e-20)), pen=pg.mkPen(CYAN, width=1.7))
        elif view == 1:
            note = ("Use Frequency over time to see how the phase changes translate into frequency."
                    if frequency is not None else "Raw samples include pulse transitions and any carrier rotation.")
            page.chart_note.setText(note)
            self._scatter(page.plot, iq.real[::4], iq.imag[::4])
        elif frequency is not None:
            time_ms = (np.arange(len(frequency)) + 2.5) * (1000 / rate)
            page.plot.plot(time_ms, frequency / 1000, pen=pg.mkPen(CYAN, width=1.6))
            page.plot.setXRange(0, .65, padding=0)
            message = ("Binary FSK switches between two frequency levels."
                       if decision.demodulation_route == "2fsk" else
                       "Gaussian pulse shaping smooths the GMSK frequency transitions.")
            page.chart_note.setText(f"{message} Scroll to zoom.")
        else:
            symbols = constellation.symbols
            page.chart_note.setText(
                f"{len(symbols):,} recovered symbols · Carrier offset {constellation.carrier_offset_hz / 1000:+.2f} kHz"
                f" · Symbol rate {constellation.symbol_rate_baud / 1000:.1f} kBd"
            )
            self._scatter(page.plot, symbols.real, symbols.imag)

    @staticmethod
    def _scatter(plot, i, q):
        plot.plot(i, q, pen=None, symbol="o", symbolSize=5, symbolPen=None,
                  symbolBrush=pg.mkBrush(88, 221, 220, 125))

    def closeEvent(self, event):
        if self.deep_analysis.recording_in_progress:
            self.footer_status.setText("IQ recording is still in progress. Stop it in Deep Analysis or let it finish.")
            event.ignore()
            return
        self.closing = True
        if any(page.pending for page in self.pages):
            self.footer_status.setText("Waiting for the current analysis to finish before closing")
            event.ignore()
            return
        if self.studio is not None:
            self.studio.close()
        self.deep_analysis.shutdown()
        self.pulse_analysis.shutdown()
        self.wideband.shutdown()
        self.executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyle(QStyleFactory.create("Fusion"))
    window = SignalXDemo()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
