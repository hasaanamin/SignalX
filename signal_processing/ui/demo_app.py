"""Presentation console for SignalX's recorded and synthetic reference cases."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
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
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStyleFactory,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from scipy.signal import welch

from signal_processing.classification.fsk_demod import recover_fsk
from signal_processing.classification.receiver import Classification
from signal_processing.classification.standalone_demod import recover_linear
from signal_processing.classification.waveform_features import (
    SymbolPreview,
    frequency_preview,
    symbol_preview,
)
from signal_processing.lte.sib import PLMN_OPERATORS
from signal_processing.ui import demo_data as data
from signal_processing.ui import wideband_data
from signal_processing.ui.analysis_pages import DeepAnalysisPage, PulseAnalysisPage
from signal_processing.ui.wideband_page import WidebandPage

MUTED = "#9fb1c4"
CYAN = "#58dddc"
GOLD = "#f7c674"
LILAC = "#aeb4fa"
GREEN = "#80dfae"
ROUTE_NAMES = {value: title for title, value in data.MODULATIONS}
ROUTE_NAMES.update({"noise": "Noise", "16qam": "16-QAM", "64qam": "64-QAM", "lte": "LTE"})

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
QPlainTextEdit#protocolJson { background: #0a121c; color: #84e1ed; padding: 10px; }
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


class LTEBroadcastPage(QWidget):
    """Expose the receiver's protocol checks and verified LTE broadcast fields."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        metrics = QHBoxLayout()
        self.values = []
        for title in ("Cell ID (PCI)", "Frame (SFN)", "Downlink BW", "TX ports", "Frequency offset",
                      "Network (PLMN)", "Sync state", "PBCH CRC"):
            card, contents = panel("metric")
            contents.setContentsMargins(10, 8, 10, 8)
            contents.addWidget(label(title, "caption", wrap=True))
            value = label("—", "value", wrap=True)
            contents.addWidget(value)
            self.values.append(value)
            metrics.addWidget(card, 1)
        layout.addLayout(metrics)

        header, header_layout = panel()
        toolbar = QHBoxLayout()
        toolbar.addWidget(label("Decoded protocol telemetry & SIB1", "eyebrow"), 1)
        self.copy_json = QPushButton("Copy JSON")
        self.export_json = QPushButton("Export JSON…")
        self.copy_json.clicked.connect(lambda: QApplication.clipboard().setText(self.payload.toPlainText()))
        self.export_json.clicked.connect(self._export)
        toolbar.addWidget(self.copy_json)
        toolbar.addWidget(self.export_json)
        header_layout.addLayout(toolbar)
        self.summary = label("", "finding", wrap=True)
        self.context = label("", "caption", wrap=True)
        header_layout.addWidget(self.summary)
        header_layout.addWidget(self.context)
        layout.addWidget(header)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 5, 0)
        left_layout.addWidget(label("Formatted JSON payload", "stage"))
        self.payload = QPlainTextEdit()
        self.payload.setObjectName("protocolJson")
        self.payload.setAccessibleName("Decoded LTE protocol JSON")
        self.payload.setReadOnly(True)
        left_layout.addWidget(self.payload, 1)
        split.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(5, 0, 0, 0)
        right_layout.addWidget(label("Decoded protocol summary", "stage"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        cards = QWidget()
        card_layout = QVBoxLayout(cards)
        card_layout.setContentsMargins(0, 0, 0, 0)
        self.cards = []
        for title in ("Mobile network · SIB1", "Cell & node identity", "Master Information Block · PBCH",
                      "CRC & control channels"):
            card, contents = panel()
            contents.addWidget(label(title, "eyebrow", wrap=True))
            details = label("—", wrap=True)
            details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            contents.addWidget(details)
            self.cards.append(details)
            card_layout.addWidget(card)
        card_layout.addStretch()
        scroll.setWidget(cards)
        right_layout.addWidget(scroll, 1)
        split.addWidget(right)
        split.setSizes([550, 450])
        layout.addWidget(split, 1)
        self.display(None)

    def _export(self):
        filename, _ = QFileDialog.getSaveFileName(self, "Export LTE Broadcast JSON",
                                                  "lte_broadcast.json", "JSON files (*.json)")
        if filename:
            try:
                Path(filename).write_text(self.payload.toPlainText() + "\n", encoding="utf-8")
            except OSError as error:
                self.context.setText(f"Could not export JSON. {error}")

    @staticmethod
    def has_cell(result):
        decision = result.decision if result is not None else None
        return decision is not None and decision.waveform == "lte" and decision.pci is not None

    def display(self, result, *, time_ms=None, message="Analyze an LTE channel from Spectrum & LTE."):
        self.context.clear()
        self.copy_json.setEnabled(self.has_cell(result))
        self.export_json.setEnabled(self.copy_json.isEnabled())
        if not self.has_cell(result):
            self.summary.setText(message)
            self.payload.clear()
            for field in (*self.values, *self.cards):
                field.setText("—")
            return

        decision = result.decision
        pci = decision.pci
        nid1, nid2 = divmod(pci, 3)
        mib = decision.lte_mib
        mib = mib if mib and mib["crc_valid"] else None
        records = [asdict(item) for item in result.ota_sib1 if item.crc_valid]
        sib = records[0] if records else None
        crc = "Passed" if mib else "Unverified"
        self.summary.setText(f"LTE cell {pci} · PBCH CRC-16 {crc.lower()}")
        center = f" · {result.center_mhz:g} MHz RF center" if result.center_mhz is not None else ""
        time = f" · Selected {time_ms:.1f} ms into snapshot" if time_ms is not None else ""
        self.context.setText(f"{result.source_name} · {result.rate / 1e6:g} MS/s{center}{time}")

        cell = {"pci": pci, "nid1": nid1, "nid2": nid2}
        network = None
        if sib:
            eci, tac = sib["cell_identity"], sib["tracking_area_code"]
            cell.update(eci=eci, enodeb_id=eci >> 8, sector_id=eci & 255, tac=tac)
            network = {key: sib[key] for key in ("plmn_ids", "frequency_band")}
            network["operators"] = {plmn: PLMN_OPERATORS[plmn]
                                    for plmn in sib["plmn_ids"] if plmn in PLMN_OPERATORS}
        sfn = bandwidth = ports = offset = "—"
        mib_details = decision.reason or "Waiting for a CRC-verified PBCH."
        mib_payload = None
        pbch = {"crc16_valid": None}
        if mib:
            fields = mib["mib"]
            sfn, ports = str(mib["system_frame_number"]), str(mib["antenna_ports"])
            bandwidth = f"{fields['downlink_bandwidth_hz'] / 1e6:g} MHz"
            offset = f"{mib['frequency_offset_hz'] / 1000:+.2f} kHz"
            bits = "".join(map(str, fields["payload_bits"]))
            mib_payload = {**fields, "payload_bits": bits, "system_frame_number": mib["system_frame_number"]}
            pbch = {"crc16_valid": True, **{key: mib[key] for key in (
                "antenna_ports", "frame_quarter", "combined_frames", "input_frame_start", "frequency_offset_hz",
            )}}
            mib_details = (f"{bandwidth} · {fields['downlink_resource_blocks']} RBs · SFN {sfn} · {ports} TX ports\n"
                           f"PHICH {fields['phich_duration']} / {fields['phich_resource']}\n"
                           f"24 payload bits  {bits}")
        self.payload.setPlainText(json.dumps({
            "source": result.source_name,
            "selected_time_ms": round(time_ms, 6) if time_ms is not None else None,
            "channel_sample_rate_hz": result.rate,
            "rf_center_mhz": result.center_mhz,
            "cell_identity": cell,
            "pbch": pbch,
            "master_information_block": mib_payload,
            "network_operator": network,
            "sib1_status": result.sib1_status,
            "sib1_messages": records,
        }, indent=2))

        plmn = ", ".join(sib["plmn_ids"]) if sib else "—"
        for value, text in zip(self.values, (str(pci), sfn, bandwidth, ports, offset, plmn, "Locked", crc)):
            value.setText(text)
        network_text = f"PLMN {plmn} · Band {sib['frequency_band']}" if sib else result.sib1_status
        if network and network["operators"]:
            network_text = ", ".join(dict.fromkeys(network["operators"].values())) + "\n" + network_text
        cell_text = f"Physical cell ID {pci} · SSS group {nid1} · PSS root {nid2}"
        control = f"PBCH CRC-16 {crc.lower()}"
        if sib:
            cell_text += (f"\nECI 0x{eci:07X} · eNodeB {cell['enodeb_id']} · Sector {cell['sector_id']}"
                          f" · TAC 0x{tac:04X}")
            control += (f" · {len(records)} SIB1 messages passed CRC-24A\n"
                        f"CFI {sib['cfi']} · PDSCH RB {sib['start_rb']} + {sib['num_rbs']} · RV {sib['rv']}")
        for card, text in zip(self.cards, (network_text, cell_text, mib_details, control)):
            card.setText(text)


class ScenarioPage(QWidget):
    """Common controls, plot, and readout for a runnable scenario."""

    def __init__(self, action, stages, plot_views, detail_title):
        super().__init__()
        self.result = None
        self.pending = False
        self.input = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(11)

        self.controls = QHBoxLayout()
        self.source = label("Awaiting selection", "caption")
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
        self.channel_analyzer = wideband_data.ChannelAnalyzer()
        self._timeline_selection = None
        self._refresh_modulation = False
        self._timeline_timer = QTimer(self, singleShot=True, interval=220)
        self._timeline_timer.timeout.connect(self._apply_timeline_selection)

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
            "Analyze channel",
            ("Selected IQ", "PSS / SSS", "PBCH / CRS", "Viterbi / CRC-16"),
            ("Spectrum & waterfall", "Sync correlation (PSS)", "PBCH constellation"), "LTE results",
        )
        self._add_waterfall()
        self.lte_broadcast = LTEBroadcastPage()
        self.open_lte_broadcast = QPushButton("Open LTE Broadcast")
        self.lte.controls.addWidget(self.open_lte_broadcast)
        self.find_bursts = QPushButton("Find bursts in this signal")
        self.lte.controls.addWidget(self.find_bursts)
        self.detector = ScenarioPage(
            "Detect bursts",
            ("Buffer IQ", "Track noise", "Detect energy", "Segment bursts", "Extract features"),
            ("Burst timeline",), "Burst results",
        )
        self._add_burst_list()
        self.classify = QPushButton("Classify channel")
        self.detector.controls.addWidget(self.classify)
        self.modulation = ScenarioPage(
            "Classify signal",
            ("Selected IQ", "Model input or LTE evidence", "Check receiver route"),
            ("Spectrum", "Raw IQ samples", "Recovered symbols"), "Modulation results",
        )
        self.modulation.view.setMinimumWidth(210)
        self.modulation.plot.getAxis("left").enableAutoSIPrefix(False)
        self.modulation_evidence = label("", "caption", wrap=True)
        self.modulation_evidence.setTextFormat(Qt.TextFormat.PlainText)
        self.modulation.findings_layout.insertWidget(self.modulation.findings_layout.count() - 1,
                                                     self.modulation_evidence)
        self.open_demodulation = QPushButton("Open Demodulated Data")
        self.modulation.controls.addWidget(self.open_demodulation)
        self.pages = {
            self.lte: (self._lte_task, self._render_lte, self._lte_metrics),
            self.detector: (self._detect_selection, self._render_detector, self._detector_metrics),
            self.modulation: (self._modulation_task, self._render_modulation, self._modulation_metrics),
        }
        for page, name in ((self.lte, "Spectrum && LTE"), (self.lte_broadcast, "LTE Broadcast"),
                           (self.detector, "Find bursts"),
                           (self.modulation, "Classification")):
            self.tabs.addTab(page, name)
        self.demodulation = QWidget()
        demod_layout = QVBoxLayout(self.demodulation)
        self.demodulation_summary = label("Classify a selected signal to inspect its recovered data.", "finding", wrap=True)
        demod_layout.addWidget(self.demodulation_summary)
        self.demodulation_data = QPlainTextEdit()
        self.demodulation_data.setReadOnly(True)
        self.demodulation_data.setAccessibleName("Recovered bits and decoded packets")
        self.demodulation_data.setPlaceholderText("Classify a burst or channel from Find bursts to see its recovered data here.")
        demod_layout.addWidget(self.demodulation_data, 1)
        self.tabs.addTab(self.demodulation, "Demodulated Data")
        for page in self.pages:
            page.run.clicked.connect(lambda checked=False, p=page: self.run_example(p))
            page.view.currentIndexChanged.connect(lambda _, p=page: self.render_page(p))
            self.reset_page(page)
        self.detector.detail_select.currentIndexChanged.connect(self._render_capture)
        self.detector.detail_select.currentIndexChanged.connect(self._update_classify_label)
        self.detector.detail_select.currentIndexChanged.connect(self._refresh_burst_classification)
        self.wideband = WidebandPage(plot_widget)
        self.tabs.insertTab(0, self.wideband, "Wideband")
        self.wideband.channel_selected.connect(self._select_channel)
        self.wideband.recording_opened.connect(self._open_recording)
        self.pulse_analysis = PulseAnalysisPage(plot_widget)
        self.deep_analysis = DeepAnalysisPage(plot_widget)
        self.tabs.addTab(self.deep_analysis, "Deep Analysis")
        self.tabs.addTab(self.pulse_analysis, "Pulse Analysis")
        self.deep_analysis.selectionReady.connect(self._inspect_selection_pulses)
        self.classify.clicked.connect(self._classify_burst_or_channel)
        self.find_bursts.clicked.connect(self._open_burst_analysis)
        self.open_lte_broadcast.clicked.connect(lambda: self.tabs.setCurrentWidget(self.lte_broadcast))
        self.open_demodulation.clicked.connect(self._show_demodulation)
        self.tabs.setCurrentWidget(self.wideband)
        self.tabs.addTab(self._qualification_page(), "Validation")
        self._update_analysis_controls()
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
        self.time_slider.valueChanged.connect(self._select_timeline_row)
        time_bar.addWidget(self.time_slider, 1)
        self.time_label = label("—", "mono")
        self.time_label.setMinimumWidth(85)
        time_bar.addWidget(self.time_label)
        page.chart_layout.insertWidget(3, self.time_bar)
        self.spectrum_curve = None
        self.spectrum_history = None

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

    def _update_analysis_controls(self):
        busy = self._timeline_selection is not None or any(page.pending for page in self.pages)
        self.wideband.set_analysis_pending(busy)
        for page in self.pages:
            page.run.setEnabled(page.input is not None and not busy)
        ready = self.lte.result is not None and not busy
        self.open_lte_broadcast.setEnabled(ready and self.lte_broadcast.has_cell(self.lte.result))
        self.classify.setEnabled(self.detector.result is not None and not busy)
        self.burst_list.setEnabled(not busy)
        self.detector.detail_select.setEnabled(not busy)
        self.lte.view.setEnabled(not busy)
        self._update_classify_label()
        self.find_bursts.setEnabled(ready)
        self.open_demodulation.setEnabled(self.modulation.result is not None and not busy)

    def _select_channel(self, selection):
        if self.closing or any(page.pending for page in self.pages):
            return
        self._set_lte_input(selection)
        self.tabs.setCurrentWidget(self.lte)
        self.run_example(self.lte)

    def _set_lte_input(self, selection):
        self.lte.input = selection
        source = f"{selection.source.name} · {selection.time_ms:.1f} ms into snapshot"
        self.lte.source.setText(source)
        self.lte.source.setToolTip(f"{selection.lower_hz / 1e3:+.1f} to {selection.upper_hz / 1e3:+.1f} kHz offset")

    def _open_burst_analysis(self):
        if self.lte.result is None:
            return
        self.detector.input = self.lte.input
        self.detector.source.setText(f"{self.lte.input.source.name} · selected band across the snapshot")
        self.tabs.setCurrentWidget(self.detector)
        self._update_analysis_controls()
        if self.detector.result is None:
            self.run_example(self.detector)

    def _update_classify_label(self):
        selected = self.detector.result is not None and self.detector.detail_select.currentIndex() > 0
        self.classify.setText("Classify selected burst" if selected else "Classify channel")

    def _refresh_burst_classification(self):
        if self.tabs.currentWidget() is self.detector and self.modulation.input is not None:
            self._classify_burst_or_channel(navigate=False)

    def _classify_burst_or_channel(self, *, navigate=True):
        detection = self.detector.result
        if detection is None or any(page.pending for page in self.pages) or self._timeline_selection is not None:
            return
        selection = self.detector.input
        spectrum = self.lte.result
        source_label = self.lte.source.text()
        index = self.detector.detail_select.currentIndex() - 1
        if 0 <= index < len(detection.captures):
            event = detection.captures[index].event
            ms = 1000 / detection.source.rate_hz
            start_ms = detection.snapshot_offset_ms + event.detected_start_sample * ms
            end_ms = detection.snapshot_offset_ms + event.detected_end_sample * ms
            original = selection.source
            first = max(0, round(start_ms * original.rate_hz / 1000))
            end = round(end_ms * original.rate_hz / 1000)
            burst = replace(original, iq=original.iq[first:end], start_sample=original.start_sample + first)
            selection = wideband_data.ChannelSelection(burst, 0.0, selection.lower_hz, selection.upper_hz)
            spectrum = None
            source_label = f"{original.name} · Burst {index + 1} · {start_ms:.1f}–{end_ms:.1f} ms"
        self._start_classification(selection, spectrum, source_label, navigate=navigate)

    def _start_classification(self, selection, spectrum, source_label, *, navigate):
        self.modulation.input = (selection, spectrum)
        self.modulation.source.setText(source_label)
        if navigate:
            self.tabs.setCurrentWidget(self.modulation)
        self.run_example(self.modulation)

    def _open_recording(self, path):
        self.tabs.setCurrentWidget(self.deep_analysis)
        self.deep_analysis.open_saved_recording(path)

    def _inspect_selection_pulses(self, capture):
        self.tabs.setCurrentWidget(self.pulse_analysis)
        self.pulse_analysis.show_capture(capture)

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
        if page.input is not None:
            page.summary.setText("Ready to analyze the selected signal")
        elif page is self.lte:
            page.summary.setText("Select a signal in Wideband and choose Analyze selected channel.")
        elif page is self.modulation:
            page.summary.setText("Choose a burst or channel to classify from Find bursts.")
        else:
            page.summary.setText("Open a selected signal from Spectrum & LTE to use this tab.")
        page.context.clear()
        page.detail.clear()
        page.detail_select.hide()
        page.set_metrics(self.pages[page][2](None))
        if page is self.lte:
            self.lte_broadcast.display(None)
        if page is self.detector:
            self.burst_list.setRowCount(0)
            self.burst_list.hide()
            self.inspect_burst.hide()
        self.render_page(page)

    @staticmethod
    def _lte_task(selection):
        capture = wideband_data.inspect_selection(selection)
        width = selection.upper_hz - selection.lower_hz
        return data.spectrum_selection(capture, try_lte=width >= wideband_data.LTE_WIDTH[0],
                                       history=data.aligned_spectrum(selection), bandwidth_hz=width)

    @staticmethod
    def _detect_selection(selection):
        # Keep the same frequency selection and retain the onset even when
        # the operator clicked in the middle of an already active signal.
        capture = wideband_data.inspect_selection(replace(selection, time_ms=0.0))
        offset = 1000 * (capture.start_sample / capture.rate_hz -
                         selection.source.start_sample / selection.source.rate_hz)
        return replace(data.detect_channel(capture), snapshot_offset_ms=offset)

    def _modulation_task(self, source):
        selection, spectrum = source
        if spectrum is None:
            spectrum = self._lte_task(selection)
        capture = spectrum.capture
        if spectrum.decision and spectrum.decision.waveform == "lte":
            iq, rate = capture.iq, capture.rate_hz
            decision = replace(spectrum.decision, evidence=(
                ("Receiver input", "LTE synchronization sequences PSS and SSS"),
                ("Physical cell ID", str(spectrum.decision.pci)),
                ("Broadcast CRC", "Passed" if spectrum.decision.lte_mib else "No verified MIB"),
            ))
        else:
            try:
                if selection.is_lte_width:
                    # This LTE-sized selection has already been tested for LTE.
                    # A narrower selection may isolate a supported standalone waveform.
                    decision = spectrum.decision or Classification(capture.name, 0, len(capture.iq),
                                                                     "insufficient_data",
                                                                     reason="Select an earlier point with enough contiguous IQ.")
                    return self._modulation_result(spectrum, capture.iq, capture.rate_hz, decision)
                output = self.channel_analyzer.analyze(selection.source, selection.time_ms, selection.lower_hz,
                                                       selection.upper_hz, include_evidence=True)
                iq, rate, decision = output.iq, output.rate_hz, output.decision
            except ValueError as error:
                iq, rate = capture.iq, capture.rate_hz
                decision = Classification(capture.name, 0, len(iq), "unavailable", reason=str(error))
        return self._modulation_result(spectrum, iq, rate, decision)

    @staticmethod
    def _modulation_result(spectrum, iq, rate, decision):
        row = dict(name=spectrum.source_name, rate=rate, ota_sib1=spectrum.ota_sib1)
        route = decision.demodulation_route
        demod = decision.demodulation
        if decision.waveform == "single_carrier" and demod is None:
            if route in ("2fsk", "gmsk"):
                recovered = recover_fsk(iq, rate, route)
                if recovered is not None and recovered[0] == route:
                    demod = recovered[1]
            elif route:
                demod = recover_linear(iq, rate, route)
            if demod is not None:
                decision = replace(decision, demodulation=demod)
        if route in ("2fsk", "gmsk"):
            row["frequency_preview"] = frequency_preview(iq, rate)
        elif demod is not None and demod.symbols is not None:
            row["symbol_preview"] = SymbolPreview(demod.symbols, demod.carrier_offset_hz, demod.symbol_rate_baud)
        elif route and route != "lte":
            row["symbol_preview"] = symbol_preview(iq, rate, route)
        return row, iq, decision

    def run_example(self, page, *, refresh_time=False):
        if self.closing or page.input is None or any(other.pending for other in self.pages):
            return
        if not refresh_time and page in (self.lte, self.detector):
            if page is self.lte:
                self._refresh_modulation = False
            children = (self.modulation, self.detector) if page is self.lte else (self.modulation,)
            for downstream in children:
                downstream.input = None
                downstream.source.setText("Awaiting selection")
                self.reset_page(downstream)
        if page is self.modulation:
            self.demodulation_summary.setText("Waiting for classification and receiver recovery…")
            self.demodulation_data.clear()
        else:
            self.demodulation_summary.setText("Classify a burst or channel to inspect its recovered data.")
            self.demodulation_data.clear()
        if not refresh_time:
            self.reset_page(page)
        page.pending = True
        self._update_analysis_controls()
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

        future = self.executor.submit(run, page.input)
        future.add_done_callback(finished)

    def _receive(self, page, result, error, elapsed):
        page.pending = False
        if self.closing:
            if not any(other.pending for other in self.pages):
                self.close()
            return
        if self._timeline_selection is not None and page is not self.detector:
            # The worker completed an older time selection while the cursor moved.
            if not self._timeline_timer.isActive():
                self._apply_timeline_selection()
            return
        if error:
            if page is not self.lte or self.spectrum_history is None:
                self.reset_page(page)
            else:
                self.lte_broadcast.display(None, message="Analysis failed for the selected time.")
            page.status.setText("Analysis failed")
            page.summary.setText("Could not analyze this input")
            page.context.setText(error)
            page.detail.setPlainText(error)
            if page is self.modulation:
                self.demodulation_summary.setText("Analysis failed for this selection")
                self.demodulation_data.setPlainText(error)
            self._update_analysis_controls()
            if self._timeline_selection is not None and not self._timeline_timer.isActive():
                self._apply_timeline_selection()
            return
        page.result = result
        page.status.setText(f"Analysis complete · {elapsed:.2f} s")
        page.set_metrics(self.pages[page][2](result))
        if page is self.detector:
            self._list_bursts(result)
        elif page is self.modulation:
            self._render_demodulation(result)
        else:
            self.lte_broadcast.display(result, time_ms=self.lte.input.time_ms,
                                       message="No LTE cell confirmed at the selected time.")
        self.render_page(page)
        self._update_analysis_controls()
        if self._timeline_selection is not None and not self._timeline_timer.isActive():
            self._apply_timeline_selection()
        elif page is self.lte and self._refresh_modulation:
            self._refresh_modulation = False
            self._start_classification(page.input, result, page.source.text(), navigate=False)

    def render_page(self, page):
        self.pages[page][1](page.result)

    def _lte_metrics(self, result):
        rows = (("Physical cell ID", "PSS + SSS"), ("Downlink bandwidth", "Broadcast MIB"),
                ("Transmit ports", "PBCH antenna mask"), ("PBCH CRC-16", "Verified BCH payload"))
        values = ("—",) * 4
        if result and result.decision:
            decision = result.decision
            mib = decision.lte_mib
            values = (decision.pci if decision.pci is not None else "No lock",
                      f'{mib["mib"]["downlink_bandwidth_hz"] / 1e6:g} MHz' if mib else "—",
                      mib["antenna_ports"] if mib else "—", "Passed" if mib else "No MIB")
        return [(title, value, note) for (title, note), value in zip(rows, values)]

    def _render_lte(self, result):
        page = self.lte
        page.chart_title.setText("RF & synchronization")
        pss_available = result is not None and result.pss is not None
        page.view.model().item(1).setEnabled(pss_available)
        page.view.model().item(2).setEnabled(pss_available)
        view = page.view.currentIndex()
        if view and not pss_available:
            page.view.blockSignals(True)
            page.view.setCurrentIndex(0)
            page.view.blockSignals(False)
            view = 0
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
            self.spectrum_history = None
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
                    lines += ["", result.sib1_status]
            elif decision.reason:
                lines += [decision.reason]
            page.detail.setPlainText("\n".join(lines))
        else:
            page.summary.setText("Selected channel spectrum ready")
            page.context.setText("Use Find bursts in this signal to detect and classify the selected waveform.")
            page.detail.setPlainText(f"Source          {result.source_name}\n"
                                     f"Sample rate     {result.rate:,} IQ/s\n"
                                     f"Window          {len(result.capture.iq):,} samples\n"
                                     "LTE search needs a wider selection centered on the cell and enough contiguous IQ.")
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
        self.spectrum_history = history
        frequency = history.frequency_mhz
        edges = history.time_edges_ms
        step = frequency[1] - frequency[0]
        lower, upper = float(frequency[0] - step / 2), float(frequency[-1] + step / 2)
        if history.color_levels is None:
            low_power, high_power = np.percentile(history.power_db, (10, 99.5))
            high_power = max(high_power, low_power + 1)
        else:
            low_power, high_power = history.color_levels
        self.waterfall_image.setImage(history.power_db, autoLevels=False, levels=(low_power, high_power))
        self.waterfall_image.setRect(QRectF(lower, float(edges[0]), upper - lower, float(edges[-1] - edges[0])))
        self.waterfall.setYRange(float(edges[0]), float(edges[-1]), padding=0)
        page.plot.setXRange(lower, upper, padding=0)
        self.waterfall.setXLink(page.plot)
        self.spectrum_curve = page.plot.plot(pen=pg.mkPen(CYAN, width=1.6))
        previous = self.time_slider.value() if self.time_slider.isEnabled() else (history.initial_row or 0)
        if history.initial_row is None and not self.time_slider.isEnabled() and result.decision and result.decision.lte_mib:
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
        if previous == history.initial_row and history.initial_trace is not None:
            self.spectrum_curve.setData(frequency, history.initial_trace)
            page.chart_note.setText(f"{history.display_source} · {history.trace_name} · Click the waterfall to inspect a row")

    def _update_time_slice(self, index):
        history = self.spectrum_history
        time = history.time_edges_ms[index]
        self.spectrum_curve.setData(history.frequency_mhz, history.power_db[index])
        self.time_cursor.setPos(time)
        self.time_label.setText(f"{time:7.1f} ms")
        self.lte.chart_note.setText(f"{history.display_source} · Selected row · Click the waterfall to inspect another time")

    def _select_timeline_row(self, index):
        if self.spectrum_curve is None or self.closing:
            return
        self._update_time_slice(index)
        time_ms = float(self.spectrum_history.time_edges_ms[index])
        selection = self.lte.input
        if self._timeline_selection is None and time_ms == selection.time_ms:
            return
        self._timeline_selection = replace(selection, time_ms=time_ms, trace_db=None, trace_name="Selected row")
        self._timeline_timer.start()
        self.lte.result = None
        self.lte.summary.setText(f"Analyzing IQ from {time_ms:.1f} ms…")
        self.lte.context.clear()
        self.lte.detail.clear()
        self.lte.set_metrics(self._lte_metrics(None))
        self.lte_broadcast.display(None, message=f"Analyzing LTE at {time_ms:.1f} ms…")
        if self.modulation.input is not None:
            self._refresh_modulation = True
            self.modulation.input = None
            self.modulation.source.setText("Awaiting selected time")
            self.reset_page(self.modulation)
        self.demodulation_data.clear()
        next_step = "waiting for recovery" if self._refresh_modulation else "classify from Find bursts"
        self.demodulation_summary.setText(f"Selected time {time_ms:.1f} ms · {next_step}")
        self._update_analysis_controls()

    def _apply_timeline_selection(self):
        if self.closing or self._timeline_selection is None or any(page.pending for page in self.pages):
            return
        selection, self._timeline_selection = self._timeline_selection, None
        self._set_lte_input(selection)
        if self.detector.input is not None:
            self.detector.input = selection
            self.burst_list.setCurrentCell(-1, -1)
            self.detector.detail_select.setCurrentIndex(0)
        self.run_example(self.lte, refresh_time=True)

    def _pick_waterfall_time(self, event):
        if not self.time_slider.isEnabled() or event.button() != Qt.MouseButton.LeftButton:
            return
        view = self.waterfall.getViewBox()
        if not view.sceneBoundingRect().contains(event.scenePos()):
            return
        time = view.mapSceneToView(event.scenePos()).y()
        edges = self.spectrum_history.time_edges_ms
        row = int(np.searchsorted(edges, time, side="right") - 1)
        self.time_slider.setValue(row)

    def _detector_metrics(self, result):
        captures = result.captures if result is not None else ()
        counts = [len(c.features.features) for c in captures if c.features]
        noise = result.noise_power if result is not None else None
        return (
            ("Detected bursts", len(captures) if result is not None else "—", "From the selected channel"),
            ("Samples inspected", f"{len(result.source.iq):,}" if result is not None else "—", "Channel IQ"),
            ("Noise power", f"{noise:.3g}" if noise is not None else "—", "Quietest stable interval"),
            ("Features per burst", max(counts, default="—"), "Available in Technical"),
        )

    def _list_bursts(self, result):
        page = self.detector
        captures = result.captures
        ms = 1000 / result.source.rate_hz
        self.burst_list.blockSignals(True)
        self.burst_list.setRowCount(len(captures))
        page.detail_select.blockSignals(True)
        page.detail_select.clear()
        page.detail_select.addItem("All bursts")
        for index, capture in enumerate(captures):
            event = capture.event
            name = f"Burst {index + 1}"
            duration = event.detected_end_sample - event.detected_start_sample
            start_ms = result.snapshot_offset_ms + event.detected_start_sample * ms
            for column, value in enumerate((name, f"{start_ms:.2f}", f"{duration * ms:.2f}")):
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
        if not self.classify.isEnabled() or result is None or event.button() != Qt.MouseButton.LeftButton:
            return
        view = page.plot.getViewBox()
        if not view.sceneBoundingRect().contains(event.scenePos()):
            return
        time_ms = view.mapSceneToView(event.scenePos()).x() - result.snapshot_offset_ms
        sample = time_ms * result.source.rate_hz / 1000
        index = next((index for index, capture in enumerate(result.captures)
                      if capture.event.detected_start_sample <= sample < capture.event.detected_end_sample), -1)
        page.detail_select.setCurrentIndex(index + 1)

    def _render_detector(self, result):
        page = self.detector
        page.chart_title.setText("Burst timeline")
        page.chart_note.setText("Cyan  signal level    ·    Green  detected burst")
        setup_plot(page.plot, "Time in Wideband snapshot (ms)", "IQ magnitude")
        self.burst_focus = None
        if result is None:
            return
        total = len(result.captures)
        if result.reference_error:
            page.summary.setText("Burst detection unavailable")
            page.context.setText(result.reference_error)
        elif total:
            page.summary.setText(f"{total} {'burst' if total == 1 else 'bursts'} detected")
            page.context.setText("Select a burst in the list or timeline to highlight it.")
        else:
            page.summary.setText("No burst above the estimated background")
            page.context.setText("The result covers the selected band across the entire snapshot.")
        ms = 1000 / result.source.rate_hz
        offset = result.snapshot_offset_ms
        top = float(result.display_magnitude.max()) * 1.07
        page.plot.plot(offset + result.display_samples * ms, result.display_magnitude, pen=pg.mkPen(CYAN))
        for capture in result.captures:
            event = capture.event
            page.plot.plot([offset + event.detected_start_sample * ms, offset + event.detected_end_sample * ms],
                           [top, top], pen=pg.mkPen(GREEN, width=4))
        page.plot.setXRange(0, offset + len(result.source.iq) * ms, padding=0)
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
            noise = result.noise_power
            lines = [f"Source       {result.source.name}", f"Sample rate  {result.source.rate_hz:,} samples/s",
                     "Reference    Lowest-power contiguous interval in the selected band",
                     f"Noise power  {noise:.3g}" if noise is not None else "Noise power  unavailable",
                     "", "Choose a burst to inspect its features."]
            page.detail.setPlainText("\n".join(lines))
            return
        capture = result.captures[index]
        event = capture.event
        if self.burst_focus is not None:
            ms = 1000 / result.source.rate_hz
            offset = result.snapshot_offset_ms
            self.burst_focus.setRegion((offset + event.detected_start_sample * ms,
                                        offset + event.detected_end_sample * ms))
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
        label_value, route, confidence, status = ("—",) * 4
        if result:
            _, _, decision = result
            label_value = ROUTE_NAMES.get(decision.modulation, "LTE" if decision.waveform == "lte" else "Unknown")
            route = ROUTE_NAMES.get(decision.demodulation_route, "Declined")
            confidence = f"{decision.confidence:.3%}" if decision.confidence is not None else "—"
            status = "Accepted" if decision.status == "classified" else decision.status.replace("_", " ").capitalize()
        return (("Waveform estimate", label_value, "Selected channel"), ("Receiver route", route, "Verified handoff"),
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
        self.modulation_evidence.clear()
        if result is None:
            return
        row, iq, decision = result
        rate = row["rate"]
        page.chart_note.setText(f"{iq.size:,} contiguous IQ samples at {rate / 1e6:g} MS/s")
        source = f"{row['name']} · {rate / 1e6:g} MS/s of channel IQ"
        route = ROUTE_NAMES.get(decision.demodulation_route)
        demod = decision.demodulation
        page.summary.setText(f"Signal identified as {route}" if route else "No receiver route selected")
        page.context.setText(source if route else f"{source}\n{decision.reason or ''}".rstrip())
        evidence = [f"{name}  {value}" for name, value in decision.evidence]
        if demod is not None:
            evidence.append(f"Receiver verification  {demod.clock_source.replace('_', ' ')} clock · "
                            f"{demod.symbol_rate_baud:g} Bd")
        if evidence:
            self.modulation_evidence.setText("Decision evidence\n" + "\n".join(evidence))
        page.detail.setPlainText("\n".join((
            f'Source       {row["name"]}',
            f'IQ window    [{decision.start_sample:,}, {decision.end_sample:,})', "",
            f"Waveform     {decision.waveform or '—'}",
            f"Modulation   {decision.modulation or '—'}",
            f"Route        {decision.demodulation_route or '—'}",
            f"Status       {decision.status}",
            *((f"Symbol rate  {demod.symbol_rate_baud:g} Bd", f"Bits         {demod.bit_count:,}",
               f"Packets      {len(demod.packets)} CRC-valid") if demod else ()),
            f"Model SHA    {decision.model_sha256[:16]}…" if decision.model_sha256 else "",
            "", *evidence, "", decision.reason or "The decision met the receiver route gate.",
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

    def _show_demodulation(self):
        self.tabs.setCurrentWidget(self.demodulation)

    def _render_demodulation(self, result):
        row, _, decision = result
        lines = [f"Selection               {self.modulation.source.text()}",
                 f"Channel sample rate     {row['rate']:,} samples/s"]
        demod = decision.demodulation
        if demod is not None:
            summary = f"{decision.demodulation_route.upper()} · {demod.bit_count:,} recovered bits"
            lines.extend((
                f"Symbol rate             {demod.symbol_rate_baud:g} Bd",
                f"Carrier offset          {demod.carrier_offset_hz:+.2f} Hz",
                f"Symbols                 {demod.symbol_count:,}",
                f"Bits per symbol         {demod.bits_per_symbol}",
                f"Bit mapping             {demod.bit_mapping}",
                f"Phase hypotheses        {demod.phase_ambiguity}",
                f"Clock source            {demod.clock_source}", "",
            ))
            packed = bytes.fromhex(demod.packed_bits_hex)
            preview = min(512, demod.bit_count)
            bits = np.unpackbits(np.frombuffer(packed[:(preview + 7) // 8], dtype=np.uint8))[:preview]
            lines.extend((f"First {preview:,} hard bits", " ".join(
                "".join(map(str, bits[start:start + 8])) for start in range(0, preview, 8)),
                "", f"Packed hard bits in hex · {demod.bit_count:,} valid bits", packed.hex(" ")))
            if demod.packets:
                lines.extend(("", "Decoded packets"))
                lines.extend(f"{packet.protocol.upper()} · CRC {'passed' if packet.crc_valid else 'failed'} · {packet.payload_hex}"
                             for packet in demod.packets)
            else:
                lines.extend(("", "No CRC-verified packets in this observation."))
        elif decision.lte_mib:
            mib = decision.lte_mib
            summary = f"LTE · PCI {decision.pci} · PBCH CRC passed"
            lines.extend((f"System frame number     {mib['system_frame_number']}",
                          f"LTE MIB payload         {''.join(map(str, mib['mib']['payload_bits']))}"))
            for sib in row["ota_sib1"]:
                lines.append(f"SIB1 · CRC passed · PLMN {', '.join(sib.plmn_ids)} · cell 0x{sib.cell_identity:07X}")
        else:
            summary = "No recovered data for this selection"
            lines.append(decision.reason or "The receiver did not recover verified symbols or a broadcast payload.")
        self.demodulation_summary.setText(summary)
        self.demodulation_data.setPlainText("\n".join(lines))

    @staticmethod
    def _scatter(plot, i, q):
        plot.plot(i, q, pen=None, symbol="o", symbolSize=5, symbolPen=None,
                  symbolBrush=pg.mkBrush(88, 221, 220, 125))

    def closeEvent(self, event):
        if self.wideband.recording_in_progress:
            self.footer_status.setText("IQ recording is still in progress. Stop it in Wideband or let it finish.")
            event.ignore()
            return
        self.closing = True
        self._timeline_timer.stop()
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
