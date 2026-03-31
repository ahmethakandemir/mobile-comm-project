"""
Main application window — dark-themed PyQt5 UI with PyQTGraph charts.
"""

import json
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QLineEdit, QPushButton, QProgressBar, QTabWidget,
    QTableWidget, QTableWidgetItem, QGroupBox, QSplitter,
    QMessageBox, QHeaderView, QFrame, QSizePolicy, QFileDialog,
)

from data_generator import (
    generate_mock_data, train_test_split, normalize_features,
    FEATURE_NAMES, generate_single_reading,
)
from training_worker import TrainingWorker

from collections import deque
import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

# ─── PyQTGraph global config ──────────────────────────────────────────
pg.setConfigOptions(antialias=True)
pg.setConfigOption("background", "#1e1e2e")
pg.setConfigOption("foreground", "#cdd6f4")

# ─── Catppuccin Mocha palette ─────────────────────────────────────────
C_BG       = "#1e1e2e"
C_SURFACE  = "#313244"
C_OVERLAY  = "#45475a"
C_TEXT     = "#cdd6f4"
C_SUBTEXT  = "#a6adc8"
C_BLUE     = "#89b4fa"
C_TEAL     = "#94e2d5"
C_GREEN    = "#a6e3a1"
C_RED      = "#f38ba8"
C_YELLOW   = "#f9e2af"
C_PEACH    = "#fab387"
C_LAVENDER = "#b4befe"
C_MANTLE   = "#181825"

_SIM_WINDOW = 60   # seconds of data shown in the scrolling live chart

DARK_STYLE = f"""
/* ── global ────────────────────────────────────────────── */
QMainWindow, QWidget {{
    background-color: {C_BG};
    color: {C_TEXT};
    font-family: 'Segoe UI', 'Ubuntu', Arial, sans-serif;
}}
/* ── group boxes ───────────────────────────────────────── */
QGroupBox {{
    border: 1px solid {C_OVERLAY};
    border-radius: 8px;
    margin-top: 12px;
    padding: 14px 10px 10px 10px;
    font-weight: bold;
    font-size: 13px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}}
/* ── line edits ────────────────────────────────────────── */
QLineEdit {{
    background-color: {C_SURFACE};
    border: 1px solid {C_OVERLAY};
    border-radius: 6px;
    padding: 8px 10px;
    color: {C_TEXT};
    font-size: 13px;
    selection-background-color: {C_BLUE};
}}
QLineEdit:focus {{
    border: 1px solid {C_BLUE};
}}
/* ── buttons ───────────────────────────────────────────── */
QPushButton {{
    background-color: {C_BLUE};
    color: {C_BG};
    border: none;
    border-radius: 6px;
    padding: 10px 20px;
    font-weight: bold;
    font-size: 13px;
}}
QPushButton:hover  {{ background-color: {C_LAVENDER}; }}
QPushButton:pressed {{ background-color: {C_OVERLAY}; color: {C_TEXT}; }}
QPushButton:disabled {{ background-color: {C_OVERLAY}; color: #585b70; }}
QPushButton#btnTrain {{
    background-color: {C_GREEN};
    font-size: 14px;
    padding: 12px 28px;
}}
QPushButton#btnTrain:hover {{ background-color: {C_TEAL}; }}
QPushButton#btnPredict {{
    background-color: {C_PEACH};
    font-size: 14px;
    padding: 12px 28px;
}}
QPushButton#btnPredict:hover {{ background-color: {C_YELLOW}; }}
/* ── progress bar ──────────────────────────────────────── */
QProgressBar {{
    border: 1px solid {C_OVERLAY};
    border-radius: 6px;
    text-align: center;
    background-color: {C_SURFACE};
    color: {C_TEXT};
    font-size: 12px;
    min-height: 22px;
}}
QProgressBar::chunk {{
    background-color: {C_GREEN};
    border-radius: 5px;
}}
/* ── table ─────────────────────────────────────────────── */
QTableWidget {{
    background-color: {C_SURFACE};
    border: 1px solid {C_OVERLAY};
    border-radius: 6px;
    gridline-color: {C_OVERLAY};
    color: {C_TEXT};
    font-size: 13px;
}}
QTableWidget::item {{ padding: 4px 8px; }}
QTableWidget::item:selected {{
    background-color: {C_OVERLAY};
    color: {C_BLUE};
}}
QHeaderView::section {{
    background-color: {C_OVERLAY};
    color: {C_TEXT};
    padding: 6px;
    border: none;
    font-weight: bold;
    font-size: 12px;
}}
/* ── tabs ──────────────────────────────────────────────── */
QTabWidget::pane {{
    border: 1px solid {C_OVERLAY};
    border-radius: 6px;
    top: -1px;
}}
QTabBar::tab {{
    background-color: {C_SURFACE};
    color: {C_SUBTEXT};
    padding: 8px 14px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
    font-size: 12px;
}}
QTabBar::tab:selected {{
    background-color: {C_OVERLAY};
    color: {C_BLUE};
    font-weight: bold;
}}
QTabBar::tab:hover {{ color: {C_LAVENDER}; }}
/* ── labels ────────────────────────────────────────────── */
QLabel {{ color: {C_TEXT}; }}
QLabel#title {{
    font-size: 20px;
    font-weight: bold;
    color: {C_BLUE};
    padding: 4px 0;
}}
QLabel#subtitle {{
    font-size: 12px;
    color: {C_SUBTEXT};
}}
QLabel#resultLabel {{
    font-size: 14px;
    font-weight: bold;
    padding: 6px 0;
}}
/* ── splitter ──────────────────────────────────────────── */
QSplitter::handle {{
    background-color: {C_OVERLAY};
    width: 2px;
}}
/* ── frame ─────────────────────────────────────────────── */
QFrame#separator {{
    background-color: {C_OVERLAY};
    max-height: 1px;
}}
"""


# ======================================================================
#  MainWindow
# ======================================================================

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Network Congestion Detection")
        self.resize(1360, 820)
        self.setStyleSheet(DARK_STYLE)

        # state ----------------------------------------------------------
        self.features = None
        self.labels = None
        self.lr_model = None
        self.rf_model = None
        self.norm_means = None
        self.norm_stds = None
        self.worker = None
        self._last_results = None

        # simulation state -----------------------------------------------
        self.sim_running = False
        self.sim_counter = 0
        self.sim_total_normal = 0
        self.sim_total_congested = 0
        _W = _SIM_WINDOW
        self.sim_time = deque(maxlen=_W)
        self.sim_delay = deque(maxlen=_W)
        self.sim_pktloss = deque(maxlen=_W)
        self.sim_conf = deque(maxlen=_W)
        self.sim_labels = deque(maxlen=_W)

        self._build_ui()

        # simulation timer (1 Hz) — created after UI so slot can touch widgets
        self.sim_timer = QTimer(self)
        self.sim_timer.setInterval(1000)
        self.sim_timer.timeout.connect(self._on_sim_tick)

    # ==================================================================
    #  UI construction
    # ==================================================================
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        # ── header row ------------------------------------------------
        hdr = QHBoxLayout()
        title = QLabel("🌐  AI Network Congestion Detection")
        title.setObjectName("title")
        hdr.addWidget(title)
        hdr.addStretch()
        self.status_label = QLabel("")
        self.status_label.setObjectName("subtitle")
        hdr.addWidget(self.status_label)
        root.addLayout(hdr)

        # ── toolbar row (train button + progress) ---------------------
        tb = QHBoxLayout()
        self.btn_train = QPushButton("  📊  Generate Data && Train Models  ")
        self.btn_train.setObjectName("btnTrain")
        self.btn_train.clicked.connect(self._on_train)
        tb.addWidget(self.btn_train)
        self.btn_export = QPushButton("  \U0001f4be  Export JSON  ")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export)
        tb.addWidget(self.btn_export)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.progress.setFormat("%p %  —  Idle")
        tb.addWidget(self.progress, 1)
        root.addLayout(tb)

        # ── main splitter (left panel | charts) -----------------------
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        left = self._build_left_panel()
        left.setMinimumWidth(320)
        left.setMaximumWidth(420)
        splitter.addWidget(left)
        right = self._build_chart_tabs()
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)

    # ── LEFT PANEL ────────────────────────────────────────────────────
    def _build_left_panel(self):
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(10)

        # input group ---------------------------------------------------
        grp_in = QGroupBox("  Network Parameters")
        gin = QGridLayout(grp_in)
        gin.setSpacing(8)
        self.inputs = {}
        placeholders = {
            "Throughput (Mbps)":  ("1 – 100",   "50"),
            "Packet Loss (%)":   ("0 – 20",     "5"),
            "Delay (ms)":        ("1 – 500",   "100"),
            "Jitter (ms)":       ("0 – 100",    "20"),
        }
        for row, (name, (ph, default)) in enumerate(placeholders.items()):
            lbl = QLabel(name)
            lbl.setStyleSheet("font-size:12px;")
            le = QLineEdit(default)
            le.setPlaceholderText(ph)
            gin.addWidget(lbl, row, 0)
            gin.addWidget(le, row, 1)
            self.inputs[name] = le

        self.btn_predict = QPushButton("  🔮  Predict Congestion  ")
        self.btn_predict.setObjectName("btnPredict")
        self.btn_predict.setEnabled(False)
        self.btn_predict.clicked.connect(self._on_predict)
        gin.addWidget(self.btn_predict, len(placeholders), 0, 1, 2)
        lay.addWidget(grp_in)

        # result group --------------------------------------------------
        grp_res = QGroupBox("  Prediction Result")
        rlay = QVBoxLayout(grp_res)
        self.lbl_lr_result = QLabel("Logistic Regression:  —")
        self.lbl_lr_result.setObjectName("resultLabel")
        self.lbl_rf_result = QLabel("Random Forest:  —")
        self.lbl_rf_result.setObjectName("resultLabel")
        rlay.addWidget(self.lbl_lr_result)
        rlay.addWidget(self.lbl_rf_result)
        lay.addWidget(grp_res)

        # comparison table ----------------------------------------------
        grp_tbl = QGroupBox("  Model Comparison")
        tlay = QVBoxLayout(grp_tbl)
        self.table = QTableWidget(6, 3)
        self.table.setHorizontalHeaderLabels(
            ["Metric", "Logistic Reg.", "Random Forest"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        for r, name in enumerate(
                ["Accuracy", "Precision", "Recall", "F1 Score", "AUC", "Test Samples"]):
            it = QTableWidgetItem(name)
            it.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(r, 0, it)
            for c in (1, 2):
                it2 = QTableWidgetItem("—")
                it2.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, c, it2)
        self.table.setMinimumHeight(210)
        tlay.addWidget(self.table)
        lay.addWidget(grp_tbl)

        # simulation group ------------------------------------------------
        grp_sim = QGroupBox("  Live Simulation")
        slay = QVBoxLayout(grp_sim)
        slay.setSpacing(4)

        self.btn_sim = QPushButton("  \u25b6  Start Simulation  ")
        self.btn_sim.setEnabled(False)
        self.btn_sim.setStyleSheet(
            f"background-color:{C_GREEN}; color:{C_BG}; font-size:14px; "
            f"padding:12px 28px; border:none; border-radius:6px; font-weight:bold;")
        self.btn_sim.clicked.connect(self._on_sim_toggle)
        slay.addWidget(self.btn_sim)

        self.lbl_sim_status = QLabel("Status:  Idle")
        self.lbl_sim_status.setStyleSheet(f"font-size:12px; color:{C_SUBTEXT};")
        slay.addWidget(self.lbl_sim_status)

        self.lbl_sim_reading = QLabel("Last reading: \u2014")
        self.lbl_sim_reading.setWordWrap(True)
        self.lbl_sim_reading.setStyleSheet("font-size:11px;")
        slay.addWidget(self.lbl_sim_reading)

        self.lbl_sim_rf = QLabel("")
        self.lbl_sim_rf.setStyleSheet("font-size:13px; font-weight:bold;")
        slay.addWidget(self.lbl_sim_rf)

        self.lbl_sim_lr = QLabel("")
        self.lbl_sim_lr.setStyleSheet("font-size:13px; font-weight:bold;")
        slay.addWidget(self.lbl_sim_lr)

        self.lbl_sim_stats = QLabel("Normal: 0  |  Congested: 0")
        self.lbl_sim_stats.setStyleSheet("font-size:12px;")
        slay.addWidget(self.lbl_sim_stats)

        lay.addWidget(grp_sim)

        lay.addStretch()
        return panel

    # ── CHART TABS ────────────────────────────────────────────────────
    def _build_chart_tabs(self):
        self.tabs = QTabWidget()

        # 1 — Distribution
        self.dist_layout = pg.GraphicsLayoutWidget()
        self.dist_plots = []
        for idx, name in enumerate(FEATURE_NAMES):
            r, c = divmod(idx, 2)
            p = self.dist_layout.addPlot(row=r, col=c, title=name)
            p.showGrid(x=True, y=True, alpha=0.15)
            self.dist_plots.append(p)
        self.tabs.addTab(self.dist_layout, "📊 Distribution")

        # 2 — Scatter
        self.scatter_pw = pg.PlotWidget(title="Delay vs Packet Loss")
        self.scatter_pw.setLabel("bottom", "Delay (ms)")
        self.scatter_pw.setLabel("left", "Packet Loss (%)")
        self.scatter_pw.showGrid(x=True, y=True, alpha=0.15)
        self.tabs.addTab(self.scatter_pw, "⚬ Scatter")

        # 3 — Training Loss
        self.loss_pw = pg.PlotWidget(title="Logistic Regression — Training Loss")
        self.loss_pw.setLabel("bottom", "Epoch")
        self.loss_pw.setLabel("left", "BCE Loss")
        self.loss_pw.showGrid(x=True, y=True, alpha=0.15)
        self.tabs.addTab(self.loss_pw, "📉 Loss Curve")

        # 4 — Confusion Matrix
        self.cm_layout = pg.GraphicsLayoutWidget()
        self.cm_plots = []
        for idx, title in enumerate(["Logistic Regression", "Random Forest"]):
            p = self.cm_layout.addPlot(row=0, col=idx, title=title)
            p.showGrid(False, False)
            p.setMouseEnabled(x=False, y=False)
            self.cm_plots.append(p)
        self.tabs.addTab(self.cm_layout, "▦ Confusion")

        # 5 — ROC
        self.roc_pw = pg.PlotWidget(title="ROC Curves")
        self.roc_pw.setLabel("bottom", "False Positive Rate")
        self.roc_pw.setLabel("left", "True Positive Rate")
        self.roc_pw.showGrid(x=True, y=True, alpha=0.15)
        self.roc_pw.addLegend(offset=(60, 10))
        self.tabs.addTab(self.roc_pw, "📈 ROC")

        # 6 — Feature Importance
        self.imp_pw = pg.PlotWidget(title="Feature Importance (Permutation)")
        self.imp_pw.setLabel("bottom", "Feature")
        self.imp_pw.setLabel("left", "Importance")
        self.imp_pw.showGrid(x=False, y=True, alpha=0.15)
        self.tabs.addTab(self.imp_pw, "⚖ Importance")

        # 7 — Live Simulation  (matplotlib, scrolling)
        self.sim_fig = Figure(figsize=(8, 5), dpi=100)
        self.sim_fig.patch.set_facecolor(C_BG)
        self.sim_ax_top = self.sim_fig.add_subplot(211)
        self.sim_ax_bot = self.sim_fig.add_subplot(212)
        self.sim_fig.subplots_adjust(
            hspace=0.45, left=0.10, right=0.97, top=0.93, bottom=0.09)
        self._style_sim_axes()
        self.sim_canvas = FigureCanvasQTAgg(self.sim_fig)
        self.tabs.addTab(self.sim_canvas, "\U0001f4e1 Live Sim")

        return self.tabs

    # ==================================================================
    #  Actions
    # ==================================================================
    def _on_train(self):
        self.btn_train.setEnabled(False)
        self.btn_predict.setEnabled(False)
        self.btn_export.setEnabled(False)
        if self.sim_running:
            self._stop_simulation()
        self._reset_simulation()
        self.btn_sim.setEnabled(False)
        self.progress.setValue(0)
        self.status_label.setText("Generating data …")

        # generate -------------------------------------------------------
        self.features, self.labels = generate_mock_data(1000)
        train_X, test_X, train_y, test_y = train_test_split(
            self.features, self.labels)
        norm_tr, norm_te, means, stds = normalize_features(train_X, test_X)
        self.norm_means, self.norm_stds = means, stds
        self.test_X_raw = test_X
        self.test_y_raw = test_y

        # charts that need only data (before training) -------------------
        self._update_distribution()
        self._update_scatter()

        # kick off training thread ---------------------------------------
        self.worker = TrainingWorker(
            train_X, train_y, test_X, test_y, norm_tr, norm_te, parent=self)
        self.worker.progress_updated.connect(self._on_progress)
        self.worker.training_complete.connect(self._on_complete)
        self.worker.error_occurred.connect(self._on_error)
        self.worker.start()

    # ── slots from worker ─────────────────────────────────────────────
    def _on_progress(self, pct, msg):
        self.progress.setValue(pct)
        self.progress.setFormat(f"%p %  —  {msg}")
        self.status_label.setText(msg)

    def _on_complete(self, res):
        self.lr_model = res["lr_model"]
        self.rf_model = res["rf_model"]
        self._last_results = res

        self._fill_table(res)
        self._update_loss(res["lr_loss_history"])
        self._update_confusion(res)
        self._update_roc(res)
        self._update_importance(res["lr_importances"], res["rf_importances"])

        self.btn_train.setEnabled(True)
        self.btn_predict.setEnabled(True)
        self.btn_sim.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.status_label.setText(
            f"✓  Models trained  |  LR acc {res['lr_metrics']['accuracy']:.1%}"
            f"   RF acc {res['rf_metrics']['accuracy']:.1%}")
        self.progress.setFormat("%p %  —  Done!")
        self.tabs.setCurrentIndex(3)        # jump to confusion tab

    def _on_error(self, msg):
        self.btn_train.setEnabled(True)
        self.progress.setFormat("Error")
        QMessageBox.critical(self, "Training Error", msg)

    # ── prediction ────────────────────────────────────────────────────
    def _on_predict(self):
        try:
            vals = []
            for name in FEATURE_NAMES:
                v = float(self.inputs[name].text())
                vals.append(v)
        except ValueError:
            QMessageBox.warning(
                self, "Invalid Input",
                "Please enter valid numeric values for all fields.")
            return

        # normalise for LR
        norm = [(vals[j] - self.norm_means[j]) / self.norm_stds[j]
                for j in range(len(vals))]

        lr_lbl, lr_prob = self.lr_model.predict_single(norm)
        rf_lbl, rf_prob = self.rf_model.predict_single(vals)

        self._show_result(self.lbl_lr_result, "Logistic Regression",
                          lr_lbl, lr_prob)
        self._show_result(self.lbl_rf_result, "Random Forest",
                          rf_lbl, rf_prob)

    @staticmethod
    def _show_result(label, model_name, lbl, prob):
        if lbl == 1:
            label.setStyleSheet(f"color:{C_RED}; font-size:14px; font-weight:bold;")
            label.setText(
                f"⚠  {model_name}:  CONGESTED  ({prob*100:.1f}% confidence)")
        else:
            label.setStyleSheet(f"color:{C_GREEN}; font-size:14px; font-weight:bold;")
            label.setText(
                f"✓  {model_name}:  Normal  ({(1-prob)*100:.1f}% confidence)")

    # ── export to JSON ────────────────────────────────────────────────
    def _on_export(self):
        """Save predictions and metrics to a JSON file."""
        if self._last_results is None:
            QMessageBox.warning(
                self, "Nothing to Export",
                "Please train the models before exporting results.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Export Predictions & Metrics",
            "congestion_results.json",
            "JSON Files (*.json);;All Files (*)")
        if not path:
            return

        res = self._last_results
        lr_m, rf_m = res["lr_metrics"], res["rf_metrics"]

        payload = {
            "feature_names": list(FEATURE_NAMES),
            "test_samples": len(res["test_y"]),
            "logistic_regression": {
                "metrics": {
                    "accuracy": lr_m["accuracy"],
                    "precision": lr_m["precision"],
                    "recall": lr_m["recall"],
                    "f1": lr_m["f1"],
                    "auc": res["lr_auc"],
                },
                "confusion_matrix": {
                    "true_negatives": lr_m["tn"],
                    "false_positives": lr_m["fp"],
                    "false_negatives": lr_m["fn"],
                    "true_positives": lr_m["tp"],
                },
                "predictions": res["lr_test_preds"],
                "probabilities": [round(p, 6) for p in res["lr_test_probs"]],
            },
            "random_forest": {
                "metrics": {
                    "accuracy": rf_m["accuracy"],
                    "precision": rf_m["precision"],
                    "recall": rf_m["recall"],
                    "f1": rf_m["f1"],
                    "auc": res["rf_auc"],
                },
                "confusion_matrix": {
                    "true_negatives": rf_m["tn"],
                    "false_positives": rf_m["fp"],
                    "false_negatives": rf_m["fn"],
                    "true_positives": rf_m["tp"],
                },
                "predictions": res["rf_test_preds"],
                "probabilities": [round(p, 6) for p in res["rf_test_probs"]],
            },
            "ground_truth": res["test_y"],
            "test_features": res["test_X"],
        }

        try:
            with open(path, "w") as f:
                json.dump(payload, f, indent=2)
            self.status_label.setText(f"Exported to {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))

    # ==================================================================
    #  Table
    # ==================================================================
    def _fill_table(self, res):
        lr_m, rf_m = res["lr_metrics"], res["rf_metrics"]
        rows = [
            ("Accuracy",     lr_m["accuracy"],  rf_m["accuracy"]),
            ("Precision",    lr_m["precision"],  rf_m["precision"]),
            ("Recall",       lr_m["recall"],     rf_m["recall"]),
            ("F1 Score",     lr_m["f1"],         rf_m["f1"]),
            ("AUC",          res["lr_auc"],      res["rf_auc"]),
            ("Test Samples", len(res["test_y"]), len(res["test_y"])),
        ]
        for r, (name, lr_v, rf_v) in enumerate(rows):
            self.table.item(r, 0).setText(name)
            fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
            lr_it = QTableWidgetItem(fmt(lr_v))
            rf_it = QTableWidgetItem(fmt(rf_v))
            lr_it.setTextAlignment(Qt.AlignCenter)
            rf_it.setTextAlignment(Qt.AlignCenter)

            # colour the winning cell green
            if isinstance(lr_v, float) and isinstance(rf_v, float):
                if lr_v > rf_v + 0.001:
                    lr_it.setForeground(QColor(C_GREEN))
                elif rf_v > lr_v + 0.001:
                    rf_it.setForeground(QColor(C_GREEN))
            self.table.setItem(r, 1, lr_it)
            self.table.setItem(r, 2, rf_it)

    # ==================================================================
    #  Chart update helpers  (numpy used only here, for pyqtgraph)
    # ==================================================================

    # 1 — Distribution histograms ──────────────────────────────────────
    def _update_distribution(self):
        feat = np.array(self.features)
        lab = np.array(self.labels)
        for idx, p in enumerate(self.dist_plots):
            p.clear()
            col = feat[:, idx]
            bins = np.linspace(col.min(), col.max(), 32)
            for cls, color, label in [
                (0, (137, 180, 250, 100), "Normal"),
                (1, (243, 139, 168, 100), "Congested"),
            ]:
                vals, edges = np.histogram(col[lab == cls], bins=bins)
                curve = pg.PlotCurveItem(
                    edges, np.append(vals, 0),
                    stepMode="right", fillLevel=0,
                    brush=pg.mkBrush(*color),
                    pen=pg.mkPen(color[:3], width=1),
                )
                p.addItem(curve)

    # 2 — Scatter ──────────────────────────────────────────────────────
    def _update_scatter(self):
        self.scatter_pw.clear()
        feat = np.array(self.features)
        lab = np.array(self.labels)
        for cls, color, name in [
            (0, C_BLUE, "Normal"),
            (1, C_RED, "Congested"),
        ]:
            mask = lab == cls
            self.scatter_pw.plot(
                feat[mask, 2], feat[mask, 1],
                pen=None,
                symbol="o", symbolSize=5,
                symbolBrush=pg.mkBrush(color),
                symbolPen=pg.mkPen(None),
                name=name,
            )

    # 3 — Loss curve ───────────────────────────────────────────────────
    def _update_loss(self, history):
        self.loss_pw.clear()
        x = np.arange(1, len(history) + 1)
        y = np.array(history)
        self.loss_pw.plot(x, y, pen=pg.mkPen(C_BLUE, width=2))

    # 4 — Confusion matrices ───────────────────────────────────────────
    def _update_confusion(self, res):
        """Per-model confusion matrices with counts, percentages, and cell labels."""
        lr_met, rf_met = res["lr_metrics"], res["rf_metrics"]
        cell_tags = [["TN", "FP"], ["FN", "TP"]]
        model_names = ["Logistic Regression", "Random Forest"]
        model_accs = [lr_met["accuracy"], rf_met["accuracy"]]
        for idx, (plot, met) in enumerate(zip(self.cm_plots, [lr_met, rf_met])):
            plot.clear()
            plot.setMouseEnabled(x=False, y=False)
            plot.hideAxis("left")
            plot.hideAxis("bottom")
            plot.setTitle(
                f"{model_names[idx]}  |  {model_accs[idx]:.1%} Accuracy",
                color=C_TEXT, size="12pt")

            cm = np.array([
                [met["tn"], met["fp"]],
                [met["fn"], met["tp"]],
            ], dtype=float)

            mx = max(cm.max(), 1)
            total = cm.sum()

            for r in range(2):
                for c in range(2):
                    val = cm[r, c]
                    t = val / mx          # 0→1 intensity
                    # diagonal = green tint,  off-diag = red tint
                    if r == c:
                        bg = (int(49 + t * 117), int(50 + t * 177), int(68 + t * 93))
                    else:
                        bg = (int(49 + t * 194), int(50 + t * 89), int(68 + t * 100))

                    bar = pg.BarGraphItem(
                        x=[c], height=[0.92], width=0.92,
                        y0=1 - r,
                        brush=pg.mkBrush(*bg),
                        pen=pg.mkPen(C_OVERLAY, width=1),
                    )
                    plot.addItem(bar)

                    # Cell type label (TN / FP / FN / TP)
                    tag = pg.TextItem(
                        html=(f'<div style="text-align:center;">'
                              f'<span style="font-size:10px;color:{C_SUBTEXT};">'
                              f'{cell_tags[r][c]}</span></div>'),
                        anchor=(0.5, 0.5),
                    )
                    tag.setPos(c + 0.46, 1 - r + 0.72)
                    plot.addItem(tag)

                    # Count value (large, white)
                    count_txt = pg.TextItem(
                        html=(f'<div style="text-align:center;">'
                              f'<span style="font-size:24px;font-weight:bold;'
                              f'color:white;">{int(val)}</span></div>'),
                        anchor=(0.5, 0.5),
                    )
                    count_txt.setPos(c + 0.46, 1 - r + 0.46)
                    plot.addItem(count_txt)

                    # Percentage of total (smaller, muted)
                    pct = val / total * 100 if total > 0 else 0
                    pct_txt = pg.TextItem(
                        html=(f'<div style="text-align:center;">'
                              f'<span style="font-size:11px;color:{C_SUBTEXT};">'
                              f'({pct:.1f}%)</span></div>'),
                        anchor=(0.5, 0.5),
                    )
                    pct_txt.setPos(c + 0.46, 1 - r + 0.22)
                    plot.addItem(pct_txt)

            # axis labels
            for c, lbl in enumerate(["Pred Normal", "Pred Congested"]):
                t = pg.TextItem(lbl, color=C_SUBTEXT, anchor=(0.5, 0))
                t.setPos(c + 0.46, -0.15)
                plot.addItem(t)
            for r, lbl in enumerate(["Actual Normal", "Actual Congested"]):
                t = pg.TextItem(lbl, color=C_SUBTEXT, anchor=(1, 0.5))
                t.setPos(-0.2, 1 - r + 0.46)
                plot.addItem(t)

            plot.setXRange(-0.8, 2.4)
            plot.setYRange(-0.4, 2.5)

    # 5 — ROC curves ───────────────────────────────────────────────────
    def _update_roc(self, res):
        self.roc_pw.clear()
        # diagonal
        self.roc_pw.plot(
            [0, 1], [0, 1],
            pen=pg.mkPen(C_OVERLAY, width=1, style=Qt.DashLine))
        # LR
        self.roc_pw.plot(
            np.array(res["lr_fpr"]), np.array(res["lr_tpr"]),
            pen=pg.mkPen(C_BLUE, width=2),
            name=f"LR  (AUC {res['lr_auc']:.3f})")
        # RF
        self.roc_pw.plot(
            np.array(res["rf_fpr"]), np.array(res["rf_tpr"]),
            pen=pg.mkPen(C_TEAL, width=2),
            name=f"RF  (AUC {res['rf_auc']:.3f})")
        self.roc_pw.setXRange(0, 1)
        self.roc_pw.setYRange(0, 1.05)

    # 6 — Feature importance ───────────────────────────────────────────
    def _update_importance(self, lr_imp, rf_imp):
        self.imp_pw.clear()
        x = np.arange(len(FEATURE_NAMES))
        w = 0.35
        bar_lr = pg.BarGraphItem(
            x=x - w / 2, height=np.array(lr_imp), width=w,
            brush=pg.mkBrush(C_BLUE), pen=pg.mkPen(None),
            name="LR",
        )
        bar_rf = pg.BarGraphItem(
            x=x + w / 2, height=np.array(rf_imp), width=w,
            brush=pg.mkBrush(C_TEAL), pen=pg.mkPen(None),
            name="RF",
        )
        self.imp_pw.addItem(bar_lr)
        self.imp_pw.addItem(bar_rf)
        # add legend manually
        legend = self.imp_pw.addLegend(offset=(60, 10))
        legend.addItem(bar_lr, "Logistic Reg.")
        legend.addItem(bar_rf, "Random Forest")

        short_names = [n.split("(")[0].strip() for n in FEATURE_NAMES]
        ax = self.imp_pw.getAxis("bottom")
        ax.setTicks([list(zip(x, short_names))])

    # ==================================================================
    #  Live Simulation
    # ==================================================================

    # ── matplotlib dark styling helper ────────────────────────────────
    def _style_sim_axes(self):
        """Apply Catppuccin dark theme to both matplotlib axes."""
        for ax in (self.sim_ax_top, self.sim_ax_bot):
            ax.set_facecolor(C_SURFACE)
            ax.tick_params(colors=C_TEXT, labelsize=9)
            for spine in ax.spines.values():
                spine.set_color(C_OVERLAY)
            ax.grid(True, alpha=0.12, color=C_OVERLAY)

        self.sim_ax_top.set_title(
            "Network Delay", fontsize=11, fontweight="bold",
            color=C_TEXT, pad=8)
        self.sim_ax_top.set_ylabel("Delay (ms)", fontsize=10, color=C_TEXT)
        self.sim_ax_top.set_xlabel("Reading #", fontsize=9, color=C_SUBTEXT)

        self.sim_ax_bot.set_title(
            "Congestion Confidence (RF)", fontsize=11, fontweight="bold",
            color=C_TEXT, pad=8)
        self.sim_ax_bot.set_ylabel("Confidence", fontsize=10, color=C_TEXT)
        self.sim_ax_bot.set_xlabel("Reading #", fontsize=9, color=C_SUBTEXT)

    # ── start / stop toggle ───────────────────────────────────────────
    def _on_sim_toggle(self):
        if self.sim_running:
            self._stop_simulation()
        else:
            self._start_simulation()

    def _start_simulation(self):
        self.sim_running = True
        self.sim_timer.start()
        self.btn_sim.setText("  \u23f9  Stop Simulation  ")
        self.btn_sim.setStyleSheet(
            f"background-color:{C_RED}; color:white; font-size:14px; "
            f"padding:12px 28px; border:none; border-radius:6px; font-weight:bold;")
        self.lbl_sim_status.setText("Status:  \u25cf Monitoring")
        self.lbl_sim_status.setStyleSheet(
            f"font-size:12px; color:{C_GREEN}; font-weight:bold;")
        self.tabs.setCurrentIndex(6)         # jump to Live Sim tab

    def _stop_simulation(self):
        self.sim_running = False
        self.sim_timer.stop()
        self.btn_sim.setText("  \u25b6  Start Simulation  ")
        self.btn_sim.setStyleSheet(
            f"background-color:{C_GREEN}; color:{C_BG}; font-size:14px; "
            f"padding:12px 28px; border:none; border-radius:6px; font-weight:bold;")
        self.lbl_sim_status.setText("Status:  \u23f8 Paused")
        self.lbl_sim_status.setStyleSheet(
            f"font-size:12px; color:{C_YELLOW}; font-weight:bold;")

    def _reset_simulation(self):
        """Clear all simulation state (called on re-train)."""
        self.sim_counter = 0
        self.sim_total_normal = 0
        self.sim_total_congested = 0
        for dq in (self.sim_time, self.sim_delay,
                    self.sim_pktloss, self.sim_conf, self.sim_labels):
            dq.clear()
        # clear chart
        self.sim_ax_top.clear()
        self.sim_ax_bot.clear()
        self._style_sim_axes()
        self.sim_canvas.draw_idle()
        # reset labels
        self.lbl_sim_status.setText("Status:  Idle")
        self.lbl_sim_status.setStyleSheet(f"font-size:12px; color:{C_SUBTEXT};")
        self.lbl_sim_reading.setText("Last reading: \u2014")
        self.lbl_sim_rf.setText("")
        self.lbl_sim_lr.setText("")
        self.lbl_sim_stats.setText("Normal: 0  |  Congested: 0")

    # ── timer tick (once per second) ──────────────────────────────────
    def _on_sim_tick(self):
        reading = generate_single_reading()

        # classify with both models
        norm = [(reading[j] - self.norm_means[j]) / self.norm_stds[j]
                for j in range(4)]
        rf_lbl, rf_prob = self.rf_model.predict_single(reading)
        lr_lbl, lr_prob = self.lr_model.predict_single(norm)

        # update counters
        self.sim_counter += 1
        if rf_lbl == 1:
            self.sim_total_congested += 1
        else:
            self.sim_total_normal += 1

        # append to rolling buffers
        self.sim_time.append(self.sim_counter)
        self.sim_delay.append(reading[2])
        self.sim_pktloss.append(reading[1])
        self.sim_conf.append(rf_prob)
        self.sim_labels.append(rf_lbl)

        # ── update left-panel labels ──────────────────────────────────
        self.lbl_sim_reading.setText(
            f"#{self.sim_counter}:  {reading[0]:.1f} Mbps,  "
            f"{reading[1]:.1f}% loss,  {reading[2]:.0f} ms,  "
            f"{reading[3]:.1f} ms jitter")

        self._show_result(self.lbl_sim_rf, "RF", rf_lbl, rf_prob)
        self._show_result(self.lbl_sim_lr, "LR", lr_lbl, lr_prob)

        total = self.sim_total_normal + self.sim_total_congested
        rate = self.sim_total_congested / total * 100 if total else 0
        self.lbl_sim_stats.setText(
            f"Normal: {self.sim_total_normal}  |  "
            f"Congested: {self.sim_total_congested}  |  "
            f"Rate: {rate:.1f}%")

        self.lbl_sim_status.setText(
            f"Status:  \u25cf Reading #{self.sim_counter}")

        # ── redraw scrolling chart ────────────────────────────────────
        self._update_sim_chart()

    # ── matplotlib chart redraw ───────────────────────────────────────
    def _update_sim_chart(self):
        t = list(self.sim_time)
        delay_v = list(self.sim_delay)
        conf_v = list(self.sim_conf)
        labels = list(self.sim_labels)

        if not t:
            return

        self.sim_ax_top.clear()
        self.sim_ax_bot.clear()

        # ── TOP : delay scatter ───────────────────────────────────────
        # connecting line
        self.sim_ax_top.plot(
            t, delay_v, color=C_OVERLAY, linewidth=0.8, alpha=0.5, zorder=1)

        # always show both legend entries even when a class has 0 points
        self.sim_ax_top.scatter([], [], c=C_GREEN, s=28, label="Normal")
        self.sim_ax_top.scatter([], [], c=C_RED, s=28, label="Congested")

        # actual coloured points
        for cls, clr in ((0, C_GREEN), (1, C_RED)):
            tx = [t[i] for i in range(len(t)) if labels[i] == cls]
            dy = [delay_v[i] for i in range(len(t)) if labels[i] == cls]
            if tx:
                self.sim_ax_top.scatter(
                    tx, dy, c=clr, s=28, zorder=5, edgecolors="none")

        self.sim_ax_top.legend(
            loc="upper left", fontsize=8, framealpha=0.6,
            facecolor=C_SURFACE, edgecolor=C_OVERLAY, labelcolor=C_TEXT)

        # ── BOTTOM : confidence bars ──────────────────────────────────
        bar_colors = [C_RED if l == 1 else C_GREEN for l in labels]
        self.sim_ax_bot.bar(t, conf_v, color=bar_colors, width=0.8, alpha=0.85)
        self.sim_ax_bot.axhline(
            0.5, color=C_YELLOW, linewidth=1.5, linestyle="--", alpha=0.8)
        self.sim_ax_bot.set_ylim(0, 1.05)

        # scrolling x-range
        if len(t) >= 2:
            self.sim_ax_top.set_xlim(t[0] - 0.5, t[-1] + 0.5)
            self.sim_ax_bot.set_xlim(t[0] - 0.5, t[-1] + 0.5)

        self._style_sim_axes()
        self.sim_canvas.draw_idle()
