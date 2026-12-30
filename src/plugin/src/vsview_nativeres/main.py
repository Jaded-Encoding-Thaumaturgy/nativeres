from __future__ import annotations

import csv
import json
from itertools import zip_longest
from logging import getLogger
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast, override

import numpy as np
import vapoursynth as vs
from jetpytools import mod2
from PySide6.QtCore import QSignalBlocker, QTimer, Signal, Slot
from PySide6.QtGui import QPalette, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from vskernels import Point
from vstools import get_h, get_w
from vsview.api import (
    Accordion,
    IconName,
    IconReloadMixin,
    NoCurrentVideoOutputError,
    NotificationSeverity,
    PluginAPI,
    PluginSettings,
    SegmentedControl,
    VideoOutputProxy,
    WidgetPluginBase,
    assert_main_thread,
    format_whats_this,
    from_thread,
    shortcut,
    stop_and_delete_timer,
)

from nativeres.constants import HIGH_RATE, LOW_RATE
from nativeres.funcs import (
    GetNativeResult,
    GetScalerResult,
    MetricMode,
    NpFloatArray1D,
    get_dct_distribution,
    getnative,
    getscaler,
)

from .components import GetNativeImportList, ProgressBar, RangeSpinStack, TabContainer
from .settings import GetNativeLocalSettings, GlobalSettings, LocalSettings
from .utils import PLUGIN_DOCS_URL, get_edge_detect_classes, warmup_plots

if TYPE_CHECKING:
    # Lazy import to avoid long startup times because of QChart
    # Import is done in warmup_plots
    from .plotting import CustomFrequencyPlotWidget, CustomRescalePlotWidget

logger = getLogger(__name__)

PLUGIN_IDENTIFIER: Final[str] = "jet_vsview_nativeres"
PLUGIN_DISPLAY_NAME: Final[str] = "Native Resolution"


class GetNativeTab(TabContainer, IconReloadMixin):
    IMPORT_PLOT_ROLE = Qt.ItemDataRole.UserRole
    IMPORT_FRAME_ROLE = Qt.ItemDataRole.UserRole + 1

    computedPlotAdded = Signal(QGraphicsView)

    def __init__(
        self,
        parent: QWidget,
        api: PluginAPI,
        settings: PluginSettings[GlobalSettings, LocalSettings],
    ) -> None:
        super().__init__(parent)

        self.api = api
        self.settings = settings

        self.controls_section = Accordion("Controls", self)
        controls = self.controls_section.add_hlayout()

        self.dimension = SegmentedControl(["Width", "Height"], self.controls_section)
        for btn in self.dimension.buttons:
            btn.setFixedHeight(24 + 2)
        self.dimension.current_layout.setContentsMargins(0, 0, 0, 0)
        self.dimension.current_layout.setSpacing(0)
        self.dimension.setToolTip("Choose whether to scan candidate source widths or heights")
        self.dimension.setWhatsThis(
            format_whats_this(
                "Selects which axis is swept across candidate native resolutions while keeping the "
                "other axis locked to the source clip dimensions.",
                title="Scan Dimension",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.dimension.segmentChanged.connect(self.on_dimension_segment_changed)
        self._last_dimension: int | None = None
        dimension_layout = self.make_vgroup("Dimension", self.dimension, parent=self.controls_section)

        self.base_parity = SegmentedControl(["Odd", "Even"], self.controls_section)
        for btn in self.base_parity.buttons:
            btn.setFixedHeight(24 + 2)
        self.base_parity.current_layout.setContentsMargins(0, 0, 0, 0)
        self.base_parity.current_layout.setSpacing(0)
        self.base_parity.setToolTip("Base container parity for fractional descales (0.5 px offset)")
        self.base_parity.setWhatsThis(
            format_whats_this(
                "Switches the integer base dimension parity used during fractional descales "
                "(<b>Step &lt; 1</b>), introducing a 0.5-pixel subpixel shift to the source offset.",
                title="Base Parity",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.base_parity.segmentChanged.connect(self.on_base_parity_segment_changed)
        self._last_base_parity: int | None = None
        base_parity_layout = self.make_vgroup("Base Parity", self.base_parity, parent=self.controls_section)

        self.reset_values_btn = QPushButton("Reset Controls", self.controls_section)
        self.reset_values_btn.setFixedHeight(24 + 2)
        self.reset_values_btn.setToolTip("Restore default range, step, kernel, and metric for the current clip")
        self.reset_values_btn.setWhatsThis(
            format_whats_this(
                "Resets all <b>Get Native</b> controls back to clip-proportional defaults and clears "
                "per-script saved control overrides.",
                title="Reset Controls",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.reset_values_btn.clicked.connect(self.on_reset_controls_clicked)

        dimension_base_parity = QVBoxLayout()
        dimension_base_parity.addLayout(dimension_layout)
        dimension_base_parity.addLayout(base_parity_layout)
        dimension_base_parity.addStretch()
        dimension_base_parity.addWidget(self.reset_values_btn)

        controls.addLayout(dimension_base_parity, 1)

        self.range_min_stack = RangeSpinStack(self.controls_section)
        self.range_max_stack = RangeSpinStack(self.controls_section)
        self.range_min_spin_h = QSpinBox(self.controls_section, suffix=" px", minimum=0, maximum=99999, singleStep=1)
        self.range_max_spin_h = QSpinBox(self.controls_section, suffix=" px", minimum=0, maximum=99999, singleStep=1)
        self.range_min_spin_w = QSpinBox(self.controls_section, suffix=" px", minimum=0, maximum=99999, singleStep=1)
        self.range_max_spin_w = QSpinBox(self.controls_section, suffix=" px", minimum=0, maximum=99999, singleStep=1)
        range_min_whats_this = format_whats_this(
            "Lowest candidate native dimension (in pixels) included in the descale sweep. "
            "Width and height ranges stay synchronized via the clip aspect ratio.",
            title="Minimum Range",
            doc_path=PLUGIN_DOCS_URL,
        )
        range_max_whats_this = format_whats_this(
            "Highest candidate native dimension (in pixels) included in the descale sweep. "
            "Width and height ranges stay synchronized via the clip aspect ratio.",
            title="Maximum Range",
            doc_path=PLUGIN_DOCS_URL,
        )
        self.range_min_spin_h.setToolTip("Lowest candidate height to test")
        self.range_max_spin_h.setToolTip("Highest candidate height to test")
        self.range_min_spin_w.setToolTip("Lowest candidate width to test")
        self.range_max_spin_w.setToolTip("Highest candidate width to test")
        self.range_min_spin_h.setWhatsThis(range_min_whats_this)
        self.range_max_spin_h.setWhatsThis(range_max_whats_this)
        self.range_min_spin_w.setWhatsThis(range_min_whats_this)
        self.range_max_spin_w.setWhatsThis(range_max_whats_this)
        self.range_min_spin_h.valueChanged.connect(self.on_range_min_h_changed)
        self.range_max_spin_h.valueChanged.connect(self.on_range_max_h_changed)
        self.range_min_spin_w.valueChanged.connect(self.on_range_min_w_changed)
        self.range_max_spin_w.valueChanged.connect(self.on_range_max_w_changed)

        self.range_min_stack.addWidget(self.range_min_spin_h)
        self.range_min_stack.addWidget(self.range_min_spin_w)
        self.range_min_stack.setCurrentWidget(self.range_min_spin_h)

        self.range_max_stack.addWidget(self.range_max_spin_h)
        self.range_max_stack.addWidget(self.range_max_spin_w)
        self.range_max_stack.setCurrentWidget(self.range_max_spin_h)

        range_layout = self.make_vgroup(
            "Range",
            self.range_min_stack,
            self.range_max_stack,
            parent=self.controls_section,
            stretch=False,
        )

        self.step_spin = QDoubleSpinBox(
            self.controls_section,
            decimals=3,
            minimum=0.001,
            maximum=1,
            stepType=QDoubleSpinBox.StepType.AdaptiveDecimalStepType,
            value=1.0,
        )
        self.step_spin.setToolTip("Increment between tested dimensions (supports fractional steps)")
        self.step_spin.setWhatsThis(
            format_whats_this(
                "Distance in pixels between consecutive tested resolutions. Use <code>1.000</code> for "
                "integer scans or smaller fractional values (for example <code>0.100</code>) to refine "
                "fractional native resolutions.",
                title="Step Size",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.step_spin.valueChanged.connect(self.on_step_changed)
        step_layout = self.make_vgroup("Step", self.step_spin, parent=self.controls_section, stretch=False)

        self.sample_grid_model_cb = QComboBox(self.controls_section)
        self.sample_grid_model_cb.addItems(["Edges", "Centers"])
        self.sample_grid_model_cb.setToolTip("Sampling grid alignment model")
        self.sample_grid_model_cb.setWhatsThis(
            format_whats_this(
                "Selects the pixel sampling grid convention used when computing descale ratios and shifts: "
                "<b>Edges</b> (standard MPEG/video convention) or <b>Centers</b> (match-centers scaling).",
                title="Sample Grid Model",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.sample_grid_model_cb.currentIndexChanged.connect(self.on_sample_grid_model_changed)
        sgm_layout = self.make_vgroup("Sample Grid Model", self.sample_grid_model_cb, parent=self.controls_section)

        self.metrics_cb = QComboBox(self.controls_section)
        self.metrics_cb.addItems(MetricMode.__value__.__args__)
        self.metrics_cb.setToolTip("Error metric comparing descaled and re-upscaled frame against source")
        self.metrics_cb.setWhatsThis(
            format_whats_this(
                "Error metric used to compare each descaled and re-upscaled candidate against the source frame. "
                "<b>MAE</b> is generally the most stable, while <b>MSE</b> and <b>RMSE</b> emphasize larger "
                "outliers with steeper slopes.",
                title="Error Metric",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.metrics_cb.currentTextChanged.connect(self.on_metric_changed)
        metrics_layout = self.make_vgroup("Metric", self.metrics_cb, parent=self.controls_section, stretch=False)

        range_step_grid = QGridLayout()
        range_step_grid.setContentsMargins(0, 0, 0, 0)
        range_step_grid.setSpacing(8)
        range_step_grid.addLayout(range_layout, 0, 0)
        range_step_grid.addLayout(sgm_layout, 0, 1)
        range_step_grid.addLayout(step_layout, 1, 0)
        range_step_grid.addLayout(metrics_layout, 1, 1)
        range_step_grid.setColumnStretch(0, 1)
        range_step_grid.setColumnStretch(1, 1)

        self.range_step_layout = QVBoxLayout()
        self.range_step_layout.addLayout(range_step_grid)
        self.range_step_layout.addStretch()

        controls.addLayout(self.range_step_layout, 1)

        self.kernels_cb = QComboBox(self.controls_section)
        self.kernels_cb.setToolTip("Descale kernel used for each candidate resolution")
        self.kernels_cb.setWhatsThis(
            format_whats_this(
                "Selects the <code>vskernels</code> inverse scaling kernel tested across the scan range. "
                "Customize the available list in <b>Settings → Plugins → Native Resolution → Kernels</b>.",
                title="Descale Kernel",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.kernels_cb.currentIndexChanged.connect(self.on_kernel_changed)
        kernels_layout = self.make_vgroup("Kernel", self.kernels_cb, parent=self.controls_section, stretch=False)

        self.mask_cb = QComboBox(self.controls_section)
        self.mask_cb.setToolTip("Optional edge-detection mask to reduce noise influence")
        self.mask_cb.setWhatsThis(
            format_whats_this(
                "Optional <code>vsmasktools</code> edge-detection mask restricting error measurement toward "
                "detail/edge regions to suppress flat-area noise or grain.",
                title="Edge Mask",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.mask_cb.currentTextChanged.connect(self.on_mask_changed)
        mask_layout = self.make_vgroup("Mask", self.mask_cb, parent=self.controls_section, stretch=False)

        self.threshold_spin = QDoubleSpinBox(
            self.controls_section,
            decimals=4,
            minimum=0.0,
            maximum=1.0,
            singleStep=0.005,
            value=0.0,
        )
        self.threshold_spin.setToolTip("Zero out per-pixel differences <= threshold")
        self.threshold_spin.setWhatsThis(
            format_whats_this(
                "Optional hard threshold applied to per-pixel absolute differences before metric aggregation. "
                "Pixels with difference <code>&lt;= threshold</code> are zeroed out.",
                title="Error Threshold",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.threshold_spin.valueChanged.connect(self.on_threshold_changed)
        threshold_layout = self.make_vgroup(
            "Threshold", self.threshold_spin, parent=self.controls_section, stretch=False
        )

        mask_threshold_layout = QHBoxLayout()
        mask_threshold_layout.addLayout(mask_layout, 1)
        mask_threshold_layout.addLayout(threshold_layout, 1)

        self.opts_layout = QVBoxLayout()
        self.opts_layout.addLayout(kernels_layout)
        self.opts_layout.addStretch()
        self.opts_layout.addLayout(mask_threshold_layout)

        controls.addLayout(self.opts_layout, 1)

        self.import_btn = QPushButton("Import...", self)
        self.import_btn.setToolTip("Import saved getnative plots from JSON or CSV files")
        self.import_btn.setWhatsThis(
            format_whats_this(
                "Loads previously exported <code>getnative</code> JSON or CSV result files into the "
                "plot viewer and history list.",
                title="Import Results",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.import_btn.clicked.connect(self.on_import_btn_clicked)
        self.imported_results = GetNativeImportList(self)
        self.imported_results.setToolTip(
            "Computed and imported plots (click to view, double-click computed items to seek)"
        )
        self.imported_results.setWhatsThis(
            format_whats_this(
                "History of computed and imported <b>Get Native</b> plots for this session. "
                "Single-click to switch back to a plot; double-click a computed entry to seek VSView "
                "to the frame it was measured on.",
                title="Plot History",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.imported_results.itemClicked.connect(self.on_import_item_clicked)
        self.imported_results.itemDoubleClicked.connect(self.on_import_item_double_clicked)
        self.imported_results.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.MinimumExpanding)
        import_layout = self.make_vgroup(
            "History", self.import_btn, self.imported_results, parent=self.controls_section, stretch=False
        )

        controls.addLayout(import_layout, 1)

        self.calculate_btn = QPushButton("Calculate", self)
        self.calculate_btn.setToolTip("Run getnative on the current frame using the selected settings")
        self.calculate_btn.setWhatsThis(
            format_whats_this(
                "Evaluates descale error across every candidate dimension on the currently displayed frame "
                "and plots the resulting error curve. Computed curves are also saved as CSV in local storage "
                "when available.",
                title="Calculate Native Resolution",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.calculate_btn.clicked.connect(self.on_calculate_clicked)

        self.btn_layout = QHBoxLayout()
        self.btn_layout.addStretch(3)
        self.btn_layout.addWidget(self.calculate_btn, 2)
        self.btn_layout.addStretch(3)

        self.add_section(self.controls_section)
        self.add_section(self.btn_layout)

        self.progress_bar = ProgressBar(self)
        self.progress_bar.setFixedHeight(24)

        self.progress_container = QWidget(self)
        progress_layout = QVBoxLayout(self.progress_container)
        progress_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        progress_layout.addWidget(self.progress_bar)

        self.plot_stack = QStackedWidget(self)
        self.plot_stack.setFrameShape(QFrame.Shape.StyledPanel)
        self.plot_stack.setFrameShadow(QFrame.Shadow.Sunken)

        self.canvas = QStackedWidget(self)
        self.canvas.setFrameShape(QFrame.Shape.StyledPanel)
        self.canvas.setFrameShadow(QFrame.Shadow.Sunken)
        self.canvas.setWhatsThis(
            format_whats_this(
                "Interactive descale error plot. Scroll to zoom, drag to pan, press the Reset Plot Zoom "
                "shortcut to restore the view, or right-click to copy/export as PNG, SVG, JSON, or CSV.",
                title="Get Native Plot",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.canvas.addWidget(self.progress_container)
        self.canvas.addWidget(self.plot_stack)
        self.canvas.setCurrentWidget(self.progress_container)

        self.progress_container.hide()

        self.add_section(self.canvas, 1)

        self.register_icon_callback(self._reload_icons)
        self._reload_icons()
        self._set_default_values()
        self._set_saved_values()

    def _reload_icons(self) -> None:
        icon = (IconName.FILE_IMPORT, self.palette().color(QPalette.ColorGroup.Normal, QPalette.ColorRole.ButtonText))
        self.import_btn.setIcon(self.make_icon(icon))

    def _set_default_values(self) -> None:
        with (
            QSignalBlocker(self.dimension),
            QSignalBlocker(self.base_parity),
            QSignalBlocker(self.range_min_stack),
            QSignalBlocker(self.range_max_stack),
            QSignalBlocker(self.range_min_spin_h),
            QSignalBlocker(self.range_max_spin_h),
            QSignalBlocker(self.range_min_spin_w),
            QSignalBlocker(self.range_max_spin_w),
            QSignalBlocker(self.step_spin),
            QSignalBlocker(self.kernels_cb),
            QSignalBlocker(self.sample_grid_model_cb),
            QSignalBlocker(self.metrics_cb),
            QSignalBlocker(self.mask_cb),
            QSignalBlocker(self.threshold_spin),
        ):
            self.dimension.index = 1
            self.base_parity.index = 1
            self._update_dimension_stack(1)
            self._last_base_parity = 1

            clip = self.api.current_voutput.vs_output.clip
            self.range_min_spin_h.setValue(int(clip.height * LOW_RATE))
            self.range_max_spin_h.setValue(int(clip.height * HIGH_RATE))
            self.range_min_spin_w.setValue(int(clip.width * LOW_RATE))
            self.range_max_spin_w.setValue(int(clip.width * HIGH_RATE))
            self.step_spin.setValue(1.0)
            self.kernels_cb.clear()
            for k in self.settings.global_.kernels:
                self.kernels_cb.addItem(k.pretty_string, k)
            self.kernels_cb.setCurrentText("Bilinear()")
            self.sample_grid_model_cb.setCurrentIndex(0)
            self.metrics_cb.setCurrentText("MAE")
            self.mask_cb.clear()
            for s in get_edge_detect_classes():
                self.mask_cb.addItem(s.__name__, s)
            self.mask_cb.insertItem(0, "", None)
            self.mask_cb.setCurrentText("")
            self.threshold_spin.setValue(0.0)

        self.update_limits()

    def _set_saved_values(self) -> None:
        with (
            QSignalBlocker(self.dimension),
            QSignalBlocker(self.base_parity),
            QSignalBlocker(self.range_min_spin_h),
            QSignalBlocker(self.range_max_spin_h),
            QSignalBlocker(self.range_min_spin_w),
            QSignalBlocker(self.range_max_spin_w),
            QSignalBlocker(self.step_spin),
            QSignalBlocker(self.kernels_cb),
            QSignalBlocker(self.sample_grid_model_cb),
            QSignalBlocker(self.metrics_cb),
            QSignalBlocker(self.mask_cb),
            QSignalBlocker(self.threshold_spin),
        ):
            local = self.settings.local_.getnative

            if (d := local.last_dimension) is not None:
                self.dimension.index = d
                self._update_dimension_stack(d)

            if (d := local.last_base_parity) is not None:
                self.base_parity.index = d
                self._last_base_parity = d

            if (range_min := local.last_min_h_range) is not None:
                self.range_min_spin_h.setValue(range_min)
            if (range_max := local.last_max_h_range) is not None:
                self.range_max_spin_h.setValue(range_max)

            if (range_min := local.last_min_w_range) is not None:
                self.range_min_spin_w.setValue(range_min)
            if (range_max := local.last_max_w_range) is not None:
                self.range_max_spin_w.setValue(range_max)

            if (step := local.last_step) is not None:
                self.step_spin.setValue(step)

            if (kernel := local.last_kernel) is not None:
                self.kernels_cb.setCurrentText(kernel.pretty_string)

            if (sample_grid_model := local.last_sample_grid_model) is not None:
                self.sample_grid_model_cb.setCurrentIndex(sample_grid_model)

            if (metric := local.last_metric) is not None:
                self.metrics_cb.setCurrentText(metric)

            if (mask := local.last_mask) is not None:
                self.mask_cb.setCurrentText(mask)

            if (threshold := local.last_threshold) is not None:
                self.threshold_spin.setValue(threshold)

        self.update_limits()

    @Slot()
    def on_reset_controls_clicked(self) -> None:
        self._set_default_values()
        local = self.settings.local_.getnative
        for field in GetNativeLocalSettings.model_fields:
            if field.startswith("last_"):
                setattr(local, field, None)

    def refresh_kernels(self) -> None:
        assert_main_thread("GetNativeTab.refresh_kernels")
        kernel = self.kernels_cb.currentText()
        with QSignalBlocker(self.kernels_cb):
            self.kernels_cb.clear()
            for k in self.settings.global_.kernels:
                self.kernels_cb.addItem(k.pretty_string, k)
            self.kernels_cb.setCurrentText(kernel)

        if self.kernels_cb.currentText() != kernel:
            self.settings.local_.getnative.last_kernel = self.kernels_cb.currentData()

    def refresh_chart_themes(self) -> None:
        assert_main_thread("GetNativeTab.refresh_chart_themes")
        from .plotting import CustomRescalePlotWidget

        theme = self.settings.global_.get_chart_theme()
        for i in range(self.plot_stack.count()):
            if isinstance((plot := self.plot_stack.widget(i)), CustomRescalePlotWidget):
                plot.set_theme(theme)

    def reset_current_plot_zoom(self) -> None:
        assert_main_thread("GetNativeTab.reset_current_plot_zoom")
        if self.canvas.currentWidget() is not self.plot_stack:
            return

        from .plotting import CustomRescalePlotWidget

        if isinstance((plot := self.plot_stack.currentWidget()), CustomRescalePlotWidget):
            plot.reset_zoom()

    def _get_max_dim(self) -> int:
        clip = self.api.current_voutput.vs_output.clip
        return clip.height if self.dimension.index == 1 else clip.width

    def update_limits(self) -> None:
        assert_main_thread("GetNativeTab.update_limits")
        clip = self.api.current_voutput.vs_output.clip
        with (
            QSignalBlocker(self.range_min_spin_h),
            QSignalBlocker(self.range_max_spin_h),
            QSignalBlocker(self.range_min_spin_w),
            QSignalBlocker(self.range_max_spin_w),
        ):
            self.range_min_spin_h.setRange(1, clip.height - 1)
            self.range_max_spin_h.setRange(2, clip.height)
            self.range_min_spin_w.setRange(1, clip.width - 1)
            self.range_max_spin_w.setRange(2, clip.width)

            self.range_max_spin_h.setMinimum(self.range_min_spin_h.value() + 1)
            self.range_min_spin_h.setMaximum(self.range_max_spin_h.value() - 1)

            self.range_max_spin_w.setMinimum(self.range_min_spin_w.value() + 1)
            self.range_min_spin_w.setMaximum(self.range_max_spin_w.value() - 1)

    @Slot(int)
    def on_range_min_h_changed(self, value: int) -> None:
        clip = self.api.current_voutput.vs_output.clip
        w_val = get_w(value, clip, 1)
        self.range_max_spin_h.setMinimum(value + 1)
        with QSignalBlocker(self.range_min_spin_w), QSignalBlocker(self.range_max_spin_w):
            self.range_min_spin_w.setValue(w_val)
            self.range_max_spin_w.setMinimum(w_val + 1)
        self.settings.local_.getnative.last_min_h_range = value
        self.settings.local_.getnative.last_min_w_range = w_val

    @Slot(int)
    def on_range_max_h_changed(self, value: int) -> None:
        clip = self.api.current_voutput.vs_output.clip
        w_val = get_w(value, clip, 1)
        self.range_min_spin_h.setMaximum(value - 1)
        with QSignalBlocker(self.range_min_spin_w), QSignalBlocker(self.range_max_spin_w):
            self.range_max_spin_w.setValue(w_val)
            self.range_min_spin_w.setMaximum(w_val - 1)
        self.settings.local_.getnative.last_max_h_range = value
        self.settings.local_.getnative.last_max_w_range = w_val

    @Slot(int)
    def on_range_min_w_changed(self, value: int) -> None:
        clip = self.api.current_voutput.vs_output.clip
        h_val = get_h(value, clip, 1)
        self.range_max_spin_w.setMinimum(value + 1)
        with QSignalBlocker(self.range_min_spin_h), QSignalBlocker(self.range_max_spin_h):
            self.range_min_spin_h.setValue(h_val)
            self.range_max_spin_h.setMinimum(h_val + 1)
        self.settings.local_.getnative.last_min_w_range = value
        self.settings.local_.getnative.last_min_h_range = h_val

    @Slot(int)
    def on_range_max_w_changed(self, value: int) -> None:
        clip = self.api.current_voutput.vs_output.clip
        h_val = get_h(value, clip, 1)
        self.range_min_spin_w.setMaximum(value - 1)
        with QSignalBlocker(self.range_min_spin_h), QSignalBlocker(self.range_max_spin_h):
            self.range_max_spin_h.setValue(h_val)
            self.range_min_spin_h.setMaximum(h_val - 1)
        self.settings.local_.getnative.last_max_w_range = value
        self.settings.local_.getnative.last_max_h_range = h_val

    @Slot(int)
    def on_dimension_segment_changed(self, index: int) -> None:
        if self._last_dimension == index:
            return
        self._update_dimension_stack(index)
        self.settings.local_.getnative.last_dimension = index

    @Slot(int)
    def on_base_parity_segment_changed(self, index: int) -> None:
        self._last_base_parity = index
        self.settings.local_.getnative.last_base_parity = index

    @Slot(float)
    def on_step_changed(self, value: float) -> None:
        self.settings.local_.getnative.last_step = value

    @Slot(int)
    def on_sample_grid_model_changed(self, index: int) -> None:
        self.settings.local_.getnative.last_sample_grid_model = index

    @Slot(str)
    def on_metric_changed(self, text: str) -> None:
        self.settings.local_.getnative.last_metric = text

    @Slot(int)
    def on_kernel_changed(self, _: int) -> None:
        self.settings.local_.getnative.last_kernel = self.kernels_cb.currentData()

    @Slot(str)
    def on_mask_changed(self, text: str) -> None:
        self.settings.local_.getnative.last_mask = text

    @Slot(float)
    def on_threshold_changed(self, value: float) -> None:
        self.settings.local_.getnative.last_threshold = value

    @Slot()
    def on_calculate_clicked(self) -> None:
        if not self.calculate_btn.isEnabled():
            return

        if (kernel := self.kernels_cb.currentData()) is None:
            self.api.notify(
                "No kernel selected. Configure at least one kernel in plugin settings.",
                NotificationSeverity.WARNING,
                PLUGIN_DISPLAY_NAME,
                key=f"{PLUGIN_IDENTIFIER}.getnative",
            )
            return

        self.calculate_btn.setDisabled(True)

        voutput = self.api.current_voutput
        clip = voutput.vs_output.clip

        start = self.range_min_stack.current.value()
        stop = self.range_max_stack.current.value()
        step_f = self.step_spin.value()

        if step_f.is_integer():
            dims = range(start, stop + 1, int(step_f))
            x_label_fmt = "%.0f"
        else:
            num = int((stop - start) / step_f) + 1
            dims = np.linspace(start, start + step_f * (num - 1), num).tolist()
            x_label_fmt = f"%.{str(step_f)[::-1].find('.') + 1}f"

            if self.base_parity.index == 0:
                dims = [(d, mod2(ceil(d)) + 1) for d in dims]

        if len(dims) > 2000:
            res = QMessageBox.warning(
                self,
                "Large Number of Dimensions",
                f"You are about to calculate {len(dims)} dimensions. "
                "This may take a long time and use significant memory.\n\n"
                "Are you sure you want to proceed?",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )

            if res == QMessageBox.StandardButton.Cancel:
                self.calculate_btn.setEnabled(True)
                return

        match self.dimension.index:
            case 1:
                dimensions = zip_longest([clip.width], dims, fillvalue=clip.width)
                dim_mode = "Height"
            case 0:
                dimensions = zip_longest(dims, [clip.height], fillvalue=clip.height)
                dim_mode = "Width"
            case _:
                self.calculate_btn.setEnabled(True)
                raise ValueError("Invalid dimension")

        frame = self.api.current_frame
        gen = self.api.generation
        sample_grid_model = self.sample_grid_model_cb.currentIndex()
        metric_mode = cast(MetricMode, self.metrics_cb.currentText())
        mask = self.mask_cb.currentData()
        threshold = self.threshold_spin.value()
        title_suffixes = list[str]()
        if mask:
            title_suffixes.append(mask.__name__)
        if threshold > 0:
            title_suffixes.append(f"thr={threshold:g}")
        title_suffix = f" ({', '.join(title_suffixes)})" if title_suffixes else ""
        title = f"{voutput.vs_name} - {kernel.pretty_string} on {dim_mode.lower()} - frame {frame}{title_suffix}"

        self.canvas.setCurrentWidget(self.progress_container)
        self.progress_bar.update_progress(fmt="Gathering data %v / %m", value=0)
        self.progress_container.show()

        def get_results() -> list[GetNativeResult]:
            nonlocal clip

            def update(current: int, total: int) -> None:
                self.progress_bar.update_progress(value=current, range=(0, total))

            with self.api.blocker(), self.api.vs_context():
                if clip.format.color_family == vs.RGB:
                    clip = Point().resample(clip, vs.GRAYS)
                return getnative(
                    clip,
                    frame,
                    dimensions,
                    kernel,
                    sample_grid_model=sample_grid_model,
                    metric_mode=metric_mode,
                    mask=mask,
                    threshold=threshold,
                    progress_cb=update,
                    func=self.on_calculate_clicked,
                )

        def on_done(_: Any) -> None:
            self.progress_container.hide()
            self.progress_bar.reset_progress()
            self.calculate_btn.setEnabled(True)

        def on_success(results: list[GetNativeResult]) -> None:
            plot = self.create_rescale_plot(title, results, dim_mode, x_label_fmt)
            self.plot_stack.addWidget(plot)
            self.plot_stack.setCurrentWidget(plot)
            self.canvas.setCurrentWidget(self.plot_stack)

            result_item = QListWidgetItem(title, self.imported_results, QListWidgetItem.ItemType.UserType)
            result_item.setData(self.IMPORT_PLOT_ROLE, plot)
            result_item.setData(self.IMPORT_FRAME_ROLE, frame)

            self.computedPlotAdded.emit(plot)

        def on_fail(e: BaseException) -> None:
            self.api.notify(
                f"Failed to compute getnative results: {e}",
                NotificationSeverity.ERROR,
                PLUGIN_DISPLAY_NAME,
                key=f"{PLUGIN_IDENTIFIER}.getnative",
                exc_info=e,
            )

        fut = self.api.env_scope.to_thread_named("GetNativeResults", get_results)
        fut = fut.add_loop_callback(on_done, owner=self)
        fut.then(
            on_success,
            on_fail,
            on_loop=True,
            owner=self,
            when=lambda: gen == self.api.generation,
            ignore_cancelled=True,
        )

    def create_rescale_plot(
        self,
        title: str,
        results: list[GetNativeResult],
        dim_mode: str,
        x_label_fmt: str,
    ) -> CustomRescalePlotWidget:
        from .plotting import CustomRescalePlotWidget

        dims, errors = zip(*results)

        dims = np.fromiter((getattr(d, dim_mode.lower()) for d in dims), dtype=np.float64)

        plot = CustomRescalePlotWidget(title, dims, errors, dim_mode.title(), self.plot_stack)
        plot.set_theme(self.settings.global_.get_chart_theme())
        plot.axis_x.setLabelFormat(x_label_fmt)

        return plot

    @Slot()
    def on_import_btn_clicked(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Import Results",
            "",
            "JSON & CSV Files (*.json *.csv)",
        )

        if not files:
            return

        from .plotting import CustomRescalePlotWidget

        for file_path in files:
            try:
                if file_path.endswith(".json"):
                    dim_mode, dims, errors = self.parse_json(file_path)
                elif file_path.endswith(".csv"):
                    dim_mode, dims, errors = self.parse_csv(file_path)
                else:
                    raise NotImplementedError(f"Unsupported file format: {file_path}")
            except Exception as exc:  # ruff: ignore[catch-exception-or-base-exception]
                self.api.notify(
                    f"Failed to import results from {Path(file_path).name}: {exc}",
                    NotificationSeverity.ERROR,
                    PLUGIN_DISPLAY_NAME,
                    key=f"{PLUGIN_IDENTIFIER}.import",
                    exc_info=exc,
                )
                break

            title = f"Imported - {Path(file_path).name}"
            plot = CustomRescalePlotWidget(title, dims, errors, dim_mode.title(), self.plot_stack)
            plot.set_theme(self.settings.global_.get_chart_theme())

            self.plot_stack.addWidget(plot)
            self.plot_stack.setCurrentWidget(plot)
            self.canvas.setCurrentWidget(self.plot_stack)

            result_item = QListWidgetItem(title, self.imported_results, QListWidgetItem.ItemType.UserType)
            result_item.setData(self.IMPORT_PLOT_ROLE, plot)
            result_item.setData(self.IMPORT_FRAME_ROLE, None)

    @Slot(QListWidgetItem)
    def on_import_item_clicked(self, item: QListWidgetItem) -> None:
        if plot := item.data(self.IMPORT_PLOT_ROLE):
            self.plot_stack.setCurrentWidget(plot)
            self.canvas.setCurrentWidget(self.plot_stack)

    @Slot(QListWidgetItem)
    def on_import_item_double_clicked(self, item: QListWidgetItem) -> None:
        self.on_import_item_clicked(item)

        if (frame := item.data(self.IMPORT_FRAME_ROLE)) is not None:
            self.api.playback.seek(frame)

    def parse_json(self, file_path: str) -> tuple[str, list[float], list[float]]:
        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)
        dim_mode = data["dimension_mode"]
        dims = [p["x"] for p in data["data"]]
        errors = [p["y"] for p in data["data"]]
        return dim_mode, dims, errors

    def parse_csv(self, file_path: str) -> tuple[str, list[float], list[float]]:
        with open(file_path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            dim_mode = header[0]
            data = list(reader)
        return dim_mode, [float(row[0]) for row in data], [float(row[1]) for row in data]

    def _update_dimension_stack(self, index: int) -> None:
        self._last_dimension = index

        match index:
            case 1:
                self.range_max_stack.setCurrentWidget(self.range_max_spin_h)
                self.range_min_stack.setCurrentWidget(self.range_min_spin_h)
            case 0:
                self.range_max_stack.setCurrentWidget(self.range_max_spin_w)
                self.range_min_stack.setCurrentWidget(self.range_min_spin_w)
            case _:
                raise ValueError("Invalid dimension")


class GetScalerTab(TabContainer):
    def __init__(
        self,
        parent: QWidget,
        api: PluginAPI,
        settings: PluginSettings[GlobalSettings, LocalSettings],
    ) -> None:
        super().__init__(parent)

        self.api = api
        self.settings = settings

        self.controls_section = Accordion("Controls", self)
        controls = self.controls_section.add_hlayout()

        self.dimension = SegmentedControl(["Width", "Height"], self.controls_section)
        self.dimension.current_layout.setContentsMargins(0, 0, 0, 0)
        self.dimension.current_layout.setSpacing(0)
        self.dimension.setToolTip("Choose whether the target value represents width or height")
        self.dimension.setWhatsThis(
            format_whats_this(
                "Selects whether the entered target dimension is a native width or native height. "
                "Switching modes automatically converts the current target value using the clip aspect ratio.",
                title="Target Dimension Axis",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.dimension.segmentChanged.connect(self.on_segment_changed)
        self._last_dimension: int | None = None

        self.target_dimension = QDoubleSpinBox(
            self.controls_section,
            minimum=1,
            maximum=99999,
            decimals=3,
            suffix=" px",
            singleStep=1,
            stepType=QDoubleSpinBox.StepType.AdaptiveDecimalStepType,
        )
        self.target_dimension.setToolTip("Target descale dimension tested against all configured kernels")
        self.target_dimension.setWhatsThis(
            format_whats_this(
                "Known or suspected native width/height (including fractional values) at which every "
                "configured kernel will be evaluated and ranked.",
                title="Target Dimension",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.target_dimension.valueChanged.connect(self.on_target_dimension_changed)

        dimension_layout = self.make_vgroup(
            "Dimension",
            self.dimension,
            self.target_dimension,
            parent=self.controls_section,
        )

        controls.addLayout(dimension_layout, 1)

        self.metrics_cb = QComboBox(self.controls_section)
        self.metrics_cb.addItems(MetricMode.__value__.__args__)
        self.metrics_cb.setToolTip("Error metric used to rank kernels")
        self.metrics_cb.setWhatsThis(
            format_whats_this(
                "Error metric used when comparing each kernel's descaled and re-upscaled output "
                "against the source frame.",
                title="Error Metric",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.metrics_cb.currentTextChanged.connect(self.on_metric_changed)
        metrics_layout = self.make_vgroup("Metric", self.metrics_cb, parent=self.controls_section)

        controls.addLayout(metrics_layout)

        self.mask_cb = QComboBox(self.controls_section)
        self.mask_cb.setToolTip("Optional edge-detection mask to reduce noise influence")
        self.mask_cb.setWhatsThis(
            format_whats_this(
                "Optional <code>vsmasktools</code> edge-detection mask restricting kernel comparison "
                "toward edges and detail rather than flat noise.",
                title="Edge Mask",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.mask_cb.currentTextChanged.connect(self.on_mask_changed)
        mask_layout = self.make_vgroup("Mask", self.mask_cb, parent=self.controls_section)

        self.threshold_spin = QDoubleSpinBox(
            self.controls_section,
            decimals=4,
            minimum=0.0,
            maximum=1.0,
            singleStep=0.005,
            value=0.0,
        )
        self.threshold_spin.setToolTip("Zero out per-pixel differences <= threshold)")
        self.threshold_spin.setWhatsThis(
            format_whats_this(
                "Optional hard threshold applied to per-pixel absolute differences before metric aggregation. "
                "Pixels with difference <code>&lt;= threshold</code> are zeroed out.",
                title="Error Threshold",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.threshold_spin.valueChanged.connect(self.on_threshold_changed)
        threshold_layout = self.make_vgroup("Threshold", self.threshold_spin, parent=self.controls_section)

        self.sample_grid_model_cb = QComboBox(self.controls_section)
        self.sample_grid_model_cb.addItems(["Edges", "Centers"])
        self.sample_grid_model_cb.setToolTip("Sampling grid alignment model")
        self.sample_grid_model_cb.setWhatsThis(
            format_whats_this(
                "Selects the pixel sampling grid convention used when evaluating each kernel: "
                "<b>Edges</b> or <b>Centers</b>.",
                title="Sample Grid Model",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.sample_grid_model_cb.currentIndexChanged.connect(self.on_sample_grid_model_changed)
        sgm_layout = self.make_vgroup("Sample Grid Model", self.sample_grid_model_cb, parent=self.controls_section)

        opts_layout = QHBoxLayout()
        opts_layout.addLayout(mask_layout)
        opts_layout.addLayout(threshold_layout)
        opts_layout.addLayout(sgm_layout)

        controls.addLayout(opts_layout, 1)

        self.calculate_btn = QPushButton("Calculate", self)
        self.calculate_btn.setToolTip("Run getscaler on the current frame with all configured kernels")
        self.calculate_btn.setWhatsThis(
            format_whats_this(
                "Tests every kernel configured in <b>Settings → Plugins → Native Resolution → Kernels</b> "
                "at the selected target dimension on the current frame and ranks them from lowest to highest error.",
                title="Calculate Best Scaler",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.calculate_btn.clicked.connect(self.on_calculate_clicked)

        self.btn_layout = QHBoxLayout()
        self.btn_layout.addStretch()
        self.btn_layout.addWidget(self.calculate_btn)
        self.btn_layout.addStretch()

        self.table = QTableWidget(self.controls_section, columnCount=3)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setHorizontalHeaderLabels(["Kernel", "Error %", "Error"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(300)
        self.table.setToolTip("Kernel ranking for the current frame (lower error means a better match)")
        self.table.setWhatsThis(
            format_whats_this(
                "Ranked comparison of all tested kernels. <b>Error %</b> shows each kernel's error "
                "relative to the best-scoring match (100% = best).",
                title="Kernel Ranking Table",
                doc_path=PLUGIN_DOCS_URL,
            )
        )

        self.add_section(self.controls_section)
        self.add_section(self.btn_layout)
        self.add_section(self.table, 1)

        self._set_default_values()
        self._set_saved_values()

    def _set_default_values(self) -> None:
        with (
            QSignalBlocker(self.dimension),
            QSignalBlocker(self.target_dimension),
            QSignalBlocker(self.metrics_cb),
            QSignalBlocker(self.mask_cb),
            QSignalBlocker(self.threshold_spin),
            QSignalBlocker(self.sample_grid_model_cb),
        ):
            self.dimension.index = 1
            self._last_dimension = 1
            self.metrics_cb.setCurrentText("MAE")
            self.target_dimension.setValue(self._get_max_dim() / 1.5)

            self.mask_cb.clear()
            for s in get_edge_detect_classes():
                self.mask_cb.addItem(s.__name__, s)
            self.mask_cb.insertItem(0, "", None)
            self.mask_cb.setCurrentText("")
            self.threshold_spin.setValue(0.0)
            self.sample_grid_model_cb.setCurrentIndex(0)

    def _set_saved_values(self) -> None:
        with (
            QSignalBlocker(self.dimension),
            QSignalBlocker(self.target_dimension),
            QSignalBlocker(self.metrics_cb),
            QSignalBlocker(self.mask_cb),
            QSignalBlocker(self.threshold_spin),
            QSignalBlocker(self.sample_grid_model_cb),
        ):
            local = self.settings.local_.getscaler

            if (dim := local.last_dimension) is not None:
                self.dimension.index = dim
                self._last_dimension = dim

            if (dim := local.last_target_dimension) is not None:
                self.target_dimension.setValue(dim)

            if (metric := local.last_metric) is not None:
                self.metrics_cb.setCurrentText(metric)

            if (mask := local.last_mask) is not None:
                self.mask_cb.setCurrentText(mask)

            if (threshold := local.last_threshold) is not None:
                self.threshold_spin.setValue(threshold)

            if (sample_grid_model := local.last_sample_grid_model) is not None:
                self.sample_grid_model_cb.setCurrentIndex(sample_grid_model)

    def _get_max_dim(self) -> int:
        clip = self.api.current_voutput.vs_output.clip
        return clip.height if self.dimension.index == 1 else clip.width

    def update_limits(self) -> None:
        assert_main_thread("GetScalerTab.update_limits")
        max_dim = self._get_max_dim()

        with QSignalBlocker(self.target_dimension):
            self.target_dimension.setMaximum(max_dim)

    @Slot(int)
    def on_segment_changed(self, index: int) -> None:
        if self._last_dimension == index:
            return

        clip = self.api.current_voutput.vs_output.clip
        self._last_dimension = index

        match self.dimension.index:
            case 0:
                func = get_w
            case 1:
                func = get_h
            case _:
                raise ValueError("Invalid dimension")

        with QSignalBlocker(self.target_dimension):
            v = self.target_dimension.value()
            self.update_limits()
            new_val = func(v, clip, 1)
            self.target_dimension.setValue(new_val)

        self.settings.local_.getscaler.last_dimension = index
        self.settings.local_.getscaler.last_target_dimension = new_val

    @Slot(float)
    def on_target_dimension_changed(self, value: float) -> None:
        self.settings.local_.getscaler.last_target_dimension = value

    @Slot(str)
    def on_metric_changed(self, text: str) -> None:
        self.settings.local_.getscaler.last_metric = text

    @Slot(str)
    def on_mask_changed(self, text: str) -> None:
        self.settings.local_.getscaler.last_mask = text

    @Slot(float)
    def on_threshold_changed(self, value: float) -> None:
        self.settings.local_.getscaler.last_threshold = value

    @Slot(int)
    def on_sample_grid_model_changed(self, index: int) -> None:
        self.settings.local_.getscaler.last_sample_grid_model = index

    @Slot()
    def on_calculate_clicked(self) -> None:
        if not self.calculate_btn.isEnabled():
            return

        self.calculate_btn.setDisabled(True)
        self.table.clearContents()

        clip = self.api.current_voutput.vs_output.clip
        frame = self.api.current_frame
        gen = self.api.generation
        kernels = self.settings.global_.kernels
        metric_mode = cast(MetricMode, self.metrics_cb.currentText())
        mask = self.mask_cb.currentData()
        threshold = self.threshold_spin.value()
        sample_grid_model = self.sample_grid_model_cb.currentIndex()

        match self.dimension.index:
            case 0:
                width, height = self.target_dimension.value(), clip.height
            case 1:
                width, height = clip.width, self.target_dimension.value()
            case _:
                self.calculate_btn.setEnabled(True)
                raise ValueError("Invalid dimension")

        def get_results() -> list[GetScalerResult]:
            nonlocal clip
            with self.api.blocker(), self.api.vs_context():
                if clip.format.color_family == vs.RGB:
                    clip = Point().resample(clip, vs.GRAYS)
                return getscaler(
                    clip,
                    frame,
                    width,
                    height,
                    kernels,
                    metric_mode=metric_mode,
                    sample_grid_model=sample_grid_model,
                    mask=mask,
                    threshold=threshold,
                    func=self.on_calculate_clicked,
                )

        def on_success(results: list[GetScalerResult]) -> None:
            if not results:
                return

            sorted_ress = sorted(results, key=lambda r: r.error)
            best = sorted_ress[0]

            self.table.setUpdatesEnabled(False)
            self.table.setRowCount(len(sorted_ress))

            try:
                for i, res in enumerate(sorted_ress):
                    self.table.setItem(i, 0, QTableWidgetItem(res.kernel.pretty_string))
                    self.table.setItem(
                        i, 1, QTableWidgetItem(f"{res.error * 100 / best.error if best.error else 0:.2f} %")
                    )
                    self.table.setItem(i, 2, QTableWidgetItem(f"{res.error:.13f}"))
            finally:
                self.table.setUpdatesEnabled(True)

        def on_fail(e: BaseException) -> None:
            self.api.notify(
                f"Failed to compute getscaler results: {e}",
                NotificationSeverity.ERROR,
                PLUGIN_DISPLAY_NAME,
                key=f"{PLUGIN_IDENTIFIER}.getscaler",
                exc_info=e,
            )

        fut = self.api.env_scope.to_thread_named("GetScalerResults", get_results)
        fut = fut.add_loop_callback(lambda _: self.calculate_btn.setEnabled(True), owner=self)
        fut.then(
            on_success,
            on_fail,
            on_loop=True,
            owner=self,
            when=lambda: gen == self.api.generation,
            ignore_cancelled=True,
        )


class GetFreqTab(TabContainer):
    def __init__(
        self,
        parent: QWidget,
        api: PluginAPI,
        settings: PluginSettings[GlobalSettings, LocalSettings],
    ) -> None:
        super().__init__(parent)

        self.api = api
        self.settings = settings

        self.plot: CustomFrequencyPlotWidget | None = None

        self.calc_timer = QTimer(self, singleShot=True, interval=100)
        self.calc_timer.timeout.connect(self._on_calc_timer_timeout)

        self.controls_section = Accordion("Controls", self)
        controls = self.controls_section.add_hlayout()

        self.cull_rate_spin = QDoubleSpinBox(
            self.controls_section,
            decimals=2,
            minimum=0.01,
            maximum=10.0,
            value=3.0,
            suffix=" x",
            singleStep=0.1,
            stepType=QDoubleSpinBox.StepType.AdaptiveDecimalStepType,
        )
        self.cull_rate_spin.setToolTip("Trim outer borders before DCT analysis to focus on frame center")
        self.cull_rate_spin.setWhatsThis(
            format_whats_this(
                "Controls how much of the outer horizontal/vertical border is trimmed before computing "
                "the 1D DCT energy distributions. Higher values keep more of the frame; lower values "
                "focus more tightly on the center.",
                title="Cull Rate",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.cull_rate_spin.valueChanged.connect(lambda _: self.calc_timer.start())
        controls.addLayout(self.make_vgroup("Cull Rate", self.cull_rate_spin, parent=self.controls_section))

        self.radius_spin = QSpinBox(self.controls_section, minimum=1, maximum=100, value=50, suffix=" px")
        self.radius_spin.setToolTip("Neighborhood radius for detecting candidate frequency spikes")
        self.radius_spin.setWhatsThis(
            format_whats_this(
                "Local neighborhood radius (in frequency bins) used to identify prominent peaks and "
                "candidate native-resolution cutoffs on the DCT curves.",
                title="Spike Detection Radius",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.radius_spin.valueChanged.connect(self.on_radius_changed)
        controls.addLayout(self.make_vgroup("Radius", self.radius_spin, parent=self.controls_section))

        self.calculate_btn = QPushButton("Calculate", self)
        self.calculate_btn.setToolTip("Compute horizontal and vertical DCT distributions on the current frame")
        self.calculate_btn.setWhatsThis(
            format_whats_this(
                "Computes the horizontal and vertical DCT frequency magnitude distributions for the "
                "current frame. Once active, the plot updates automatically when seeking or changing outputs.",
                title="Calculate Frequencies",
                doc_path=PLUGIN_DOCS_URL,
            )
        )
        self.calculate_btn.clicked.connect(self.on_calculate_clicked)
        calculate_layout = self.make_vgroup("", parent=self.controls_section)
        calculate_layout.addWidget(self.calculate_btn)
        controls.addLayout(calculate_layout)

        controls.addStretch()

        self.add_section(self.controls_section)

        self.canvas = QStackedWidget(self)
        self.canvas.setFrameShape(QFrame.Shape.StyledPanel)
        self.canvas.setFrameShadow(QFrame.Shadow.Sunken)
        self.canvas.setMinimumHeight(400)
        self.canvas.setWhatsThis(
            format_whats_this(
                "Interactive DCT frequency spectrum showing horizontal (width) and vertical (height) "
                "energy distributions along with detected spikes. Right-click to reset zoom or copy/export.",
                title="Frequency Distribution Plot",
                doc_path=PLUGIN_DOCS_URL,
            )
        )

        self._last_request_id = 0

        self.add_section(self.canvas, 1)

        self.api.register_on_destroy(self.on_destroy)

    def refresh_chart_theme(self) -> None:
        assert_main_thread("GetFreqTab.refresh_chart_theme")
        if self.plot:
            self.plot.set_theme(
                self.settings.global_.get_chart_theme(),
                hpen_color=self.settings.global_.frequency_width_color,
                vpen_color=self.settings.global_.frequency_height_color,
            )

    def reset_plot_zoom(self) -> None:
        assert_main_thread("GetFreqTab.reset_plot_zoom")
        if self.plot:
            self.plot.reset_zoom()

    def on_destroy(self) -> None:
        self._last_request_id += 1
        self.calc_timer.stop()
        if self.plot:
            self.canvas.removeWidget(self.plot)
            self.plot.deleteLater()
            self.plot = None

    @Slot()
    def _on_calc_timer_timeout(self) -> None:
        if self.plot and not self.api.is_playing:
            self.on_calculate_clicked()

    @Slot(int)
    def on_radius_changed(self, value: int) -> None:
        if self.plot:
            self.plot.check_radius = value
            self.plot.set_spikes_h()
            self.plot.set_spikes_v()

    @Slot()
    def on_calculate_clicked(self) -> None:
        assert_main_thread("GetFreqTab.on_calculate_clicked")
        try:
            voutput = self.api.current_voutput
        except NoCurrentVideoOutputError:
            return

        clip = voutput.vs_output.clip
        frame = self.api.current_frame
        gen = self.api.generation
        cull_rate = self.cull_rate_spin.value()
        title = f"DCT Distribution - {voutput.vs_name} frame {frame}"

        self._last_request_id += 1
        request_id = self._last_request_id

        def get_results() -> tuple[NpFloatArray1D, NpFloatArray1D]:
            nonlocal clip
            with self.api.vs_context():
                if clip.format.color_family == vs.RGB:
                    clip = Point().resample(clip, vs.GRAYS)
                return get_dct_distribution(clip, frame, cull_rate)

        def on_success(results: tuple[NpFloatArray1D, NpFloatArray1D]) -> None:
            new_plot = self.create_freq_plot(title, results, clip)

            if self.plot:
                self.canvas.removeWidget(self.plot)
                self.plot.deleteLater()

            self.canvas.addWidget(new_plot)
            self.canvas.setCurrentWidget(new_plot)
            self.plot = new_plot

        def on_fail(e: BaseException) -> None:
            self.api.notify(
                f"Failed to compute DCT distribution: {e}",
                NotificationSeverity.ERROR,
                PLUGIN_DISPLAY_NAME,
                key=f"{PLUGIN_IDENTIFIER}.getfreq",
                exc_info=e,
            )

        self.api.env_scope.to_thread_named("GetDCTDistribution", get_results).then(
            on_success,
            on_fail,
            on_loop=True,
            owner=self,
            when=lambda: request_id == self._last_request_id and gen == self.api.generation,
            ignore_cancelled=True,
        )

    def create_freq_plot(
        self, title: str, results: tuple[NpFloatArray1D, NpFloatArray1D], clip: vs.VideoNode
    ) -> CustomFrequencyPlotWidget:
        from .plotting import CustomFrequencyPlotWidget

        min_val_h, max_val_h = int(clip.width * LOW_RATE), int(clip.width * HIGH_RATE)
        min_val_v, max_val_v = int(clip.height * LOW_RATE), int(clip.height * HIGH_RATE)

        plot = CustomFrequencyPlotWidget(
            title,
            results[0],
            results[1],
            min_val_h,
            max_val_h,
            min_val_v,
            max_val_v,
            self.radius_spin.value(),
            self.canvas,
        )
        plot.set_theme(
            self.settings.global_.get_chart_theme(),
            hpen_color=self.settings.global_.frequency_width_color,
            vpen_color=self.settings.global_.frequency_height_color,
        )

        return plot


class NativeResPlugin(WidgetPluginBase[GlobalSettings, LocalSettings]):
    identifier = PLUGIN_IDENTIFIER
    display_name = PLUGIN_DISPLAY_NAME
    default_visible_as_panel = True
    default_visible_as_dock = False

    def __init__(self, parent: QWidget, api: PluginAPI) -> None:
        super().__init__(parent, api)

        self.setWhatsThis(
            format_whats_this(
                "Interactive descale analysis suite powered by <code>nativeres</code>. "
                "Estimate native resolution with <b>Get Native</b>, rank inverse scaling kernels with "
                "<b>Get Scaler</b>, or inspect DCT energy cutoffs with <b>Get Frequencies</b>.",
                title=PLUGIN_DISPLAY_NAME,
                doc_path=PLUGIN_DOCS_URL,
            )
        )

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.tabs = QTabWidget(self, movable=False, tabsClosable=False)

        self.tab_getnative = GetNativeTab(self.tabs, self.api, self.settings)
        self.tab_getnative.computedPlotAdded.connect(self.dump_plot_results)
        idx = self.tabs.addTab(self.tab_getnative, "Get Native")
        self.tabs.setTabWhatsThis(
            idx,
            format_whats_this(
                "Sweeps candidate source widths or heights and plots descale error to pinpoint "
                "the clip's native resolution.",
                title="Get Native",
                doc_path=PLUGIN_DOCS_URL,
            ),
        )

        self.tab_getscaler = GetScalerTab(self.tabs, self.api, self.settings)
        idx = self.tabs.addTab(self.tab_getscaler, "Get Scaler")
        self.tabs.setTabWhatsThis(
            idx,
            format_whats_this(
                "Compares every configured descale kernel at a chosen target dimension and ranks them by error.",
                title="Get Scaler",
                doc_path=PLUGIN_DOCS_URL,
            ),
        )

        self.tab_getfreq = GetFreqTab(self.tabs, self.api, self.settings)
        idx = self.tabs.addTab(self.tab_getfreq, "Get Frequencies")
        self.tabs.setTabWhatsThis(
            idx,
            format_whats_this(
                "Plots horizontal and vertical DCT frequency distributions to visually spot upscaling cutoffs.",
                title="Get Frequencies",
                doc_path=PLUGIN_DOCS_URL,
            ),
        )

        main_layout.addWidget(self.tabs)
        warmup_plots()

    # Plugin hooks
    @override
    def on_current_voutput_changed(self, voutput: VideoOutputProxy, tab_index: int) -> None:
        from_thread(self._on_voutput_changed)

    @override
    def on_frame_displayed(self, n: int) -> None:
        assert_main_thread("NativeResPlugin.on_frame_displayed")
        if self.tab_getfreq.plot:
            self.tab_getfreq.calc_timer.start()

    @override
    def on_playback_stopped(self) -> None:
        assert_main_thread("NativeResPlugin.on_playback_stopped")
        self._on_voutput_changed()

    @override
    def on_hide(self) -> None:
        assert_main_thread("NativeResPlugin.on_hide")
        self.tab_getfreq.calc_timer.stop()

    @override
    def on_workspace_destroy(self) -> None:
        from_thread(lambda: stop_and_delete_timer(self.tab_getfreq.calc_timer))

    @override
    def on_global_settings_changed(self, changed: frozenset[str]) -> None:
        if "kernels" in changed:
            self.tab_getnative.refresh_kernels()
        if "chart_theme" in changed:
            self.tab_getnative.refresh_chart_themes()
        if changed & {"chart_theme", "frequency_width_color", "frequency_height_color"}:
            self.tab_getfreq.refresh_chart_theme()

    def _on_voutput_changed(self) -> None:
        if self.api.is_playing:
            return

        try:
            self.tab_getnative.update_limits()
            self.tab_getscaler.update_limits()
        except NoCurrentVideoOutputError:
            return

        if self.tab_getfreq.plot:
            self.tab_getfreq.calc_timer.start()

    # Shortcuts
    @shortcut("calculate", "Calculate", "Ctrl+Return")
    def _shortcut_calculate(self) -> None:
        current = self.tabs.currentWidget()
        if isinstance(current, (GetNativeTab, GetScalerTab, GetFreqTab)):
            current.on_calculate_clicked()

    @shortcut("reset_zoom", "Reset Plot Zoom", "Esc")
    def _shortcut_reset_zoom(self) -> None:
        current = self.tabs.currentWidget()
        if isinstance(current, GetNativeTab):
            current.reset_current_plot_zoom()
        elif isinstance(current, GetFreqTab):
            current.reset_plot_zoom()

    @shortcut("import_results", "Import Results", "")
    def _shortcut_import_results(self) -> None:
        self.tabs.setCurrentWidget(self.tab_getnative)
        self.tab_getnative.on_import_btn_clicked()

    @shortcut("reset_controls", "Reset Controls", "")
    def _shortcut_reset_controls(self) -> None:
        self.tabs.setCurrentWidget(self.tab_getnative)
        self.tab_getnative.on_reset_controls_clicked()

    @Slot(QGraphicsView)
    def dump_plot_results(self, plot: CustomRescalePlotWidget) -> None:
        if not (storage_dir := self.api.get_local_storage(self)):
            logger.debug("No local storage path found")
            return

        title = plot.chart().title()

        def write_csv() -> None:
            out_path = (storage_dir / title).with_suffix(".csv")
            with out_path.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows(plot.serialize_csv())
            logger.info("Dumped plot results to %s", out_path)

        def on_fail(exc: BaseException) -> None:
            self.api.notify(
                f"Failed to dump plot results: {exc}",
                NotificationSeverity.WARNING,
                PLUGIN_DISPLAY_NAME,
                key=f"{PLUGIN_IDENTIFIER}.dump",
                exc_info=exc,
            )

        self.api.ui_scope.to_thread_named("DumpPlotResults", write_csv).catch(
            on_fail,
            on_loop=True,
            owner=self,
            ignore_cancelled=True,
        )
