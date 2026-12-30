from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from logging import getLogger
from typing import TYPE_CHECKING, Annotated, Literal, override

from jetpytools import get_subclasses
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer, ValidationError
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QWidget
from vskernels import ComplexKernel
from vsview.api import ColorPicker, Dropdown, ListEdit, ListEditWidget, format_whats_this, is_callable

from nativeres.funcs import resolve_kernel
from nativeres.kernels import default_kernels

from .utils import PLUGIN_DOCS_URL

if TYPE_CHECKING:
    from PySide6.QtCharts import QChart

logger = getLogger(__name__)


@cache
def get_kernel_names() -> tuple[str, ...]:
    names = list[str]()
    for kernel in get_subclasses(ComplexKernel):
        if not kernel.is_abstract:
            names.append(kernel.__name__)

            with suppress(Exception):
                names.append(kernel().pretty_string)
    return tuple(sorted(names))


class KernelListEditWidget(ListEditWidget[str]):
    @override
    def validate_text(self, text: str) -> None:
        try:
            val = self.adapter.validate_python(text)
            resolve_kernel(val, ValidationError)
            self._add_value(val)
        except Exception as e:  # ruff: ignore[catch-exception-or-base-exception]
            logger.error("Invalid value: %s", e)


@dataclass(frozen=True, slots=True)
class KernelsListEdit(ListEdit[str]):
    @override
    def create_widget(self, parent: QWidget | None = None) -> KernelListEditWidget:
        default_val = (
            self.default_value()
            if is_callable(self.default_value, Callable[[], str | Sequence[str]])
            else self.default_value
        )
        w = KernelListEditWidget(
            self.value_type,
            parent,
            default_val,
            self.dialog_label_text or "Enter kernel name, class or instance:",
            self.completions or get_kernel_names(),
            allow_empty=self.allow_empty,
        )
        w.list_widget.setMaximumHeight(200)
        return w


def _kernels_to_ui(kernels: Sequence[ComplexKernel | str]) -> list[str]:
    return [k.pretty_string if isinstance(k, ComplexKernel) else k for k in kernels]


def _kernels_from_ui(values: Sequence[str]) -> list[ComplexKernel]:
    return [resolve_kernel(v) for v in values]


PydanticQColorMetadata = (BeforeValidator(QColor), PlainSerializer(lambda c: c.name()))

PydanticKernel = Annotated[
    ComplexKernel,
    BeforeValidator(lambda v: v if isinstance(v, ComplexKernel) else resolve_kernel(v)),
    PlainSerializer(lambda k: k.pretty_string, return_type=str),
]


class GlobalSettings(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    __section_whats_this__ = format_whats_this(
        "Configure chart appearance and descale kernel presets used by the Native Resolution plugin.",
        title="Native Resolution Settings",
        doc_path=PLUGIN_DOCS_URL,
    )

    chart_theme: Annotated[
        str,
        Dropdown(
            label="Chart Theme",
            tooltip="Color theme used for Get Native and Get Frequencies plots",
            whats_this=format_whats_this(
                "Selects the Qt Charts color theme applied to <b>Get Native</b> and <b>Get Frequencies</b> plots. "
                "<b>Default</b> follows VSView's active light/dark color scheme with a transparent chart background.",
                title="Chart Theme",
                doc_path=PLUGIN_DOCS_URL,
            ),
            items=[
                ("Default", "Default"),
                ("Light", "Light"),
                ("BlueCerulean", "BlueCerulean"),
                ("Dark", "Dark"),
                ("BrownSand", "BrownSand"),
                ("BlueNcs", "BlueNcs"),
                ("HighContrast", "HighContrast"),
                ("BlueIcy", "BlueIcy"),
                ("Qt", "Qt"),
            ],
        ),
    ] = "Default"
    frequency_width_color: Annotated[
        QColor,
        *PydanticQColorMetadata,
        ColorPicker(
            label="Frequency Width Color",
            tooltip="Line color for horizontal (width) DCT distribution (Default theme only)",
            whats_this=format_whats_this(
                "Sets the stroke color of the horizontal (width) frequency curve in the "
                "<b>Get Frequencies</b> plot. Only applies when <b>Chart Theme</b> is set to <b>Default</b>.",
                title="Frequency Width Color",
                doc_path=PLUGIN_DOCS_URL,
            ),
        ),
    ] = QColor(Qt.GlobalColor.green)
    frequency_height_color: Annotated[
        QColor,
        *PydanticQColorMetadata,
        ColorPicker(
            label="Frequency Height Color",
            tooltip="Line color for vertical (height) DCT distribution (Default theme only)",
            whats_this=format_whats_this(
                "Sets the stroke color of the vertical (height) frequency curve in the "
                "<b>Get Frequencies</b> plot. Only applies when <b>Chart Theme</b> is set to <b>Default</b>.",
                title="Frequency Height Color",
                doc_path=PLUGIN_DOCS_URL,
            ),
        ),
    ] = QColor(Qt.GlobalColor.cyan)
    kernels: Annotated[
        list[PydanticKernel],
        KernelsListEdit(
            label="Kernels",
            value_type=str,
            tooltip="Descale kernels available in Get Native and tested by Get Scaler",
            whats_this=format_whats_this(
                "Ordered list of <code>vskernels</code> descale kernels shown in the <b>Get Native</b> kernel "
                "selector and compared simultaneously by <b>Get Scaler</b>. Accepts kernel names, classes, "
                "or parameterized calls such as <code>Bicubic(b=0, c=0.5)</code>.",
                title="Kernels",
                doc_path=PLUGIN_DOCS_URL,
            ),
            default_value=lambda: [k.pretty_string for k in default_kernels],
            sort=False,
            to_ui=_kernels_to_ui,
            from_ui=_kernels_from_ui,
        ),
    ] = Field(default_factory=lambda: list(default_kernels))

    def get_chart_theme(self) -> Literal[False] | QChart.ChartTheme:
        from PySide6.QtCharts import QChart

        return False if self.chart_theme == "Default" else getattr(QChart.ChartTheme, f"ChartTheme{self.chart_theme}")


class GetNativeLocalSettings(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    last_dimension: int | None = None
    last_base_parity: int | None = None
    last_min_h_range: int | None = None
    last_max_h_range: int | None = None
    last_min_w_range: int | None = None
    last_max_w_range: int | None = None
    last_step: float | None = None
    last_kernel: PydanticKernel | None = None
    last_sample_grid_model: int | None = None
    last_metric: str | None = None
    last_mask: str | None = None
    last_threshold: float | None = None


class GetScalerLocalSettings(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    last_dimension: int | None = None
    last_target_dimension: float | None = None
    last_metric: str | None = None
    last_mask: str | None = None
    last_threshold: float | None = None
    last_sample_grid_model: int | None = None


class LocalSettings(BaseModel):
    getnative: GetNativeLocalSettings = Field(default_factory=GetNativeLocalSettings)
    getscaler: GetScalerLocalSettings = Field(default_factory=GetScalerLocalSettings)
