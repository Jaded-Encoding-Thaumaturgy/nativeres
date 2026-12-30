import json
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QBuffer, QIODevice
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from nativeres.plotting import FrequencyPlotWidget, RescalePlotWidget


@pytest.fixture
def rescale_widget(qtbot: QtBot) -> RescalePlotWidget:
    widget = RescalePlotWidget(
        "Error plot - Bilinear() on height",
        [718.0, 719.0, 720.0, 721.0, 722.0],
        [0.05, 0.02, 1e-6, 0.02, 0.05],
        "Height",
    )
    qtbot.addWidget(widget)
    widget.resize(640, 400)
    return widget


def test_rescale_plot_serialization(rescale_widget: RescalePlotWidget) -> None:
    payload = rescale_widget.serialize_json()
    assert payload["dimension_mode"] == "Height"
    assert len(payload["data"]) == 5
    assert payload["data"][2] == {"x": 720.0, "y": pytest.approx(1e-6)}

    rows = [list(r) for r in rescale_widget.serialize_csv()]
    assert rows[0] == ["Height", "Error"]
    assert len(rows) == 6
    assert rows[3][0] == pytest.approx(720.0)
    assert rows[3][1] == pytest.approx(1e-6)


def test_rescale_plot_empty_data(qtbot: QtBot) -> None:
    widget = RescalePlotWidget("Empty", [], [], "Width")
    qtbot.addWidget(widget)
    assert widget.initial_x_range == (0.0, 10.0)
    assert widget.initial_y_range == (-15.0, 0.0)
    assert widget.serialize_json() == {"dimension_mode": "Width", "data": []}


def test_rescale_plot_reset_zoom(rescale_widget: RescalePlotWidget) -> None:
    rescale_widget.chart().zoom(2.0)
    rescale_widget.reset_zoom()

    assert rescale_widget.axis_x.min() == pytest.approx(rescale_widget.initial_x_range[0])
    assert rescale_widget.axis_x.max() == pytest.approx(rescale_widget.initial_x_range[1])
    assert rescale_widget.axis_y.min() == pytest.approx(rescale_widget.initial_y_range[0])
    assert rescale_widget.axis_y.max() == pytest.approx(rescale_widget.initial_y_range[1])


def test_rescale_plot_render_and_clipboard(rescale_widget: RescalePlotWidget, tmp_path: Path) -> None:
    rescale_widget.set_overlays_visible(True)
    image = rescale_widget.render_to_image()
    assert not image.isNull()
    assert image.width() > 0
    assert image.height() > 0
    assert not rescale_widget.v_line.isVisible()

    svg_buf = QBuffer()
    svg_buf.open(QIODevice.OpenModeFlag.WriteOnly)
    try:
        rescale_widget.render_to_svg(output=svg_buf)
    finally:
        svg_buf.close()
    assert b"<svg" in bytes(svg_buf.data().data())

    svg_file = tmp_path / "plot.svg"
    rescale_widget.render_to_svg(file=str(svg_file))
    assert svg_file.exists()
    assert "<svg" in svg_file.read_text(encoding="utf-8")

    rescale_widget.copy_json()
    clipboard_json = json.loads(QApplication.clipboard().text())
    assert clipboard_json["dimension_mode"] == "Height"

    rescale_widget.copy_csv()
    clipboard_csv = QApplication.clipboard().text().splitlines()
    assert clipboard_csv[0] == "Height,Error"


def test_frequency_plot_widget_spikes_focus_and_serialization(qtbot: QtBot) -> None:
    dct_h = np.full(200, 1.0, dtype=np.float64)
    dct_h[120] = 50.0  # prominent spike inside [90, 180]
    dct_v = np.full(120, 1.0, dtype=np.float64)
    dct_v[72] = 40.0  # prominent spike inside [50, 110]

    widget = FrequencyPlotWidget(
        "DCT Frequency - test",
        dct_h,
        dct_v,
        min_val_h=90,
        max_val_h=180,
        min_val_v=50,
        max_val_v=110,
        check_radius=10,
    )
    qtbot.addWidget(widget)
    widget.resize(640, 400)

    assert widget.series_spikes_h.count() >= 1
    assert widget.series_spikes_v.count() >= 1
    assert any(p.x() == pytest.approx(120.0) for p in widget.series_spikes_h.points())
    assert any(p.x() == pytest.approx(72.0) for p in widget.series_spikes_v.points())

    widget.focus_series("h")
    assert widget._current_focus == "h"
    widget.focus_series("v")
    assert widget._current_focus == "v"
    widget.reset_focus_series()
    assert widget._current_focus == ""

    widget.chart().zoom(1.5)
    widget.reset_zoom()
    assert widget.axis_x_h.max() == pytest.approx(widget.initial_xh_range[1])
    assert widget.axis_x_v.max() == pytest.approx(widget.initial_xv_range[1])

    payload = widget.serialize_json()
    assert len(payload["width"]) == 200
    assert len(payload["height"]) == 120

    rows = list(widget.serialize_csv())
    assert rows[0] == ["Index", "Width (log10)", "Height (log10)"]
    assert len(rows) == 201
