from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox
from pytestqt.qtbot import QtBot
from vskernels import Bilinear
from vsview.api import NotificationSeverity
from vsview.testing import PluginTestHarness
from vsview_nativeres.main import NativeResPlugin
from vsview_nativeres.plotting import CustomRescalePlotWidget

from nativeres.constants import HIGH_RATE, LOW_RATE

if TYPE_CHECKING:
    from tests.conftest import UpscaledClipFactory


@pytest.mark.vpy("no-core")
def test_getnative_defaults_and_range_sync(
    vsview_harness: PluginTestHarness, make_upscaled_clip: UpscaledClipFactory
) -> None:
    with vsview_harness.vs_context():
        vsview_harness.set_clip(make_upscaled_clip(128, 72, 192, 108, kernel=Bilinear))

    plugin = vsview_harness.create_plugin(NativeResPlugin)
    tab = plugin.tab_getnative

    assert tab.dimension.index == 1
    assert tab.base_parity.index == 1
    assert tab.range_min_spin_h.value() == int(108 * LOW_RATE)
    assert tab.range_max_spin_h.value() == int(108 * HIGH_RATE)
    assert tab.range_min_spin_w.value() == int(192 * LOW_RATE)
    assert tab.range_max_spin_w.value() == int(192 * HIGH_RATE)
    assert tab.kernels_cb.currentText() == "Bilinear()"
    assert tab.metrics_cb.currentText() == "MAE"

    # Changing height range syncs width range and persists local settings
    tab.range_min_spin_h.setValue(60)
    assert tab.settings.local_.getnative.last_min_h_range == 60
    assert tab.range_min_spin_w.value() == tab.settings.local_.getnative.last_min_w_range

    tab.range_max_spin_h.setValue(90)
    assert tab.settings.local_.getnative.last_max_h_range == 90
    assert tab.range_max_spin_w.value() == tab.settings.local_.getnative.last_max_w_range

    # Switching to Width swaps stacked spinboxes
    tab.dimension.buttons[0].click()
    assert tab.range_min_stack.current is tab.range_min_spin_w
    assert tab.range_max_stack.current is tab.range_max_spin_w

    # Reset controls restores defaults and clears saved local settings
    tab.on_reset_controls_clicked()
    assert tab.dimension.index == 1
    assert tab.settings.local_.getnative.model_dump()["last_min_h_range"] is None
    assert tab.settings.local_.getnative.model_dump()["last_max_h_range"] is None


@pytest.mark.vpy("no-core")
def test_getnative_calculate_async_and_csv_dump(
    vsview_harness: PluginTestHarness,
    qtbot: QtBot,
    make_upscaled_clip: UpscaledClipFactory,
) -> None:
    with vsview_harness.vs_context():
        vsview_harness.set_clip(make_upscaled_clip(128, 72, 192, 108, kernel=Bilinear), name="TestClip")

    plugin = vsview_harness.create_plugin(NativeResPlugin)
    tab = plugin.tab_getnative
    tab.range_min_spin_h.setValue(70)
    tab.range_max_spin_h.setValue(74)
    tab.step_spin.setValue(1.0)
    tab.kernels_cb.setCurrentText("Bilinear()")

    with qtbot.waitSignal(tab.computedPlotAdded, timeout=15_000):
        tab.on_calculate_clicked()

    qtbot.waitUntil(tab.calculate_btn.isEnabled, timeout=15_000)

    assert tab.plot_stack.count() == 1
    plot = tab.plot_stack.currentWidget()
    assert isinstance(plot, CustomRescalePlotWidget)
    assert len(plot.dims) == 5
    best_idx = int(plot.errors.argmin())
    assert plot.dims[best_idx] == pytest.approx(72.0)

    assert tab.imported_results.count() == 1
    item = tab.imported_results.item(0)
    assert item is not None
    assert item.data(tab.IMPORT_FRAME_ROLE) == 0

    # Double-clicking computed item seeks playback to its frame
    vsview_harness.set_frame(3)
    tab.on_import_item_double_clicked(item)
    assert vsview_harness.current_frame == 0

    # Verify background CSV dump to local storage
    storage_dir = vsview_harness.get_local_storage(plugin)
    assert storage_dir is not None
    expected_csv = (storage_dir / plot.chart().title()).with_suffix(".csv")
    qtbot.waitUntil(expected_csv.exists, timeout=5_000)
    assert "Height,Error" in expected_csv.read_text(encoding="utf-8")


@pytest.mark.vpy("no-core")
def test_getnative_empty_kernels_warns(
    vsview_harness: PluginTestHarness,
    make_upscaled_clip: UpscaledClipFactory,
) -> None:
    with vsview_harness.vs_context():
        vsview_harness.set_clip(make_upscaled_clip(128, 72, 192, 108, kernel=Bilinear))

    plugin = vsview_harness.create_plugin(NativeResPlugin)
    tab = plugin.tab_getnative
    tab.kernels_cb.clear()

    tab.on_calculate_clicked()
    assert tab.calculate_btn.isEnabled()
    assert any(n.severity == NotificationSeverity.WARNING for n in vsview_harness.notifications)


@pytest.mark.vpy("no-core")
def test_getnative_large_dimension_warning_cancel(
    vsview_harness: PluginTestHarness,
    monkeypatch: pytest.MonkeyPatch,
    make_upscaled_clip: UpscaledClipFactory,
) -> None:
    with vsview_harness.vs_context():
        vsview_harness.set_clip(make_upscaled_clip(128, 72, 192, 108, kernel=Bilinear))

    plugin = vsview_harness.create_plugin(NativeResPlugin)
    tab = plugin.tab_getnative
    tab.range_min_spin_h.setValue(60)
    tab.range_max_spin_h.setValue(90)
    tab.step_spin.setValue(0.01)  # 3001 dims > 2000

    called = False

    def fake_warning(*args: object, **kwargs: object) -> QMessageBox.StandardButton:
        nonlocal called
        called = True
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "warning", fake_warning)
    tab.on_calculate_clicked()

    assert called
    assert tab.calculate_btn.isEnabled()
    assert tab.plot_stack.count() == 0


@pytest.mark.vpy("no-core")
def test_getnative_import_json_csv_and_error(
    vsview_harness: PluginTestHarness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_upscaled_clip: UpscaledClipFactory,
) -> None:
    with vsview_harness.vs_context():
        vsview_harness.set_clip(make_upscaled_clip(128, 72, 192, 108, kernel=Bilinear))

    plugin = vsview_harness.create_plugin(NativeResPlugin)
    tab = plugin.tab_getnative

    json_file = tmp_path / "sample.json"
    json_file.write_text(
        json.dumps({"dimension_mode": "Height", "data": [{"x": 719, "y": 0.02}, {"x": 720, "y": 0.001}]}),
        encoding="utf-8",
    )
    csv_file = tmp_path / "sample.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Width", "Error"])
        writer.writerow([1279, 0.03])
        writer.writerow([1280, 0.001])

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args, **kwargs: ([str(json_file), str(csv_file)], ""))
    tab.on_import_btn_clicked()

    assert tab.plot_stack.count() == 2
    assert tab.imported_results.count() == 2

    # Clicking first history item switches back to first plot
    first_item = tab.imported_results.item(0)
    assert first_item is not None
    tab.on_import_item_clicked(first_item)
    assert tab.plot_stack.currentWidget() is first_item.data(tab.IMPORT_PLOT_ROLE)

    # Unsupported file triggers error notification
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("oops", encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args, **kwargs: ([str(bad_file)], ""))
    tab.on_import_btn_clicked()
    assert any(n.severity == NotificationSeverity.ERROR for n in vsview_harness.notifications)
