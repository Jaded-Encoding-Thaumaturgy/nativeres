from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pytestqt.qtbot import QtBot
from vskernels import Bilinear, Lanczos, Mitchell
from vsview.testing import PluginTestHarness
from vsview_nativeres.main import NativeResPlugin

if TYPE_CHECKING:
    from tests.conftest import UpscaledClipFactory


@pytest.mark.vpy("no-core")
def test_getscaler_defaults_and_dimension_switch(
    vsview_harness: PluginTestHarness,
    make_upscaled_clip: UpscaledClipFactory,
) -> None:
    with vsview_harness.vs_context():
        vsview_harness.set_clip(make_upscaled_clip(128, 72, 192, 108, kernel=Bilinear))

    plugin = vsview_harness.create_plugin(NativeResPlugin)
    tab = plugin.tab_getscaler

    assert tab.dimension.index == 1
    assert tab.target_dimension.value() == pytest.approx(108 / 1.5)
    assert tab.metrics_cb.currentText() == "MAE"

    # Switch to Width: target dimension converts via aspect ratio (72 -> 128)
    tab.dimension.buttons[0].click()
    assert tab.target_dimension.value() == pytest.approx(128.0)
    assert tab.target_dimension.maximum() == pytest.approx(192.0)
    assert tab.settings.local_.getscaler.last_dimension == 0


@pytest.mark.vpy("no-core")
def test_getscaler_calculate_async_populates_ranked_table(
    vsview_harness: PluginTestHarness,
    qtbot: QtBot,
    make_upscaled_clip: UpscaledClipFactory,
) -> None:
    with vsview_harness.vs_context():
        vsview_harness.set_clip(make_upscaled_clip(128, 72, 192, 108, kernel=Mitchell))

    plugin = vsview_harness.create_plugin(NativeResPlugin)
    plugin.update_global_settings(kernels=[Bilinear(), Mitchell(), Lanczos(taps=3)])

    tab = plugin.tab_getscaler
    tab.dimension.index = 1
    tab.target_dimension.setValue(72.0)

    tab.on_calculate_clicked()
    qtbot.waitUntil(lambda: tab.calculate_btn.isEnabled() and tab.table.rowCount() == 3, timeout=15_000)

    best_kernel_item = tab.table.item(0, 0)
    best_pct_item = tab.table.item(0, 1)
    assert best_kernel_item is not None
    assert best_pct_item is not None
    assert best_kernel_item.text() == Mitchell().pretty_string
    assert best_pct_item.text() in ("100.00 %", "0.00 %")
