from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from PySide6.QtCharts import QChart
from PySide6.QtGui import QColor
from pytestqt.qtbot import QtBot
from vskernels import Bilinear, Mitchell
from vsview.testing import PluginTestHarness
from vsview_nativeres.main import NativeResPlugin

if TYPE_CHECKING:
    from tests.conftest import UpscaledClipFactory


@pytest.mark.vpy("no-core")
def test_plugin_voutput_change_and_global_settings_hooks(
    vsview_harness: PluginTestHarness,
    qtbot: QtBot,
    make_upscaled_clip: UpscaledClipFactory,
) -> None:
    with vsview_harness.vs_context():
        vsview_harness.set_clip(make_upscaled_clip(128, 72, 192, 108, kernel=Bilinear))

    plugin = vsview_harness.create_plugin(NativeResPlugin)

    # Switching to a larger clip updates spinbox limits
    with vsview_harness.vs_context():
        vsview_harness.set_clip(make_upscaled_clip(160, 90, 240, 136, kernel=Bilinear))

    qtbot.waitUntil(lambda: plugin.tab_getnative.range_max_spin_h.maximum() == 136, timeout=5_000)
    assert plugin.tab_getscaler.target_dimension.maximum() == pytest.approx(136.0)

    # Compute a freq plot so theme/color updates exercise active plots
    plugin.tab_getfreq.on_calculate_clicked()
    qtbot.waitUntil(lambda: plugin.tab_getfreq.plot is not None, timeout=15_000)

    # Global settings change: kernels + chart_theme + frequency colors
    plugin.update_global_settings(
        kernels=[Mitchell()],
        chart_theme="Dark",
        frequency_width_color=QColor("#112233"),
        frequency_height_color=QColor("#445566"),
    )
    vsview_harness.emit_global_settings_changed()

    assert plugin.tab_getnative.kernels_cb.count() == 1
    assert plugin.tab_getnative.kernels_cb.itemText(0) == Mitchell().pretty_string
    assert plugin.tab_getfreq.plot is not None
    assert plugin.tab_getfreq.plot.chart().theme() == QChart.ChartTheme.ChartThemeDark


@pytest.mark.vpy("no-core")
def test_plugin_visibility_gating_playback_and_shortcuts(
    vsview_harness: PluginTestHarness,
    qtbot: QtBot,
    make_upscaled_clip: UpscaledClipFactory,
) -> None:
    vsview_harness.visibility_gating = True
    with vsview_harness.vs_context():
        vsview_harness.set_clip(make_upscaled_clip(128, 72, 192, 108, kernel=Bilinear))

    plugin = vsview_harness.create_plugin(NativeResPlugin, show=True)

    # Start a freq plot so frame display / hide / playback hooks interact with calc_timer
    plugin.tab_getfreq.on_calculate_clicked()
    qtbot.waitUntil(lambda: plugin.tab_getfreq.plot is not None, timeout=15_000)

    vsview_harness.set_frame(2)
    assert plugin.tab_getfreq.calc_timer.isActive()

    vsview_harness.hide_plugin(plugin)
    assert not plugin.tab_getfreq.calc_timer.isActive()

    vsview_harness.show_plugin(plugin)
    vsview_harness.start_playback()
    vsview_harness.stop_playback()

    # Shortcuts
    plugin.tab_getnative.range_min_spin_h.setValue(60)
    plugin._shortcut_reset_controls()
    assert plugin.tabs.currentWidget() is plugin.tab_getnative
    assert plugin.tab_getnative.settings.local_.getnative.last_min_h_range is None

    plugin.tabs.setCurrentWidget(plugin.tab_getfreq)
    assert plugin.tab_getfreq.plot is not None
    plugin.tab_getfreq.plot.chart().zoom(1.5)
    plugin._shortcut_reset_zoom()
    assert plugin.tab_getfreq.plot.axis_x_h.max() == pytest.approx(plugin.tab_getfreq.plot.initial_xh_range[1])
