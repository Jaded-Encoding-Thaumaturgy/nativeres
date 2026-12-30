from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pytestqt.qtbot import QtBot
from vskernels import Bilinear
from vsview.testing import PluginTestHarness
from vsview_nativeres.main import NativeResPlugin

if TYPE_CHECKING:
    from tests.conftest import UpscaledClipFactory


@pytest.mark.vpy("no-core")
def test_getfreq_calculate_radius_and_destroy(
    vsview_harness: PluginTestHarness,
    qtbot: QtBot,
    make_upscaled_clip: UpscaledClipFactory,
) -> None:
    with vsview_harness.vs_context():
        vsview_harness.set_clip(make_upscaled_clip(128, 72, 192, 108, kernel=Bilinear))

    plugin = vsview_harness.create_plugin(NativeResPlugin)
    tab = plugin.tab_getfreq

    assert tab.plot is None
    tab.on_calculate_clicked()

    qtbot.waitUntil(lambda: tab.plot is not None, timeout=15_000)
    assert tab.plot is not None
    assert tab.canvas.currentWidget() is tab.plot

    tab.radius_spin.setValue(12)
    assert tab.plot.check_radius == 12

    tab.on_destroy()
    assert tab.plot is None
    assert not tab.calc_timer.isActive()
