import vsview_nativeres
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot
from vsview.testing import assert_valid_plugin_module
from vsview_nativeres.settings import KernelsListEdit


def test_plugin_contract(qapp: QApplication) -> None:
    assert_valid_plugin_module(vsview_nativeres)


def test_kernel_list_edit_widget_validation(qtbot: QtBot) -> None:
    meta = KernelsListEdit(label="Kernels", value_type=str, default_value=["Bilinear()"])
    widget = meta.create_widget()
    qtbot.addWidget(widget)
    widget.set_values(["Bilinear()"])

    widget.validate_text("Bicubic(0, 0.5)")
    assert widget.get_values() == ["Bilinear()", "Bicubic(0, 0.5)"]

    widget.validate_text("DefinitelyNotAKernel")
    assert widget.get_values() == ["Bilinear()", "Bicubic(0, 0.5)"]
