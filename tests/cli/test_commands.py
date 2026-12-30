from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QMainWindow
from pytestqt.qtbot import QtBot
from rich.console import Console

from nativeres.cli import app
from nativeres.plotting import FrequencyPlotWidget, RescalePlotWidget

pytestmark = pytest.mark.vpy("initial-core")


@pytest.fixture
def cli_console() -> Console:
    return Console(width=100, force_terminal=False, highlight=False, color_system=None, legacy_windows=False)


@pytest.fixture
def vpy_upscaled_script() -> Path:
    return Path(__file__).parent / "fixtures" / "upscaled.py"


@pytest.mark.parametrize(
    "tokens",
    [["--help"], ["getnative", "--help"], ["getscaler", "--help"], ["getfreq", "--help"]],
)
def test_cli_help_pages(tokens: list[str], capsys: pytest.CaptureFixture[str], cli_console: Console) -> None:
    with pytest.raises(SystemExit) as exc_info:
        app(tokens, console=cli_console)

    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "Usage:" in out


@pytest.mark.parametrize(
    ("flag", "expected_snippet"),
    [("--show-kernels", "Bilinear()"), ("--show-vskernels", "Bilinear"), ("--show-masks", "Sobel")],
)
def test_cli_meta_helper_flags(flag: str, expected_snippet: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        app.meta([flag])

    assert exc_info.value.code == 0
    assert expected_snippet in capsys.readouterr().err


def test_cli_getscaler_end_to_end(vpy_upscaled_script: Path, capsys: pytest.CaptureFixture[str]) -> None:
    app(
        [
            "getscaler",
            str(vpy_upscaled_script),
            "72",
            "-k",
            "Bicubic(0, 0.5)",
            "-mm",
            "MAE",
            "-t",
            "0.0",
            "--sample-grid-model",
            "edges",
        ],
        result_action="return_value",
    )
    out = capsys.readouterr().err
    assert "Results for frame 0" in out
    assert "192x72" in out
    assert "Bilinear()" in out
    assert "Smallest error archieved by Bilinear()" in out


def test_cli_getscaler_width_mode_and_crop_and_mask(
    vpy_upscaled_script: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    app(
        [
            "getscaler",
            str(vpy_upscaled_script),
            "128",
            "-dm",
            "w",
            "-c",
            "2",
            "2",
            "2",
            "2",
            "-m",
            "Sobel",
            "-mm",
            "MSE",
        ],
        result_action="return_value",
    )
    out = capsys.readouterr().err
    assert "128x108" in out
    assert "MSE" in out


def test_cli_getnative_end_to_end(
    qtbot: QtBot,
    vpy_upscaled_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_windows: list[QMainWindow] = []

    def fake_show(self: QMainWindow) -> None:
        qtbot.addWidget(self)
        captured_windows.append(self)

    monkeypatch.setattr(QMainWindow, "show", fake_show)
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)

    with pytest.raises(SystemExit) as exc_info:
        app(
            [
                "getnative",
                str(vpy_upscaled_script),
                "-rd",
                "70",
                "74",
                "-k",
                "Bilinear",
                "-s",
                "1",
                "-t",
                "0.001",
                "-m",
                "Sobel",
            ],
            result_action="return_value",
        )

    assert exc_info.value.code == 0
    assert len(captured_windows) == 1
    plot = captured_windows[0].centralWidget()
    assert isinstance(plot, RescalePlotWidget)
    assert len(plot.dims) == 5
    assert "Sobel" in plot.chart().title()
    assert "thr=0.001" in plot.chart().title()


def test_cli_getnative_fractional_odd_parity(
    qtbot: QtBot,
    vpy_upscaled_script: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_windows: list[QMainWindow] = []

    def fake_show(self: QMainWindow) -> None:
        qtbot.addWidget(self)
        captured_windows.append(self)

    monkeypatch.setattr(QMainWindow, "show", fake_show)
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)

    with pytest.raises(SystemExit) as exc_info:
        app(
            [
                "getnative",
                str(vpy_upscaled_script),
                "-rd",
                "71",
                "73",
                "-s",
                "0.5",
                "-bp",
                "odd",
                "-dm",
                "height",
            ],
            result_action="return_value",
        )

    assert exc_info.value.code == 0
    assert len(captured_windows) == 1
    plot = captured_windows[0].centralWidget()
    assert isinstance(plot, RescalePlotWidget)
    assert len(plot.dims) == 5


def test_cli_getfreq_end_to_end(qtbot: QtBot, vpy_upscaled_script: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured_windows: list[QMainWindow] = []

    def fake_show(self: QMainWindow) -> None:
        qtbot.addWidget(self)
        captured_windows.append(self)

    monkeypatch.setattr(QMainWindow, "show", fake_show)
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)

    app(["getfreq", str(vpy_upscaled_script), "-cr", "3.0", "-r", "10"], result_action="return_value")

    assert len(captured_windows) == 1
    plot = captured_windows[0].centralWidget()
    assert isinstance(plot, FrequencyPlotWidget)
    assert plot.check_radius == 10


@pytest.mark.parametrize(
    "bad_tokens",
    [
        ["getnative"],
        ["getscaler", "missing.vpy", "72", "-mm", "INVALID"],
        ["getnative", "missing.vpy", "-k", "NotAKernel"],
    ],
)
def test_cli_invalid_arguments_exit_nonzero(bad_tokens: list[str], cli_console: Console) -> None:
    with pytest.raises(SystemExit) as exc_info:
        app(bad_tokens, console=cli_console, error_console=cli_console)

    assert exc_info.value.code != 0
