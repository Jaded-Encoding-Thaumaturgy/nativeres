from pathlib import Path

import pytest
from jetpytools import CustomValueError, SPath
from vssource import BestSource

from nativeres.cli.helpers import (
    get_all_idx,
    get_videonode_from_input,
    resolve_dimension,
    resolve_dimension_mode,
    resolve_idx,
)


def test_resolve_dimension() -> None:
    val_int = resolve_dimension("720")
    assert val_int == 720
    assert isinstance(val_int, int)

    val_int_dot = resolve_dimension("720.0")
    assert val_int_dot == 720
    assert isinstance(val_int_dot, int)

    val_float = resolve_dimension("720.5")
    assert val_float == pytest.approx(720.5)
    assert isinstance(val_float, float)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("h", "height"), ("height", "height"), ("w", "width"), ("width", "width")],
)
def test_resolve_dimension_mode(raw: str, expected: str) -> None:
    assert resolve_dimension_mode(raw) == expected


def test_resolve_dimension_mode_invalid() -> None:
    with pytest.raises(ValueError, match="Unknown dimension"):
        resolve_dimension_mode("depth")


@pytest.mark.vpy("initial-core")
def test_get_all_idx_and_resolve_idx() -> None:
    indexers = get_all_idx()
    assert len(indexers) > 0
    assert indexers == sorted(indexers)
    assert "bestsource" in indexers

    idx = resolve_idx("bestsource")
    assert isinstance(idx, BestSource)


def test_get_videonode_from_input_missing_file(tmp_path: Path) -> None:
    missing = SPath(tmp_path / "does_not_exist.vpy")
    with pytest.raises(ValueError, match="doesn't exist"):
        get_videonode_from_input(missing, BestSource())


@pytest.mark.vpy("initial-core")
def test_get_videonode_from_input_vpy_script(tmp_path: Path) -> None:
    script = tmp_path / "sample.vpy"
    script.write_text(
        "import vapoursynth as vs\n"
        "vs.core.std.BlankClip(width=64, height=48, format=vs.YUV420P8, length=5).set_output(0)\n"
        "vs.core.std.BlankClip(width=96, height=54, format=vs.YUV420P8, length=5).set_output(1)\n",
        encoding="utf-8",
    )

    clip0 = get_videonode_from_input(SPath(script), BestSource())
    assert (clip0.width, clip0.height) == (64, 48)

    clip1 = get_videonode_from_input(SPath(script), BestSource(), output=1)
    assert (clip1.width, clip1.height) == (96, 54)


@pytest.mark.vpy("initial-core")
def test_get_videonode_from_input_non_video_output_raises(tmp_path: Path) -> None:
    script = tmp_path / "audio_only.vpy"
    script.write_text("import vapoursynth as vs\nvs.core.std.BlankAudio(length=4800).set_output(0)\n", encoding="utf-8")

    with pytest.raises(CustomValueError):
        get_videonode_from_input(SPath(script), BestSource(), output=0)
