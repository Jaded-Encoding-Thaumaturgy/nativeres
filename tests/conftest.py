from typing import Protocol

import pytest
import vapoursynth as vs
from vskernels import Bilinear, ComplexKernelLike, Kernel


class TexturedClipFactory(Protocol):
    def __call__(
        self,
        width: int = 128,
        height: int = 72,
        length: int = 10,
        fmt: vs.PresetVideoFormat = vs.YUV420P8,
    ) -> vs.VideoNode: ...


class UpscaledClipFactory(Protocol):
    def __call__(
        self,
        native_width: int = 128,
        native_height: int = 72,
        target_width: int = 192,
        target_height: int = 108,
        kernel: ComplexKernelLike = Bilinear,
        length: int = 10,
        fmt: vs.PresetVideoFormat = vs.YUV420P8,
    ) -> vs.VideoNode: ...


def _make_textured_clip(
    width: int = 128,
    height: int = 72,
    length: int = 10,
    fmt: vs.PresetVideoFormat = vs.YUV420P8,
) -> vs.VideoNode:
    """Create a fast synthetic clip with rich horizontal and vertical edges for descale/DCT tests."""
    core = vs.core
    base = core.std.BlankClip(width=width, height=height, length=length, format=vs.GRAY8, color=16)
    y_plane = core.zexpr.Expr(base, "X 8 % 4 < Y 8 % 4 < xor 180 40 ? X 3 * Y 5 * + 255 % 0.35 * + 16 235 clamp trunc")
    if fmt == vs.GRAY8:
        return y_plane
    if fmt == vs.GRAYS:
        return y_plane.resize.Point(format=vs.GRAYS)
    return y_plane.resize.Point(format=fmt, matrix_s="709").std.SetFrameProps(_Matrix=1, _Transfer=1, _Primaries=1)


def _make_upscaled_clip(
    native_width: int = 128,
    native_height: int = 72,
    target_width: int = 192,
    target_height: int = 108,
    kernel: ComplexKernelLike = Bilinear,
    length: int = 10,
    fmt: vs.PresetVideoFormat = vs.YUV420P8,
) -> vs.VideoNode:
    """Create a synthetic textured clip upscaled from `(native_width, native_height)` using `kernel`."""
    src = _make_textured_clip(width=native_width, height=native_height, length=length, fmt=vs.GRAYS)
    upscaled = Kernel.ensure_obj(kernel).scale(src, target_width, target_height)
    if fmt == vs.GRAYS:
        return upscaled
    return upscaled.resize.Point(format=fmt, matrix_s="709").std.SetFrameProps(_Matrix=1, _Transfer=1, _Primaries=1)


@pytest.fixture
def make_textured_clip() -> TexturedClipFactory:
    return _make_textured_clip


@pytest.fixture
def make_upscaled_clip() -> UpscaledClipFactory:
    return _make_upscaled_clip
