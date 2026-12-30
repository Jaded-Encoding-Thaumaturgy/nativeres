from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from jetpytools import CustomValueError
from vskernels import BicubicSharp, Bilinear, ComplexKernel, Lanczos, Mitchell
from vsmasktools import Sobel

from nativeres import get_dct_distribution, get_descale_error, getnative, getscaler
from nativeres.funcs import MetricMode, ResolutionFrac

if TYPE_CHECKING:
    from tests.conftest import TexturedClipFactory, UpscaledClipFactory

pytestmark = pytest.mark.vpy("initial-core")


def test_get_descale_error_matches_true_resolution_and_kernel(make_upscaled_clip: UpscaledClipFactory) -> None:
    clip = make_upscaled_clip(native_width=128, native_height=72, target_width=192, target_height=108, kernel=Bilinear)

    err_true = get_descale_error(clip, 0, 128, 72, Bilinear)
    err_wrong_dim = get_descale_error(clip, 0, 128, 80, Bilinear)
    err_wrong_kernel = get_descale_error(clip, 0, 128, 72, Lanczos(taps=4))

    assert err_true < err_wrong_dim
    assert err_true < err_wrong_kernel


@pytest.mark.parametrize("metric_mode", ["MAE", "MSE", "RMSE"])
def test_get_descale_error_metric_modes(metric_mode: MetricMode, make_upscaled_clip: UpscaledClipFactory) -> None:
    clip = make_upscaled_clip(native_width=128, native_height=72, target_width=192, target_height=108, kernel=Bilinear)

    err_true = get_descale_error(clip, 0, 128, 72, Bilinear, metric_mode=metric_mode)
    err_wrong = get_descale_error(clip, 0, 128, 80, Bilinear, metric_mode=metric_mode)

    assert err_true >= 0.0
    assert err_true < err_wrong


@pytest.mark.parametrize("metric_mode", ["MAE", "MSE", "RMSE"])
def test_get_descale_error_threshold(metric_mode: MetricMode, make_upscaled_clip: UpscaledClipFactory) -> None:
    clip = make_upscaled_clip(native_width=128, native_height=72, target_width=192, target_height=108, kernel=Bilinear)

    err_no_thr = get_descale_error(clip, 0, 128, 80, Bilinear, metric_mode=metric_mode, threshold=0.0)
    err_with_thr = get_descale_error(clip, 0, 128, 80, Bilinear, metric_mode=metric_mode, threshold=0.5)
    err_full_thr = get_descale_error(clip, 0, 128, 80, Bilinear, metric_mode=metric_mode, threshold=1.0)

    assert err_no_thr > 0.0
    assert err_with_thr <= err_no_thr
    assert err_full_thr == pytest.approx(0.0)


@pytest.mark.parametrize("bad_threshold", [-0.01, math.nan, math.inf, -math.inf, True, False])
def test_invalid_threshold_raises(bad_threshold: float, make_textured_clip: TexturedClipFactory) -> None:
    clip = make_textured_clip(width=64, height=64)

    with pytest.raises(CustomValueError):
        get_descale_error(clip, 0, 48, 48, Bilinear, threshold=bad_threshold)

    with pytest.raises(CustomValueError):
        getnative(clip, 0, [(48, 48)], Bilinear, threshold=bad_threshold)

    with pytest.raises(CustomValueError):
        getscaler(clip, 0, 48, 48, Bilinear, threshold=bad_threshold)


@pytest.mark.parametrize("borders_aware", [True, False, 4, (4, 4, 2, 2)])
def test_get_descale_error_options(
    borders_aware: bool | int | tuple[int, int, int, int],
    make_upscaled_clip: UpscaledClipFactory,
) -> None:
    clip = make_upscaled_clip(native_width=128, native_height=72, target_width=192, target_height=108, kernel=Mitchell)

    err = get_descale_error(
        clip,
        0,
        128.0,
        72.0,
        Mitchell,
        base_width=128,
        base_height=72,
        crop=(2, 2, 2, 2),
        shift=(0.0, 0.0),
        mask=Sobel,
        borders_aware=borders_aware,
    )
    assert err >= 0.0


def test_getnative_finds_true_height_and_reports_progress(make_upscaled_clip: UpscaledClipFactory) -> None:
    clip = make_upscaled_clip(native_width=128, native_height=72, target_width=192, target_height=108, kernel=Bilinear)
    candidate_heights = [68, 70, 72, 74, 76]
    dims = [(128, h) for h in candidate_heights]

    progress_events: list[tuple[int, int]] = []
    results = getnative(
        clip,
        0,
        dims,
        Bilinear,
        progress_cb=lambda cur, tot: progress_events.append((cur, tot)),
    )

    assert len(results) == len(candidate_heights)
    assert [r.dim for r in results] == [ResolutionFrac(128, h) for h in candidate_heights]

    best = min(results, key=lambda r: r.error)
    assert best.dim.height == 72

    assert progress_events[0] == (0, len(candidate_heights))
    assert progress_events[-1] == (len(candidate_heights) - 1, len(candidate_heights))


def test_getnative_fractional_with_base_dims_and_mask(make_upscaled_clip: UpscaledClipFactory) -> None:
    clip = make_upscaled_clip(
        native_width=128,
        native_height=72,
        target_width=192,
        target_height=108,
        kernel=Bilinear,
    )
    dims: list[tuple[float | tuple[float, int], float | tuple[float, int]]] = [
        ((127.5, 128), (71.5, 72)),
        ((128.0, 128), (72.0, 72)),
        ((128.5, 130), (72.5, 74)),
    ]

    results = getnative(clip, 0, dims, Bilinear, mask=Sobel)
    assert len(results) == 3
    assert results[0].dim == ResolutionFrac(127.5, 71.5, 128, 72)
    assert results[2].dim == ResolutionFrac(128.5, 72.5, 130, 74)
    assert all(math.isfinite(r.error) for r in results)


def test_getscaler_ranks_true_kernel_best_and_deduplicates(make_upscaled_clip: UpscaledClipFactory) -> None:
    clip = make_upscaled_clip(
        native_width=128,
        native_height=72,
        target_width=192,
        target_height=108,
        kernel=Mitchell,
    )
    kernels: list[ComplexKernel] = [Bilinear(), Mitchell(), Mitchell(), BicubicSharp(), Lanczos(taps=3)]

    results = getscaler(clip, 0, 128, 72, kernels)

    # Mitchell() passed twice should be deduplicated
    assert len(results) == 4

    best = min(results, key=lambda r: r.error)
    assert best.kernel == Mitchell()


def test_getscaler_single_kernel(make_upscaled_clip: UpscaledClipFactory) -> None:
    clip = make_upscaled_clip(native_width=128, native_height=72, target_width=192, target_height=108, kernel=Bilinear)
    results = getscaler(clip, 0, 128, 72, Bilinear)
    assert len(results) == 1
    assert results[0].kernel == Bilinear()


@pytest.mark.parametrize("cull_rate", [3.0, 0.0])
def test_get_dct_distribution(cull_rate: float, make_textured_clip: TexturedClipFactory) -> None:
    clip = make_textured_clip(width=192, height=108)
    dct_h, dct_v = get_dct_distribution(clip, 0, cull_rate=cull_rate)

    assert dct_h.ndim == 1
    assert dct_v.ndim == 1
    assert dct_h.size > 0
    assert dct_v.size > 0
    assert np.all(np.isfinite(dct_h))
    assert np.all(np.isfinite(dct_v))
    assert np.all(dct_h >= 0.0)
    assert np.all(dct_v >= 0.0)
