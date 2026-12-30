from typing import Literal

import pytest
from cyclopts import Token
from vskernels import Bicubic, Bilinear, Lanczos, Mitchell, SampleGridModel

from nativeres.cli.components import CropOpt, KernelsOpt, RescaleOpts


def test_kernels_opt_parse_single_and_comma_separated() -> None:
    parsed = KernelsOpt.parse([Token(value="Bilinear, Mitchell"), Token(value="Bicubic(0, 0.5), Lanczos(taps=3)")])
    assert list(parsed) == [Bilinear(), Mitchell(), Bicubic(0, 0.5), Lanczos(taps=3)]


def test_kernels_opt_parse_invalid_raises() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        KernelsOpt.parse([Token(value="NotARealKernel")])


def test_crop_opt_parse_four_tokens() -> None:
    crop = CropOpt.parse([Token(value="2"), Token(value="4"), Token(value="6"), Token(value="8")])
    assert crop == (2, 4, 6, 8)


def test_crop_opt_parse_single_space_separated_token() -> None:
    crop = CropOpt.parse([Token(value="2 4 6 8")])
    assert crop == (2, 4, 6, 8)


@pytest.mark.parametrize(
    "tokens",
    [
        [Token(value="2"), Token(value="4")],
        [Token(value="2 4 6")],
        [Token(value="a"), Token(value="b"), Token(value="c"), Token(value="d")],
    ],
)
def test_crop_opt_parse_invalid(tokens: list[Token]) -> None:
    with pytest.raises(ValueError, match=r"(?i)invalid"):
        CropOpt.parse(tokens)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("edges", SampleGridModel.MATCH_EDGES),
        ("centers", SampleGridModel.MATCH_CENTERS),
        (0, SampleGridModel.MATCH_EDGES),
        (1, SampleGridModel.MATCH_CENTERS),
    ],
)
def test_rescale_opts_resolved_sample_grid_model(
    raw: Literal["centers", "edges", 0, 1], expected: SampleGridModel
) -> None:
    opts = RescaleOpts(sample_grid_model=raw)
    assert opts.resolved_sample_grid_model == expected
