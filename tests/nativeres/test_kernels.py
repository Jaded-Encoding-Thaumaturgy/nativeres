import pytest
from vskernels import Bicubic, Bilinear, ComplexKernel, Lanczos, Mitchell

from nativeres.funcs import resolve_kernel


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("Bilinear", Bilinear()),
        ("  Bilinear()  ", Bilinear()),
        ("Mitchell", Mitchell()),
        ("Bicubic(0, 0.5)", Bicubic(0, 0.5)),
        ("Bicubic(b=0, c=0.5)", Bicubic(b=0, c=0.5)),
        ("Lanczos(taps=3)", Lanczos(taps=3)),
        ("Lanczos(4)", Lanczos(4)),
    ],
)
def test_resolve_kernel_valid(spec: str, expected: ComplexKernel) -> None:
    assert resolve_kernel(spec) == expected


@pytest.mark.parametrize("bad_spec", ["", "123Invalid", "NotAKernelName", "Bilinear(foo)"])
def test_resolve_kernel_invalid_default_exc(bad_spec: str) -> None:
    with pytest.raises((ValueError, SyntaxError)):
        resolve_kernel(bad_spec)


def test_resolve_kernel_custom_exc_type() -> None:
    class CustomParseError(Exception):
        pass

    with pytest.raises(CustomParseError):
        resolve_kernel("123bad", exc_type=CustomParseError)

    with pytest.raises(ValueError, match="DefinitelyNotAKernel"):
        resolve_kernel("DefinitelyNotAKernel", exc_type=CustomParseError)
