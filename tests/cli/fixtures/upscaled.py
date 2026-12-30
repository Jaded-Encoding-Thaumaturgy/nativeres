import vapoursynth as vs
from vskernels import Bilinear

core = vs.core

base = core.std.BlankClip(width=128, height=72, length=5, format=vs.GRAY8, color=16)
y = core.zexpr.Expr(base, "X 8 % 4 < Y 8 % 4 < xor 180 40 ? X 3 * Y 5 * + 255 % 0.35 * + 16 235 clamp trunc")
clip = Bilinear().scale(y.resize.Point(format=vs.GRAYS), 192, 108)
clip.resize.Point(format=vs.YUV420P8, matrix_s="709").set_output(0)
