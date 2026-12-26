"""AVX2 rgb24 -> RGB kernels against the libswscale pass they replace.

When the encoder does not resize, rgb24 into another RGB layout (bgra for
bmp, gbrp10le for r210/dpx, gbrpf32le for exr, rgb48le for 16-bit dpx, ...)
runs a byte-exact AVX2 kernel instead of sws_scale
(include/Nelux/conversion/cpu/RgbToRgbAvx2.hpp). Each case runs the real
converter twice through a test hook, once allowed to use the kernel and once
held on sws_scale, and compares every visible byte.

On an AVX2 x86-64 CPU every supported case must also report that the kernel
ran. If that fails after an FFmpeg pin bump, the kernels are deliberately off
(swscaleIsVerifiedVersion); re-prove them before bumping it.
"""

from __future__ import annotations

import os
import platform
import random
import zlib

import numpy as np
import pytest
import torch

import nelux  # noqa: F401  (loads the in-tree extension)
from nelux import _nelux

DESTINATIONS = [
    "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "rgb0", "bgr0", "0rgb", "0bgr",
    "gbrp", "gbrap",
    "gbrp9le", "gbrp10le", "gbrp12le", "gbrp14le",
    "gbrp16le", "gbrpf32le", "rgb48le",
]

# (width, height, align): tiny, odd, below and past every vector width.
GEOMETRIES = [(1, 1, 1), (2, 3, 32), (15, 5, 1), (17, 9, 64), (35, 19, 1), (642, 362, 64)]


def _kernel_expected() -> bool:
    if os.environ.get("NELUX_DISABLE_SIMD_RGB2RGB"):
        return False
    if platform.machine().lower() not in ("amd64", "x86_64"):
        return False
    return torch.backends.cpu.get_cpu_capability() in ("AVX2", "AVX512")


def _source(w: int, h: int, seed: int) -> bytes:
    buf = bytearray(random.Random(seed).randbytes(w * h * 3))
    # Black, white and gray stripes in the noise.
    row = w * 3
    for y in range(0, h, 3):
        fill = (0x00, 0xFF, 0x80)[(y // 3) % 3]
        buf[y * row:y * row + row // 2] = bytes([fill]) * (row // 2)
    return bytes(buf)


def _convert(src: bytes, dfmt: str, w: int, h: int, simd: bool, align: int) -> tuple[bytes, bool]:
    return _nelux._convert_rgb_to_yuv(src, "rgb24", dfmt, w, h, 2, 0, simd, align)


@pytest.mark.parametrize("dfmt", DESTINATIONS)
def test_kernel_matches_swscale(dfmt: str) -> None:
    expect_kernel = _kernel_expected()
    for w, h, align in GEOMETRIES:
        src = _source(w, h, seed=zlib.crc32(f"{dfmt}{w}x{h}".encode()))
        ref, ref_simd = _convert(src, dfmt, w, h, False, align)
        out, used = _convert(src, dfmt, w, h, True, align)
        assert not ref_simd
        assert used == expect_kernel, f"{dfmt} {w}x{h}"
        assert out == ref, f"rgb24->{dfmt} {w}x{h} differs"


@pytest.mark.parametrize("simd", [True, False])
@pytest.mark.parametrize("dfmt,dtype,top", [
    ("gbrp9le", "<u2", 511), ("gbrp10le", "<u2", 1023), ("gbrp12le", "<u2", 4095),
    ("gbrp14le", "<u2", 16383), ("gbrp16le", "<u2", 65535), ("gbrp16be", ">u2", 65535),
    ("gbrpf32le", "<f4", 1), ("gbrpf32be", ">f4", 1), ("gbrapf32le", "<f4", 1),
    ("rgb48le", "<u2", 65535), ("rgba64le", "<u2", 65535)])
def test_deeper_rgb_spans_the_whole_range(dfmt: str, dtype: str, top: int, simd: bool) -> None:
    """Every 8-bit level is that part of the deeper format's full scale:
    libswscale alone takes rgb24 there through limited-range YUV, white as
    1020 of 1023."""
    levels = np.arange(256, dtype=np.uint8)
    rgb = np.stack([levels, levels[::-1], np.roll(levels, 7)], 1)
    out, _ = _convert(rgb.tobytes(), dfmt, 256, 1, simd, 32)
    got = np.frombuffer(out, dtype).astype(float)
    if dfmt.startswith("gbr"):
        got = got.reshape(-1, 256)[[2, 0, 1]].T
    else:
        got = got.reshape(256, -1)[:, :3]
    want = rgb.astype(float) * 257 / 65535 * top
    assert np.abs(got - want).max() <= (1 if top > 1 else 1e-6)
    assert np.array_equal(got[rgb == 255], np.full(3, float(top)))
    assert not got[rgb == 0].any()


@pytest.mark.parametrize("dfmt", ["gbrap16le", "x2rgb10le", "rgb555le", "gray", "bgr8"])
def test_unsupported_stays_on_swscale(dfmt: str) -> None:
    w, h = 35, 19
    src = _source(w, h, seed=7)
    ref, _ = _convert(src, dfmt, w, h, False, 32)
    out, used = _convert(src, dfmt, w, h, True, 32)
    assert not used
    assert out == ref


def test_kill_switch(monkeypatch) -> None:
    monkeypatch.setenv("NELUX_DISABLE_SIMD_RGB2RGB", "1")
    src = _source(35, 19, seed=3)
    out, used = _convert(src, "gbrp10le", 35, 19, True, 32)
    ref, _ = _convert(src, "gbrp10le", 35, 19, False, 32)
    assert not used
    assert out == ref
