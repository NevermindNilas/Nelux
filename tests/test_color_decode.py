"""Colours and memory safety of the CPU decode paths.

Every expectation is computed from the sample values written into the fixture
and the definition of the format, not taken from another run of Nelux. Cases
that used to write past a buffer or end the process run in a child process.
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

import nelux
from nelux import VideoReader

_REPO = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


def _ffmpeg(*args, data=None):
    env = dict(os.environ)
    libs = _REPO / "external" / "ffmpeg" / "lib"
    if os.name != "nt" and libs.is_dir():
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(libs), *filter(None, [env.get("LD_LIBRARY_PATH")])])
    done = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)],
                          input=data, capture_output=True, env=env)
    message = done.stderr.decode(errors="replace")
    if "Unknown encoder" in message:
        pytest.skip(message.strip().splitlines()[0])
    assert done.returncode == 0, message
    return done.stdout


def _raw(path, fmt, width, height, data, *output, frames=1):
    """Write raw samples to @path; rawvideo in NUT unless told otherwise."""
    if str(path).endswith(".nut"):
        frames = max(frames, 3)  # a single frame has no frame rate there
    _ffmpeg("-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{width}x{height}", "-r", "25", "-i", "-",
            *(output or ("-c:v", "rawvideo")), path, data=bytes(data) * frames)
    return str(path)


def _yuv420(width, height, codes, dtype=np.uint8):
    chroma = ((width + 1) // 2) * ((height + 1) // 2)
    return b"".join(np.full(n, c, dtype).tobytes()
                    for n, c in zip((width * height, chroma, chroma), codes))


def _solid(path, fmt, yuv, *output, size=(64, 64), frames=1, dtype=np.uint8):
    return _raw(path, fmt, *size, _yuv420(*size, yuv, dtype), *output, frames=frames)


def _tags(space="unknown", rng="unknown", *more):
    # The filter, because the CLI takes the input's tags otherwise.
    vf = f"setparams=colorspace={space}:range={rng}" + "".join(f":{m}" for m in more)
    return ("-vf", vf, "-c:v", "ffv1")


def _u8(frame):
    a = np.asarray(frame)
    return a.astype(np.float64) / 257 if a.dtype == np.uint16 else a.astype(np.float64)


def _outputs(path, **kwargs):
    """First frame through every way of getting one, as 0..255 floats."""
    reader = lambda **more: VideoReader(path, **{**kwargs, **more})  # noqa: E731
    return {
        "iterate": _u8(next(iter(reader()))),
        "no workers": _u8(next(iter(reader(convert_workers=0)))),
        "frame_at": _u8(reader().frame_at(0.0)),
        "batch": _u8(reader().decode_batch([0])[0]),
        "approximate": _u8(reader(seek_mode="approximate").decode_batch([0])[0]),
        "8 bit": _u8(next(iter(reader(force_8bit=True)))),
    }


def _child(code, *args, env=None):
    prelude = f"import sys; sys.path.insert(0, {str(_REPO)!r}); import torch, nelux\n"
    if hasattr(os, "add_dll_directory"):
        prelude = (f"import os; os.add_dll_directory({str(_REPO / 'external/ffmpeg/bin')!r})\n"
                   + prelude)
    done = subprocess.run([sys.executable, "-c", prelude + textwrap.dedent(code), *map(str, args)],
                          capture_output=True, text=True, timeout=120,
                          env={**os.environ, **(env or {})})
    assert done.returncode == 0, f"rc {done.returncode}: {done.stderr[-600:]}"
    return done.stdout


# --- Buffers -----------------------------------------------------------------

@pytest.mark.parametrize("width,fmt", [(360, "yuv420p"), (426, "yuv420p"), (1080, "yuv420p"),
                                       (360, "yuv422p")])
def test_batch_frames_do_not_spill_into_each_other(tmp_path, width, fmt):
    """swscale stores past the last row at these widths, 1080x1920 included."""
    clip = tmp_path / "portrait.mkv"
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=s={width}x64:r=25", "-frames:v", "4",
            "-vf", f"negate,format={fmt}", "-c:v", "ffv1", clip)
    frames = torch.stack([f.clone() for f in VideoReader(str(clip))])
    batch = VideoReader(str(clip)).decode_batch([3, 2, 1, 0])
    assert torch.equal(batch, frames.flip(0))


def test_random_access_does_not_write_past_the_frame(tmp_path):
    clip = tmp_path / "portrait.mkv"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=360x640:r=25", "-frames:v", "8",
            "-vf", "format=yuv420p", "-c:v", "libx264", "-qp", "0", clip)
    _child("""
        r = nelux.VideoReader(sys.argv[1])
        for k in range(200):
            x = r.frame_at((k % 8) / 25)
            y = [bytearray(100) for _ in range(50)]
    """, clip)


def test_a_stream_that_changes_keeps_the_opened_shape_and_depth(tmp_path):
    """A frame of another size or depth is converted, on every path."""
    def part(name, size, fmt):
        out = tmp_path / name
        _ffmpeg("-f", "lavfi", "-i", f"color=red:s={size}:r=25", "-frames:v", "20",
                "-vf", f"format={fmt}", "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
                "-bf", "0", "-g", "10", out)
        return out.read_bytes()

    small, big = part("a.h264", "128x64", "yuv420p"), part("b.h264", "256x128", "yuv420p")
    deep = part("c.h264", "128x64", "yuv420p10le")
    for name, first, second in (("grow", small, big), ("shrink", big, small),
                                ("deeper", small, deep), ("shallower", deep, small)):
        joined = tmp_path / f"{name}.h264"
        joined.write_bytes(first + second)
        _ffmpeg("-fflags", "+genpts", "-r", "25", "-i", joined, "-c", "copy",
                tmp_path / f"{name}.mkv")
    _child("""
        import numpy as np
        for name, shape, dtype in (("grow", (64, 128, 3), "uint8"), ("shrink", (128, 256, 3), "uint8"),
                                   ("deeper", (64, 128, 3), "uint8"),
                                   ("shallower", (64, 128, 3), "uint16")):
            R = lambda **k: nelux.VideoReader(f"{sys.argv[1]}/{name}.mkv", **k)
            got = {
                "iterate": [f.clone() for f in R()],
                "workers": [f.clone() for f in R(convert_workers=0)],
                "prefetch": [f.clone() for f in R(prefetch=True)],
                "index": [R()[i].clone() for i in (0, 39)],
                "batch": list(R().decode_batch([0, 39])),
            }
            for path, frames in got.items():
                for f in (frames[0], frames[-1]):
                    a = f.numpy()
                    assert a.shape == shape and str(a.dtype) == dtype, (name, path, a.shape, a.dtype)
                    a = a.astype(float) / (257 if dtype == "uint16" else 1)
                    assert abs(a - np.array([254.0, 0, 0])).max() <= 2, (name, path, a[0, 0], a[-1, -1])
    """, tmp_path)


def test_a_format_swscale_cannot_read_raises(tmp_path):
    clip = _raw(tmp_path / "packed.nut", "rgb4", 64, 64, b"\x5a" * (64 * 32))
    out = _child("""
        for kwargs in ({}, {"convert_workers": 0}, {"prefetch": True}):
            try:
                for f in nelux.VideoReader(sys.argv[1], force_8bit=True, **kwargs): pass
                print("no error")
            except RuntimeError as e:
                print("raised", "rgb4" in str(e))
    """, clip)
    assert out.splitlines() == ["raised True"] * 3


@pytest.mark.parametrize("width", [1, 2, 7, 15, 17])
def test_tiny_frames(tmp_path, width):
    clip = _solid(tmp_path / "t.nut", "yuv420p", (81, 90, 240), size=(width, 6))
    for path, frame in _outputs(clip).items():
        assert frame.shape == (6, width, 3)
        assert np.abs(frame - [254, 0, 0]).max() <= 2, path


# --- Gray --------------------------------------------------------------------

_CODES = np.array([0, 16, 128, 235, 255])


def _gray_row(fmt):
    """Sixteen columns of each code, at the format's depth."""
    codes = np.repeat(_CODES, 16)
    if fmt == "gray":
        return np.tile(codes.astype(np.uint8), (16, 1))
    if fmt == "ya8":
        return np.tile(np.stack([codes, np.full_like(codes, 255)], -1).astype(np.uint8), (16, 1, 1))
    if fmt == "grayf32le":
        return np.tile((codes / 255).astype("<f4"), (16, 1))
    bits = int(fmt[4:6])
    full = np.round(codes / 255 * ((1 << bits) - 1)).astype("<u2")
    return np.tile(full.astype(">u2") if fmt.endswith("be") else full, (16, 1))


@pytest.mark.parametrize("color_format", ["rgb", "gray"])
@pytest.mark.parametrize("fmt,output", [
    ("gray16le", ("-c:v", "tiff", "-update", "1", "s.tif")),
    ("gray16be", ("-c:v", "pgm", "-update", "1", "s.pgm")),
    ("gray16le", ("-c:v", "rawvideo", "s.nut")),
    ("gray10le", ("-c:v", "rawvideo", "s.nut")),
    ("grayf32le", ("-c:v", "pfm", "-update", "1", "s.pfm")),
    ("ya8", ("-c:v", "tiff", "-update", "1", "s.tif")),
    ("gray", ("-c:v", "tiff", "-update", "1", "s.tif")),
])
def test_untagged_gray_is_full_range(tmp_path, fmt, output, color_format):
    """Black and white were crushed to 16..235 at 16 bits, or only when resized."""
    clip = _raw(tmp_path / output[-1], fmt, 80, 16, _gray_row(fmt).tobytes(), *output[:-1])
    for kwargs in ({}, {"resize": (160, 32)}):
        for path, frame in _outputs(clip, color_format=color_format, **kwargs).items():
            step = frame.shape[1] // 5
            got = frame[frame.shape[0] // 2, step // 2::step, 0]
            assert np.abs(got - _CODES).max() <= 1.01, (path, kwargs, got)


@pytest.mark.parametrize("color_format", ["rgb", "rgba", "gray"])
@pytest.mark.parametrize("fmt", ["gray", "gray10le", "gray16le"])
def test_gray_tagged_limited_is_expanded(tmp_path, fmt, color_format):
    """Whether it was depended on the depth, the output and the matrix tag."""
    clip = _raw(tmp_path / "tv.mkv", fmt, 80, 16, _gray_row(fmt).tobytes(), *_tags("bt709", "tv"))
    want = np.clip((_CODES - 16) * 255 / 219, 0, 255)
    for kwargs in ({}, {"resize": (160, 32)}):
        for path, frame in _outputs(clip, color_format=color_format, **kwargs).items():
            step = frame.shape[1] // 5
            got = frame[frame.shape[0] // 2, step // 2::step]
            # swscale's 16-bit white, when it resizes, is 254 of 255.
            limit = 1.3 if kwargs else 0.6
            assert np.abs(got[:, 0] - want).max() <= limit, (path, kwargs, got[:, 0])
            if color_format == "rgba":
                assert (got[:, 3] == 255).all()


@pytest.mark.parametrize("fmt,bits", [("gray", 8), ("gray10le", 10), ("gray12le", 12),
                                      ("gray16le", 16)])
def test_limited_gray_is_expanded_exactly(tmp_path, fmt, bits):
    codes = np.arange(65536).reshape(256, 256) & (1 << bits) - 1
    clip = _raw(tmp_path / "tv.mkv", fmt, 256, 256,
                codes.astype(np.uint8 if bits == 8 else "<u2").tobytes(), *_tags("bt709", "tv"))
    for eight in (False, True):
        top, span = 255 if eight or bits == 8 else 65535, 219 << bits - 8
        want = (((codes - (16 << bits - 8)) * top * 2 + span) // (2 * span)).clip(0, top)
        for color_format, channels in (("gray", 1), ("rgb", 3), ("rgba", 4)):
            frame = VideoReader(clip, color_format=color_format, force_8bit=eight)[0].numpy()
            assert (frame[..., :min(channels, 3)] == want[..., None]).all()
            assert channels < 4 or (frame[..., 3] == top).all()


@pytest.mark.parametrize("name,rng", [("g.avi", "unknown"), ("g.mkv", "unknown"),
                                      ("g.mkv", "pc"), ("g.mkv", "tv")])
def test_magicyuv_gray_has_the_range_of_the_container(tmp_path, name, rng):
    """FFmpeg's decoder flags every such frame as limited."""
    clip = _raw(tmp_path / name, "gray", 80, 16, _gray_row("gray").tobytes(),
                *_tags(rng=rng)[:2], "-c:v", "magicyuv")
    want = np.clip((_CODES - 16) * 255 / 219, 0, 255) if rng == "tv" else _CODES
    for color_format in ("rgb", "gray"):
        for path, frame in _outputs(clip, color_format=color_format).items():
            assert np.abs(frame[8, 8::16, 0] - want).max() <= 0.6, (path, frame[8, 8::16, 0])


@pytest.mark.parametrize("space,fmt", [("bt470bg", "yuv420p"), ("unknown", "yuv420p"),
                                       ("bt2020nc", "yuv420p10le"), ("bt709", "yuv420p")])
def test_gray_output_is_the_luma_of_a_yuv_source(tmp_path, monkeypatch, space, fmt):
    """It went through RGB and came back weighted with BT.709, whatever the source."""
    deep = fmt.endswith("10le")
    y, u, v = (81, 90, 240)
    clip = _solid(tmp_path / "y.mkv", fmt, [c << 2 if deep else c for c in (y, u, v)],
                  *_tags(space, "tv"), dtype="<u2" if deep else np.uint8)
    want = (y - 16) * 255 / 219
    for fast in (False, True):
        if fast:
            monkeypatch.setenv("NELUX_ENABLE_YUV_GRAY_FAST", "1")
        for kwargs in ({}, {"resize": (32, 32)}):
            for path, frame in _outputs(clip, color_format="gray", **kwargs).items():
                assert np.abs(frame - want).max() <= 1.01, (fast, path, kwargs, frame[9, 9])


def test_gray_output_of_an_rgb_source_uses_bt601_weights(tmp_path):
    clip = _raw(tmp_path / "green.nut", "rgb24", 64, 64, bytes([0, 255, 0]) * 64 * 64)
    for path, frame in _outputs(clip, color_format="gray").items():
        assert np.abs(frame - 0.587 * 255).max() <= 1.01, (path, frame[9, 9])


# --- Matrices ----------------------------------------------------------------

def _yuv(rgb, kr, kb, full=False):
    r, g, b = (c / 255 for c in rgb)
    y = kr * r + (1 - kr - kb) * g + kb * b
    cb, cr = (b - y) / (2 * (1 - kb)), (r - y) / (2 * (1 - kr))
    return [round(255 * y), round(128 + 255 * cb), round(128 + 255 * cr)] if full else \
        [round(16 + 219 * y), round(128 + 224 * cb), round(128 + 224 * cr)]


def _ycgco(rgb, full=False):
    r, g, b = (c / 255 for c in rgb)
    y, cg, co = (r + 2 * g + b) / 4, (2 * g - r - b) / 4, (r - b) / 2
    return [round(255 * y), round(128 + 255 * cg), round(128 + 255 * co)] if full else \
        [round(16 + 219 * y), round(128 + 224 * cg), round(128 + 224 * co)]


@pytest.mark.parametrize("rgb", [(200, 40, 90), (30, 180, 60)])
@pytest.mark.parametrize("rng", ["tv", "pc"])
@pytest.mark.parametrize("fmt", ["yuv420p", "yuv420p10le"])
def test_ycgco(tmp_path, rgb, rng, fmt):
    deep = fmt.endswith("10le")
    codes = _ycgco(rgb, rng == "pc")
    if deep:
        codes = [round(c * 1023 / 255) if rng == "pc" and i == 0 else c * 4
                 for i, c in enumerate(codes)]
    # The CLI has no scaler for a YCgCo source, so the tag goes into the bitstream.
    clip = _solid(tmp_path / "c.mp4", fmt, codes, "-c:v", "libx264", "-qp", "0", "-bsf:v",
                  "h264_metadata=colour_primaries=1:transfer_characteristics=1:"
                  f"matrix_coefficients=8:video_full_range_flag={int(rng == 'pc')}",
                  dtype="<u2" if deep else np.uint8)
    for kwargs in ({}, {"resize": (40, 90)}, {"color_format": "rgba"}):
        for path, frame in _outputs(clip, **kwargs).items():
            assert np.abs(frame[..., :3] - rgb).max() <= 2.5, (path, kwargs, frame[9, 9])


@pytest.mark.parametrize("primaries,kr,kb", [("bt709", 0.2126, 0.0722), ("bt2020", 0.2627, 0.0593),
                                             ("smpte170m", 0.299, 0.114)])
def test_chroma_derived_matrix_follows_the_primaries(tmp_path, primaries, kr, kb):
    rgb = (200, 40, 90)
    clip = _solid(tmp_path / "c.mkv", "yuv420p", _yuv(rgb, kr, kb),
                  *_tags("chroma-derived-nc", "tv", f"color_primaries={primaries}"))
    for path, frame in _outputs(clip).items():
        assert np.abs(frame - rgb).max() <= 2.5, (path, frame[9, 9])


def test_a_matrix_nelux_cannot_decode_warns_once(tmp_path):
    def clip(space):
        return _solid(tmp_path / f"{space}.mkv", "yuv420p", (81, 90, 240), *_tags(space, "tv"),
                      frames=3)

    ictcp, plain = clip("ictcp"), clip("bt709")
    with pytest.warns(RuntimeWarning, match="ictcp") as caught:
        reader = VideoReader(ictcp)
        assert len([1 for _ in reader]) == 3
    assert len([w for w in caught if w.category is RuntimeWarning]) == 1
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reader = VideoReader(plain)
        VideoReader(clip("ycgco"))
    with pytest.warns(RuntimeWarning, match="ictcp"):
        reader.reconfigure(ictcp)


def test_xyz_is_the_same_resized_and_in_8_bit(tmp_path):
    codes = np.tile(np.array([1200, 1400, 1300], "<u2") << 4, 64 * 64)
    clip = _raw(tmp_path / "x.nut", "xyz12le", 64, 64, codes.tobytes())
    want = _u8(next(iter(VideoReader(clip))))[9, 9]
    for kwargs in ({"resize": (32, 32)}, {"resize": (32, 32), "force_8bit": True},
                   {"force_8bit": True}):
        assert np.abs(_u8(next(iter(VideoReader(clip, **kwargs))))[9, 9] - want).max() <= 1.01, kwargs


@pytest.mark.parametrize("width,kwargs", [(65, {}), (64, {"resize": (33, 64)}),
                                          (64, {"resize": (33, 64), "resize_filter": "area"}),
                                          (65, {"color_format": "rgba"})])
def test_deep_output_of_an_odd_width(tmp_path, monkeypatch, width, kwargs):
    """Chroma below neutral wrapped around in swscale's 16-bit writer."""
    rgb = (40, 170, 60)
    clip = _solid(tmp_path / "o.nut", "yuv420p10le", [c << 2 for c in _yuv(rgb, 0.299, 0.114)],
                  size=(width, 64), dtype="<u2")
    for rgb10 in (False, True):
        if rgb10:
            monkeypatch.setenv("NELUX_ENABLE_RGB10", "1")
        for path, frame in _outputs(clip, **kwargs).items():
            assert np.abs(frame[..., :3] - rgb).max() <= 2.5, (rgb10, path)


# --- Depths and dtypes -------------------------------------------------------

def test_float_sources_are_uint16_everywhere(tmp_path):
    planes = [np.full(64 * 32, v, "<f4").tobytes() for v in (0.5, 1.0, 0.25)]  # G, B, R
    clip = _raw(tmp_path / "f.mkv", "gbrpf32le", 64, 32, b"".join(planes), "-c:v", "ffv1",
                "-strict", "-2")
    reader = VideoReader(clip)
    frames = {"iterate": next(iter(reader)), "index": VideoReader(clip)[0],
              "frame_at": reader.frame_at(0.0), "batch": reader.decode_batch([0])[0],
              "resized batch": VideoReader(clip, resize=(32, 16)).decode_batch([0])[0]}
    for path, frame in frames.items():
        assert frame.dtype == torch.uint16, path
        assert np.abs(frame.numpy().astype(int) - [16384, 32768, 65535]).max() <= 4, path


@pytest.mark.parametrize("fmt,data,output,want", [
    ("rgb555le", struct.pack("<H", 0x7C00) * 1024, ("-c:v", "bmp", "s.bmp"), (255, 0, 0)),
    ("monob", b"\xff" * 128, ("-c:v", "png", "s.png"), (255, 255, 255)),
    ("rgb8", b"\xe0" * 1024, ("-c:v", "rawvideo", "s.nut"), (252, 0, 0)),
])
def test_shallow_sources_are_uint8(tmp_path, fmt, data, output, want):
    clip = _raw(tmp_path / output[-1], fmt, 32, 32, data, *output[:-1])
    assert VideoReader(clip).read_frame().dtype == torch.uint8
    for frame in (*_outputs(clip).values(), _u8(nelux.decode_image(clip))):
        assert np.abs(frame - want).max() <= 3


@pytest.mark.parametrize("bits", [9, 14])
def test_odd_depths_are_uint16(tmp_path, bits):
    clip = _solid(tmp_path / "s.nut", f"yuv420p{bits}le",
                  [c << bits - 8 for c in (81, 90, 240)], dtype="<u2")
    assert VideoReader(clip).read_frame().dtype == torch.uint16
    assert VideoReader(clip).decode_batch([0]).dtype == torch.uint16
    for path, frame in _outputs(clip).items():
        assert np.abs(frame - [254, 0, 0]).max() <= 2, (path, frame[9, 9])


# --- Cropping ----------------------------------------------------------------

@pytest.mark.parametrize("left", [2, 8, 26])
@pytest.mark.parametrize("codec,fmt", [("h264", "yuv420p"), ("h264", "yuv420p10le"),
                                       ("hevc", "yuv420p")])
def test_a_left_crop_is_applied_exactly(tmp_path, codec, fmt, left):
    """The hidden columns were kept and the wider picture squeezed into the cropped size."""
    luma = np.tile(np.arange(16, 208, 2, dtype="<u2"), (64, 1))
    deep = fmt.endswith("10le")
    planes = [luma, *[np.full((32, 48), 128, "<u2")] * 2]
    data = b"".join((p * 4 if deep else p.astype(np.uint8)).tobytes() for p in planes)
    quality = ("-c:v", "libx264", "-qp", "0") if codec == "h264" else (
        "-c:v", "libx265", "-x265-params", "lossless=1:log-level=none")
    whole = _raw(tmp_path / "whole.mkv", fmt, 96, 64, data, *quality, "-pix_fmt", fmt, frames=3)
    clip = str(tmp_path / "crop.mp4")
    _ffmpeg("-i", whole, "-c", "copy", "-bsf:v", f"{codec}_metadata=crop_left={left}", clip)
    want = np.arange(left, 96) * 2 * 255 / 219
    frames = _outputs(clip)
    frames["prefetch"] = _u8(next(iter(VideoReader(clip, prefetch=True))))
    frames["decode_image"] = _u8(nelux.decode_image(clip))
    for path, frame in frames.items():
        assert frame.shape == (64, 96 - left, 3), path
        assert np.abs(frame - want[None, :, None]).max() <= 2.5, path


# --- Packets, palettes, alpha ------------------------------------------------

@pytest.mark.parametrize("container", ["mov", "avi"])
def test_a_palette_survives_seeking(tmp_path, container):
    """These demuxers attach it to the first packet of the file only."""
    frame = bytes([7]) * 4096 + b"".join(bytes([40, 80, 200, 255]) for _ in range(256))
    clip = _raw(tmp_path / f"p.{container}", "pal8", 64, 64, frame, frames=60)
    far = {
        "index": VideoReader(clip)[50],
        "batch": VideoReader(clip).decode_batch([50])[0],
        "frame_at": VideoReader(clip).frame_at(2.0),
        "approximate": VideoReader(clip, seek_mode="approximate").decode_batch([50])[0],
    }
    reader = VideoReader(clip)
    reader.set_range(50, 52)
    far["range"] = next(iter(reader))
    for path, got in far.items():
        assert got[30, 30].tolist() == [200, 80, 40], path


def test_a_palette_that_changes_on_the_way(tmp_path):
    """Seeking gave a frame the first palette, or the last one read."""
    colours = [(200, 80, 40), (40, 200, 80), (80, 40, 200)]
    data = b"".join((bytes(4096) + bytes([b, g, r, 255]) * 256) * 50 for r, g, b in colours)
    clip = _raw(tmp_path / "p.avi", "pal8", 64, 64, data)
    order = [5, 60, 65, 140, 20, 45, 52, 149, 0]
    exact, timed = VideoReader(clip), VideoReader(clip)
    approximate = VideoReader(clip, seek_mode="approximate")
    for i in order:
        want = list(colours[i // 50])
        assert exact[i][30, 30].tolist() == want, i
        assert timed.frame_at(i / 25)[30, 30].tolist() == want, i
        assert approximate.decode_batch([i])[0, 30, 30].tolist() == want, i
    assert VideoReader(clip).decode_batch(order)[:, 30, 30].tolist() == [
        list(colours[i // 50]) for i in order]


def _hevc_with_alpha(path):
    """A 480x270 HEVC picture of luma 128 with a ramp as its alpha layer.

    Few x265 builds write such streams, so this one is put together: the alpha
    is a picture of its own, moved to layer 1, and the VPS is that of a file
    from Apple's encoder, which says that layer 1 is the alpha of layer 0.
    """
    def units(luma):
        source = f"color=s=480x270,format=yuv420p,geq=lum={luma}:cb=128:cr=128"
        stream = _ffmpeg("-f", "lavfi", "-i", source, "-frames:v", "1", "-c:v", "libx265",
                         "-x265-params", "log-level=none:info=0:crf=5", "-f", "hevc", "-")
        found = [u.rstrip(b"\0") for u in re.split(b"\0\0\1", stream)[1:]]
        kind = lambda u: u[0] >> 1 & 63  # noqa: E731
        return [u for u in found if kind(u) in (33, 34)], [u for u in found if kind(u) < 32]

    vps = bytes.fromhex("40010c11ffff016000000300b0000003000003005d1702ff5d08000830285280f000"
                        "88500f5c5e90")
    headers, slices = units("128")
    alpha_headers, alpha_slices = (
        [bytes([u[0], u[1] | 8]) + u[2:] for u in group] for group in units("32+X/3"))
    picture = [vps, *headers, *alpha_headers, *slices, *alpha_slices]
    _ffmpeg("-f", "hevc", "-i", "-", "-c", "copy", "-bsf:v", "setts=ts=N", path,
            data=b"".join(b"\0\0\0\1" + u for u in picture))
    return str(path)


def test_hevc_alpha_reaches_rgba(tmp_path):
    clip = _hevc_with_alpha(tmp_path / "a.mp4")
    want = 32 + np.arange(480) // 3
    frames = _outputs(clip, color_format="rgba")
    frames["prefetch"] = _u8(next(iter(VideoReader(clip, color_format="rgba", prefetch=True))))
    frames["decode_image"] = _u8(nelux.decode_image(clip, color_format="rgba"))
    for path, frame in frames.items():
        assert np.abs(frame[135, :, 3] - want).max() <= 3, path
        assert np.abs(frame[..., :3] - (128 - 16) * 255 / 219).max() <= 2, path
    for path, frame in _outputs(clip).items():
        assert np.abs(frame - (128 - 16) * 255 / 219).max() <= 2, path


@pytest.mark.parametrize("encoder", ["libvpx-vp9", "libvpx"])
def test_vpx_alpha_reaches_rgba(tmp_path, encoder):
    pixels = np.full((64, 96, 4), 200, np.uint8)
    pixels[..., 3] = np.repeat([0, 128, 255], 32)
    clip = _raw(tmp_path / "a.webm", "rgba", 96, 64, pixels.tobytes(), "-pix_fmt", "yuva420p",
                "-c:v", encoder, "-auto-alt-ref", "0", frames=3)
    for path, frame in _outputs(clip, color_format="rgba").items():
        assert np.abs(frame[30, 16::32, 3] - [0, 128, 255]).max() <= 3, path
    # RGB output has no use for it and keeps FFmpeg's faster decoder.
    assert not VideoReader(clip).codec.startswith("libvpx")


def test_premultiplied_exr_gives_straight_rgba(tmp_path):
    pixels = np.tile(np.array([200, 100, 40, 128], np.uint8), 64 * 64)
    image = _raw(tmp_path / "a.exr", "rgba", 64, 64, pixels.tobytes(), "-c:v", "exr", "-update", "1")
    for frame in (*_outputs(image, color_format="rgba").values(),
                  _u8(nelux.decode_image(image, color_format="rgba"))):
        assert np.abs(frame[9, 9] - [200, 100, 40, 128]).max() <= 1.5


def test_an_empty_packet_repeats_the_frame_and_is_not_an_error(tmp_path):
    clip = tmp_path / "e.mov"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=64x64:r=25", "-frames:v", "5", "-c:v", "qtrle", clip)
    data = bytearray(clip.read_bytes())
    table = data.rindex(b"stsz") + 16  # sample sizes, after version, size and count
    assert struct.unpack(">I", data[table - 4:table]) == (5,)
    data[table + 16:table + 20] = bytes(4)
    clip.write_bytes(data)
    frames = [f.clone() for f in VideoReader(str(clip))]
    assert len(frames) == 4
    assert torch.equal(VideoReader(str(clip))[3], frames[3])
    assert torch.equal(VideoReader(str(clip)).decode_batch([2, 0]), torch.stack([frames[2], frames[0]]))
