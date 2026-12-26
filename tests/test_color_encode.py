"""What VideoEncoder writes shows the colours it was given.

Each file is read back with the bundled ffmpeg and ffprobe, not with nelux:
the matrix, range and tags have to be right for other readers. The settings
are all decided in one place (Encoder::settleColour) once the codec has
settled the pixel format.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

import nelux
from nelux import VideoEncoder

_HERE = Path(__file__).resolve().parent


def _find_tool(name: str) -> str | None:
    for candidate in (name, f"{name}.exe"):
        bundled = _HERE.parent / "external" / "ffmpeg" / "bin" / candidate
        if bundled.exists():
            return str(bundled)
    return shutil.which(name)


_FFMPEG = _find_tool("ffmpeg")
_FFPROBE = _find_tool("ffprobe")

pytestmark = pytest.mark.skipif(
    _FFMPEG is None or _FFPROBE is None, reason="ffmpeg/ffprobe not found"
)

_ENCODERS = {e["name"] for e in nelux.get_available_encoders()}

# Saturated and mid colours, black, white and near-black, as 32-pixel columns.
_PATCHES = np.array([[0, 0, 0], [255, 255, 255], [16, 16, 16], [128, 128, 128],
                     [255, 0, 0], [0, 255, 0], [0, 0, 255], [200, 120, 60]], np.uint8)


def _need(codec: str) -> None:
    if codec not in _ENCODERS:
        pytest.skip(f"{codec} encoder not in this FFmpeg build")


def _need_nvenc(codec: str) -> None:
    _need(codec)
    try:
        with VideoEncoder(None, format="mkv", codec=codec, width=256, height=256):
            pass
    except RuntimeError as e:
        pytest.skip(f"{codec} does not open here: {e}")


def _chart(height: int = 64) -> np.ndarray:
    return np.broadcast_to(np.repeat(_PATCHES, 32, 0), (height, 256, 3)).copy()


def _encode(path, frame, count=1, **kwargs) -> VideoEncoder:
    kwargs.setdefault("width", frame.shape[1])
    kwargs.setdefault("height", frame.shape[0])
    with VideoEncoder(str(path), **kwargs) as encoder:
        for _ in range(count):
            encoder.encode_frame(torch.from_numpy(np.ascontiguousarray(frame)))
    return encoder


def _tags(path) -> dict:
    out = subprocess.run([_FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_streams",
                          "-of", "json", str(path)], capture_output=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    return {k: s.get(f"color_{k}", "unknown")
            for k in ("space", "range", "primaries", "transfer")} | {"pix_fmt": s["pix_fmt"]}


def _read(path, pix_fmt: str, dtype, *extra: str) -> np.ndarray:
    raw = subprocess.run([_FFMPEG, "-v", "error", "-i", str(path), "-frames:v", "1", *extra,
                          "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype)


def _patches_off(path, height: int = 64) -> int:
    """The largest error of a patch centre, as the ffmpeg CLI shows the file."""
    rgb = _read(path, "rgb24", np.uint8).reshape(height, 256, 3)
    centres = rgb[height // 2, 16::32].astype(int)
    return int(np.abs(centres - _PATCHES).max())


# --- RGB files -------------------------------------------------------------


@pytest.mark.parametrize("height", [64, 720])
@pytest.mark.parametrize("codec,name,pixel_format,options", [
    ("libx264rgb", "x.mp4", None, {"qp": "0"}),
    ("libvpx-vp9", "x.webm", "gbrp", {"lossless": "1"}),
    ("ffv1", "x.mkv", "bgr0", {}),
    (None, "x.png", None, {}),
])
def test_rgb_is_tagged_rgb(tmp_path, codec, name, pixel_format, options, height):
    if codec:
        _need(codec)
    path = tmp_path / name
    _encode(path, _chart(height), codec=codec, pixel_format=pixel_format, options=options)
    tags = _tags(path)
    assert (tags["space"], tags["range"]) == ("gbr", "pc")
    assert (tags["primaries"], tags["transfer"]) == ("unknown", "unknown")
    assert _patches_off(path, height) == 0


def test_png_has_no_colour_chunks(tmp_path):
    path = tmp_path / "x.png"
    _encode(path, _chart())
    data = path.read_bytes()
    assert not [c for c in (b"cICP", b"gAMA", b"cHRM") if c in data]


def test_x264rgb_ignores_a_yuv_matrix(tmp_path):
    """The matrix in the stream is what tells the decoder that it is RGB."""
    _need("libx264rgb")
    path = tmp_path / "x.mkv"
    with pytest.warns(RuntimeWarning, match="YUV matrix"):
        _encode(path, _chart(), codec="libx264rgb", options={"qp": "0", "colorspace": "bt709"})
    assert _tags(path)["space"] == "gbr" and _patches_off(path) == 0


@pytest.mark.parametrize("name,codec,pixel_format", [
    ("x.png", None, None), ("x.apng", "apng", None), ("x.gif", "gif", None),
    ("x.bmp", "bmp", None), ("x.tif", "tiff", None), ("x.avi", "huffyuv", "rgb24"),
    ("x.hevc", "libx265", "gbrp")])
def test_rgb_files_that_hold_no_matrix_take_one_silently(tmp_path, name, codec, pixel_format):
    """One set of options for every output format: a file that says nothing
    (or says RGB by itself, as x265 does) shows the right colours."""
    if codec:
        _need(codec)
    plain, tagged = tmp_path / ("plain_" + name), tmp_path / name
    settings = {"codec": codec, "pixel_format": pixel_format}
    _encode(plain, _chart(), **settings)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _encode(tagged, _chart(), strict=True,
                options={"colorspace": "bt709", "color_range": "pc"}, **settings)
    assert tagged.read_bytes() == plain.read_bytes()
    assert _tags(tagged) == _tags(plain)


@pytest.mark.parametrize("codec,name,pixel_format,options", [
    ("libx264rgb", "x.mp4", None, {"qp": "0"}),
    ("libvpx-vp9", "x.webm", "gbrp", {"lossless": "1"}),
    ("ffv1", "x.mkv", "bgr0", {}),
])
def test_rgb_is_never_tagged_limited(tmp_path, codec, name, pixel_format, options):
    _need(codec)
    path = tmp_path / name
    settings = {"codec": codec, "pixel_format": pixel_format,
                "options": {**options, "color_range": "tv"}}
    with pytest.warns(RuntimeWarning, match="color_range=tv does not apply"):
        _encode(path, _chart(), **settings)
    tags = _tags(path)
    assert (tags["space"], tags["range"]) == ("gbr", "pc") and _patches_off(path) == 0
    with pytest.warns(RuntimeWarning, match="color_range=tv does not apply"):
        _encode(path, _chart(), strict=True, **settings)


@pytest.mark.parametrize("codec,name,pixel_format,options", [
    ("png", "x.png", None, {}), ("ffv1", "x.mxf", "bgr0", {}),
    ("png", "x.png", None, {"color_primaries": "bt709", "color_trc": "bt709"}),
    ("apng", "x.apng", None, {"color_primaries": "bt709", "color_trc": "bt709"}),
])
def test_rgb_that_comes_out_full_range_takes_tv_silently(tmp_path, codec, name, pixel_format,
                                                         options):
    _need(codec)
    path = tmp_path / name
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _encode(path, _chart(), codec=codec, pixel_format=pixel_format, strict=True,
                options={**options, "color_range": "tv"})
    assert _patches_off(path) == 0
    if options:  # cICP: primaries, transfer, matrix, full range
        assert path.read_bytes().split(b"cICP")[1][:4] == bytes([1, 1, 0, 1])


@pytest.mark.parametrize("codec,name,pixel_format", [
    ("ffv1", "x.mkv", "gray10le"), ("libx264", "x.mp4", "gray"), ("png", "x.png", "ya8")])
def test_gray_without_a_range_tag_is_full(tmp_path, codec, name, pixel_format):
    _need(codec)
    plain, unknown = tmp_path / ("plain_" + name), tmp_path / name
    _encode(plain, _RAMP, codec=codec, pixel_format=pixel_format)
    _encode(unknown, _RAMP, codec=codec, pixel_format=pixel_format,
            options={"color_range": "unknown"})
    assert _tags(unknown) == _tags(plain)
    assert np.array_equal(_read(unknown, "gray", np.uint8), _read(plain, "gray", np.uint8))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("codec,name,pixel_format,read,raw,top", [
    ("r210", "x.avi", None, "gbrp10le", "<u2", 1023),
    ("dpx", "x.dpx", "gbrp12le", "gbrp12le", "<u2", 4095),
    ("ffv1", "x.mkv", "gbrp10le", "gbrp10le", "<u2", 1023),
    ("png", "x.png", "rgb48be", "rgb48le", "<u2", 65535),
    ("pfm", "x.pfm", None, "gbrpf32le", "<f4", 1)])
def test_deep_rgb_reaches_full_white(tmp_path, dtype, codec, name, pixel_format, read, raw, top):
    _need(codec)
    frame = _chart()
    if dtype == np.uint16:
        frame = frame.astype(np.uint16) * 257
    elif dtype == np.float32:
        frame = frame.astype(np.float32) / 255
    path = tmp_path / name
    _encode(path, frame, codec=codec, pixel_format=pixel_format)
    samples = _read(path, read, raw).astype(float)
    if read.startswith("gbr"):
        g, b, r = samples.reshape(3, 64, 256)
        samples = np.dstack([r, g, b])
    centres = samples.reshape(64, 256, 3)[32, 16::32]
    assert np.array_equal(centres[_PATCHES == 255], np.full((_PATCHES == 255).sum(), top))
    assert np.abs(centres / top - _PATCHES / 255).max() < (1 / top if top > 1 else 1e-6)


@pytest.mark.parametrize("name,codec", [("x.tif", "tiff"), ("x.jp2", "jpeg2000")])
def test_tiff_and_jpeg2000_images_default_to_rgb(tmp_path, name, codec):
    _need(codec)
    assert _encode(tmp_path / name, _chart()).pixel_format == "rgb24"
    assert _patches_off(tmp_path / name) == 0


def test_xyz_matches_ffmpeg(tmp_path):
    """swscale reaches XYZ through RGB: a YUV matrix skewed 8-bit input."""
    path = tmp_path / "x.yuv"
    _encode(path, _chart(), codec="rawvideo", pixel_format="xyz12le")
    cli = subprocess.run([_FFMPEG, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                          "256x64", "-i", "-", "-f", "rawvideo", "-pix_fmt", "xyz12le", "-"],
                         input=_chart().tobytes(), capture_output=True, check=True).stdout
    ours, theirs = (np.frombuffer(b, "<u2").astype(int) >> 4 for b in (path.read_bytes(), cli))
    assert np.abs(ours - theirs).max() <= 16  # of 4095


# --- The YUV matrix --------------------------------------------------------


@pytest.mark.parametrize("height", [144, 720])
@pytest.mark.parametrize("codec,name,pixel_format", [
    ("mpeg4", "x.avi", None),        # nothing carries the matrix
    ("ffvhuff", "x.nut", "yuv420p"),
    ("mjpeg", "x.mkv", None),        # the decoder reports BT.601 whatever the tag
    ("libvpx", "x.webm", None),
    ("libwebp", "x.webp", None),
    ("speedhq", "x.mkv", None),
    ("tiff", "x.tif", "yuv420p"),
    ("dnxhd", "x.mov", "yuv422p"),   # and BT.709
    ("vc2", "x.mkv", "yuv422p"),
    ("utvideo", "x.mkv", "yuv420p"),
    ("prores", "x.mov", None),
    ("prores_ks", "x.mov", None),
    ("libx264", "x.mp4", None),
    ("rawvideo", "x.y4m", "yuv420p"),
])
def test_default_matrix_is_the_one_readers_use(tmp_path, codec, name, pixel_format, height):
    _need(codec)
    path = tmp_path / name
    rate = {} if codec in ("dnxhd", "vc2") else {"bit_rate": 20_000_000}
    _encode(path, _chart(height), codec=codec, pixel_format=pixel_format, **rate)
    assert _patches_off(path, height) <= 5


def test_sd_tags(tmp_path):
    """The samples are converted with BT.601, but nothing here says the
    primaries of the source: BT.709, as for HD."""
    _need("libx264")
    path = tmp_path / "x.mp4"
    _encode(path, _chart(), codec="libx264")
    assert _tags(path) == {"space": "bt470bg", "range": "tv", "primaries": "bt709",
                           "transfer": "bt709", "pix_fmt": "yuv420p"}


def test_options_win(tmp_path):
    _need("libx264")
    path = tmp_path / "x.mkv"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _encode(path, _chart(), codec="libx264", options={
            "colorspace": "bt2020nc", "color_range": "pc", "color_primaries": "bt2020",
            "color_trc": "smpte2084"})
    tags = _tags(path)
    tags.pop("pix_fmt")  # yuvj420p to ffprobe, for the range
    assert tags == {"space": "bt2020nc", "range": "pc", "primaries": "bt2020",
                    "transfer": "smpte2084"}
    assert _patches_off(path) <= 5


def test_vc2_smpte170m_is_written_as_bt470bg(tmp_path):
    """The same matrix; vc2 has no code for the first name."""
    _need("vc2")
    path = tmp_path / "x.mkv"
    _encode(path, _chart(), codec="vc2", pixel_format="yuv422p",
            options={"colorspace": "smpte170m"})
    assert _tags(path)["space"] == "bt470bg" and _patches_off(path) <= 5


@pytest.mark.parametrize("matrix", ["ycgco", "rgb", "bt2020c", "chroma-derived-nc", "ictcp"])
def test_matrix_the_conversion_lacks_raises(tmp_path, matrix):
    _need("libx264")
    with pytest.raises(ValueError, match="no such matrix"):
        _encode(tmp_path / "x.mkv", _chart(), codec="libx264", pixel_format="yuv444p",
                options={"colorspace": matrix})


def test_matrix_that_is_lost_warns(tmp_path):
    _need("mpeg4")
    with pytest.warns(RuntimeWarning, match="colorspace=bt709 does not reach"):
        _encode(tmp_path / "x.avi", _chart(), codec="mpeg4", options={"colorspace": "bt709"})


@pytest.mark.parametrize("codec,name", [("mpeg4", "x.avi"), ("mjpeg", "x.avi"),
                                        ("libvpx-vp9", "x.webm")])
def test_fcc_is_read_as_bt601(tmp_path, codec, name):
    """Its weights are BT.601's to a level or two, so nothing is lost."""
    _need(codec)
    path = tmp_path / name
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _encode(path, _chart(), codec=codec, strict=True, pixel_format="yuv420p",
                options={"colorspace": "fcc", "b": "20000000"})
    assert _patches_off(path) <= 5


def test_filters_know_the_matrix_of_untagged_frames(tmp_path):
    """DNxHD is BT.709 whatever the caller leaves unsaid."""
    _need("dnxhd")
    path = tmp_path / "x.mov"
    _encode(path, _chart(128), codec="dnxhd", pixel_format="yuv422p", filters="format=rgb24",
            options={"colorspace": "unknown", "profile": "dnxhr_hq"})
    assert _patches_off(path, 128) <= 5


def test_a_colour_warning_comes_before_the_file_is_opened(tmp_path):
    _need("mpeg4")
    path = tmp_path / "x.avi"
    path.write_bytes(b"precious")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning, match="does not reach"):
            _encode(path, _chart(), codec="mpeg4", options={"colorspace": "bt709"})
    assert path.read_bytes() == b"precious"


# --- The range -------------------------------------------------------------


@pytest.mark.parametrize("codec,name", [("prores_ks", "x.mov"), ("mpeg2video", "x.mkv"),
                                        ("libvpx", "x.webm"), ("ffvhuff", "x.avi")])
def test_full_range_that_is_lost_warns(tmp_path, codec, name):
    _need(codec)
    options = {"color_range": "pc"}
    with pytest.warns(RuntimeWarning, match="color_range=pc does not reach"):
        _encode(tmp_path / name, _chart(), codec=codec, options=options)
    with pytest.warns(RuntimeWarning, match="color_range=pc does not reach"):
        _encode(tmp_path / name, _chart(), codec=codec, options=options, strict=True)


def test_full_range_that_is_kept_does_not_warn(tmp_path):
    _need("ffv1")
    path = tmp_path / "x.mkv"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _encode(path, _chart(), codec="ffv1", options={"color_range": "pc"}, strict=True)
    assert _tags(path)["range"] == "pc" and _patches_off(path) <= 5


# --- Gray ------------------------------------------------------------------

_RAMP = np.tile(np.arange(256, dtype=np.uint8), (64, 1))


@pytest.mark.parametrize("pixel_format,dtype,top", [("gray", np.uint8, 255),
                                                    ("gray10le", "<u2", 1023),
                                                    ("gray12le", "<u2", 4095),
                                                    ("gray16le", "<u2", 65535)])
def test_gray_is_full_range(tmp_path, pixel_format, dtype, top):
    _need("ffv1")
    path = tmp_path / "x.mkv"
    _encode(path, _RAMP, codec="ffv1", pixel_format=pixel_format)
    tags = _tags(path)
    assert tags["pix_fmt"] == pixel_format and tags["range"] == "pc"
    assert (tags["primaries"], tags["transfer"]) == ("unknown", "unknown")
    y = _read(path, pixel_format, dtype).reshape(64, 256)
    assert np.abs(y[0] / top - _RAMP[0] / 255).max() < 1 / 255


def test_gray_is_never_tagged_limited(tmp_path):
    _need("ffv1")
    path = tmp_path / "x.mkv"
    with pytest.warns(RuntimeWarning, match="color_range=tv does not apply"):
        _encode(path, _RAMP, codec="ffv1", pixel_format="gray", options={"color_range": "tv"})
    assert _tags(path)["range"] == "pc"
    assert (_read(path, "gray", np.uint8).reshape(64, 256) == _RAMP).all()


@pytest.mark.parametrize("pixel_format,dtype", [("grayf32le", "<f4"), ("grayf32be", ">f4")])
@pytest.mark.parametrize("source", ["float", "uint8", "uint16", "rgb"])
def test_float_gray_holds_the_values(tmp_path, pixel_format, dtype, source):
    _need("pfm")
    values = np.linspace(0, 1, 256, dtype=np.float32) * np.ones((64, 1), np.float32)
    frame = {"float": values, "uint8": _RAMP, "uint16": _RAMP.astype(np.uint16) * 257,
             "rgb": np.dstack([values] * 3)}[source]
    path = tmp_path / "x.pfm"
    encoder = _encode(path, frame, codec="pfm", pixel_format=pixel_format)
    stored = encoder.pixel_format
    y = _read(path, stored, "<f4" if stored == "grayf32le" else ">f4").reshape(64, 256)
    assert np.abs(y - values).max() < 1e-6


@pytest.mark.parametrize("graph,error", [
    ("null", 1e-6), ("crop=256:64", 1e-6), ("vflip,vflip", 1e-6),
    ("eq=contrast=1", 1 / 255), ("unsharp=3:3:0", 2 / 65535), ("format=gray16le", 1 / 65535),
    ("format=gray10le", 1 / 1023), ("format=gray", 1 / 255), ("format=yuv420p", 2 / 219)])
def test_float_gray_through_filters(tmp_path, graph, error):
    """libswscale takes float gray for limited range, in and out of the graph.
    (Fewer bits dither.)"""
    _need("pfm")
    values = np.linspace(0, 1, 256, dtype=np.float32) ** 2 * np.ones((64, 1), np.float32)
    path = tmp_path / "x.pfm"
    encoder = _encode(path, values, codec="pfm", pixel_format="grayf32le", filters=graph)
    stored = encoder.pixel_format
    y = _read(path, stored, "<f4" if stored == "grayf32le" else ">f4").reshape(64, 256)
    assert np.abs(y - values).max() <= error
    assert (y[0, 0], y[0, -1]) == (0, 1)


def test_float_gray_resized(tmp_path):
    _need("pfm")
    path = tmp_path / "x.pfm"
    encoder = _encode(path, np.full((64, 256), 0.25, np.float32), codec="pfm",
                      pixel_format="grayf32le", width=128, height=32, resize=True)
    y = _read(path, encoder.pixel_format, "<f4" if encoder.pixel_format == "grayf32le" else ">f4")
    assert y.size == 128 * 32 and np.abs(y - 0.25).max() < 1e-3


@pytest.mark.parametrize("pixel_format,dtype,top", [("gray", np.uint8, 255),
                                                    ("gray10le", "<u2", 1023),
                                                    ("gray16le", "<u2", 65535)])
@pytest.mark.parametrize("height", [64, 720])
def test_colour_to_gray_is_bt601_luma(tmp_path, pixel_format, dtype, top, height):
    _need("ffv1")
    path = tmp_path / "x.mkv"
    _encode(path, _chart(height), codec="ffv1", pixel_format=pixel_format)
    y = _read(path, pixel_format, dtype).reshape(height, 256)[height // 2, 16::32]
    want = _PATCHES @ np.array([0.299, 0.587, 0.114]) / 255
    assert np.abs(y / top - want).max() < 1.5 / 255


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_gray_input_keeps_its_depth_in_a_colour_file(tmp_path, dtype):
    _need("ffv1")
    ramp = np.linspace(0, 1, 64 * 256).reshape(64, 256)
    frame = (ramp * 65535).astype(np.uint16) if dtype is np.uint16 else ramp.astype(dtype)
    path = tmp_path / "x.mkv"
    _encode(path, frame, codec="ffv1", pixel_format="yuv420p10le")
    assert len(np.unique(_read(path, "yuv420p10le", "<u2")[:64 * 256])) > 800


@pytest.mark.parametrize("dtype,value,want", [
    (np.int8, -1, 0), (np.int16, -5, 0), (np.uint32, 256, 255), (np.uint64, 1000, 255),
    (np.int64, -3, 0), (np.int32, 128, 128), (np.bool_, 1, 255)])
@pytest.mark.parametrize("shape", [(32, 32, 3), (32, 32)])
def test_integer_levels_are_clamped(tmp_path, dtype, value, want, shape):
    path = tmp_path / "x.png"
    _encode(path, np.full(shape, value).astype(dtype), codec="png", pixel_format="rgb24")
    assert set(_read(path, "rgb24", np.uint8)) == {want}


# --- Codecs and containers -------------------------------------------------


def test_vc2_default_rate_keeps_the_picture(tmp_path):
    _need("vc2")
    y, x = np.mgrid[0:360, 0:640]
    frame = np.dstack([x * 255 // 639, y * 255 // 359, (x + y) % 256]).astype(np.uint8)
    path = tmp_path / "x.mkv"
    _encode(path, frame, codec="vc2", pixel_format="yuv444p")
    got = _read(path, "rgb24", np.uint8).reshape(frame.shape)
    assert np.abs(got.astype(int) - frame).mean() < 2


@pytest.mark.parametrize("name,pixel_format,hint", [("x.avi", "rgb24", ".mov"),
                                                    ("x.mov", "yuv420p", ".avi"),
                                                    ("x.nut", "p010le", "ffv1"),
                                                    ("x.ts", "yuv420p", ".mkv")])
def test_rawvideo_the_container_cannot_describe_is_refused(tmp_path, name, pixel_format, hint):
    with pytest.raises(RuntimeError, match="cannot hold rawvideo in") as error:
        _encode(tmp_path / name, _chart(), codec="rawvideo", pixel_format=pixel_format)
    assert hint in str(error.value)


@pytest.mark.parametrize("name,pixel_format", [("x.avi", "bgr24"), ("x.mov", "rgb24"),
                                               ("x.mov", None), ("x.nut", "rgb24")])
def test_rawvideo_the_container_can_describe(tmp_path, name, pixel_format):
    _encode(tmp_path / name, _chart(), codec="rawvideo", pixel_format=pixel_format)
    assert _patches_off(tmp_path / name) == 0


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_exr_colour_is_premultiplied(tmp_path, dtype):
    _need("exr")
    frame = np.zeros((32, 64, 4), np.float32)
    frame[..., :3] = (0.8, 0.4, 0.2)
    frame[..., 3] = np.linspace(0, 1, 64)
    if dtype is np.uint8:
        frame = (frame * 255).round().astype(np.uint8)
    path = tmp_path / "x.exr"
    _encode(path, frame, pixel_format="gbrapf32le")
    g, b, r, a = _read(path, "gbrapf32le", "<f4").reshape(4, 32, 64)
    assert np.abs(a[0] - np.linspace(0, 1, 64)).max() < 0.003
    for plane, value in ((r, 0.8), (g, 0.4), (b, 0.2)):
        assert np.abs(plane - value * a).max() < 0.003


# --- NVENC -----------------------------------------------------------------


def test_nvenc_rgb_surfaces_are_tagged_as_coded(tmp_path):
    """NVENC converts them to BT.601 limited range at every size."""
    _need_nvenc("h264_nvenc")
    path = tmp_path / "x.mkv"
    _encode(path, _chart(720), codec="h264_nvenc", pixel_format="bgr0")
    tags = _tags(path)
    assert (tags["space"], tags["range"]) == ("bt470bg", "tv")
    assert _patches_off(path, 720) <= 5


@pytest.mark.parametrize("asked,opened", [
    ("yuv420p10le", "p010le"), ("yuv422p10le", "p010le"), ("yuv444p10le", "yuv444p10msble"),
    ("yuva444p", "yuv444p"), ("gbrp", "nv12"), ("gbrp10le", "p010le"), ("yuv422p", "nv12"), ("gray", "nv12"), ("gray10le", "p010le")])
def test_nvenc_stand_ins_keep_depth_and_chroma(tmp_path, asked, opened):
    _need_nvenc("hevc_nvenc")
    encoder = _encode(tmp_path / "x.mkv", _chart(256), codec="hevc_nvenc", pixel_format=asked)
    if encoder.pixel_format == "nv12" != opened:
        pytest.skip(f"this GPU does not code {opened}")
    assert encoder.pixel_format == opened


@pytest.mark.parametrize("asked", ["yuv420p10le", "yuv444p10le"])
def test_h264_nvenc_still_opens_for_deep_formats(tmp_path, asked):
    _need_nvenc("h264_nvenc")
    path = tmp_path / "x.mkv"
    _encode(path, _chart(256), codec="h264_nvenc", pixel_format=asked)
    assert _patches_off(path, 256) <= 5


def test_gray_filter_before_p010_keeps_neutral_chroma(tmp_path):
    _need_nvenc("hevc_nvenc")
    path = tmp_path / "x.mkv"
    encoder = _encode(path, _chart(256), codec="hevc_nvenc", pixel_format="p010le",
                      filters="format=gray", options={"color_range": "pc"})
    assert encoder.pixel_format == "p010le"
    rgb = _read(path, "rgb24", np.uint8).reshape(256, 256, 3)[128, 16::32].astype(int)
    assert np.ptp(rgb, axis=1).max() <= 3


@pytest.mark.parametrize("codec,name", [("mjpeg", "x.avi"), ("libvpx", "x.webm"), ("mpeg4", "x.avi"),
                                        ("ffv1", "x.avi"), ("wmv2", "x.wmv")])
def test_strict_is_not_about_colours(tmp_path, codec, name):
    """Applications pass strict=True for the option names and one colorspace for every codec."""
    _need(codec)
    with pytest.warns(RuntimeWarning, match="colorspace=bt709 does not reach"):
        _encode(tmp_path / name, _chart(), codec=codec, options={"colorspace": "bt709"}, strict=True)


def test_full_range_vc2_above_8_bits_warns(tmp_path):
    _need("vc2")
    options = {"color_range": "pc", "b": "60000000"}
    with pytest.warns(RuntimeWarning, match="color_range=pc does not reach"):
        _encode(tmp_path / "deep.mkv", _chart(128), codec="vc2", pixel_format="yuv422p10le",
                options=options)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _encode(tmp_path / "x.mkv", _chart(128), codec="vc2", pixel_format="yuv422p", options=options)


@pytest.mark.parametrize("dtype,white", [(np.uint8, 255), (np.uint16, 65535), (np.float32, 1.0)])
@pytest.mark.parametrize("pixel_format,span", [("yuv420p10le", (64, 940)), ("yuv444p12le", (256, 3760))])
def test_gray_white_is_the_same_in_every_dtype(tmp_path, dtype, white, pixel_format, span):
    _need("ffv1")
    path = tmp_path / "x.mkv"
    frame = np.zeros((64, 64), dtype)
    frame[:, 32:] = white
    _encode(path, frame, codec="ffv1", pixel_format=pixel_format)
    luma = _read(path, pixel_format, "<u2")[:64 * 64].reshape(64, 64)
    assert abs(int(luma[8, 8]) - span[0]) <= 1 and abs(int(luma[8, 56]) - span[1]) <= span[0] / 64


@pytest.mark.parametrize("pixel_format,top", [("gray10le", 1023), ("gray12le", 4095),
                                              ("gray16le", 65535)])
def test_deep_gray_keeps_16_bit_levels(tmp_path, pixel_format, top):
    _need("ffv1")
    path = tmp_path / "x.mkv"
    ramp = np.tile(np.linspace(0, 65535, 256).round().astype(np.uint16), (64, 1))
    _encode(path, ramp, codec="ffv1", pixel_format=pixel_format)
    levels = _read(path, pixel_format, "<u2").reshape(64, 256)
    assert np.abs(levels / top - ramp / 65535).max() * 1023 <= 1.5


# Those with the output not at the end of the text once sent the constructor round for ever.
@pytest.mark.parametrize("filters", [
    "format=gray[out]", "[in]format=gray[out] ", "[in]format=gray[a];[a]null[out]", "format=gray;",
    "[g]format=gray[out];[in]null[g]", "[g]format=gray;[in]null[g]", r"[in]format=gray[o\[x]",
    "[in]split[a][b];[a]format=gray[out];[b]nullsink"])
def test_gray_filter_with_a_labelled_output(tmp_path, filters):
    path = tmp_path / "x.yuv"
    _encode(path, _chart(), codec="rawvideo", pixel_format="p010le", filters=filters,
            options={"color_range": "pc"})
    chroma = np.fromfile(path, "<u2")[256 * 64:256 * 96] >> 6
    assert np.abs(chroma.astype(int) - 512).max() <= 1


@pytest.mark.parametrize("codec,name", [("tiff", "x.tif"), ("ffv1", "x.mkv")])
def test_pixel_format_among_the_options_is_the_argument(tmp_path, codec, name):
    """It reached the codec alone, which then read planes the frames do not have."""
    _need(codec)
    path = tmp_path / name
    encoder = _encode(path, _chart(), codec=codec, options={"pixel_format": "yuv444p"})
    assert encoder.pixel_format == "yuv444p" and _patches_off(path) <= 5
    with pytest.raises(ValueError, match="contradict"):
        _encode(path, _chart(), codec=codec, pixel_format="rgb24", options={"pixel_format": "yuv444p"})
