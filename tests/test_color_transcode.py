"""nelux.transcode keeps the source's colours: gray range tags, EXR's
premultiplied alpha, matrices libswscale lacks, monochrome H.264 on NVENC,
tags for the pixel format the encoder takes, and HDR tags and metadata.

The ffmpeg CLI is the reference; where transcode departs from it on purpose
(limited gray, a matrix libswscale lacks) the expected samples are computed.
"""
from __future__ import annotations

import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

import nelux
from test_native_transcode import (_FFMPEG, _FFPROBE, _ffmpeg, _need, _need_nvenc,
                                   _stream_hashes)

pytestmark = pytest.mark.skipif(not (_FFMPEG and _FFPROBE), reason="ffmpeg/ffprobe not found")

W, H, CELL = 256, 128, 32
# Flat 32x32 patches, in full-range gray: black, white and steps between.
LEVELS = np.array([0, 16, 24, 64, 96, 128, 200, 255])


def _patches(values, dtype) -> np.ndarray:
    return np.tile(np.repeat(np.asarray(values), CELL), (H, 1)).astype(dtype)


def _write(path: Path, planes, pix_fmt: str, codec: list[str], frames: int = 2, **tags) -> Path:
    raw = b"".join(np.ascontiguousarray(p).tobytes() for p in planes) * frames
    args = [_FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix_fmt,
            "-s", f"{W}x{H}", "-r", "25", "-i", "-"]
    if tags:  # setparams: output options are overridden by the untagged frames
        args += ["-vf", "setparams=" + ":".join(f"{k}={v}" for k, v in tags.items())]
    subprocess.run([*args, *codec, str(path)], input=raw, check=True)
    return path


def _raw(path: Path, pix_fmt: str, dtype) -> np.ndarray:
    out = subprocess.run([_FFMPEG, "-loglevel", "error", "-i", str(path), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype)


def _centres(plane: np.ndarray) -> np.ndarray:
    """The patches' centre samples of a full-size plane."""
    return plane[:W * H].reshape(H, W)[H // 2, CELL // 2::CELL].astype(float)


def _tags(path: Path) -> dict[str, str]:
    out = subprocess.run([_FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=pix_fmt,color_range,color_space,chroma_location", "-of", "default=nw=1",
                          str(path)], check=True, capture_output=True, text=True).stdout
    return dict(line.split("=", 1) for line in out.split())


def _transcode(source: Path, out: Path, pixel_format: str | None = None, **kwargs) -> None:
    if pixel_format:  # an explicit None would replace the source's format
        kwargs["pixel_format"] = pixel_format
    nelux.transcode(source, out, **kwargs)


# --- gray -------------------------------------------------------------------

def _limited(bits: int) -> np.ndarray:
    return np.round((219 * LEVELS / 255 + 16) * (1 << (bits - 8)))


def _gray_source(tmp_path: Path, bits: int, color_range: str | None) -> Path:
    """A gray FFV1 of LEVELS in the range the tag says (untagged: full)."""
    top = (1 << bits) - 1
    samples = _limited(bits) if color_range == "tv" else np.round(LEVELS / 255 * top)
    tags = {"colorspace": "bt709"}
    if color_range:
        tags["range"] = color_range
    path = _write(tmp_path / f"gray{bits}_{color_range}.mkv",
                  [_patches(samples, np.uint8 if bits == 8 else np.uint16)],
                  "gray" if bits == 8 else f"gray{bits}le",
                  ["-c:v", "ffv1", "-write_crc32", "0"], **tags)
    if color_range is None:  # FFV1 in Matroska is written as limited: untag it
        data = path.read_bytes()
        assert data.count(b"\x55\xb9\x81") == 1
        at = data.index(b"\x55\xb9\x81") + 3
        path.write_bytes(data[:at] + b"\0" + data[at + 1:])
    return path


@pytest.mark.parametrize("codec, options", [
    ("ffv1", {}), ("libx264", {"qp": "0"}),
    ("libx265", {"x265-params": "lossless=1:log-level=0"})])
@pytest.mark.parametrize("bits", [8, 10])
def test_gray_passing_through_keeps_its_range_and_matrix(tmp_path, codec, options, bits):
    """A limited-range monochrome video used to be tagged full range over its
    unchanged 16..235 samples, so it played with gray blacks."""
    _need(codec)
    src = _gray_source(tmp_path, bits, "tv")
    ours, cli = tmp_path / "ours.mkv", tmp_path / "cli.mkv"
    nelux.transcode(src, ours, codec=codec, bit_rate=0, options=dict(options))
    _ffmpeg("-i", str(src), "-c:v", codec, *(a for k, v in options.items() for a in (f"-{k}", v)),
            str(cli))
    assert _tags(ours) == _tags(cli)
    assert _tags(ours)["color_range"] == "tv"
    assert _tags(ours)["color_space"] == "bt709"
    assert _stream_hashes(ours) == _stream_hashes(cli)


@pytest.mark.parametrize("color_range", ["pc", None])
def test_untagged_and_full_gray_stay_full(tmp_path, color_range):
    src = _gray_source(tmp_path, 8, color_range)
    out = tmp_path / "out.mkv"
    nelux.transcode(src, out, codec="ffv1")
    assert _tags(out)["color_range"] == "pc"
    np.testing.assert_array_equal(_centres(_raw(out, "gray", np.uint8)), LEVELS)


@pytest.mark.parametrize("bits", [8, 10, 16])
@pytest.mark.parametrize("color_range", ["tv", "pc", None])
@pytest.mark.parametrize("codec, ext, pixel_format, raw, top", [
    ("prores_ks", "mov", None, "yuv422p10le", None),
    ("png", "mov", "rgb48be", "rgb48le", 65535),
    ("ffv1", "mkv", "gray12le", "gray12le", 4095)])
def test_converted_gray_has_the_picture_its_range_says(tmp_path, bits, color_range, codec, ext,
                                                       pixel_format, raw, top):
    """libswscale reads every gray frame as full range: a limited one came out
    of a conversion with its black at 16 and its white at 235."""
    src = _gray_source(tmp_path, bits, color_range)
    out = tmp_path / f"out.{ext}"
    options = {"qscale": "1"} if codec == "prores_ks" else {}
    _transcode(src, out, codec=codec, pixel_format=pixel_format, options=options)
    samples = _raw(out, raw, np.uint16).astype(float)
    if raw == "rgb48le":
        samples = samples.reshape(-1, 3)[:, 1]
    got = (_centres(samples) / 4 - 16) / 219 if top is None else _centres(samples) / top
    # 8-bit limited YUV to 16-bit RGB: libswscale itself is 2/255 low.
    np.testing.assert_allclose(got * 255, LEVELS, atol=2.1)


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("codec, name", [
    ("png", "f_%d.png"), ("tiff", "f_%d.tif"), ("jpeg2000", "f_%d.jp2"), ("ffv1", "f.avi"),
    ("ffv1", "f.mp4")])
def test_limited_gray_is_expanded_where_the_output_cannot_say_so(tmp_path, bits, codec, name):
    """The same gray format in and out: nothing converted the samples, and
    readers take gray without a range tag, and any PNG, as full range."""
    _need(codec)
    src = _gray_source(tmp_path, bits, "tv")
    nelux.transcode(src, tmp_path / name, codec=codec)
    out = tmp_path / name.replace("%d", "1")
    assert _tags(out)["pix_fmt"].startswith("gray" if bits == 8 else "gray16")
    assert _tags(out)["color_range"] != "tv"
    got = _centres(_raw(out, "gray16le", np.uint16)) / 257
    np.testing.assert_allclose(got, LEVELS, atol=1.1)


@pytest.mark.parametrize("bits, codec, codec_args", [
    (8, "ffv1", []), (16, "jpeg2000", ["-pred", "1"])])
@pytest.mark.parametrize("pixel_format", [None, "gray16be", "rgb24"])
def test_limited_gray_with_alpha_is_expanded(tmp_path, bits, codec, codec_args, pixel_format):
    """Only the luma is limited, never the alpha."""
    _need(codec)
    top, dtype = (1 << bits) - 1, np.uint8 if bits == 8 else np.uint16
    alpha = np.linspace(0, top, H).astype(dtype)[:, None].repeat(W, 1)
    src = _write(tmp_path / "ya.mkv", [np.dstack([_patches(_limited(bits), dtype), alpha])],
                 "ya8" if bits == 8 else "ya16le", ["-c:v", codec, *codec_args], range="tv")
    assert _tags(src)["color_range"] == "tv"
    out = tmp_path / "f_%d.png"
    _transcode(src, out, codec="png", pixel_format=pixel_format)
    got = _raw(tmp_path / "f_1.png", "ya16le", np.uint16).reshape(H, W, 2) / 257
    np.testing.assert_allclose(got[H // 2, CELL // 2::CELL, 0], LEVELS, atol=1.5)
    if pixel_format is None:
        np.testing.assert_allclose(got[:, 0, 1], alpha[:, 0] / top * 255, atol=1)


@pytest.mark.parametrize("color_range, ext", [("tv", "mkv"), ("pc", "mkv"), (None, "avi")])
def test_magicyuv_gray_has_the_containers_range(tmp_path, color_range, ext):
    """Its decoder calls every gray picture limited, whatever it holds."""
    _need("magicyuv")
    samples = _limited(8) if color_range == "tv" else LEVELS
    src = _write(tmp_path / f"src.{ext}", [_patches(samples, np.uint8)], "gray",
                 ["-c:v", "magicyuv"], **({"range": color_range} if color_range else {}))
    out = tmp_path / "out.mov"
    nelux.transcode(src, out, codec="png")
    np.testing.assert_allclose(_centres(_raw(out, "gray", np.uint8)), LEVELS, atol=1.1)


@pytest.mark.parametrize("pix_fmt", ["yuv420p", "gbrp"])
def test_float_gray_holds_black_at_zero_and_white_at_one(tmp_path, pix_fmt):
    """libswscale writes grayf32 in 16..235, whatever the ranges."""
    _need("exr")
    gray = _gray_source(tmp_path, 8, None)
    src, out = tmp_path / "src.mkv", tmp_path / "f_%d.exr"
    _ffmpeg("-i", str(gray), "-c:v", "ffv1", "-pix_fmt", pix_fmt, str(src))
    nelux.transcode(src, out, codec="exr", pixel_format="grayf32le")
    got = _raw(tmp_path / "f_1.exr", "grayf32le", np.float32)
    np.testing.assert_allclose(_centres(got) * 255, LEVELS, atol=2.1)


@pytest.mark.parametrize("depth", ["half", "float"])
@pytest.mark.parametrize("pixel_format", ["gray16be", "rgb48be"])
def test_float_gray_source_keeps_its_blacks(tmp_path, depth, pixel_format):
    """libswscale reads float gray as 16..235: blacks were crushed."""
    _need("exr")
    exr = tmp_path / "f_%d.exr"
    _write(exr, [_patches(LEVELS / 255, np.float32)], "grayf32le",
           ["-c:v", "exr", "-format", depth])
    out = tmp_path / "out.mov"
    _transcode(exr, out, codec="png", pixel_format=pixel_format)
    got = _raw(out, "gray16le" if pixel_format == "gray16be" else "rgb48le", np.uint16)
    got = got.reshape(H, W, -1)[H // 2, CELL // 2::CELL, 0] / 257
    np.testing.assert_allclose(got, LEVELS, atol=0.1)


# --- chroma --------------------------------------------------------------------

def test_yuv410p_chroma_has_no_slice_seams(tmp_path):
    """libswscale's threaded yuv410p -> yuv420p breaks the chroma rows at each
    slice; one thread is the reference."""
    src, out, raw = tmp_path / "src.mkv", tmp_path / "out.mkv", tmp_path / "ref.yuv"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=256x128:rate=25", "-frames:v", "1",
            "-pix_fmt", "yuv410p", "-c:v", "ffv1", str(src))
    nelux.transcode(src, out, codec="ffv1", pixel_format="yuv420p")
    _ffmpeg("-i", str(src), "-vf", "scale=threads=1", "-pix_fmt", "yuv420p", "-f", "rawvideo",
            str(raw))
    np.testing.assert_array_equal(_raw(out, "yuv420p", np.uint8), np.fromfile(raw, np.uint8))


def test_range_conversion_drops_the_chroma_location(tmp_path):
    """ffv1 takes limited range only: a full-range source is converted, and the
    converted frames have lost their chroma location, as with the CLI."""
    _need("libx264")
    src, ours, cli = tmp_path / "src.mkv", tmp_path / "ours.mkv", tmp_path / "cli.mkv"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=256x128:rate=25", "-frames:v", "2",
            "-vf", "scale=out_range=pc,format=yuv420p10le,setparams=range=pc:colorspace=bt709",
            "-c:v", "libx264", str(src))
    nelux.transcode(src, ours, codec="ffv1")
    _ffmpeg("-i", str(src), "-c:v", "ffv1", str(cli))
    assert _tags(ours) == _tags(cli)
    assert _tags(ours)["chroma_location"] == "unspecified"
    assert _stream_hashes(ours) == _stream_hashes(cli)


# --- alpha ------------------------------------------------------------------

def _rgba_png(tmp_path: Path, pix_fmt: str = "rgba") -> Path:
    img = np.zeros((H, W, 4), np.uint8)
    for i, level in enumerate(LEVELS):
        img[:, i * CELL:(i + 1) * CELL] = [level, 255 - level, 255, 255]
    img[..., 3] = np.linspace(0, 255, H).astype(np.uint8)[:, None]
    return _write(tmp_path / f"{pix_fmt}.mkv", [img], "rgba",
                  ["-c:v", "png" if pix_fmt == "rgba" else "ffv1", "-pix_fmt", pix_fmt])


@pytest.mark.parametrize("source", ["rgba", "yuva444p", "yuva420p10le"])
@pytest.mark.parametrize("pixel_format, options", [
    ("gbrapf32le", {}), ("gbrapf32le", {"format": "half"})], ids=["float", "half"])
def test_exr_gets_premultiplied_alpha_as_the_cli_writes_it(tmp_path, source, pixel_format,
                                                           options):
    """EXR stores premultiplied colour; it used to get the straight one."""
    _need("exr")
    src = _rgba_png(tmp_path, source)
    ours, cli = tmp_path / "ours", tmp_path / "cli"
    ours.mkdir(), cli.mkdir()
    _transcode(src, ours / "f_%d.exr", codec="exr", pixel_format=pixel_format,
                    options=options)
    _ffmpeg("-i", str(src), "-c:v", "exr", "-pix_fmt", pixel_format,
            *(a for k, v in options.items() for a in (f"-{k}", v)), str(cli / "f_%d.exr"))
    assert len(list(ours.iterdir())) == 2
    for name in ("f_1.exr", "f_2.exr"):
        assert (ours / name).read_bytes() == (cli / name).read_bytes()
    g, b, r, a = _raw(ours / "f_1.exr", "gbrapf32le", np.float32).reshape(4, H, W)
    row, white = H // 2, LEVELS.size * CELL - CELL // 2  # alpha about 0.5, red 255
    assert 0.45 < a[row, white] < 0.55
    assert r[row, white] == pytest.approx(a[row, white], abs=0.01)


@pytest.mark.parametrize("pixel_format", [None, "rgb24"])
def test_exr_source_is_unpremultiplied_into_png(tmp_path, pixel_format):
    """The other way round: PNG takes straight alpha, also where the output
    then drops it."""
    _need("exr")
    exr = tmp_path / "src_%d.exr"
    _ffmpeg("-i", str(_rgba_png(tmp_path)), "-c:v", "exr", "-pix_fmt", "gbrapf32le", str(exr))
    ours, cli = tmp_path / "ours.mov", tmp_path / "cli.mov"
    _transcode(exr, ours, codec="png", pixel_format=pixel_format)
    _ffmpeg("-i", str(exr), "-c:v", "png",
            *(("-pix_fmt", pixel_format) if pixel_format else ()), str(cli))
    assert _stream_hashes(ours) == _stream_hashes(cli)
    out = _raw(ours, "rgba", np.uint8).reshape(H, W, 4)
    np.testing.assert_allclose(out[H // 2, CELL // 2::CELL, 0], LEVELS, atol=1)


# --- a pixel format the encoder does not take ----------------------------------

@pytest.fixture(scope="module")
def bt709_source(tmp_path_factory) -> Path:
    planes = [np.kron(np.random.default_rng(2).integers(16, 235, (H // s // 8, W // s // 8)),
                      np.ones((8, 8))).astype(np.uint8) for s in (1, 2, 2)]
    return _write(tmp_path_factory.mktemp("bt709") / "src.mkv", planes, "yuv420p",
                  ["-c:v", "ffv1"], colorspace="bt709", range="tv")


@pytest.mark.parametrize("codec, ext, pixel_format, options, taken", [
    ("libx264rgb", "mkv", "yuv420p", {"qp": "0", "threads": "1"}, "gbrp"),
    ("libx264", "mp4", "rgb24", {"qp": "0", "threads": "1"}, "yuv444p"),
    ("prores_ks", "mov", "rgb24", {}, "yuv444p12le"),
    ("mpeg2video", "mkv", "rgb24", {"qmin": "1", "qmax": "1", "threads": "1"}, "yuv420p"),
    ("ffvhuff", "mkv", "p010le", {}, "yuv420p10le"),
    ("png", "mov", "gray16le", {}, "gray16be"), ("png", "mov", "gray10le", {}, "gray16be"),
    ("png", "mov", "yuv420p", {}, "rgb24"), ("libsvtav1", "mp4", "rgb24", {}, "yuv420p")])
def test_an_unlisted_pixel_format_becomes_the_clis_and_is_tagged_for_it(
        bt709_source, tmp_path, codec, ext, pixel_format, options, taken):
    """The tags used to be those of the format asked for: RGB samples tagged
    bt709 (white read back yellow), YUV ones tagged gbr. And the closest gray
    was pal8, which nothing converts to."""
    _need(codec)
    ours, cli = tmp_path / f"ours.{ext}", tmp_path / f"cli.{ext}"
    nelux.transcode(bt709_source, ours, codec=codec, pixel_format=pixel_format, bit_rate=0,
                    options=dict(options))
    _ffmpeg("-i", str(bt709_source), "-c:v", codec, "-pix_fmt", pixel_format,
            *(a for k, v in options.items() for a in (f"-{k}", v)), str(cli))
    assert _tags(ours) == _tags(cli)
    assert _tags(ours)["pix_fmt"] == taken
    if codec not in ("libsvtav1", "mpeg2video"):  # their rate control differs
        assert _stream_hashes(ours) == _stream_hashes(cli)


def test_strict_refuses_an_unlisted_pixel_format(bt709_source, tmp_path):
    _need("libx264")
    with pytest.raises(RuntimeError, match="does not take pixel_format 'rgb24'"):
        nelux.transcode(bt709_source, tmp_path / "out.mkv", codec="libx264",
                        pixel_format="rgb24", strict=True)


@pytest.mark.parametrize("codec, pixel_format, taken", [
    ("hevc_nvenc", "yuv420p10le", "p010le"), ("hevc_nvenc", "yuv444p10le", "yuv444p10msble"),
    ("hevc_nvenc", "yuv422p10le", "p010le"), ("hevc_nvenc", "yuv422p", "nv12"),
    ("hevc_nvenc", "gray10le", "p010le"), ("hevc_nvenc", "gbrp10le", "p010le"),
    ("h264_nvenc", "yuv420p10le", "nv12"), ("h264_nvenc", "yuv444p10le", "yuv444p"),
    ("h264_nvenc", "p010le", "p010le"), ("av1_nvenc", "yuv444p10le", "p010le"),
    ("av1_nvenc", "gbrp", "nv12")])
def test_nvenc_gets_the_closest_format_it_takes(bt709_source, codec, pixel_format, taken):
    _need(codec)
    settings = nelux._nelux._transcode_settings(str(bt709_source), "x.mp4", codec, pixel_format)
    assert settings["pixel_format"] == taken


def test_h264_nvenc_codes_a_ten_bit_source_in_8_bits(matrix_sources, tmp_path):
    """Few GPUs code 10-bit H.264: the others refused the source's format."""
    _need_nvenc("h264_nvenc")
    out = tmp_path / "out.mp4"
    nelux.transcode(matrix_sources["bt709"], out, codec="h264_nvenc")
    assert _tags(out)["pix_fmt"] == "yuv420p"
    assert _tags(out)["color_space"] == "bt709"


# --- matrices libswscale lacks -----------------------------------------------

@pytest.fixture(scope="module")
def matrix_sources(tmp_path_factory) -> dict[str, Path]:
    tmp = tmp_path_factory.mktemp("matrix")
    rng = np.random.default_rng(1)
    planes = [np.kron(rng.integers(64, 940, (H // s // 8, W // s // 8)), np.ones((8, 8)))
              .astype(np.uint16) for s in (1, 2, 2)]
    return {m: _write(tmp / f"{m}.mkv", planes, "yuv420p10le", ["-c:v", "ffv1"],
                      colorspace=m, range="tv") for m in ("bt709", "ycgco", "ictcp", "bt2020c")}


@pytest.mark.parametrize("matrix", ["ycgco", "ictcp", "bt2020c"])
@pytest.mark.parametrize("codec, ext, pixel_format", [
    ("ffv1", "mkv", None), ("ffv1", "mkv", "yuv422p10le"), ("ffv1", "mkv", "yuv420p"),
    ("prores_ks", "mov", None)])
def test_yuv_with_an_unsupported_matrix_keeps_its_components(matrix_sources, tmp_path, matrix,
                                                             codec, ext, pixel_format):
    """Between YUV formats the matrix plays no part: the samples are those of
    the same planes tagged bt709, and the tag stays the source's."""
    ours, ref = tmp_path / f"ours.{ext}", tmp_path / f"ref.{ext}"
    _transcode(matrix_sources[matrix], ours, codec=codec, pixel_format=pixel_format)
    _transcode(matrix_sources["bt709"], ref, codec=codec, pixel_format=pixel_format)
    fmt = _tags(ref)["pix_fmt"]
    assert _tags(ours)["pix_fmt"] == fmt
    if codec == "ffv1":  # mov's colr atom cannot name every matrix
        assert _tags(ours)["color_space"] == matrix
    dtype = np.uint8 if fmt == "yuv420p" else np.uint16
    np.testing.assert_array_equal(_raw(ours, fmt, dtype), _raw(ref, fmt, dtype))


@pytest.mark.parametrize("matrix", ["ycgco", "ictcp", "bt2020c"])
@pytest.mark.parametrize("codec, ext, options", [
    ("png", "mov", {}), ("ffv1", "mkv", {"colorspace": "bt709"})])
def test_converting_from_an_unsupported_matrix_raises(matrix_sources, tmp_path, matrix, codec,
                                                      ext, options):
    with pytest.raises(ValueError, match=f"{matrix} matrix"):
        nelux.transcode(matrix_sources[matrix], tmp_path / f"out.{ext}", codec=codec,
                        options=options)


# --- monochrome H.264 into NVENC ----------------------------------------------

@pytest.mark.parametrize("ext", ["mkv", "mp4", "ts", "h264"])
@pytest.mark.parametrize("encoder", ["h264_nvenc", "hevc_nvenc"])
def test_nvenc_monochrome_h264_decodes_on_the_cpu(tmp_path, ext, encoder):
    """NVDEC returns a flat grey picture for 4:0:0 without an error, and
    libavcodec calls the stream yuv420p (avcC and Annex B parameter sets)."""
    _need("libx264")
    _need_nvenc(encoder)
    luma = _patches(16 + 219 * LEVELS / 255, np.uint8)
    src = _write(tmp_path / f"mono.{ext}", [luma], "gray",
                 ["-c:v", "libx264", "-qp", "0", "-g", "1"], frames=12, range="tv")
    out = tmp_path / "out.mp4"
    nelux.transcode(src, out, codec=encoder, bit_rate=0, options={"tune": "lossless"})
    planes = _raw(out, "yuv420p", np.uint8)
    np.testing.assert_allclose(_centres(planes), luma[0, CELL // 2::CELL], atol=1)
    np.testing.assert_allclose(planes[W * H:W * H * 3 // 2], 128, atol=1)


# --- HDR metadata --------------------------------------------------------------

@pytest.fixture(scope="module")
def hdr10_source(tmp_path_factory) -> Path:
    """HDR10 whose metadata is in the HEVC stream alone."""
    _need("libx265")
    planes = [np.full((H // s, W // s), v, np.uint16) for s, v in ((1, 500), (2, 480), (2, 540))]
    return _write(tmp_path_factory.mktemp("hdr") / "src.ts", planes, "yuv420p10le",
                  ["-c:v", "libx265", "-x265-params",
                   "log-level=0:hdr10=1:repeat-headers=1:max-cll=1000,400:master-display="
                   "G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,50)"],
                  frames=12, colorspace="bt2020nc", range="tv", color_trc="smpte2084",
                  color_primaries="bt2020")


def _hdr_metadata(path: Path) -> list[str]:
    out = subprocess.run([_FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_frames",
                          "-show_streams", "-read_intervals", "%+#1", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    probed = json.loads(out)
    return sorted(f"{level} {sorted(entry.items())}" for level in ("streams", "frames")
                  for entry in probed[level][0].get("side_data_list", [])
                  if entry["side_data_type"].startswith(("Mastering", "Content light")))


@pytest.mark.parametrize("codec, ext, options", [
    ("libx265", "mp4", {"x265-params": "log-level=0"}), ("libx265", "mkv", {}),
    ("libsvtav1", "mp4", {"preset": "12"}), ("libx264", "mp4", {}), ("ffv1", "mkv", {}),
    ("hevc_nvenc", "mp4", {})])
def test_hdr10_metadata_reaches_the_encoder(hdr10_source, tmp_path, codec, ext, options):
    (_need_nvenc if codec.endswith("nvenc") else _need)(codec)
    ours, cli = tmp_path / f"ours.{ext}", tmp_path / f"cli.{ext}"
    nelux.transcode(hdr10_source, ours, codec=codec, bit_rate=0, options=dict(options))
    _ffmpeg("-i", str(hdr10_source), "-c:v", codec,
            *(a for k, v in options.items() for a in (f"-{k}", v)), str(cli))
    assert len(_hdr_metadata(ours)) >= 2
    assert _hdr_metadata(ours) == _hdr_metadata(cli)


def _without_tags(path: Path, out: Path, ids: list[bytes]) -> Path:
    """The Matroska file with those entries of its Colour element voided."""
    data = bytearray(path.read_bytes())
    colour = data.index(b"\x55\xb0")
    for entry in ids:
        at = data.index(entry, colour, colour + 64)
        data[at:at + 3] = b"\xec\x40" + bytes([data[at + 2] & 0x7F])
    out.write_bytes(data)
    return out


_MATRIX, _TRANSFER, _PRIMARIES = b"\x55\xb1", b"\x55\xba", b"\x55\xbb"


@pytest.mark.parametrize("missing", [[_TRANSFER, _PRIMARIES], [_TRANSFER], [_MATRIX, _TRANSFER]],
                         ids=["matrix-only", "no-transfer", "primaries-only"])
def test_tags_the_container_leaves_open_come_from_the_stream(hdr10_source, tmp_path, missing):
    """A container with some colour tags hid the stream's others, and with
    them that it is HDR: no PQ tag and no metadata in the output."""
    full = tmp_path / "full.mkv"
    _ffmpeg("-i", str(hdr10_source), "-c", "copy", "-write_crc32", "0", str(full))
    src = _without_tags(full, tmp_path / "src.mkv", missing)
    ours, cli = tmp_path / "ours.mkv", tmp_path / "cli.mkv"
    nelux.transcode(src, ours, codec="ffv1")
    _ffmpeg("-i", str(src), "-c:v", "ffv1", str(cli))
    assert _hdr_tags(ours) == _hdr_tags(cli) == ("bt2020nc", "smpte2084", "bt2020")
    assert len(_hdr_metadata(ours)) >= 2
    assert _hdr_metadata(ours) == _hdr_metadata(cli)


def _hdr_tags(path: Path) -> tuple[str, ...]:
    out = subprocess.run([_FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=color_space,color_transfer,color_primaries", "-of", "json",
                          str(path)], check=True, capture_output=True, text=True).stdout
    stream = json.loads(out)["streams"][0]
    return tuple(stream.get(k) for k in ("color_space", "color_transfer", "color_primaries"))


def test_hdr10_metadata_in_the_container_needs_no_decode(hdr10_source, tmp_path):
    """Opening a 4K HDR source used to decode a frame whatever the container
    said. No frame of this one can be decoded."""
    src = tmp_path / "src.mp4"
    _ffmpeg("-i", str(hdr10_source), "-c:v", "libx265", "-x265-params", "log-level=0", str(src))
    packets = subprocess.run([_FFPROBE, "-v", "error", "-show_entries", "packet=pos,size", "-of",
                              "csv=p=0", str(src)], check=True, capture_output=True,
                             text=True).stdout.split()
    data = bytearray(src.read_bytes())
    for size, pos in (map(int, line.strip(",").split(",")[:2]) for line in packets):
        data[pos:pos + size] = bytes(size)
    src.write_bytes(data)
    settings = nelux._nelux._transcode_settings(str(src), "x.mkv", "libx265", None)
    assert any("side_data" in key for key in {**settings, **settings["options"]})


def test_nvenc_keeps_ten_bits_for_an_hdr_source(hdr10_source, tmp_path):
    """yuv420p10le, which NVENC does not take, came out as 8-bit HDR10."""
    _need_nvenc("hevc_nvenc")
    out = tmp_path / "out.mp4"
    nelux.transcode(hdr10_source, out, codec="hevc_nvenc", pixel_format="yuv420p10le")
    assert _tags(out)["pix_fmt"] == "yuv420p10le"
    assert _hdr_tags(out) == ("bt2020nc", "smpte2084", "bt2020")
    assert len(_hdr_metadata(out)) >= 2


def test_create_encoder_takes_the_options_an_hdr_source_needs(hdr10_source, tmp_path):
    """The call docs/usage.md gives for HDR."""
    out = tmp_path / "out.mp4"
    with nelux.VideoReader(str(hdr10_source)) as reader:
        frame = reader.read_frame()
        with reader.create_encoder(str(out), codec="libx265", pixel_format="yuv420p10le",
                                   options={"colorspace": "bt2020nc",
                                            "color_primaries": "bt2020",
                                            "color_trc": "smpte2084",
                                            "x265-params": "lossless=1:log-level=0"}) as encoder:
            encoder.encode_frame(frame)
    assert _tags(out)["pix_fmt"] == "yuv420p10le"
    assert _hdr_tags(out) == ("bt2020nc", "smpte2084", "bt2020")
    planes = _raw(out, "yuv420p10le", np.uint16)
    for plane, value in ((planes[:W * H], 500), (planes[W * H:W * H * 5 // 4], 480),
                         (planes[W * H * 5 // 4:], 540)):
        np.testing.assert_allclose(plane, value, atol=5)  # through 8-bit or 16-bit RGB


def test_create_encoder_keywords_win_over_the_readers(bt709_source):
    with nelux.VideoReader(str(bt709_source)) as reader:
        with reader.create_encoder(None, format="mkv", codec="ffv1", width=64, height=48,
                                   fps=10.0) as encoder:
            encoder.encode_frame(torch.zeros((48, 64, 3), dtype=torch.uint8))
        data = encoder.get_encoded_data()
    with nelux.VideoReader(bytes(data.numpy())) as encoded:
        assert (encoded.width, encoded.height, encoded.fps) == (64, 48, 10.0)


def test_hdr10_metadata_reaches_every_encode_worker(hdr10_source, tmp_path):
    out = tmp_path / "out.mkv"
    nelux.transcode(hdr10_source, out, codec="libx265", options={"crf": "30", "g": "4"},
                    encode_workers=2, strict=True)
    assert len(_hdr_metadata(out)) >= 2


@pytest.mark.parametrize("options, kept", [
    ({"color_trc": "bt709"}, False), ({"color_primaries": "bt709"}, False),
    ({"color_trc": "smpte2084", "color_primaries": "9"}, True)])
def test_hdr10_metadata_is_dropped_with_the_colours_it_describes(hdr10_source, tmp_path,
                                                                 options, kept):
    out = tmp_path / "out.mkv"
    nelux.transcode(hdr10_source, out, codec="ffv1", options=options)
    assert bool(_hdr_metadata(out)) == kept


@pytest.mark.parametrize("side_data", ["1", "1,1;11", "1,1;11=0", "1,1;11=zz", "1,1;999=00",
                                       "1,1;11=00", "1,1;x"])
def test_malformed_source_side_data_raises(tmp_path, side_data):
    _need("libx264")
    with pytest.raises(ValueError, match="HDR metadata"):
        nelux.VideoEncoder(str(tmp_path / "x.mp4"), codec="libx264", width=64, height=64,
                           _source_side_data=side_data,
                           options={"color_primaries": "bt709", "color_trc": "bt709"})


@pytest.mark.parametrize("key", ["_decoded_frames", "_source_side_data"])
def test_the_frames_origin_is_not_an_option(tmp_path, key):
    _need("libx264")
    with pytest.raises(RuntimeError, match=f"'{key}' is not an option"):
        nelux.VideoEncoder(str(tmp_path / "x.mp4"), codec="libx264", width=64, height=64,
                           strict=True, options={key: "1"})


# --- options --------------------------------------------------------------------

def test_limited_gray_stays_limited_when_asked_to(tmp_path):
    _need("ffv1")
    src, out = _gray_source(tmp_path, 8, "tv"), tmp_path / "out.mkv"
    nelux.transcode(src, out, codec="ffv1", options={"color_range": "tv"}, strict=True)
    assert _stream_hashes(out) == _stream_hashes(src)
    assert _tags(out)["color_range"] == "tv"


@pytest.mark.parametrize("codec, ext, options, message", [
    ("mpeg2video", "ts", {"color_range": "pc"}, "color_range=pc does not reach"),
    ("mjpeg", "avi", {"colorspace": "bt709"}, "colorspace=bt709 does not reach")])
def test_a_colour_option_the_output_cannot_carry_warns(tmp_path, codec, ext, options, message):
    _need(codec)
    src = _write(tmp_path / "src.mkv", [_patches(LEVELS, np.uint8), np.full(W * H // 2, 128, np.uint8)],
                 "yuv420p", ["-c:v", "ffv1"], colorspace="bt709", range="tv")
    out = tmp_path / f"out.{ext}"
    with pytest.warns(RuntimeWarning, match=message):
        nelux.transcode(src, out, codec=codec, options=options)
    with pytest.warns(RuntimeWarning, match=message):
        nelux.transcode(src, out, codec=codec, options=options, strict=True)
    # The same tag from the source is no request.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nelux.transcode(src, out, codec=codec, strict=True)


def test_a_pixel_format_of_none_means_the_sources(tmp_path):
    src = _write(tmp_path / "src.mkv", [_patches(LEVELS * 4, np.uint16)] * 3, "yuv444p10le",
                 ["-c:v", "ffv1"], colorspace="bt709", range="tv")
    out = tmp_path / "out.mkv"
    nelux.transcode(src, out, codec="ffv1", pixel_format=None, bit_rate=None)
    assert _tags(out)["pix_fmt"] == "yuv444p10le"


def test_raw_video_the_container_cannot_name_is_refused(tmp_path):
    """mov has no code for raw yuv420p: the file could not be read back."""
    src = _write(tmp_path / "src.mkv", [_patches(LEVELS, np.uint8), np.full(W * H // 2, 128, np.uint8)],
                 "yuv420p", ["-c:v", "ffv1"])
    with pytest.raises(RuntimeError, match="cannot hold rawvideo in yuv420p"):
        nelux.transcode(src, tmp_path / "out.mov", codec="rawvideo")
    nelux.transcode(src, tmp_path / "out.avi", codec="rawvideo")
    assert _tags(tmp_path / "out.avi")["pix_fmt"] == "yuv420p"


def test_a_left_crop_is_applied_exactly(tmp_path):
    """The decoder kept the hidden columns: a frame wider than the video."""
    _need("libx264")
    ramp = np.tile(np.arange(16, 16 + W // 2).repeat(2), (H, 1)).astype(np.uint8)
    whole = _write(tmp_path / "whole.mkv", [ramp, np.full(W * H // 2, 128, np.uint8)], "yuv420p",
                   ["-c:v", "libx264", "-qp", "0"])
    src, out = tmp_path / "crop.mp4", tmp_path / "out.mkv"
    _ffmpeg("-i", str(whole), "-c", "copy", "-bsf:v", "h264_metadata=crop_left=10", str(src))
    nelux.transcode(src, out, codec="ffv1")
    luma = _raw(out, "yuv420p", np.uint8)[:(W - 10) * H].reshape(H, W - 10)
    np.testing.assert_array_equal(luma, ramp[:, 10:])


@pytest.mark.parametrize("codec", ["h264", "hevc"])
@pytest.mark.parametrize("crop", ["crop_left=32", "crop_top=32", "crop_left=16:crop_top=16"])
def test_nvenc_gets_the_cropped_picture(tmp_path, codec, crop):
    """The whole coded picture was squeezed into the cropped size."""
    _need_nvenc(f"{codec}_nvenc")
    whole, src, out = (tmp_path / name for name in ("whole.mkv", "crop.mkv", "out.mkv"))
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=512x256:r=25:d=0.2", "-c:v", f"{codec}_nvenc",
            "-tune", "lossless", "-pix_fmt", "yuv420p", str(whole))
    _ffmpeg("-i", str(whole), "-c", "copy", "-bsf:v", f"{codec}_metadata={crop}", str(src))
    nelux.transcode(src, out, codec=f"{codec}_nvenc", options={"tune": "lossless"})
    np.testing.assert_array_equal(_raw(out, "yuv420p", np.uint8), _raw(src, "yuv420p", np.uint8))


@pytest.mark.parametrize("ext", ["mkv", "mxf", "mov"])
@pytest.mark.parametrize("codec", ["libx264", "prores_ks", "ffv1"])
def test_reserved_tags_count_as_none(tmp_path, ext, codec):
    """Some ProRes files have 0 for primaries and transfer, which no encoder takes."""
    _need(codec)
    src, out = tmp_path / f"src.{ext}", tmp_path / "out.mkv"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=0.2", "-vf",
            "setparams=colorspace=bt709", "-c:v", "prores_ks", "-bsf:v",
            "prores_metadata=color_primaries=unknown:color_trc=unknown:colorspace=bt709", str(src))
    for pixel_format in (None, "yuv420p10le", "yuv422p"):  # copied, and converted
        nelux.transcode(src, out, codec=codec, pixel_format=pixel_format)
        assert len(nelux.VideoReader(str(out))) == 5


@pytest.mark.parametrize("ext", ["mkv", "mp4"])
@pytest.mark.parametrize("tags", [("bt2020", "smpte2084", "bt2020nc"), ("bt709", "bt709", "bt709")])
@pytest.mark.parametrize("codec", ["libx264", "ffv1"])
def test_tags_only_the_container_has_are_kept(tmp_path, ext, tags, codec):
    """HDR ones were dropped, and other ones written on a picture converted from BT.601."""
    _need("libx265")
    _need(codec)
    whole, src, out = tmp_path / "whole.mkv", tmp_path / f"src.{ext}", tmp_path / "out.mkv"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=0.12", "-pix_fmt", "yuv420p10le",
            "-c:v", "libx265", "-x265-params", "log-level=none", str(whole))
    primaries, transfer, matrix = tags
    _ffmpeg("-i", str(whole), "-c", "copy", "-color_primaries", primaries, "-color_trc", transfer,
            "-colorspace", matrix, str(src))
    options = {"qp": "0"} if codec == "libx264" else {}
    nelux.transcode(src, out, codec=codec, options=options)
    np.testing.assert_array_equal(_raw(out, "yuv420p10le", "<u2"), _raw(src, "yuv420p10le", "<u2"))
    assert _tags(out)["color_space"] == matrix
    properties = nelux.VideoReader(str(out)).get_properties()
    assert properties["color_primaries"] == primaries
