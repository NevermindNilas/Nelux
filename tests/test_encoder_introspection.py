"""describe_encoder / describe_pixel_format / describe_filter / describe_muxer.

A caller that takes encoder settings from a person -- an ffmpeg-style string
such as ``-c:v libx265 -pix_fmt yuv420p10le -vf hqdn3d -movflags +faststart``
-- has to know, before it opens anything, whether the codec exists, which
pixel formats it takes, which keys are its options, and which filter and muxer
names are real. ``get_available_encoders()`` answered the first question only.

The answers are read from the same static tables the ffmpeg CLI prints with
``-h encoder=``, ``-h muxer=`` and ``-filters``, so the bundled CLI is the
reference wherever it prints the same fact. Nothing here opens an encoder:
h264_nvenc is described on a machine with no GPU.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

import nelux

_HERE = Path(__file__).resolve().parent


def _find_tool(name: str) -> str | None:
    for candidate in (name, f"{name}.exe"):
        bundled = _HERE.parent / "external" / "ffmpeg" / "bin" / candidate
        if bundled.exists():
            return str(bundled)
    return shutil.which(name)


_FFMPEG = _find_tool("ffmpeg")
_ENCODERS = {e["name"] for e in nelux.get_available_encoders()}

_CODECS = ["libx264", "libx265", "libsvtav1", "prores_ks", "ffv1", "h264_nvenc"]

_OPTION_KEYS = {"name", "help", "type", "min", "max", "default", "constants", "private"}
_OPTION_TYPES = {
    "int", "int64", "uint", "uint64", "float", "double", "string", "bool", "flags",
    "rational", "dict", "binary", "duration", "image_size", "video_rate", "pixel_fmt",
    "sample_fmt", "color", "chlayout", "other",
}


def _need(codec: str) -> None:
    if codec not in _ENCODERS:
        pytest.skip(f"{codec} encoder not in this FFmpeg build")


def _cli(*args: str) -> str:
    if _FFMPEG is None:
        pytest.skip("ffmpeg not found")
    r = subprocess.run([_FFMPEG, "-hide_banner", *args], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _option(desc: dict, name: str, private: bool) -> dict:
    found = [o for o in desc["options"] if o["name"] == name and o["private"] is private]
    assert len(found) == 1, f"{name} (private={private}): {found}"
    return found[0]


# --- describe_encoder ---------------------------------------------------------


@pytest.mark.parametrize("codec", _CODECS)
def test_encoder_description_has_the_documented_shape(codec):
    _need(codec)
    d = nelux.describe_encoder(codec)
    assert set(d) == {"name", "long_name", "is_hardware", "pixel_formats",
                      "default_bit_rate", "options"}
    assert d["name"] == codec
    assert isinstance(d["long_name"], str) and d["long_name"]
    assert d["is_hardware"] is (codec == "h264_nvenc")
    assert isinstance(d["default_bit_rate"], int)
    assert d["pixel_formats"] and all(isinstance(f, str) for f in d["pixel_formats"])
    assert d["options"]
    for o in d["options"]:
        assert set(o) == _OPTION_KEYS, o
        assert isinstance(o["name"], str) and o["name"]
        assert isinstance(o["help"], str)
        assert o["type"] in _OPTION_TYPES, o
        assert isinstance(o["min"], float) and isinstance(o["max"], float)
        assert o["default"] is None or isinstance(o["default"], str)
        assert all(isinstance(c, str) for c in o["constants"])
        assert isinstance(o["private"], bool)
    # The encoder's own options and the generic AVCodecContext ones are both there.
    assert any(o["private"] for o in d["options"])
    assert _option(d, "b", False)["type"] == "int64"
    assert _option(d, "g", False)["type"] == "int"


@pytest.mark.parametrize("codec", _CODECS)
def test_encoder_agrees_with_get_available_encoders(codec):
    _need(codec)
    listed = next(e for e in nelux.get_available_encoders() if e["name"] == codec)
    d = nelux.describe_encoder(codec)
    assert {k: d[k] for k in ("name", "long_name", "is_hardware")} == listed


@pytest.mark.parametrize("codec", _CODECS)
def test_pixel_formats_are_the_cli_list_without_hardware_surfaces(codec):
    _need(codec)
    line = re.search(r"Supported pixel formats: (.*)", _cli("-h", f"encoder={codec}"))
    assert line, "the CLI printed no pixel format list"
    cli = line.group(1).split()
    software = [f for f in cli if not nelux.describe_pixel_format(f)["is_hwaccel"]]
    assert nelux.describe_encoder(codec)["pixel_formats"] == software
    if codec == "h264_nvenc":
        assert "cuda" in cli and "cuda" not in software


@pytest.mark.parametrize("codec", _CODECS)
def test_private_options_are_the_ones_the_cli_lists(codec):
    """`ffmpeg -h encoder=X` prints the encoder's own AVOptions as "  -name"."""
    _need(codec)
    cli = set(re.findall(r"^  -(\S+)\s+<", _cli("-h", f"encoder={codec}"), flags=re.M))
    ours = {o["name"] for o in nelux.describe_encoder(codec)["options"] if o["private"]}
    assert ours == cli


def test_x264_options_carry_type_default_and_range():
    _need("libx264")
    d = nelux.describe_encoder("libx264")
    assert d["default_bit_rate"] == 0  # libx264's defaults table: CRF, no rate
    preset = _option(d, "preset", True)
    assert preset["type"] == "string" and preset["default"] == "medium"
    crf = _option(d, "crf", True)
    assert crf["type"] == "float" and crf["default"] == "-1" and crf["min"] == -1.0
    assert _option(d, "tune", True)["default"] is None
    aud = _option(d, "aud", True)
    assert aud["type"] == "bool" and (aud["min"], aud["max"]) == (-1.0, 1.0)
    flags = _option(d, "flags", False)
    assert flags["type"] == "flags"
    assert {"cgop", "global_header", "qscale"} <= set(flags["constants"])
    assert "yuv420p10le" in d["pixel_formats"] and "rgb24" not in d["pixel_formats"]


def test_named_constants_are_listed_where_the_codec_defines_them():
    _need("libsvtav1")
    _need("prores_ks")
    # NVENC's presets are an int option with named values; the default is
    # reported by name, as the CLI's help prints it.
    if "h264_nvenc" in _ENCODERS:
        preset = _option(nelux.describe_encoder("h264_nvenc"), "preset", True)
        assert preset["type"] == "int"
        assert {"p1", "p4", "p7", "slow", "medium", "fast"} <= set(preset["constants"])
        assert preset["default"] == "p4"
        rc = _option(nelux.describe_encoder("h264_nvenc"), "rc", True)
        assert {"constqp", "vbr", "cbr"} <= set(rc["constants"])
    profile = _option(nelux.describe_encoder("prores_ks"), "profile", True)
    assert {"proxy", "lt", "standard", "hq", "4444", "4444xq"} <= set(profile["constants"])
    assert nelux.describe_encoder("libsvtav1")["pixel_formats"] == ["yuv420p", "yuv420p10le"]
    assert nelux.describe_encoder("prores_ks")["pixel_formats"] == [
        "yuv422p10le", "yuv444p10le", "yuva444p10le"]


def test_no_constant_row_is_reported_as_an_option():
    _need("libx265")
    names = [o["name"] for o in nelux.describe_encoder("prores_ks")["options"] if o["private"]]
    assert "hq" not in names and "4444" not in names
    generic = [o["name"] for o in nelux.describe_encoder("libx265")["options"]
               if not o["private"]]
    assert "cgop" not in generic  # a value of "flags", not a key
    assert len(generic) == len(set(generic))
    # Audio-only and decode-only generic options are not offered for video.
    assert "ar" not in generic and "ac" not in generic and "skip_frame" not in generic


def test_default_bit_rate_is_the_fresh_context_value():
    _need("ffv1")
    # 200 kb/s is libavcodec's generic default; libx264/libx265/libsvtav1 zero
    # it in their defaults table so that their CRF runs.
    assert nelux.describe_encoder("ffv1")["default_bit_rate"] == 200000
    for codec in ("libx264", "libx265", "libsvtav1"):
        if codec in _ENCODERS:
            assert nelux.describe_encoder(codec)["default_bit_rate"] == 0, codec


@pytest.mark.parametrize("name", ["", "libx266", "h264", "aac", "libmp3lame", "yuv420p"])
def test_unknown_or_non_video_encoder_is_none(name):
    # "h264" is a decoder name here, aac an audio encoder.
    assert nelux.describe_encoder(name) is None


def test_every_available_encoder_can_be_described():
    for e in nelux.get_available_encoders():
        d = nelux.describe_encoder(e["name"])
        assert d is not None and d["name"] == e["name"]
        assert not any(nelux.describe_pixel_format(f)["is_hwaccel"]
                       for f in d["pixel_formats"]), e["name"]


# --- describe_pixel_format ----------------------------------------------------


@pytest.mark.parametrize(
    "name,bits,components,rgb,gray,alpha,chroma,full",
    [
        ("yuv420p", 8, 3, False, False, False, "420", False),
        ("yuvj420p", 8, 3, False, False, False, "420", True),
        ("yuvj444p", 8, 3, False, False, False, "444", True),
        ("nv12", 8, 3, False, False, False, "420", False),
        ("p010le", 10, 3, False, False, False, "420", False),
        ("yuv422p10le", 10, 3, False, False, False, "422", False),
        ("yuv444p10le", 10, 3, False, False, False, "444", False),
        ("yuva444p10le", 10, 4, False, False, True, "444", False),
        ("yuv411p", 8, 3, False, False, False, "411", False),
        ("yuv410p", 8, 3, False, False, False, "410", False),
        ("yuv440p", 8, 3, False, False, False, "440", False),
        ("rgb24", 8, 3, True, False, False, "", False),
        ("rgba", 8, 4, True, False, True, "", False),
        ("gbrp10le", 10, 3, True, False, False, "", False),
        ("rgb48be", 16, 3, True, False, False, "", False),
        ("gray", 8, 1, False, True, False, "", False),
        ("gray16le", 16, 1, False, True, False, "", False),
        ("ya8", 8, 2, False, True, True, "", False),
    ],
)
def test_pixel_format_description(name, bits, components, rgb, gray, alpha, chroma, full):
    assert nelux.describe_pixel_format(name) == {
        "name": name, "bits": bits, "components": components, "is_rgb": rgb,
        "is_gray": gray, "has_alpha": alpha, "is_hwaccel": False, "chroma": chroma,
        "full_range_default": full,
    }


def test_hardware_and_odd_pixel_formats():
    cuda = nelux.describe_pixel_format("cuda")
    assert cuda["is_hwaccel"] is True and cuda["chroma"] == "" and not cuda["is_gray"]
    # A palette counts one component and 1-bit mono is not a gray depth.
    assert nelux.describe_pixel_format("pal8")["is_gray"] is False
    assert nelux.describe_pixel_format("monow")["is_gray"] is False


@pytest.mark.parametrize("name", ["", "yuv999p", "yuv420p10bit", "libx264", "YUV420P"])
def test_unknown_pixel_format_is_none(name):
    assert nelux.describe_pixel_format(name) is None


def test_endianless_name_resolves_to_the_native_format():
    """av_get_pix_fmt takes "yuv420p10" for the native-endian format, as -pix_fmt does."""
    import sys

    assert nelux.describe_pixel_format("yuv420p10")["name"] == f"yuv420p10{sys.byteorder[0]}e"


def test_bit_depth_matches_the_cli_table():
    """`ffmpeg -pix_fmts` prints NB_COMPONENTS and BIT_DEPTHS for every format."""
    rows = re.findall(r"^[I.][O.][H.][P.][B.]\s+(\S+)\s+(\d+)\s+\d+\s+([\d-]+)$",
                      _cli("-pix_fmts"), flags=re.M)
    assert len(rows) > 150
    for name, components, depths in rows:
        d = nelux.describe_pixel_format(name)
        assert d is not None, name
        assert d["components"] == int(components), name
        assert d["bits"] == max(int(x) for x in depths.split("-")), name


# --- describe_filter / get_available_filters ----------------------------------


def test_filter_description_shape():
    d = nelux.describe_filter("scale")
    assert set(d) == {"name", "description", "inputs", "outputs", "video_inputs",
                      "video_outputs", "is_hardware", "options"}
    assert d["name"] == "scale" and d["description"]
    assert (d["inputs"], d["outputs"], d["video_inputs"], d["video_outputs"]) == (1, 1, 1, 1)
    assert d["is_hardware"] is False
    assert {"w", "h", "flags", "out_color_matrix", "out_range"} <= set(d["options"])
    assert len(d["options"]) == len(set(d["options"]))


@pytest.mark.parametrize(
    "name,inputs,outputs,video_in,video_out",
    [
        ("format", 1, 1, 1, 1),
        ("fps", 1, 1, 1, 1),
        ("hqdn3d", 1, 1, 1, 1),
        ("overlay", 2, 1, 2, 1),
        ("concat", -1, -1, 0, 0),   # pads come from n=/v=/a=
        ("split", 1, -1, 1, 0),
        ("hstack", -1, 1, 0, 1),
        ("volume", 1, 1, 0, 0),     # audio
        ("testsrc", 0, 1, 0, 1),    # a source
    ],
)
def test_filter_pad_counts(name, inputs, outputs, video_in, video_out):
    d = nelux.describe_filter(name)
    if d is None:
        pytest.skip(f"{name} filter not in this FFmpeg build")
    assert (d["inputs"], d["outputs"], d["video_inputs"], d["video_outputs"]) == (
        inputs, outputs, video_in, video_out)


@pytest.mark.parametrize("name", ["hwupload", "hwupload_cuda", "scale_vulkan", "scale_cuda",
                                  "scale_vaapi", "scale_qsv", "scale_npp", "avgblur_opencl"])
def test_hardware_filters_are_flagged(name):
    d = nelux.describe_filter(name)
    if d is None:
        pytest.skip(f"{name} filter not in this FFmpeg build")
    assert d["is_hardware"] is True


@pytest.mark.parametrize("name", ["", "nosuchfilter", "libx264", "Scale"])
def test_unknown_filter_is_none(name):
    assert nelux.describe_filter(name) is None


def test_available_filters_are_the_cli_video_to_video_ones():
    """`ffmpeg -filters` prints each filter's pads: "V->V" is one video in, one out."""
    cli = set(re.findall(r"^ [T.][S.] (\S+)\s+V->V\s", _cli("-filters"), flags=re.M))
    ours = nelux.get_available_filters()
    assert len(ours) == len(set(ours))
    assert set(ours) == cli
    assert {"scale", "format", "fps", "crop", "pad"} <= set(ours)
    assert not {"overlay", "concat", "split", "volume", "testsrc", "buffer"} & set(ours)
    for name in ours:
        d = nelux.describe_filter(name)
        assert (d["video_inputs"], d["video_outputs"]) == (1, 1), name


# --- describe_muxer -----------------------------------------------------------


def test_muxer_description_shape():
    d = nelux.describe_muxer("mp4")
    assert set(d) == {"name", "long_name", "extensions", "options"}
    assert d["name"] == "mp4" and d["long_name"] and d["extensions"] == ["mp4"]
    assert {"movflags", "brand", "frag_duration"} <= set(d["options"])
    # Generic AVFormatContext options that apply to writing are there too.
    assert {"fflags", "flush_packets", "avoid_negative_ts"} <= set(d["options"])
    # ...and the demuxing-only ones are not, nor the values of "movflags".
    assert not {"probesize", "analyzeduration", "faststart"} & set(d["options"])
    assert len(d["options"]) == len(set(d["options"]))


def test_muxer_private_options_are_the_ones_the_cli_lists():
    for name in ("mp4", "matroska", "mov"):
        cli = set(re.findall(r"^  -(\S+)\s+<", _cli("-h", f"muxer={name}"), flags=re.M))
        assert cli, name
        assert cli <= set(nelux.describe_muxer(name)["options"]), name


@pytest.mark.parametrize(
    "path,muxer",
    [
        ("out.mp4", "mp4"),
        ("out.mkv", "matroska"),
        ("out.mov", "mov"),
        ("out.webm", "webm"),
        ("C:/clips/final cut.avi", "avi"),
        ("/tmp/frames_%05d.png", "image2"),
        ("matroska", "matroska"),
        ("nut", "nut"),
    ],
)
def test_muxer_resolves_by_name_then_by_path(path, muxer):
    assert nelux.describe_muxer(path)["name"] == muxer


def test_muxer_resolves_a_path_like_the_encoder_does(tmp_path):
    """The muxer described for a path is the one VideoEncoder writes it with."""
    if _find_tool("ffprobe") is None or "ffv1" not in _ENCODERS:
        pytest.skip("ffprobe or ffv1 not available")
    import torch

    for ext in ("mkv", "avi", "nut", "mp4"):
        out = tmp_path / f"clip.{ext}"
        with nelux.VideoEncoder(str(out), codec="ffv1", width=64, height=48) as enc:
            enc.encode_frame(torch.zeros(48, 64, 3, dtype=torch.uint8))
        r = subprocess.run([_find_tool("ffprobe"), "-v", "error", "-show_entries",
                            "format=format_name", "-of", "default=nw=1:nk=1", str(out)],
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        described = nelux.describe_muxer(str(out))
        assert described["name"].split(",")[0] in r.stdout.strip().split(","), ext
        assert ext in described["extensions"]


@pytest.mark.parametrize("name", ["", "nosuchmuxer", "clip.nosuchext", "libx264"])
def test_unknown_muxer_is_none(name):
    assert nelux.describe_muxer(name) is None


def test_introspection_is_exported_from_the_package():
    for name in ("describe_encoder", "describe_pixel_format", "describe_filter",
                 "describe_muxer", "get_available_filters"):
        assert name in nelux.__all__ and callable(getattr(nelux, name))
