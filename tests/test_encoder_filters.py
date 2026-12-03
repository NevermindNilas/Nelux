"""VideoEncoder(filters=...): an ffmpeg ``-vf`` graph between the RGB conversion and the codec.

The graph sits where the ffmpeg CLI's sits when it re-encodes a file: it sees
frames in the encoder's pixel format, and what leaves it is encoded. That
placement is what these tests pin, by comparing against the bundled CLI: the
unfiltered Nelux output, written losslessly (ffv1), run through
``ffmpeg -vf <same graph>`` must decode to the frames Nelux wrote with
``filters=<same graph>`` -- exactly, frame for frame.

Everything here runs on the CPU. NVENC takes the same route (the filtered host
frame is uploaded by the encoder) and is not exercised by this file.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import threading
from pathlib import Path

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
_FILTERS = set(nelux.get_available_filters())


def _need(codec: str) -> None:
    if codec not in _ENCODERS:
        pytest.skip(f"{codec} encoder not in this FFmpeg build")


def _need_filters(graph: str) -> None:
    """Skip when a filter of a plain a,b=c,d chain is not in this build."""
    for part in graph.split(","):
        name = part.split("=")[0].strip()
        if name and nelux.describe_filter(name) is None:
            pytest.skip(f"{name} filter not in this FFmpeg build")


def _frames(w: int, h: int, n: int, dtype=torch.uint8) -> torch.Tensor:
    """A gradient with a block moving across it and a little moving noise:
    something for a denoiser, a sharpener and a temporal filter to change."""
    gen = torch.Generator().manual_seed(7)
    ys = torch.linspace(0, 255, h).view(h, 1, 1).expand(h, w, 1)
    xs = torch.linspace(0, 255, w).view(1, w, 1).expand(h, w, 1)
    base = torch.cat([xs, ys, 255 - xs], dim=2)
    noise = torch.randint(-12, 13, (h, w, 3), generator=gen)
    out = []
    for i in range(n):
        f = (base + noise.roll(3 * i, dims=1)).clamp(0, 255)
        x = (7 * i) % (w - 32)
        f[h // 4 : h // 4 + 32, x : x + 32] = torch.tensor([240.0, 40.0, 40.0])
        out.append(f)
    frames = torch.stack(out)
    if dtype == torch.uint16:
        return (frames * 257.0).round().clamp(0, 65535).to(torch.int32).to(torch.uint16)
    return frames.to(torch.uint8)


def _write(path, frames: torch.Tensor, fps=24.0, **kwargs) -> VideoEncoder:
    h, w = frames.shape[1], frames.shape[2]
    enc = VideoEncoder(path if path is None else str(path), width=w, height=h, fps=fps,
                       **kwargs)
    for f in frames:
        enc.encode_frame(f.contiguous())
    enc.close()
    return enc


def _stream(path, entries: str = "codec_name,pix_fmt,width,height") -> dict[str, str]:
    r = subprocess.run(
        [_FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", f"stream={entries}", "-of", "default=nw=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)


def _frame_md5(path) -> list[str]:
    """One hash per decoded video frame, in order."""
    r = subprocess.run(
        [_FFMPEG, "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "framemd5", "-"],
        capture_output=True, text=True, check=True,
    )
    return [line.rsplit(",", 1)[1].strip() for line in r.stdout.splitlines()
            if line and not line.startswith("#")]


def _cli_filter(src: Path, dst: Path, graph: str, pix_fmt: str) -> None:
    subprocess.run(
        [_FFMPEG, "-v", "error", "-y", "-i", str(src), "-vf", graph, "-c:v", "ffv1",
         "-pix_fmt", pix_fmt, str(dst)],
        check=True, capture_output=True,
    )


def _decode(path, pix_fmt: str, w: int, h: int, channels: int) -> torch.Tensor:
    r = subprocess.run(
        [_FFMPEG, "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo",
         "-pix_fmt", pix_fmt, "-"],
        capture_output=True, check=True,
    )
    data = torch.frombuffer(bytearray(r.stdout), dtype=torch.uint8)
    return data.view(-1, h, w, channels)


# --- (1) an identity graph changes nothing -------------------------------------


@pytest.mark.parametrize(
    "name,kwargs,dtype",
    [
        ("out.mp4", dict(codec="libx264", pixel_format="yuv420p"), torch.uint8),
        ("out.nut", dict(codec="ffv1", pixel_format="yuv444p"), torch.uint8),
        ("out.mp4", dict(codec="libx264", pixel_format="yuv420p10le"), torch.uint16),
        ("out.mov", dict(codec="prores_ks"), torch.uint16),
        ("out.avi", dict(codec="mpeg4"), torch.uint8),
        ("out.avi", dict(codec="mjpeg", pixel_format="yuvj420p"), torch.uint8),
    ],
)
def test_null_graph_writes_the_same_file(tmp_path, name, kwargs, dtype):
    """filters="null" is the unfiltered encode, byte for byte: same frames, same
    timestamps, same colour tags, same codec settings."""
    _need(kwargs["codec"])
    frames = _frames(160, 120, 12, dtype)
    plain = tmp_path / ("plain_" + name)
    nulled = tmp_path / ("null_" + name)
    a = _write(plain, frames, **kwargs)
    b = _write(nulled, frames, filters="null", **kwargs)
    assert plain.read_bytes() == nulled.read_bytes()
    assert (a.width, a.height, a.pixel_format) == (b.width, b.height, b.pixel_format)
    assert _frame_md5(plain) == _frame_md5(nulled)
    assert len(_frame_md5(nulled)) == 12


def test_null_graph_at_an_ntsc_rate_keeps_the_exact_rate(tmp_path):
    _need("libx264")
    frames = _frames(160, 120, 10)
    plain, nulled = tmp_path / "plain.mp4", tmp_path / "null.mp4"
    _write(plain, frames, fps=23.976, codec="libx264")
    _write(nulled, frames, fps=23.976, codec="libx264", filters="null")
    assert plain.read_bytes() == nulled.read_bytes()
    assert _stream(nulled, "r_frame_rate")["r_frame_rate"] == "24000/1001"


def test_empty_filters_string_is_no_filters(tmp_path):
    _need("libx264")
    frames = _frames(160, 120, 6)
    plain, empty = tmp_path / "plain.mp4", tmp_path / "empty.mp4"
    _write(plain, frames, codec="libx264")
    _write(empty, frames, codec="libx264", filters="")
    assert plain.read_bytes() == empty.read_bytes()


def test_null_graph_through_the_banded_and_row_loader_converts(tmp_path):
    """Large frames and CHW views are converted by the convert pool straight
    from the caller's tensor; their frames go through the graph like staged
    ones."""
    _need("libx264")
    big = _frames(1280, 720, 3)
    big = torch.nn.functional.interpolate(
        big.permute(0, 3, 1, 2).float(), size=(1440, 2560)).round().to(torch.uint8)
    big = big.contiguous(memory_format=torch.contiguous_format)
    # [N,3,H,W] -> an [H,W,3] view of planar memory: the row loader's case.
    views = big.permute(0, 2, 3, 1)
    assert not views[0].is_contiguous()
    outs = []
    for label, filters in (("plain", None), ("null", "null")):
        out = tmp_path / f"{label}.mp4"
        enc = VideoEncoder(str(out), codec="libx264", width=2560, height=1440, fps=24.0,
                           preset="ultrafast", filters=filters)
        for f in views:
            enc.encode_frame(f)
        for f in views:
            enc.encode_frame(f.contiguous())
        enc.close()
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]


# --- (2) the sink's size is the encoded size ------------------------------------


def test_scale_changes_the_encoded_size_and_the_properties(tmp_path):
    _need("libx264")
    out = tmp_path / "out.mp4"
    frames = _frames(640, 360, 8)
    enc = VideoEncoder(str(out), codec="libx264", width=640, height=360, fps=24.0,
                       filters="scale=320:180")
    assert (enc.width, enc.height, enc.pixel_format) == (320, 180, "yuv420p")
    # encode_frame keeps taking the constructor's size, not the encoded one.
    with pytest.raises(ValueError, match="360x640x3"):
        enc.encode_frame(torch.zeros(180, 320, 3, dtype=torch.uint8))
    for f in frames:
        enc.encode_frame(f)
    enc.close()
    assert (enc.width, enc.height) == (320, 180)  # still answer after close
    s = _stream(out, "width,height,pix_fmt,nb_read_frames,r_frame_rate")
    assert (s["width"], s["height"], s["pix_fmt"]) == ("320", "180", "yuv420p")
    assert s["nb_read_frames"] == "8" and s["r_frame_rate"] == "24/1"


def test_properties_without_filters_are_the_constructor_size(tmp_path):
    _need("libx264")
    enc = VideoEncoder(str(tmp_path / "out.mp4"), codec="libx264", width=160, height=120)
    assert (enc.width, enc.height) == (160, 120)
    enc.close()


@pytest.mark.parametrize("graph,sar", [
    ("scale=320:240", "N/A"),
    ("scale=320:240,setsar=4/3", "4:3"),
    ("scale=320:240,setdar=16/9", "4:3"),
    ("setsar=1", "1:1"),
])
def test_pixel_aspect_is_tagged_as_the_cli_tags_it(tmp_path, graph, sar):
    """Tensors carry no pixel aspect, like the CLI's image and raw inputs, so
    a scale alone tags none; setsar/setdar name one and it reaches the file."""
    _need("libx264")
    frames = _frames(640, 360, 4)
    base, ours, cli = tmp_path / "base.nut", tmp_path / "ours.mp4", tmp_path / "cli.mp4"
    _write(base, frames, codec="ffv1")
    _write(ours, frames, codec="libx264", filters=graph, strict=True)
    subprocess.run([_FFMPEG, "-v", "error", "-y", "-i", str(base), "-vf", graph,
                    "-c:v", "libx264", str(cli)], check=True, capture_output=True)
    want = _stream(cli, "sample_aspect_ratio")
    assert want["sample_aspect_ratio"] == sar
    assert _stream(ours, "sample_aspect_ratio") == want


# --- (3) the graph runs where the CLI's does: on frames in the pixel format ----


@pytest.mark.parametrize("pix_fmt", ["yuv444p", "yuv420p"])
@pytest.mark.parametrize(
    "graph",
    [
        "hqdn3d",
        "unsharp",
        "unsharp=5:5:0.8:3:3:0.4",
        "scale=320:180",
        "scale=320:180:flags=lanczos",
        "hqdn3d,unsharp,scale=200:100",
        "eq=contrast=1.2:brightness=0.05",
        "tmix=frames=3",
        "pad=iw+20:ih+20:10:10",
        "hflip,vflip",
    ],
)
def test_filtered_frames_are_the_clis(tmp_path, graph, pix_fmt):
    """ffmpeg -vf <graph> over the unfiltered (lossless) output decodes to
    exactly the frames filters=<graph> wrote."""
    _need("ffv1")
    _need_filters(graph)
    frames = _frames(640, 360, 8)
    base, ours, cli = (tmp_path / n for n in ("base.mkv", "ours.mkv", "cli.mkv"))
    _write(base, frames, codec="ffv1", pixel_format=pix_fmt)
    _write(ours, frames, codec="ffv1", pixel_format=pix_fmt, filters=graph, strict=True)
    _cli_filter(base, cli, graph, pix_fmt)
    assert _frame_md5(ours) == _frame_md5(cli)
    assert _frame_md5(ours) != _frame_md5(base)  # the graph did something
    assert _stream(ours)["pix_fmt"] == pix_fmt


def test_hd_frames_keep_their_matrix_through_a_downscale(tmp_path):
    """720p is converted and tagged BT.709; scaled to an SD size the frames
    are still BT.709, in the pixels and in the tag."""
    _need("ffv1")
    frames = _frames(1280, 720, 4)
    base, ours, cli = (tmp_path / n for n in ("base.mkv", "ours.mkv", "cli.mkv"))
    _write(base, frames, codec="ffv1", pixel_format="yuv420p")
    _write(ours, frames, codec="ffv1", pixel_format="yuv420p", filters="scale=320:180")
    _cli_filter(base, cli, "scale=320:180", "yuv420p")
    assert _frame_md5(ours) == _frame_md5(cli)
    tags = "color_space,color_range,color_primaries,color_transfer"
    assert _stream(ours, tags) == _stream(base, tags)
    assert _stream(ours, tags)["color_space"] == "bt709"


# --- (4) the encoder always gets its own pixel format back ---------------------


@pytest.mark.parametrize("graph", ["format=yuv444p", "format=yuv444p,hqdn3d",
                                   "format=gbrp,hflip", "format=yuv422p10le,unsharp"])
@pytest.mark.parametrize("size", [(640, 360), (1280, 720)])
def test_a_format_change_inside_the_graph_ends_in_the_encoder_format(tmp_path, graph, size):
    _need("ffv1")
    _need_filters(graph)
    frames = _frames(size[0], size[1], 4)
    base, ours, cli = (tmp_path / n for n in ("base.mkv", "ours.mkv", "cli.mkv"))
    _write(base, frames, codec="ffv1", pixel_format="yuv420p")
    enc = _write(ours, frames, codec="ffv1", pixel_format="yuv420p", filters=graph)
    assert enc.pixel_format == "yuv420p"
    assert _stream(ours)["pix_fmt"] == "yuv420p"
    # The conversions libavfilter inserts are the CLI's (bicubic, the source's
    # matrix both ways for the RGB round trip).
    _cli_filter(base, cli, graph, "yuv420p")
    assert _frame_md5(ours) == _frame_md5(cli)
    tags = "color_space,color_range"
    assert _stream(ours, tags) == _stream(base, tags)


def test_a_format_the_codec_cannot_take_falls_back_and_the_graph_follows(tmp_path):
    """libx264 has no rgb24: without strict it opens yuv420p, and the graph is
    built for (and ends in) that."""
    _need("libx264")
    out = tmp_path / "out.mp4"
    enc = _write(out, _frames(160, 120, 5), codec="libx264", pixel_format="rgb24",
                 filters="hqdn3d")
    assert enc.pixel_format == "yuv420p"
    s = _stream(out, "pix_fmt,nb_read_frames")
    assert s == {"pix_fmt": "yuv420p", "nb_read_frames": "5"}


# --- (5) crop and pad -----------------------------------------------------------


def test_crop_cuts_the_converted_frame(tmp_path):
    _need("ffv1")
    frames = _frames(320, 240, 5)
    base, ours = tmp_path / "base.mkv", tmp_path / "ours.mkv"
    _write(base, frames, codec="ffv1", pixel_format="yuv444p")
    enc = _write(ours, frames, codec="ffv1", pixel_format="yuv444p",
                 filters="crop=100:60:40:20")
    assert (enc.width, enc.height) == (100, 60)
    full = _decode(base, "yuv444p", 320, 240 * 3, 1).view(5, 3, 240, 320)
    cut = _decode(ours, "yuv444p", 100, 60 * 3, 1).view(5, 3, 60, 100)
    assert torch.equal(cut, full[:, :, 20:80, 40:140])


def test_pad_surrounds_the_converted_frame(tmp_path):
    _need("ffv1")
    frames = _frames(160, 120, 4)
    base, ours = tmp_path / "base.mkv", tmp_path / "ours.mkv"
    _write(base, frames, codec="ffv1", pixel_format="yuv444p")
    enc = _write(ours, frames, codec="ffv1", pixel_format="yuv444p",
                 filters="pad=200:160:20:30:black")
    assert (enc.width, enc.height) == (200, 160)
    full = _decode(base, "yuv444p", 160, 120 * 3, 1).view(4, 3, 120, 160)
    padded = _decode(ours, "yuv444p", 200, 160 * 3, 1).view(4, 3, 160, 200)
    assert torch.equal(padded[:, :, 30:150, 20:180], full)
    assert int(padded[:, 0, :30].max()) == 16  # limited-range black luma


def test_crop_then_pad_in_one_graph(tmp_path):
    _need("libx264")
    out = tmp_path / "out.mp4"
    enc = _write(out, _frames(320, 240, 6), codec="libx264",
                 filters="crop=100:50:10:20,pad=200:100:50:25")
    assert (enc.width, enc.height) == (200, 100)
    s = _stream(out, "width,height,nb_read_frames")
    assert s == {"width": "200", "height": "100", "nb_read_frames": "6"}


# --- (6) filters that hold frames back lose none --------------------------------


@pytest.mark.parametrize(
    "graph",
    ["tmix=frames=3", "nlmeans", "deflicker", "atadenoise", "bwdif=mode=send_frame",
     "yadif", "hqdn3d,tmix=frames=5", "reverse"],
)
@pytest.mark.parametrize("codec,name", [("libx264", "out.mp4"), ("ffv1", "out.mkv")])
def test_frames_a_filter_holds_are_encoded_at_close(tmp_path, graph, codec, name):
    _need(codec)
    _need_filters(graph)
    out = tmp_path / name
    n = 17
    _write(out, _frames(160, 120, n), codec=codec, filters=graph)
    s = _stream(out, "nb_read_frames,r_frame_rate")
    assert s == {"nb_read_frames": str(n), "r_frame_rate": "24/1"}


def test_reverse_holds_every_frame_until_close(tmp_path):
    """The whole stream sits in the graph until the end of stream is pushed,
    then comes out backwards: the flush hands over all of it, in order."""
    _need("ffv1")
    _need_filters("reverse")
    frames = _frames(160, 120, 11)
    base, ours = tmp_path / "base.mkv", tmp_path / "ours.mkv"
    _write(base, frames, codec="ffv1", pixel_format="yuv420p")
    _write(ours, frames, codec="ffv1", pixel_format="yuv420p", filters="reverse")
    forward = _frame_md5(base)
    assert len(set(forward)) == 11
    assert _frame_md5(ours) == forward[::-1]


def test_lookahead_output_is_the_clis(tmp_path):
    _need("ffv1")
    _need_filters("atadenoise")
    frames = _frames(160, 120, 15)
    base, ours, cli = (tmp_path / n for n in ("base.nut", "ours.mkv", "cli.mkv"))
    _write(base, frames, codec="ffv1", pixel_format="yuv420p")
    _write(ours, frames, codec="ffv1", pixel_format="yuv420p", filters="atadenoise")
    _cli_filter(base, cli, "atadenoise", "yuv420p")
    assert _frame_md5(ours) == _frame_md5(cli)
    assert len(_frame_md5(ours)) == 15


def test_closing_a_filtered_encoder_that_got_no_frame(tmp_path):
    _need("libx264")
    enc = VideoEncoder(str(tmp_path / "out.mp4"), codec="libx264", width=160, height=120,
                       filters="tmix=frames=3")
    enc.close()
    enc.close()


def test_a_filtered_encoder_dropped_without_close_is_finalised(tmp_path):
    _need("libx264")
    out = tmp_path / "out.mp4"
    enc = VideoEncoder(str(out), codec="libx264", width=160, height=120, fps=24.0,
                       filters="tmix=frames=3")
    for f in _frames(160, 120, 9):
        enc.encode_frame(f)
    del enc
    assert _stream(out, "nb_read_frames")["nb_read_frames"] == "9"


# --- (7) what is refused, at construction ---------------------------------------


def _refused(tmp_path, exc, match, **kwargs):
    out = tmp_path / "out.mp4"
    with pytest.raises(exc, match=match):
        VideoEncoder(str(out), codec="libx264", width=160, height=120, fps=24.0, **kwargs)
    # Refused before the output was opened.
    assert not out.exists()


def test_unknown_filter_is_named(tmp_path):
    _refused(tmp_path, ValueError, "no filter named 'hqdn4d'", filters="scale=80:60,hqdn4d")


def test_unparseable_graph_raises(tmp_path):
    _refused(tmp_path, ValueError, r"scale=80:60,,\[", filters="scale=80:60,,[")


def test_bad_filter_option_raises(tmp_path):
    _refused(tmp_path, ValueError, "scale=w=abc:h=10", filters="scale=w=abc:h=10")
    _refused(tmp_path, ValueError, "nosuchoption", filters="hqdn3d=nosuchoption=1")


def test_graph_libavfilter_cannot_configure_raises(tmp_path):
    # A crop larger than the frame is only found when the graph is configured.
    _refused(tmp_path, RuntimeError, "crop=2000:2000.*160x120 yuv420p",
             filters="crop=2000:2000")


@pytest.mark.parametrize("graph,inputs,outputs", [
    ("overlay", 2, 1), ("hstack", 2, 1), ("split", 1, 2), ("color=red", 0, 1),
    ("nullsink", 1, 0), ("split[a][b];[a]hflip[c]", 1, 2),
])
def test_only_one_input_and_one_output(tmp_path, graph, inputs, outputs):
    _need_filters(graph.split("[")[0].split("=")[0])
    _refused(tmp_path, ValueError,
             rf"one video input and one video output.*{inputs} input\(s\) and {outputs} output",
             filters=graph)


def test_audio_filter_is_refused(tmp_path):
    _refused(tmp_path, ValueError, "one video input and one video output", filters="volume=2")


@pytest.mark.parametrize("name", ["hwupload_cuda", "hwupload", "scale_vaapi", "scale_cuda",
                                  "scale_vulkan", "scale_npp"])
def test_hardware_filters_are_refused(tmp_path, name):
    described = nelux.describe_filter(name)
    if described is None:
        pytest.skip(f"{name} filter not in this FFmpeg build")
    assert described["is_hardware"]
    _refused(tmp_path, ValueError, f"'{name}' is a hardware filter", filters=name)
    _refused(tmp_path, ValueError, f"'{name}' is a hardware filter",
             filters=f"hqdn3d,{name},unsharp")


def test_filters_with_resize_is_refused(tmp_path):
    _refused(tmp_path, ValueError, "filters and resize=True cannot be combined",
             filters="hqdn3d", resize=True)


def test_filters_must_be_a_string(tmp_path):
    with pytest.raises(TypeError):
        VideoEncoder(str(tmp_path / "out.mp4"), codec="libx264", width=160, height=120,
                     filters=["hqdn3d"])


def test_transcode_does_not_take_filters(tmp_path):
    _need("libx264")
    src = tmp_path / "src.mp4"
    _write(src, _frames(160, 120, 6), codec="libx264")
    with pytest.raises(ValueError, match="filters"):
        nelux.transcode(str(src), str(tmp_path / "out.mp4"), codec="libx264",
                        filters="hqdn3d")
    enc = VideoEncoder(str(tmp_path / "direct.mp4"), codec="libx264", width=160, height=120,
                       fps=24.0, filters="hqdn3d")
    with pytest.raises(ValueError, match="does not take filters"):
        enc._transcode_from(str(src), 0.0, -1.0)
    enc.close()


def test_a_graph_within_the_rules_may_branch(tmp_path):
    """One input and one output, with labelled branches in between."""
    _need("libx264")
    out = tmp_path / "out.mp4"
    enc = _write(out, _frames(160, 120, 6), codec="libx264",
                 filters="split[a][b];[a]hflip[c];[b][c]hstack")
    assert (enc.width, enc.height) == (320, 120)
    assert _stream(out, "width,nb_read_frames") == {"width": "320", "nb_read_frames": "6"}


def test_new_keyword_order_after_resize_filter(tmp_path):
    """muxer_options, filters, strict: appended after resize_filter."""
    _need("libx264")
    out = tmp_path / "out.mp4"
    enc = VideoEncoder(str(out), "libx264", 160, 120, None, 24.0, None, None, "yuv420p",
                       None, False, "bilinear", {"movflags": "+faststart"},
                       "scale=80:60", True)
    assert (enc.width, enc.height) == (80, 60)
    enc.close()


# --- (8) a graph that changes the frame rate ------------------------------------


@pytest.mark.parametrize("graph,rate,count", [
    ("fps=12", "12/1", 12), ("fps=48", "48/1", 48), ("fps=10", "10/1", 10),
    ("fps=30000/1001", "30000/1001", 30), ("hqdn3d,fps=12,unsharp", "12/1", 12),
])
def test_fps_filter_sets_the_rate_and_the_frame_count(tmp_path, graph, rate, count):
    """24 frames at 24 fps is one second: the output has the sink's rate, the
    frames that fill the same second at it, and the same duration."""
    _need("libx264")
    out = tmp_path / "out.mp4"
    _write(out, _frames(160, 120, 24), codec="libx264", filters=graph)
    s = _stream(out, "r_frame_rate,avg_frame_rate,nb_read_frames,duration")
    assert s["r_frame_rate"] == rate and s["avg_frame_rate"] == rate
    assert s["nb_read_frames"] == str(count)
    assert abs(float(s["duration"]) - 1.0) < 0.02


@pytest.mark.parametrize("graph", ["fps=12", "fps=48", "fps=10", "fps=30000/1001"])
def test_fps_filter_picks_the_frames_the_cli_picks(tmp_path, graph):
    """Which source frame fills each output slot, and where the stream ends
    (the end of stream carries the last frame's full length). The base is
    .nut, whose time base holds 1/24 exactly; Matroska's millisecond stamps
    move the CLI's own picks."""
    _need("ffv1")
    frames = _frames(160, 120, 9)
    base, ours, cli = (tmp_path / n for n in ("base.nut", "ours.nut", "cli.nut"))
    _write(base, frames, codec="ffv1", pixel_format="yuv420p")
    _write(ours, frames, codec="ffv1", pixel_format="yuv420p", filters=graph)
    _cli_filter(base, cli, graph, "yuv420p")
    assert _frame_md5(ours) == _frame_md5(cli)
    assert _stream(ours, "r_frame_rate") == _stream(cli, "r_frame_rate")


def test_frame_dropping_filter_keeps_timestamps(tmp_path):
    """mpdecimate drops repeats without changing the rate it reports: the
    frames that remain keep their times, so the duration holds."""
    _need("libx264")
    _need_filters("mpdecimate")
    frames = _frames(160, 120, 6).repeat_interleave(4, dim=0)  # 24 frames, 6 distinct
    out = tmp_path / "out.mkv"
    _write(out, frames, codec="libx264", filters="mpdecimate")
    r = subprocess.run(
        [_FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pts_time", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True)
    times = sorted(float(x.strip().rstrip(",")) for x in r.stdout.split() if x.strip())
    assert len(times) == 6
    assert times == pytest.approx([i * 4 / 24 for i in range(6)], abs=0.002)


# --- (9) deep colour -------------------------------------------------------------


@pytest.mark.parametrize("graph", ["hqdn3d", "unsharp", "scale=320:180"])
def test_ten_bit_from_uint16_goes_through_the_graph_at_ten_bits(tmp_path, graph):
    _need("ffv1")
    frames = _frames(640, 360, 6, torch.uint16)
    base, ours, cli = (tmp_path / n for n in ("base.mkv", "ours.mkv", "cli.mkv"))
    _write(base, frames, codec="ffv1", pixel_format="yuv420p10le")
    enc = _write(ours, frames, codec="ffv1", pixel_format="yuv420p10le", filters=graph)
    assert enc.pixel_format == "yuv420p10le"
    _cli_filter(base, cli, graph, "yuv420p10le")
    assert _stream(ours)["pix_fmt"] == "yuv420p10le"
    assert _frame_md5(ours) == _frame_md5(cli)
    # The 10-bit base differs from an 8-bit source's: the low bits arrived.
    eight = tmp_path / "eight.mkv"
    _write(eight, _frames(640, 360, 6), codec="ffv1", pixel_format="yuv420p10le")
    assert _frame_md5(base) != _frame_md5(eight)


def test_ten_bit_x264_with_a_filter(tmp_path):
    _need("libx264")
    out = tmp_path / "out.mp4"
    enc = _write(out, _frames(160, 120, 8, torch.uint16), codec="libx264",
                 pixel_format="yuv420p10le", filters="hqdn3d", strict=True)
    assert enc.pixel_format == "yuv420p10le"
    s = _stream(out, "pix_fmt,nb_read_frames")
    assert s == {"pix_fmt": "yuv420p10le", "nb_read_frames": "8"}


def test_float_frames_with_a_filter(tmp_path):
    _need("ffv1")
    frames = _frames(160, 120, 5)
    a, b = tmp_path / "u8.mkv", tmp_path / "f32.mkv"
    _write(a, frames, codec="ffv1", pixel_format="yuv420p", filters="hqdn3d")
    _write(b, frames.float() / 255.0, codec="ffv1", pixel_format="yuv420p", filters="hqdn3d")
    assert _frame_md5(a) == _frame_md5(b)


# --- (10) passthrough ------------------------------------------------------------


def _clip_with_audio(tmp_path: Path) -> Path:
    src = tmp_path / "src.mkv"
    r = subprocess.run(
        [_FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc=size=160x120:rate=24:duration=2", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=2", "-c:v", "mpeg4", "-c:a",
         "pcm_s16le", str(src)],
        capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("could not make a clip with audio: " + r.stderr[-200:])
    return src


def _audio(path) -> tuple[str, float]:
    md5 = subprocess.run(
        [_FFMPEG, "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "md5", "-"],
        capture_output=True, text=True, check=True).stdout.strip()
    r = subprocess.run(
        [_FFPROBE, "-v", "error", "-select_streams", "a:0", "-show_entries",
         "packet=pts_time,duration_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True)
    rows = [row.split(",") for row in r.stdout.split() if row.strip()]
    end = max(float(row[0]) + float(row[1]) for row in rows)
    return md5, end


@pytest.mark.parametrize("graph", ["hqdn3d", "scale=80:60", "tmix=frames=3", "fps=12",
                                   "reverse"])
def test_passthrough_audio_is_unchanged_by_filters(tmp_path, graph):
    """The copied audio is the source's, whole, whether or not the video goes
    through a graph -- also one that holds every frame until close, or halves
    the frame rate."""
    _need("libx264")
    _need_filters(graph)
    src = _clip_with_audio(tmp_path)
    frames = _frames(160, 120, 48)  # the clip's two seconds
    outs = {}
    for label, filters in (("plain", None), ("filtered", graph)):
        out = tmp_path / f"{label}.mkv"
        enc = VideoEncoder(str(out), codec="libx264", width=160, height=120, fps=24.0,
                           filters=filters)
        enc.add_passthrough(str(src), audio=True, subtitles=False)
        for f in frames:
            enc.encode_frame(f)
        enc.close()
        outs[label] = out
    want_md5, want_end = _audio(src)
    plain_md5, plain_end = _audio(outs["plain"])
    got_md5, got_end = _audio(outs["filtered"])
    assert plain_md5 == want_md5
    assert got_md5 == want_md5
    assert got_end == pytest.approx(want_end, abs=0.001) == pytest.approx(plain_end, abs=0.001)
    assert want_end == pytest.approx(2.0, abs=0.05)
    video = _stream(outs["filtered"], "nb_read_frames")
    assert video["nb_read_frames"] == ("24" if graph == "fps=12" else "48")


def test_add_passthrough_after_a_filtered_frame_still_raises(tmp_path):
    _need("libx264")
    src = _clip_with_audio(tmp_path)
    enc = VideoEncoder(str(tmp_path / "out.mkv"), codec="libx264", width=160, height=120,
                       fps=24.0, filters="hqdn3d")
    enc.encode_frame(_frames(160, 120, 1)[0])
    with pytest.raises(RuntimeError, match="before the first encode_frame"):
        enc.add_passthrough(str(src), audio=True, subtitles=False)
    enc.close()


# --- (11) images and gray --------------------------------------------------------


def test_single_png_with_filters(tmp_path):
    """One named image: the frame is filtered in the PNG's own rgb24."""
    _need("png")
    frame = _frames(160, 120, 1)[0]
    plain, nulled, flipped = (tmp_path / n for n in ("plain.png", "null.png", "flip.png"))
    for out, filters in ((plain, None), (nulled, "null"), (flipped, "hflip,scale=80:60")):
        enc = VideoEncoder(str(out), width=160, height=120, filters=filters)
        enc.encode_frame(frame)
        if filters:
            with pytest.raises(RuntimeError, match="accepts one frame"):
                enc.encode_frame(frame)
        enc.close()
    assert plain.read_bytes() == nulled.read_bytes()
    assert _stream(flipped) == {"codec_name": "png", "pix_fmt": "rgb24", "width": "80",
                                "height": "60"}
    # RGB in, RGB filtered, RGB out: a flip moves the pixels and nothing else.
    enc = VideoEncoder(str(tmp_path / "hflip.png"), width=160, height=120, filters="hflip")
    enc.encode_frame(frame)
    enc.close()
    back = _decode(tmp_path / "hflip.png", "rgb24", 160, 120, 3)[0]
    assert torch.equal(back, frame.flip(1))


def test_png_sequence_with_filters(tmp_path):
    _need("png")
    frames = _frames(160, 120, 5)
    enc = VideoEncoder(str(tmp_path / "f_%03d.png"), codec="png", width=160, height=120,
                       fps=24.0, filters="vflip,crop=80:60:10:20")
    for f in frames:
        enc.encode_frame(f)
    enc.close()
    files = sorted(tmp_path.glob("f_*.png"))
    assert len(files) == 5
    for i, path in enumerate(files):
        back = _decode(path, "rgb24", 80, 60, 3)[0]
        assert torch.equal(back, frames[i].flip(0)[20:80, 10:90])


def test_gray_frames_with_filters(tmp_path):
    """A gray output takes single-channel frames verbatim; the graph then runs
    on gray frames."""
    _need("ffv1")
    gray = _frames(160, 120, 5)[..., 1].contiguous()
    plain, nulled, flipped = (tmp_path / n for n in ("plain.nut", "null.nut", "flip.nut"))
    for out, filters in ((plain, None), (nulled, "null"), (flipped, "hflip")):
        enc = VideoEncoder(str(out), codec="ffv1", pixel_format="gray", width=160,
                           height=120, fps=24.0, filters=filters)
        for f in gray:
            enc.encode_frame(f)
        enc.close()
        assert enc.pixel_format == "gray"
    assert plain.read_bytes() == nulled.read_bytes()
    back = _decode(flipped, "gray", 160, 120, 1)[..., 0]
    assert torch.equal(back, gray.flip(2))


def test_gray16_frames_with_a_scale(tmp_path):
    _need("ffv1")
    gray = (_frames(160, 120, 3)[..., 1].to(torch.int32) * 257).to(torch.uint16)
    out = tmp_path / "out.mkv"
    enc = VideoEncoder(str(out), codec="ffv1", pixel_format="gray16le", width=160,
                       height=120, fps=24.0, filters="scale=80:60")
    for f in gray:
        enc.encode_frame(f)
    enc.close()
    s = _stream(out, "pix_fmt,width,height,nb_read_frames")
    assert s == {"pix_fmt": "gray16le", "width": "80", "height": "60",
                 "nb_read_frames": "3"}


def test_gray_input_to_a_colour_encoder_with_filters(tmp_path):
    _need("ffv1")
    gray = _frames(160, 120, 4)[..., 1].contiguous()
    a, b = tmp_path / "plain.nut", tmp_path / "null.nut"
    for out, filters in ((a, None), (b, "null")):
        enc = VideoEncoder(str(out), codec="ffv1", pixel_format="yuv420p", width=160,
                           height=120, fps=24.0, filters=filters)
        for f in gray:
            enc.encode_frame(f)
        enc.close()
    assert a.read_bytes() == b.read_bytes()


def test_rgba_frames_keep_alpha_through_a_graph(tmp_path):
    _need("ffv1")
    rgb = _frames(160, 120, 3)
    alpha = torch.linspace(0, 255, 160).view(1, 1, 160, 1).expand(3, 120, 160, 1)
    rgba = torch.cat([rgb, alpha.to(torch.uint8)], dim=3).contiguous()
    out = tmp_path / "out.mkv"
    enc = VideoEncoder(str(out), codec="ffv1", pixel_format="bgra", width=160, height=120,
                       fps=24.0, filters="hflip")
    for f in rgba:
        enc.encode_frame(f)
    enc.close()
    assert enc.pixel_format == "bgra"
    back = _decode(out, "rgba", 160, 120, 4)
    assert torch.equal(back, rgba.flip(2))


# --- destinations, strictness, threads ------------------------------------------


def test_memory_and_stream_destinations_with_filters(tmp_path):
    _need("libx264")
    frames = _frames(160, 120, 10)
    on_disk = tmp_path / "disk.mkv"
    _write(on_disk, frames, codec="libx264", filters="scale=80:60,hqdn3d")
    want = _frame_md5(on_disk)
    assert len(want) == 10

    data = nelux.encode_video(frames, format="mkv", codec="libx264", fps=24.0,
                              filters="scale=80:60,hqdn3d")
    from_memory = tmp_path / "memory.mkv"
    from_memory.write_bytes(bytes(data.numpy()))
    assert _frame_md5(from_memory) == want

    stream = io.BytesIO()
    enc = VideoEncoder(stream, format="mkv", codec="libx264", width=160, height=120,
                       fps=24.0, filters="scale=80:60,hqdn3d")
    for f in frames:
        enc.encode_frame(f)
    enc.close()
    from_stream = tmp_path / "stream.mkv"
    from_stream.write_bytes(stream.getvalue())
    assert _frame_md5(from_stream) == want
    assert _stream(from_stream, "width,height") == {"width": "80", "height": "60"}


def test_strict_with_filters(tmp_path):
    _need("libx264")
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError, match="'nope'"):
        VideoEncoder(str(out), codec="libx264", width=160, height=120, strict=True,
                     options={"nope": "1"}, filters="hqdn3d")
    with pytest.raises(RuntimeError, match="does not take pixel_format"):
        VideoEncoder(str(out), codec="libx264", width=160, height=120, strict=True,
                     pixel_format="rgb24", filters="hqdn3d")
    enc = _write(out, _frames(160, 120, 5), codec="libx264", pixel_format="yuv444p",
                 strict=True, filters="hqdn3d",
                 muxer_options={"movflags": "+faststart"})
    assert enc.pixel_format == "yuv444p"
    assert _stream(out, "pix_fmt,nb_read_frames") == {"pix_fmt": "yuv444p",
                                                      "nb_read_frames": "5"}


def test_caller_options_reach_the_encoder_beside_filters(tmp_path):
    """options= still goes to the codec, and an "aspect" the caller names is
    kept over the one the graph's setsar would tag."""
    _need("libx264")
    out = tmp_path / "out.mp4"
    _write(out, _frames(640, 360, 4), codec="libx264", filters="scale=320:240,setsar=4/3",
           options={"aspect": "1/1", "crf": "30"})
    assert _stream(out, "sample_aspect_ratio")["sample_aspect_ratio"] == "1:1"


def test_filtered_encoders_run_side_by_side(tmp_path):
    """Each encoder owns its graph: four at once write what one alone writes."""
    _need("libx264")
    frames = _frames(160, 120, 20)
    alone = tmp_path / "alone.mp4"
    _write(alone, frames, codec="libx264", filters="hqdn3d,tmix=frames=3")
    errors: list[BaseException] = []

    def work(i: int) -> None:
        try:
            _write(tmp_path / f"t{i}.mp4", frames, codec="libx264",
                   filters="hqdn3d,tmix=frames=3")
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    want = alone.read_bytes()
    for i in range(4):
        assert (tmp_path / f"t{i}.mp4").read_bytes() == want


def test_one_filtered_encoder_fed_from_several_threads(tmp_path):
    """encode_frame is serialised per encoder; the graph sees one frame at a
    time whichever thread sent it, and none is lost."""
    _need("libx264")
    out = tmp_path / "out.mp4"
    frames = _frames(160, 120, 40)
    enc = VideoEncoder(str(out), codec="libx264", width=160, height=120, fps=24.0,
                       filters="tmix=frames=3,hqdn3d")

    def work(part: torch.Tensor) -> None:
        for f in part:
            enc.encode_frame(f)

    threads = [threading.Thread(target=work, args=(frames[i::4],)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    enc.close()
    assert _stream(out, "nb_read_frames")["nb_read_frames"] == "40"


def test_available_filters_can_be_named_in_a_graph(tmp_path, monkeypatch):
    """Every software filter get_available_filters lists that needs no
    argument builds as a graph, or fails with the documented exceptions."""
    _need("libx264")
    monkeypatch.chdir(tmp_path)  # a filter that writes a file writes it here
    built = 0
    for name in sorted(_FILTERS):
        described = nelux.describe_filter(name)
        try:
            enc = VideoEncoder(str(tmp_path / "probe.mkv"), codec="libx264", width=160,
                               height=120, fps=24.0, filters=name)
        except (ValueError, RuntimeError) as exc:
            if described["is_hardware"]:
                assert "hardware filter" in str(exc)
            continue
        assert not described["is_hardware"]
        enc.close()
        built += 1
    assert built > 50


def test_a_graph_failure_while_encoding_raises_from_encode_or_close(tmp_path):
    """The graph runs on the encoder's submit thread, after encode_frame has
    returned; what goes wrong there is raised by a later encode_frame or by
    close(), and the frames encoded before it are still a readable file.

    scale's eval=frame lets the output size follow the frame number; a size
    the encoder was not opened for is such a failure."""
    _need("libx264")
    out = tmp_path / "out.mkv"
    enc = VideoEncoder(str(out), codec="libx264", width=160, height=120, fps=24.0,
                       filters="scale=w='if(gt(n,3),80,160)':h=120:eval=frame")
    assert (enc.width, enc.height) == (160, 120)
    raised = []
    try:
        for f in _frames(160, 120, 30):
            enc.encode_frame(f)
    except RuntimeError as exc:
        raised.append(str(exc))
    # close() reports a worker's failure too, as it does for any other.
    try:
        enc.close()
    except RuntimeError as exc:
        raised.append(str(exc))
    assert raised and all("changed to 80x120 mid-stream" in r for r in raised)
    enc.close()  # nothing left to report
    assert 0 < int(_stream(out, "nb_read_frames")["nb_read_frames"]) <= 4


# --- (11) graphs that retime, repeat or end the stream ----------------------------


def _packet_times(path) -> list[float]:
    r = subprocess.run(
        [_FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pts_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True)
    return sorted(float(x.strip().rstrip(",")) for x in r.stdout.split() if x.strip())


@pytest.mark.parametrize(
    "graph, count",
    [
        ("setpts=0.5*PTS", 12),       # two frames per tick: one of each pair stays
        ("setpts=PTS-5", 19),         # five frames before time zero
        ("settb=1/48,setpts=N", 13),  # half a tick apart
    ],
)
def test_frames_not_after_the_last_one_are_dropped_not_lost(tmp_path, graph, count):
    """A sink frame whose time is not after the one before it (or is negative)
    is dropped before the codec, as `ffmpeg -fps_mode cfr` drops it. Handed
    on, the muxer refused packets and a 24-frame encode closed with one frame
    in the file."""
    _need("libx264")
    out = tmp_path / "out.mp4"
    _write(out, _frames(160, 120, 24), codec="libx264", filters=graph)
    assert _stream(out, "nb_read_frames") == {"nb_read_frames": str(count)}
    times = _packet_times(out)
    assert len(times) == count
    assert all(b > a for a, b in zip(times, times[1:]))
    assert times[0] == pytest.approx(0.0, abs=0.002)


def test_a_filter_that_repeats_a_time_writes_what_the_cli_writes(tmp_path):
    """mestimate hands its first frame over twice at one time."""
    _need("ffv1")
    _need_filters("mestimate")
    frames = _frames(160, 120, 24)
    base, ours, cli = (tmp_path / n for n in ("base.mkv", "ours.mkv", "cli.mkv"))
    _write(base, frames, codec="ffv1", pixel_format="yuv420p")
    _write(ours, frames, codec="ffv1", pixel_format="yuv420p", filters="mestimate")
    _cli_filter(base, cli, "mestimate", "yuv420p")
    assert _frame_md5(ours) == _frame_md5(cli)
    times = _packet_times(ours)
    assert all(b > a for a, b in zip(times, times[1:]))


def test_a_graph_that_ends_the_stream_ends_the_file(tmp_path):
    """trim closes its output after five frames; the frames that still come
    are not an error ("the graph did not take frame 6: End of file")."""
    _need("libx264")
    out = tmp_path / "out.mp4"
    _write(out, _frames(160, 120, 24), codec="libx264", filters="trim=end_frame=5")
    assert _stream(out, "nb_read_frames") == {"nb_read_frames": "5"}


# --- (12) frames a hardware encoder can upload -------------------------------------


@pytest.mark.parametrize("graph", ["vflip", "crop=100:60:50:30", "hqdn3d"])
def test_compact_copy_of_a_filtered_frame_is_the_frame(tmp_path, monkeypatch, graph):
    """A hardware encoder gets each sink frame as a plain copy (vflip's has a
    negative linesize, crop's planes sit inside a larger buffer, and the
    upload copies one block per plane). NELUX_FILTER_COMPACT_FRAMES=1 runs
    that copy for a software encoder, where the result can be compared."""
    _need("ffv1")
    frames = _frames(320, 240, 6)
    direct, copied = tmp_path / "direct.mkv", tmp_path / "copied.mkv"
    _write(direct, frames, codec="ffv1", pixel_format="yuv420p", filters=graph)
    monkeypatch.setenv("NELUX_FILTER_COMPACT_FRAMES", "1")
    _write(copied, frames, codec="ffv1", pixel_format="yuv420p", filters=graph)
    md5 = _frame_md5(direct)
    assert len(md5) == 6
    assert _frame_md5(copied) == md5
    assert _stream(copied) == _stream(direct)


# --- (13) a codec that falls back to another pixel format ---------------------------


@pytest.mark.parametrize(
    "codec, name, opened, size",
    [
        ("prores_ks", "out.mov", "yuv422p10le", (100, 61)),  # asked: yuv420p -> 100x60
        ("png", "out.mkv", "rgb24", (101, 61)),
    ],
)
def test_odd_crop_follows_the_format_the_codec_fell_back_to(tmp_path, codec, name,
                                                             opened, size):
    """The size an odd crop gives depends on the chroma subsampling of the
    frames it is fed. Probed for the requested yuv420p only, the codec opened
    at 100x60, the real graph gave 100x61 and the constructor raised with a
    stub file left behind."""
    _need(codec)
    out = tmp_path / name
    enc = _write(out, _frames(256, 144, 4), codec=codec, filters="crop=101:61")
    assert enc.pixel_format == opened
    assert (enc.width, enc.height) == size
    s = _stream(out, "pix_fmt,width,height,nb_read_frames")
    assert s == {"pix_fmt": opened, "width": str(size[0]), "height": str(size[1]),
                 "nb_read_frames": "4"}


# --- (14) uint16 RGB into a gray format ---------------------------------------------


@pytest.mark.parametrize(
    "pix_fmt, value, expected",
    [
        ("gray16le", 32896, 32896),  # was 65535: every sample clamped to 255 first
        ("gray16le", 1000, 1000),
        ("gray16le", 65535, 65535),
        ("gray", 32896, 128 * 257),
        ("gray", 65535, 65535),
    ],
)
def test_uint16_rgb_into_gray_keeps_its_level(tmp_path, pix_fmt, value, expected):
    _need("ffv1")
    out = tmp_path / "out.mkv"
    frame = torch.full((1, 64, 64, 3), value, dtype=torch.int32).to(torch.uint16)
    _write(out, frame, codec="ffv1", pixel_format=pix_fmt)
    r = subprocess.run(
        [_FFMPEG, "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "gray16le",
         "-"], capture_output=True, check=True)
    got = torch.frombuffer(bytearray(r.stdout), dtype=torch.uint16).to(torch.int32)
    assert got.numel() == 64 * 64
    assert int(got.min()) == int(got.max()) == expected


def test_uint16_rgb_into_gray16_weighs_the_channels(tmp_path):
    _need("ffv1")
    out = tmp_path / "out.mkv"
    frame = torch.zeros((1, 64, 64, 3), dtype=torch.int32)
    frame[..., 0] = 65535  # pure red
    _write(out, frame.to(torch.uint16), codec="ffv1", pixel_format="gray16le")
    r = subprocess.run(
        [_FFMPEG, "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "gray16le",
         "-"], capture_output=True, check=True)
    got = torch.frombuffer(bytearray(r.stdout), dtype=torch.uint16).to(torch.int32)
    assert int(got.min()) == int(got.max()) == round(0.299 * 65535)


def test_reopened_encoder_leaves_a_stream_destination_clean(tmp_path):
    """A codec reopened for its fallback format writes nothing from the first open.

    prores_ks falls back from yuv420p to 4:2:2, where an odd crop has another
    size, so the constructor opens the codec twice. The discarded encoder used
    to write a header and trailer into the caller's stream ahead of the real
    one: every frame of the file was then undecodable.
    """
    import io

    stream = io.BytesIO()
    encoder = nelux.VideoEncoder(
        stream, format="mov", codec="prores_ks", width=128, height=64, fps=24.0,
        pixel_format="yuv420p", filters="crop=101:61",
    )
    assert stream.getbuffer().nbytes == 0
    frame = torch.full((64, 128, 3), 128, dtype=torch.uint8)
    for _ in range(6):
        encoder.encode_frame(frame)
    encoder.close()
    path = tmp_path / "reopened.mov"
    path.write_bytes(stream.getvalue())
    assert len(list(nelux.VideoReader(str(path)))) == 6


def test_compact_copy_drops_the_previous_frames_side_data(tmp_path, monkeypatch):
    """The reused hardware-upload frame does not collect side data per frame."""
    import resource

    monkeypatch.setenv("NELUX_FILTER_COMPACT_FRAMES", "1")
    encoder = nelux.VideoEncoder(
        str(tmp_path / "side.mkv"), codec="mpeg4", width=320, height=240, fps=24.0,
        pixel_format="yuv420p", filters="mestimate",
    )
    frame = torch.zeros((240, 320, 3), dtype=torch.uint8)
    for _ in range(60):
        encoder.encode_frame(frame)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for _ in range(600):
        encoder.encode_frame(frame)
    encoder.close()
    grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before
    # mestimate attaches ~100 KB of motion vectors per 320x240 frame: kept
    # for 600 frames that is well over 50 MB.
    assert grown < 30 * 1024
