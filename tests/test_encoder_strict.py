"""strict=, muxer_options=, bit_rate=0 and the pixel_format/width/height properties.

``VideoEncoder`` settled three kinds of mistake without a word, which is the
wrong default for settings a person typed:

* an ``options`` key the encoder does not have (``{"b:v": "500k"}``,
  ``{"vf": ...}``, a typo) was dropped by ``avcodec_open2`` behind a warning
  the logger does not print at its default level -- the file was byte-identical
  to one written with no options;
* a ``pixel_format`` the encoder cannot take (libsvtav1 + yuv444p10le,
  libx264 + rgb24) fell back to another, and the encoder never said which;
* a ``pixel_format`` FFmpeg has no such name for (``"yuv999p"``) became
  yuv420p.

``strict=True`` raises for the first two, the third raises always, and the
``pixel_format`` property reports what was opened. Muxer options
(``movflags=+faststart``) had no way in at all, and ``bit_rate=0`` now means
what the ffmpeg CLI does without ``-b:v``.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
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


def _need(codec: str) -> None:
    if codec not in _ENCODERS:
        pytest.skip(f"{codec} encoder not in this FFmpeg build")


def _frames(w: int, h: int, n: int) -> torch.Tensor:
    """A gradient with a block moving across it, plus a little fixed noise:
    content a rate control has something to decide about."""
    gen = torch.Generator().manual_seed(7)
    ys = torch.linspace(0, 255, h).view(h, 1, 1).expand(h, w, 1)
    xs = torch.linspace(0, 255, w).view(1, w, 1).expand(h, w, 1)
    base = torch.cat([xs, ys, 255 - xs], dim=2)
    noise = torch.randint(-12, 13, (h, w, 3), generator=gen)
    out = []
    for i in range(n):
        f = (base + noise.roll(3 * i, dims=1)).clamp(0, 255).to(torch.uint8)
        x = (7 * i) % (w - 32)
        f[h // 4 : h // 4 + 32, x : x + 32] = torch.tensor([240, 40, 40], dtype=torch.uint8)
        out.append(f)
    return torch.stack(out)


def _write(path, frames: torch.Tensor, **kwargs) -> VideoEncoder:
    n, h, w, _ = frames.shape
    enc = VideoEncoder(path if path is None else str(path), width=w, height=h, fps=24.0,
                       **kwargs)
    for f in frames:
        enc.encode_frame(f.contiguous())
    enc.close()
    return enc


def _stream(path: Path, entries: str = "codec_name,pix_fmt,width,height") -> dict[str, str]:
    r = subprocess.run(
        [_FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
         f"stream={entries}", "-of", "default=nw=1", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, r.stderr
    return dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)


def _x264_settings(data: bytes) -> str:
    """The options string x264 writes into its SEI: what the encoder ran with."""
    m = re.search(rb"x264 - core [^\x00]*", data)
    assert m, "no x264 SEI in the stream"
    return m.group(0).decode("ascii", "replace")


# --- strict: option keys ------------------------------------------------------


@pytest.mark.parametrize("key", ["nonexistent_opt", "b:v", "vf", "pix_fmt", "crf:v"])
def test_strict_unknown_option_raises_and_names_the_key(tmp_path, key):
    _need("libx264")
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError) as err:
        VideoEncoder(str(out), codec="libx264", width=64, height=48,
                     options={"crf": "20", key: "1"}, strict=True)
    assert f"'{key}'" in str(err.value) and "libx264" in str(err.value)
    assert "'crf'" not in str(err.value)
    # Refused before anything was opened: no empty file left behind.
    assert not out.exists()


def test_strict_names_every_unknown_key(tmp_path):
    _need("libx264")
    with pytest.raises(RuntimeError, match=r"'bogus_a', 'bogus_b' are not options"):
        VideoEncoder(str(tmp_path / "out.mp4"), codec="libx264", width=64, height=48,
                     options={"bogus_b": "1", "preset": "fast", "bogus_a": "2"}, strict=True)


def test_unknown_option_without_strict_still_encodes_the_default_stream(tmp_path):
    _need("libx264")
    frames = _frames(128, 96, 6)
    plain = tmp_path / "plain.mp4"
    ignored = tmp_path / "ignored.mp4"
    _write(plain, frames, codec="libx264", options={"threads": "1"})
    _write(ignored, frames, codec="libx264",
           options={"threads": "1", "nonexistent_opt": "1", "b:v": "500k"})
    assert ignored.read_bytes() == plain.read_bytes()
    _write(tmp_path / "explicit.mp4", frames, codec="libx264", strict=False,
           options={"nonexistent_opt": "1"})


def test_strict_accepts_every_kind_of_real_option(tmp_path):
    """Private options, generic AVCodecContext ones, flags, and the keys nelux
    adds itself (x265's log level, the still-image defaults) all pass."""
    _need("libx264")
    frames = _frames(128, 96, 4)
    out = tmp_path / "x264.mp4"
    _write(out, frames, codec="libx264", strict=True, preset="veryfast",
           options={"crf": "30", "tune": "film", "x264-params": "ref=2", "g": "12",
                    "bf": "0", "flags": "+cgop", "threads": "2", "colorspace": "bt709",
                    "color_range": "tv", "b": "0", "maxrate": "2M", "bufsize": "4M"})
    assert _stream(out)["codec_name"] == "h264"
    assert "ref=2" in _x264_settings(out.read_bytes())
    if "libx265" in _ENCODERS:
        _write(tmp_path / "x265.mp4", frames, codec="libx265", strict=True, preset=1, cq=30)
    if "libsvtav1" in _ENCODERS:
        _write(tmp_path / "svt.mkv", frames, codec="libsvtav1", strict=True, preset=9, cq=40)
    _write(tmp_path / "still.png", frames[:1], strict=True)
    assert _stream(tmp_path / "still.png")["codec_name"] == "png"


def test_strict_holds_the_encoder_only_to_a_format_that_was_asked_for(tmp_path):
    """No pixel_format is "yuv420p by default", not a request for it: png and
    prores_ks take no yuv420p and still open, with their own format."""
    _need("prores_ks")
    frames = _frames(128, 96, 2)
    enc = _write(tmp_path / "out.mov", frames, codec="prores_ks", strict=True)
    assert enc.pixel_format == "yuv422p10le"
    enc = _write(tmp_path / "still.png", frames[:1], strict=True)
    assert enc.pixel_format == "rgb24"
    with pytest.raises(RuntimeError, match="does not take pixel_format 'yuv420p'"):
        _write(tmp_path / "asked.mov", frames, codec="prores_ks", pixel_format="yuv420p",
               strict=True)


def test_strict_does_not_excuse_a_bad_value(tmp_path):
    _need("libx264")
    for strict in (False, True):
        with pytest.raises(RuntimeError, match="Failed to open video codec"):
            VideoEncoder(str(tmp_path / f"bad{strict}.mp4"), codec="libx264", width=64,
                         height=48, options={"preset": "warpspeed"}, strict=strict)


def test_strict_option_check_follows_the_codec(tmp_path):
    """crf is libx264's; mpeg4 has no such key, so the same dict is refused there."""
    _need("libx264")
    _need("mpeg4")
    VideoEncoder(str(tmp_path / "a.mp4"), codec="libx264", width=64, height=48,
                 options={"crf": "20"}, strict=True).close()
    with pytest.raises(RuntimeError, match=r"'crf' is not an option of the mpeg4 encoder"):
        VideoEncoder(str(tmp_path / "b.mp4"), codec="mpeg4", width=64, height=48,
                     options={"crf": "20"}, strict=True)


def test_every_described_option_passes_the_strict_key_check(tmp_path):
    """describe_encoder and strict agree on what a key is: one probe per option
    would open the encoder a hundred times, so every key is sent with a value
    its type cannot parse -- a known key then fails at open, never as unknown."""
    _need("libx264")
    for option in nelux.describe_encoder("libx264")["options"]:
        if option["type"] in ("string", "dict", "binary", "other"):
            continue  # any text is a valid value
        with pytest.raises(RuntimeError) as err:
            VideoEncoder(str(tmp_path / "probe.mp4"), codec="libx264", width=64, height=48,
                         options={option["name"]: "!not a value!"}, strict=True)
        assert "not an option" not in str(err.value), option["name"]


# --- strict: pixel format -----------------------------------------------------


@pytest.mark.parametrize(
    "codec,ext,asked,fallback,listed",
    [
        ("libsvtav1", "mkv", "yuv444p10le", "yuv420p", "yuv420p, yuv420p10le"),
        ("libx264", "mp4", "rgb24", "yuv420p", "yuv420p, yuvj420p, yuv422p"),
        ("prores_ks", "mov", "yuv420p", "yuv422p10le", "yuv422p10le, yuv444p10le"),
    ],
)
def test_strict_unsupported_pixel_format_raises_and_lists_what_is_taken(
        tmp_path, codec, ext, asked, fallback, listed):
    _need(codec)
    out = tmp_path / f"strict.{ext}"
    with pytest.raises(RuntimeError) as err:
        VideoEncoder(str(out), codec=codec, width=128, height=96, pixel_format=asked,
                     strict=True)
    message = str(err.value)
    assert f"'{asked}'" in message and codec in message and listed in message
    for fmt in nelux.describe_encoder(codec)["pixel_formats"]:
        assert fmt in message
    assert not out.exists()

    # Without strict it falls back as before, and now says to what.
    out = tmp_path / f"fallback.{ext}"
    enc = _write(out, _frames(128, 96, 3), codec=codec, pixel_format=asked)
    assert enc.pixel_format == fallback
    assert _stream(out)["pix_fmt"] == fallback


@pytest.mark.parametrize(
    "codec,ext,pix_fmt",
    [
        ("libx264", "mp4", "yuv420p"),
        ("libx264", "mp4", "yuv444p10le"),
        ("libsvtav1", "mkv", "yuv420p10le"),
        ("prores_ks", "mov", "yuv422p10le"),
        ("ffv1", "mkv", "gray"),
        ("ffv1", "mkv", "bgr0"),
        ("ffv1", "mkv", "gray16le"),
    ],
)
def test_strict_supported_pixel_format_opens_with_it(tmp_path, codec, ext, pix_fmt):
    _need(codec)
    out = tmp_path / f"out.{ext}"
    enc = _write(out, _frames(128, 96, 3), codec=codec, pixel_format=pix_fmt, strict=True)
    assert enc.pixel_format == pix_fmt
    assert _stream(out)["pix_fmt"] == pix_fmt


@pytest.mark.parametrize("name", ["yuv999p", "yuv420", "YUV420P", "", "libx264", "420"])
@pytest.mark.parametrize("strict", [False, True])
def test_unknown_pixel_format_name_always_raises_value_error(tmp_path, name, strict):
    _need("libx264")
    out = tmp_path / "out.mp4"
    with pytest.raises(ValueError, match="Unknown pixel_format") as err:
        VideoEncoder(str(out), codec="libx264", width=64, height=48, pixel_format=name,
                     strict=strict)
    assert f"'{name}'" in str(err.value)
    assert not out.exists()


def test_endianless_pixel_format_name_is_still_a_name(tmp_path):
    """av_get_pix_fmt reads "yuv420p10" as the native-endian format, like -pix_fmt."""
    _need("libx264")
    enc = _write(tmp_path / "out.mp4", _frames(64, 48, 2), codec="libx264",
                 pixel_format="yuv420p10", strict=True)
    assert enc.pixel_format == nelux.describe_pixel_format("yuv420p10")["name"]


# --- pixel_format / width / height properties ----------------------------------


def test_properties_report_what_the_encoder_opened_with(tmp_path):
    _need("libx264")
    out = tmp_path / "out.mp4"
    enc = VideoEncoder(str(out), codec="libx264", width=160, height=96,
                       pixel_format="yuv422p10le")
    assert (enc.pixel_format, enc.width, enc.height) == ("yuv422p10le", 160, 96)
    for f in _frames(160, 96, 2):
        enc.encode_frame(f)
    enc.close()
    # Still answered once closed: they are what the file was written with.
    assert (enc.pixel_format, enc.width, enc.height) == ("yuv422p10le", 160, 96)
    info = _stream(out)
    assert (info["pix_fmt"], info["width"], info["height"]) == ("yuv422p10le", "160", "96")
    for name in ("pixel_format", "width", "height"):
        with pytest.raises(AttributeError):
            setattr(enc, name, getattr(enc, name))


def test_properties_default_to_yuv420p_1080p(tmp_path):
    _need("libx264")
    enc = VideoEncoder(str(tmp_path / "out.mp4"), codec="libx264")
    assert (enc.pixel_format, enc.width, enc.height) == ("yuv420p", 1920, 1080)
    enc.close()


def test_properties_with_resize_are_the_encoded_size(tmp_path):
    _need("libx264")
    out = tmp_path / "out.mp4"
    enc = VideoEncoder(str(out), codec="libx264", width=96, height=64, resize=True)
    enc.encode_frame(_frames(192, 128, 1)[0])
    enc.close()
    assert (enc.width, enc.height) == (96, 64)
    info = _stream(out)
    assert (info["width"], info["height"]) == ("96", "64")


def test_mjpeg_property_matches_the_file(tmp_path):
    """mjpeg opens the yuv420p default as full range; ffprobe spells that yuvj420p."""
    _need("mjpeg")
    out = tmp_path / "out.mkv"
    enc = _write(out, _frames(128, 96, 2), codec="mjpeg")
    probed = _stream(out)["pix_fmt"]
    assert enc.pixel_format in (probed, probed.replace("yuvj", "yuv"))


# --- muxer_options ------------------------------------------------------------


def _atom_order(data: bytes) -> list[str]:
    """Top-level MP4 boxes, in file order."""
    boxes, pos = [], 0
    while pos + 8 <= len(data):
        size = int.from_bytes(data[pos:pos + 4], "big")
        kind = data[pos + 4:pos + 8].decode("latin-1")
        if size == 1:
            size = int.from_bytes(data[pos + 8:pos + 16], "big")
        boxes.append(kind)
        if size < 8:
            break
        pos += size
    return boxes


@pytest.mark.parametrize("ext", ["mp4", "mov"])
def test_faststart_moves_the_moov_atom_before_the_media(tmp_path, ext):
    _need("libx264")
    frames = _frames(128, 96, 12)
    plain = tmp_path / f"plain.{ext}"
    fast = tmp_path / f"fast.{ext}"
    _write(plain, frames, codec="libx264", options={"threads": "1"})
    _write(fast, frames, codec="libx264", options={"threads": "1"},
           muxer_options={"movflags": "+faststart"}, strict=True)
    before, after = _atom_order(plain.read_bytes()), _atom_order(fast.read_bytes())
    assert before.index("mdat") < before.index("moov"), before
    assert after.index("moov") < after.index("mdat"), after
    # Same stream either way; only the container layout moved.
    assert len(fast.read_bytes()) == len(plain.read_bytes())
    r = subprocess.run([_FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0",
                        "-show_entries", "stream=nb_read_frames", "-of",
                        "default=nw=1:nk=1", str(fast)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "12", r.stderr


def test_faststart_layout_matches_the_cli(tmp_path):
    """`ffmpeg -movflags +faststart` and muxer_options write the same box order."""
    _need("libx264")
    frames = _frames(128, 96, 8)
    ours = tmp_path / "ours.mp4"
    _write(ours, frames, codec="libx264", muxer_options={"movflags": "+faststart"})
    cli = tmp_path / "cli.mp4"
    r = subprocess.run(
        [_FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "128x96",
         "-r", "24", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags",
         "+faststart", str(cli)],
        input=frames.numpy().tobytes(), capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert _atom_order(ours.read_bytes()) == _atom_order(cli.read_bytes())


def test_muxer_options_reach_memory_and_stream_destinations():
    _need("libx264")
    frames = _frames(128, 96, 12)
    fragmented = {"movflags": "+frag_keyframe+empty_moov"}
    data = nelux.encode_video(frames, codec="libx264", options={"g": "4"},
                              muxer_options=fragmented, strict=True)
    order = _atom_order(bytes(data.numpy()))
    assert order.count("moof") >= 2 and "mdat" in order, order
    stream = io.BytesIO()
    nelux.encode_video(frames, stream, codec="libx264", options={"g": "4"},
                       muxer_options=fragmented)
    assert _atom_order(stream.getvalue()) == order
    plain = nelux.encode_video(frames, codec="libx264", options={"g": "4"})
    assert "moof" not in _atom_order(bytes(plain.numpy()))


@pytest.mark.parametrize("flags", ["+faststart", "faststart", "+frag_keyframe+faststart"])
def test_faststart_without_a_path_is_refused_at_construction(flags):
    """The muxer reopens the finished file by path to move its index. With no
    path that failed at close(), after the whole encode, as "Could not
    finalize memory output: No such file or directory"."""
    _need("libx264")
    frames = _frames(64, 48, 2)
    with pytest.raises(RuntimeError, match="faststart needs an output path"):
        nelux.encode_video(frames, codec="libx264", muxer_options={"movflags": flags})
    with pytest.raises(RuntimeError, match="faststart needs an output path"):
        nelux.encode_video(frames, io.BytesIO(), codec="libx264",
                           muxer_options={"movflags": flags})


def test_fragmented_mp4_through_muxer_options(tmp_path):
    _need("libx264")
    out = tmp_path / "frag.mp4"
    _write(out, _frames(128, 96, 12), codec="libx264", options={"g": "4"},
           muxer_options={"movflags": "+frag_keyframe+empty_moov"}, strict=True)
    order = _atom_order(out.read_bytes())
    assert order.count("moof") >= 2 and order.index("moov") < order.index("moof"), order


def test_generic_format_option_is_a_muxer_option(tmp_path):
    """AVFormatContext options (not only the muxer's own) are accepted."""
    _need("ffv1")
    _write(tmp_path / "out.mkv", _frames(64, 48, 2), codec="ffv1",
           muxer_options={"flush_packets": "1", "reserve_index_space": "1024"}, strict=True)


@pytest.mark.parametrize("key", ["bogus_muxer_key", "crf", "faststart"])
def test_strict_bogus_muxer_key_raises_at_construction(tmp_path, key):
    _need("libx264")
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError) as err:
        VideoEncoder(str(out), codec="libx264", width=64, height=48,
                     muxer_options={"movflags": "+faststart", key: "1"}, strict=True)
    assert f"'{key}'" in str(err.value) and "mp4" in str(err.value)
    assert "'movflags'" not in str(err.value)
    assert not out.exists()


def test_muxer_key_of_another_muxer_is_refused_for_this_one(tmp_path):
    _need("ffv1")
    with pytest.raises(RuntimeError, match=r"'movflags' is not an option of the matroska"):
        VideoEncoder(str(tmp_path / "out.mkv"), codec="ffv1", width=64, height=48,
                     muxer_options={"movflags": "+faststart"}, strict=True)


def test_bogus_muxer_key_without_strict_is_ignored(tmp_path):
    _need("libx264")
    frames = _frames(128, 96, 4)
    plain = tmp_path / "plain.mp4"
    ignored = tmp_path / "ignored.mp4"
    _write(plain, frames, codec="libx264", options={"threads": "1"})
    _write(ignored, frames, codec="libx264", options={"threads": "1"},
           muxer_options={"bogus_muxer_key": "1"})
    assert ignored.read_bytes() == plain.read_bytes()


@pytest.mark.parametrize("strict", [False, True])
def test_bad_muxer_option_value_raises_at_construction(tmp_path, strict):
    _need("libx264")
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError, match="muxer_options"):
        VideoEncoder(str(out), codec="libx264", width=64, height=48,
                     muxer_options={"movflags": "+nosuchflag"}, strict=strict)
    assert not out.exists()


def test_every_described_muxer_option_passes_the_strict_key_check(tmp_path):
    _need("libx264")
    for name in nelux.describe_muxer("mp4")["options"]:
        try:
            VideoEncoder(str(tmp_path / "probe.mp4"), codec="libx264", width=64, height=48,
                         muxer_options={name: "!not a value!"}, strict=True).close()
        except RuntimeError as err:  # a value it cannot parse, never an unknown key
            assert "not an option" not in str(err), name


# --- bit_rate=0 ---------------------------------------------------------------


def _cli_encode(path: Path, frames: torch.Tensor, *args: str) -> None:
    n, h, w, _ = frames.shape
    r = subprocess.run(
        [_FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{w}x{h}", "-r", "24", "-i", "-", *args, str(path)],
        input=frames.numpy().tobytes(), capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr.decode(errors="replace")


def _video_bytes(path: Path) -> int:
    r = subprocess.run([_FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "packet=size", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return sum(int(x) for x in r.stdout.split())


def test_bit_rate_zero_on_x264_is_the_cli_default_crf_23(tmp_path):
    """`ffmpeg -c:v libx264` with no rate flag runs CRF 23; so does bit_rate=0."""
    _need("libx264")
    frames = _frames(320, 240, 48)
    ours = tmp_path / "ours.mp4"
    cli = tmp_path / "cli.mp4"
    default = tmp_path / "default.mp4"
    _write(ours, frames, codec="libx264", pixel_format="yuv420p", bit_rate=0, strict=True)
    _cli_encode(cli, frames, "-c:v", "libx264", "-pix_fmt", "yuv420p")
    _write(default, frames, codec="libx264", pixel_format="yuv420p")

    ours_rc = _x264_settings(ours.read_bytes())
    cli_rc = _x264_settings(cli.read_bytes())
    assert "rc=crf" in ours_rc and "crf=23.0" in ours_rc, ours_rc
    assert "rc=crf" in cli_rc and "crf=23.0" in cli_rc, cli_rc
    # Every x264 setting is the CLI's, not just the rate control.
    assert ours_rc.split(" - ", 2)[-1] == cli_rc.split(" - ", 2)[-1]
    # Same encoder settings on the same frames: the sizes agree to within what
    # the two RGB->YUV conversions differ by.
    assert abs(_video_bytes(ours) - _video_bytes(cli)) <= 0.05 * _video_bytes(cli)
    # bit_rate=None is unchanged: 4 Mb/s ABR.
    default_rc = _x264_settings(default.read_bytes())
    assert "rc=abr" in default_rc and "bitrate=4000" in default_rc, default_rc


def test_bit_rate_zero_keeps_the_codec_default_rate(tmp_path):
    """mpeg4's default is 200 kb/s, which is what the CLI encodes at with no
    -b:v. A zero written into the context was a different encode."""
    _need("mpeg4")
    frames = _frames(320, 240, 48)
    ours = tmp_path / "ours.mp4"
    cli = tmp_path / "cli.mp4"
    default = tmp_path / "default.mp4"
    _write(ours, frames, codec="mpeg4", pixel_format="yuv420p", bit_rate=0)
    _cli_encode(cli, frames, "-c:v", "mpeg4", "-pix_fmt", "yuv420p")
    _write(default, frames, codec="mpeg4", pixel_format="yuv420p")
    assert nelux.describe_encoder("mpeg4")["default_bit_rate"] == 200000
    assert abs(_video_bytes(ours) - _video_bytes(cli)) <= 0.10 * _video_bytes(cli)
    # None still asks for 4 Mb/s (more than this clip can use at mpeg4's qmin).
    assert _video_bytes(default) > 1.5 * _video_bytes(ours)


def test_bit_rate_zero_leaves_the_rate_to_options(tmp_path):
    _need("libx264")
    frames = _frames(160, 96, 8)
    crf = tmp_path / "crf.mp4"
    _write(crf, frames, codec="libx264", bit_rate=0, options={"crf": "30"})
    assert "crf=30.0" in _x264_settings(crf.read_bytes())
    rate = tmp_path / "rate.mp4"
    _write(rate, frames, codec="libx264", bit_rate=0, options={"b": "300k"})
    settings = _x264_settings(rate.read_bytes())
    assert "rc=abr" in settings and "bitrate=300" in settings, settings


def test_explicit_bit_rate_is_unchanged(tmp_path):
    _need("libx264")
    out = tmp_path / "out.mp4"
    _write(out, _frames(160, 96, 8), codec="libx264", bit_rate=750000)
    settings = _x264_settings(out.read_bytes())
    assert "rc=abr" in settings and "bitrate=750" in settings, settings


# --- the keywords reach the other entry points ---------------------------------


def test_encode_video_forwards_strict(tmp_path):
    _need("libx264")
    frames = _frames(64, 48, 2)
    with pytest.raises(RuntimeError, match="'nope'"):
        nelux.encode_video(frames, tmp_path / "a.mp4", codec="libx264",
                           options={"nope": "1"}, strict=True)
    with pytest.raises(RuntimeError, match="does not take pixel_format 'rgb24'"):
        nelux.encode_video(frames, codec="libx264", pixel_format="rgb24", strict=True)
    with pytest.raises(ValueError, match="Unknown pixel_format"):
        nelux.encode_video(frames, codec="libx264", pixel_format="nope")


def test_transcode_forwards_strict_and_muxer_options(tmp_path):
    _need("libx264")
    src = tmp_path / "src.mkv"
    _write(src, _frames(128, 96, 8), codec="libx264")
    out = tmp_path / "out.mp4"
    nelux.transcode(src, out, codec="libx264", strict=True, audio=False, subtitles=False,
                    muxer_options={"movflags": "+faststart"})
    order = _atom_order(out.read_bytes())
    assert order.index("moov") < order.index("mdat"), order
    with pytest.raises(RuntimeError, match="'nope'"):
        nelux.transcode(src, tmp_path / "bad.mp4", codec="libx264", strict=True,
                        options={"nope": "1"})


def test_new_keywords_are_positional_after_resize_filter(tmp_path):
    """Appended after resize_filter, so every existing positional call is unmoved."""
    _need("libx264")
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError, match="'nope'"):
        VideoEncoder(str(out), "libx264", 64, 48, None, 24.0, None, None, "yuv420p",
                     {"nope": "1"}, False, "bilinear", {"movflags": "+faststart"}, None, True)
    enc = VideoEncoder(str(out), "libx264", 64, 48, None, 24.0, None, None, "yuv420p",
                       None, False, "bilinear")
    enc.close()
