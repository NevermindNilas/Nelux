"""Colours of the CUDA decode paths: NVDEC and nvJPEG.

The fixtures are a chart of flat patches whose YUV samples are computed here
from the H.273 formulas, so neither FFmpeg nor Nelux defines what is right: at
the patch centres the decoded RGB must be the chart. Flat patches keep codec
noise and chroma interpolation out of the comparison.
"""

import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

import nelux  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]


def _find_ffmpeg() -> str | None:
    for candidate in ("ffmpeg", "ffmpeg.exe"):
        bundled = _ROOT / "external" / "ffmpeg" / "bin" / candidate
        if bundled.exists():
            return str(bundled)
    return shutil.which("ffmpeg")


_FFMPEG = _find_ffmpeg()

pytestmark = [
    pytest.mark.skipif(_FFMPEG is None, reason="ffmpeg not found"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
]

CHART = np.array([
    [0, 0, 0], [8, 8, 8], [16, 16, 16], [64, 64, 64],
    [128, 128, 128], [235, 235, 235], [255, 255, 255], [250, 200, 170],
    [255, 0, 0], [0, 255, 0], [0, 0, 255], [0, 255, 255],
    [255, 0, 255], [255, 255, 0], [200, 120, 90], [60, 110, 180]], np.float64)
COLS, ROWS = 8, 2
KR_KB = {"bt709": (.2126, .0722), "bt470bg": (.299, .114), "fcc": (.30, .11),
         "smpte240m": (.212, .087), "bt2020nc": (.2627, .0593)}
LOSSLESS = {
    "libx264": ["-qp", "0", "-preset", "ultrafast"],
    "libx265": ["-preset", "ultrafast", "-x265-params", "log-level=none:lossless=1:pools=2"],
    "libvpx-vp9": ["-lossless", "1", "-cpu-used", "8"],
    "libaom-av1": ["-crf", "4", "-cpu-used", "8"],
    "libvpx": ["-b:v", "8M", "-qmax", "4"],
    "mpeg1video": ["-q:v", "2"],
    "mpeg2video": ["-q:v", "2"],
    "mpeg4": ["-q:v", "2"],
    "rawvideo": [],
}


def _image(w, h):
    rows, cols = np.arange(h) * ROWS // h, np.arange(w) * COLS // w
    return CHART.reshape(ROWS, COLS, 3)[rows[:, None], cols[None]]


def _planes(image, matrix, full, depth, sub):
    """The image as integer planes in the pixel format's order."""
    peak = (1 << depth) - 1
    e = image / 255
    if matrix == "gbr":
        planes = [e[..., i] * peak for i in (1, 2, 0)]
    else:
        if matrix == "ycgco":
            y = e @ [.25, .5, .25]
            u, v = e @ [-.25, .5, -.25], e @ [.5, 0, -.5]
        else:
            kr, kb = KR_KB[matrix]
            y = e @ [kr, 1 - kr - kb, kb]
            u, v = (e[..., 2] - y) / (2 - 2 * kb), (e[..., 0] - y) / (2 - 2 * kr)
        unit, half = 1 << (depth - 8), 1 << (depth - 1)
        if full:
            planes = [y * peak, u * peak + half, v * peak + half]
        else:
            planes = [(219 * y + 16) * unit, 224 * unit * u + half, 224 * unit * v + half]
        if sub == "gray":
            planes = planes[:1]
        elif sub == "420":
            planes[1:] = [p[::2, ::2] for p in planes[1:]]
    kind = np.uint8 if depth == 8 else np.uint16
    return b"".join(np.clip(np.floor(p + .5), 0, peak).astype(kind).tobytes() for p in planes)


def _run(args, data=None):
    subprocess.run([_FFMPEG, "-v", "error", "-y", *map(str, args)], input=data, check=True)


def _clip(path, encoder, pix_fmt="yuv420p", samples="bt709", full=False, tag=None, rng=None,
          primaries=None, size=(256, 160), frames=2):
    """Encode the chart. `samples` and `full` say what the samples are, `tag`,
    `rng` and `primaries` what the file claims (None leaves it out)."""
    if encoder != "rawvideo" and encoder not in {e["name"] for e in nelux.get_available_encoders()}:
        pytest.skip(f"{encoder} encoder not in this FFmpeg build")
    w, h = size
    depth = 10 if "10" in pix_fmt else 12 if "12" in pix_fmt else 8
    sub = "gray" if "gray" in pix_fmt else "420" if "420" in pix_fmt else "444"
    data = _planes(_image(w, h), samples, full, depth, sub) * frames
    # setparams, because encoders take the tags of the frames, not of the options.
    tags = [f"{k}={v}" for k, v in (("colorspace", tag), ("range", rng),
                                    ("color_primaries", primaries)) if v]
    _run(["-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{w}x{h}", "-r", "25", "-i", "-",
          *(["-vf", "setparams=" + ":".join(tags)] if tags else []),
          "-c:v", encoder, *LOSSLESS[encoder], "-pix_fmt", pix_fmt, path], data)
    return path


def _reader(path, **options):
    try:
        return nelux.VideoReader(str(path), decode_accelerator="nvdec", **options)
    except Exception as e:  # no NVDEC for this codec on this GPU
        pytest.skip(f"NVDEC unavailable: {e}")


def _centres(frame):
    frame = frame.cpu().numpy()
    h, w = frame.shape[0] // ROWS, frame.shape[1] // COLS
    values = frame[h // 2::h, w // 2::w][:ROWS, :COLS].astype(np.float64).reshape(-1, 3)
    return values / 257 if frame.dtype == np.uint16 else values


def _error(frame, want=CHART):
    return np.abs(_centres(frame) - want).max()


def _nvdec_error(path, **options):
    with _reader(path, **options) as reader:
        return _error(reader.read_frame())


def test_untagged_video_is_bt601_at_every_size(tmp_path):
    # Frames of about HD size and up were taken for BT.709.
    path = _clip(tmp_path / "hd.mkv", "libx264", samples="bt470bg", size=(1536, 768), frames=1)
    assert _nvdec_error(path) < 3


@pytest.mark.parametrize("matrix, full", [
    ("smpte240m", True), ("fcc", True), ("fcc", False), ("ycgco", True), ("ycgco", False)])
@pytest.mark.parametrize("pix_fmt", ["yuv420p", "yuv420p10le"])
def test_matrices_and_ranges(tmp_path, matrix, full, pix_fmt):
    path = _clip(tmp_path / "m.mkv", "libx265", pix_fmt, matrix, full, matrix,
                 "pc" if full else "tv")
    assert _nvdec_error(path) < 3
    assert _nvdec_error(path, force_8bit=True) < 3


@pytest.mark.parametrize("primaries, samples", [("bt709", "bt709"), ("bt2020", "bt2020nc")])
def test_chroma_derived_matrix_follows_the_primaries(tmp_path, primaries, samples):
    path = _clip(tmp_path / "derived.mkv", "libx265", samples=samples, tag="chroma-derived-nc",
                 rng="tv", primaries=primaries)
    assert _nvdec_error(path) < 3


@pytest.mark.parametrize("pix_fmt", ["gbrp", "gbrp10le"])
def test_hevc_gbr_is_not_taken_for_yuv(tmp_path, pix_fmt):
    path = _clip(tmp_path / "gbr.mkv", "libx265", pix_fmt, "gbr", True, "gbr", "pc")
    assert _nvdec_error(path) < 2


@pytest.mark.parametrize("encoder", ["libvpx-vp9", "libaom-av1"])
def test_full_range_vp9_and_av1(tmp_path, encoder):
    # CUVID reports neither the range of AV1 nor any tag of VP9.
    path = _clip(tmp_path / "pc.mkv", encoder, full=True, tag="bt709", rng="pc")
    assert _nvdec_error(path) < 3


def test_vp9_container_tags_do_not_override_the_bitstream(tmp_path):
    # The bitstream says BT.601 limited, the container BT.709 full. FFmpeg's
    # decoders go by the bitstream.
    plain = _clip(tmp_path / "plain.ivf", "libvpx-vp9", samples="bt470bg", tag="bt470bg", rng="tv")
    path = tmp_path / "conflict.mkv"
    _run(["-i", plain, "-c", "copy", "-colorspace", "bt709", "-color_range", "pc", path])
    assert _nvdec_error(path) < 3


@pytest.mark.parametrize("encoder, samples", [
    ("libx264", "bt709"), ("mpeg1video", "bt709"), ("mpeg2video", "bt709"),
    # CUVID calls every MPEG-4 stream BT.709.
    ("mpeg4", "bt470bg")])
def test_container_tags_fill_in_for_the_bitstream(tmp_path, encoder, samples):
    raw = _clip(tmp_path / "raw.mkv", encoder, samples=samples)
    path = tmp_path / "tagged.mkv"
    _run(["-i", raw, "-c", "copy", "-colorspace", samples, "-color_range", "tv", path])
    assert _nvdec_error(path) < 4


@pytest.mark.parametrize("rng", ["pc", "tv"])
def test_monochrome_av1(tmp_path, rng):
    path = _clip(tmp_path / "gray.mkv", "libaom-av1", "gray", full=rng == "pc", tag="bt709", rng=rng)
    kr, kb = KR_KB["bt709"]
    luma = np.repeat(CHART @ np.array([[kr], [1 - kr - kb], [kb]]), 3, axis=1)
    with _reader(path) as reader:
        frame = reader.read_frame()
        assert _error(frame, luma) < 3
        assert torch.equal(frame[..., 0], frame[..., 1])
        assert torch.equal(frame[..., 0], frame[..., 2])


@pytest.mark.parametrize("encoder, codec", [("libx264", "h264"), ("libx265", "hevc")])
def test_monochrome_is_refused_when_opened(tmp_path, encoder, codec):
    path = _clip(tmp_path / "gray.mkv", encoder, "gray", full=True, tag="bt709", rng="pc")
    with pytest.raises(Exception, match=f"monochrome {codec}"):
        nelux.VideoReader(str(path), decode_accelerator="nvdec")


@pytest.mark.parametrize("encoder", ["mpeg1video", "mpeg2video", "mpeg4"])
def test_mpeg_resize(tmp_path, encoder):
    # cuvid's scaler leaves most of these frames unwritten.
    path = _clip(tmp_path / "source.mkv", encoder, tag="bt709", rng="tv", size=(640, 320))
    with _reader(path, resize=(320, 160)) as reader:
        frame = reader.read_frame().clone()
        batch = reader.decode_batch([1, 0])
    assert frame.shape == (160, 320, 3)
    assert _error(frame) < 5
    assert torch.equal(batch[1], frame)
    with nelux.VideoReader(str(path), resize=(320, 160)) as reader:
        reference = reader.read_frame()
    assert (frame.cpu().float() - reference.float()).abs().mean() < 0.5


@pytest.mark.parametrize("encoder, name, size", [
    ("libvpx", "odd.ivf", (175, 144)), ("libvpx", "odd.ivf", (176, 143)),
    ("mpeg2video", "odd.mkv", (255, 160))])
def test_odd_sizes_equal_the_cpu_path(tmp_path, encoder, name, size):
    # CUVID drops the last column or row of these.
    w, h = size
    source = _clip(tmp_path / "even.mkv", "libx264", size=(w + w % 2, h + h % 2), frames=2)
    path = tmp_path / name
    _run(["-i", source, "-vf", f"crop={w}:{h}:0:0:exact=1", "-c:v", encoder, *LOSSLESS[encoder], path])
    with nelux.VideoReader(str(path)) as reader:
        reference = [frame.clone() for frame in reader]
    with _reader(path) as reader:
        frames = [frame.cpu() for frame in reader]
        batch = reader.decode_batch([1, 0]).cpu()
    assert frames[0].shape == (h, w, 3)
    assert len(frames) == len(reference) == 2
    for got, want in zip(frames, reference):
        assert torch.equal(got, want)
    assert torch.equal(batch, torch.stack(reference[::-1]))


ODD = [("mpeg1video", "yuv420p"), ("mpeg2video", "yuv420p"), ("mpeg4", "yuv420p"),
       ("libvpx-vp9", "yuv420p"), ("libaom-av1", "yuv420p"), ("libaom-av1", "yuv420p10le"),
       ("libx265", "yuv444p"), ("libx265", "yuv444p10le")]


@pytest.mark.parametrize("encoder, pix_fmt", ODD)
@pytest.mark.parametrize("size", [(256, 159), (255, 157)])
def test_odd_sizes_keep_every_row_in_place(tmp_path, encoder, pix_fmt, size):
    # CUVID stretched the picture to an even size, and FFmpeg took the chroma of
    # MPEG and of 4:4:4 from the wrong rows.
    w, h = size
    rng = np.random.default_rng(0)

    def blocks(low, high):
        return np.repeat(np.repeat(rng.integers(low, high, (h // 8 + 1, w // 8 + 1)), 8, 0),
                         8, 1)[:h, :w].astype(np.uint8)

    luma = blocks(80, 170)
    if "444" in pix_fmt:
        chroma = [blocks(90, 160), blocks(90, 160)]
    else:  # flat, because the CPU path scales the chroma of an odd-sized picture
        chroma = [np.full(((h + 1) // 2, (w + 1) // 2), v, np.uint8) for v in (100, 150)]
    path = tmp_path / "odd.mkv"
    _run(["-f", "rawvideo", "-pix_fmt", "yuv444p" if "444" in pix_fmt else "yuv420p",
          "-s", f"{w}x{h}", "-r", "25", "-i", "-", "-c:v", encoder, *LOSSLESS[encoder],
          "-pix_fmt", pix_fmt, path], b"".join(p.tobytes() for p in (luma, *chroma)) * 3)
    with nelux.VideoReader(str(path), force_8bit=True) as reader:
        reference = reader.read_frame().float()
    with _reader(path, force_8bit=True) as reader:
        frames = [frame.clone() for frame in reader]
        batch = reader.decode_batch([2, 0])
        single = reader[1].clone()
    assert frames[0].shape == (h, w, 3)
    assert (frames[0].cpu().float() - reference).abs().max() < 8
    assert torch.equal(batch[0], frames[2]) and torch.equal(batch[1], frames[0])
    assert torch.equal(single, frames[1])


@pytest.mark.parametrize("encoder, pix_fmt, source", [
    ("libx265", "yuv444p", (256, 160)), ("mpeg4", "yuv420p", (255, 159))])
def test_resize_to_an_odd_size(tmp_path, encoder, pix_fmt, source):
    path = _clip(tmp_path / "source.mkv", encoder, pix_fmt, tag="bt709", rng="tv", size=source)
    with _reader(path, resize=(127, 79)) as reader:
        frame = reader.read_frame().cpu()
    with nelux.VideoReader(str(path), resize=(127, 79)) as reader:
        reference = reader.read_frame()
    assert frame.shape == (79, 127, 3)
    assert (frame[:8].float() - reference[:8].float()).abs().mean() < 3


@pytest.mark.parametrize("encoder", ["libx264", "libx265"])
@pytest.mark.parametrize("second", [(128, 96), (320, 192)])
@pytest.mark.parametrize("options", [{}, {"resize": (128, 80)}])
def test_a_change_of_size_is_refused(tmp_path, encoder, second, options):
    # CUVID delivered solid green or stale pictures instead.
    path = tmp_path / "change.ts"
    parts = [_clip(tmp_path / f"{i}.ts", encoder, tag="bt709", rng="tv", size=size, frames=12)
             for i, size in enumerate([(256, 160), second])]
    path.write_bytes(b"".join(part.read_bytes() for part in parts))
    frames = []
    with _reader(path, **options) as reader:
        with pytest.raises(RuntimeError, match="decode_accelerator='cpu'"):
            for frame in reader:
                frames.append(frame.clone())
        with pytest.raises(RuntimeError, match="decode_accelerator='cpu'"):
            reader.read_frame()
    assert 0 < len(frames) <= 12
    assert max(_error(frame) for frame in frames) < 5


@pytest.mark.parametrize("formats", [("yuv420p", "yuv420p10le"), ("yuv420p10le", "yuv420p"),
                                     ("yuv420p", "yuv444p")])
def test_a_change_of_depth_or_chroma_is_refused(tmp_path, formats):
    path = tmp_path / "change.ts"
    path.write_bytes(b"".join(
        _clip(tmp_path / f"{i}.ts", "libx265", pix_fmt, tag="bt709", rng="tv", frames=12).read_bytes()
        for i, pix_fmt in enumerate(formats)))
    frames = []
    with _reader(path) as reader:
        with pytest.raises(RuntimeError, match="decode_accelerator='cpu'"):
            for frame in reader:
                frames.append(frame.clone())
    assert 0 < len(frames) <= 12
    assert max(_error(frame) for frame in frames) < 5


@pytest.mark.parametrize("options", [{}, {"resize": (640, 360)}])
@pytest.mark.parametrize("size", [(1280, 720), (720, 480)])
@pytest.mark.parametrize("encoders", [
    [("libx265", ()), ("hevc_nvenc", ())], [("hevc_nvenc", ()), ("libx265", ())],
    [("libx264", ()), ("libx264", ("-flags", "+ildct+ilme"))]])
def test_another_padding_is_no_change_of_size(tmp_path, encoders, size, options):
    # x265 codes 720 lines as they are, NVENC pads them to 736, interlaced H.264 likewise.
    if any("nvenc" in name for name, _ in encoders):
        try:
            nelux.VideoEncoder(str(tmp_path / "probe.mkv"), codec="hevc_nvenc", width=256, height=256,
                               fps=25).close()
        except RuntimeError as e:
            pytest.skip(f"hevc_nvenc does not open here: {e}")
    flat = "color=0x249784:s={}x{}:r=25:d=0.48".format(*size)
    parts = []
    for i, (encoder, flags) in enumerate(encoders):
        parts.append(tmp_path / f"{i}.ts")
        _run(["-f", "lavfi", "-i", flat, "-c:v", encoder, *flags, "-pix_fmt", "yuv420p", parts[-1]])
    path = tmp_path / "joined.ts"
    path.write_bytes(b"".join(part.read_bytes() for part in parts))
    with _reader(path, **options) as reader:
        frames = [frame.float() for frame in reader]
    assert len(frames) == 24
    assert max((frame - frames[0][:1, :1]).abs().max() for frame in frames) <= 4


def _joined(tmp_path, encoder, sizes, ext="mkv"):
    parts = [_clip(tmp_path / f"{i}.{ext}", encoder, tag="bt709", rng="tv", size=size, frames=12)
             for i, size in enumerate(sizes)]
    (tmp_path / "list.txt").write_text("".join(f"file '{part.as_posix()}'\n" for part in parts))
    path = tmp_path / f"joined.{ext}"
    _run(["-f", "concat", "-safe", "0", "-i", tmp_path / "list.txt", "-c", "copy", path])
    return path


@pytest.mark.parametrize("encoder", ["libvpx-vp9", "libaom-av1"])
def test_a_vp9_or_av1_stream_that_shrinks_can_be_resized(tmp_path, encoder):
    path = _joined(tmp_path, encoder, [(320, 192), (256, 160)])
    with _reader(path, resize=(160, 96)) as reader:
        errors = [_error(frame) for frame in reader]
    assert len(errors) == 24 and max(errors) < 5


@pytest.mark.parametrize("sizes", [[(320, 192), (160, 96)], [(256, 160), (320, 192)]])
def test_a_vp9_size_the_scaler_cannot_follow_is_refused(tmp_path, sizes):
    # NVDEC dropped pictures under 128 pixels a side without an error.
    with _reader(_joined(tmp_path, "libvpx-vp9", sizes), resize=(160, 96)) as reader:
        with pytest.raises(RuntimeError, match="decode_accelerator='cpu'"):
            for _ in reader:
                pass


def test_a_picture_larger_than_the_container_says_is_whole(tmp_path):
    # Only its top left part came out.
    path = tmp_path / "wrong.mkv"
    data = _clip(tmp_path / "right.mkv", "libvpx", size=(320, 192)).read_bytes()
    width, height = b"\xb0\x82\x01\x40", b"\xba\x81\xc0"  # PixelWidth 320, PixelHeight 192
    assert data.count(width) == 1 and data.count(height) == 1
    path.write_bytes(data.replace(width, b"\xb0\x82\x01\x00").replace(height, b"\xba\x81\xa0"))
    with _reader(path) as reader:
        frame = next(iter(reader))
        assert tuple(frame.shape) == (160, 256, 3)
        whole = _centres(frame)
    reference = _centres(next(iter(nelux.VideoReader(str(path)))))
    assert np.abs(whole - reference).max() < 8


@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("size", [(640, 360), (854, 480)])
def test_h264_padding_the_bitstream_does_not_crop_is_cut_off(tmp_path, size, ext):
    # As Canon cameras write it: 1088 lines, and 1080 in the container only.
    whole = _clip(tmp_path / "whole.mp4", "libx264", tag="bt709", rng="tv", size=size, frames=4)
    path = tmp_path / f"camera.{ext}"
    _run(["-i", whole, "-c", "copy", "-bsf:v", "h264_metadata=crop_bottom=0:crop_right=0", path])
    with nelux.VideoReader(str(path)) as reader:
        want = [frame.float() for frame in reader]
    with _reader(path) as reader:
        frames = [frame.cpu().float() for frame in reader]
        batch = reader.decode_batch([3, 0]).cpu().float()
    assert len(frames) == 4 and frames[0].shape == (size[1], size[0], 3)
    for got, reference in [*zip(frames, want), (batch[0], want[3]), (batch[1], want[0])]:
        assert (got - reference).abs().mean() < 2


@pytest.mark.parametrize("cropped", [True, False])
def test_h264_with_an_odd_size_in_the_container_is_cut(tmp_path, cropped):
    # 4:2:0 H.264 cannot say an odd size. The picture was stretched by the difference.
    clip = _clip(tmp_path / "even.mkv", "libx264", tag="bt709", rng="tv", size=(854, 480), frames=2)
    if not cropped:
        whole, clip = clip, tmp_path / "whole.mkv"
        _run(["-i", whole, "-c", "copy", "-bsf:v", "h264_metadata=crop_bottom=0:crop_right=0", clip])
    data = clip.read_bytes()
    width, height = b"\xb0\x82\x03\x56", b"\xba\x82\x01\xe0"  # PixelWidth 854, PixelHeight 480
    assert data.count(width) == 1 and data.count(height) == 1
    path = tmp_path / "odd.mkv"
    path.write_bytes(data.replace(width, b"\xb0\x82\x03\x55").replace(height, b"\xba\x82\x01\xdf"))
    want = next(iter(nelux.VideoReader(str(path)))).float()
    with _reader(path) as reader:
        frame = next(iter(reader)).cpu().float()
    assert frame.shape == want.shape == (479, 853, 3)
    assert (frame - want).abs().mean() < 2


@pytest.fixture(scope="module")
def large_vpx(tmp_path_factory):
    """Clips larger than what the first reader has taken when a second one would open."""
    clips = {}
    for encoder in ("libvpx", "libvpx-vp9"):
        path = tmp_path_factory.mktemp("vpx") / f"{encoder}.webm"
        _run(["-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=6,noise=alls=40:allf=t", "-pix_fmt",
              "yuv420p", "-c:v", encoder, "-b:v", "6M", "-deadline", "realtime", "-cpu-used", "8", path])
        clips[encoder] = path.read_bytes()
        assert len(clips[encoder]) > 2_000_000
    return clips


@pytest.mark.skipif(os.name == "nt", reason="hands a POSIX file descriptor to FFmpeg")
@pytest.mark.parametrize("url", ["pipe:{}", "cache:pipe:{}"])
@pytest.mark.parametrize("encoder", ["libvpx", "libvpx-vp9"])
def test_vpx_from_a_pipe_keeps_every_frame(large_vpx, encoder, url):
    # The tags were looked up through a second reader, which took frames from the first.
    out, into = os.pipe()

    def feed():
        try:
            with open(into, "wb") as pipe:
                pipe.write(large_vpx[encoder])
        except BrokenPipeError:
            pass

    thread = threading.Thread(target=feed, daemon=True)
    thread.start()
    try:
        with _reader(url.format(out)) as reader:
            assert sum(1 for _ in reader) == 150
    finally:
        os.close(out)
        thread.join(10)


@pytest.mark.parametrize("encoder", ["mpeg1video", "mpeg2video"])
@pytest.mark.parametrize("width", [642, 648, 654])
def test_mpeg12_right_edge(tmp_path, encoder, width):
    # CUVID leaves the columns past the last full macroblock green.
    path = tmp_path / "edge.mkv"
    _run(["-f", "lavfi", "-i", f"color=0x249784:s={width}x96:r=25:d=0.2", "-c:v", encoder,
          "-q:v", "2", path])
    with _reader(path) as reader:
        frame = next(iter(reader)).float()
    assert (frame - frame[:, :1]).abs().max() <= 3


@pytest.mark.parametrize("vui, tags", [
    ("video_full_range_flag=0", ["-color_range", "pc"]),
    ("matrix_coefficients=2:colour_primaries=1:transfer_characteristics=1:video_full_range_flag=0",
     ["-colorspace", "bt709", "-color_range", "pc"])])
def test_h264_container_tags_do_not_override_the_bitstream(tmp_path, vui, tags):
    raw = _clip(tmp_path / "raw.mkv", "libx264", samples="bt470bg")
    path = tmp_path / "conflict.mkv"
    _run(["-i", raw, "-c", "copy", "-bsf:v", "h264_metadata=" + vui, *tags, path])
    assert _nvdec_error(path) < 3


def test_vp9_full_range_in_a_container_that_says_limited(tmp_path):
    raw = _clip(tmp_path / "raw.ivf", "libvpx-vp9", samples="bt470bg", full=True, rng="pc")
    path = tmp_path / "conflict.mkv"
    _run(["-i", raw, "-c", "copy", "-color_range", "tv", path])
    assert _nvdec_error(path) < 3


@pytest.mark.parametrize("pix_fmt, matrix, rng", [
    ("yuv420p", "bt709", "tv"), ("yuv420p", "bt470bg", "pc"), ("yuv444p", "bt2020nc", "tv"),
    ("yuv420p10le", "bt709", "pc")])
@pytest.mark.parametrize("size", [(256, 160), (192, 128)])
def test_rawvideo_honours_its_tags(tmp_path, pix_fmt, matrix, rng, size):
    path = tmp_path / "raw.mkv"
    w, h = 256, 160
    depth = 10 if "10" in pix_fmt else 8
    data = _planes(_image(w, h), matrix, rng == "pc", depth, "420" if "420" in pix_fmt else "444")
    _run(["-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{w}x{h}", "-r", "25", "-i", "-",
          "-vf", f"setparams=colorspace={matrix}:range={rng}", "-c:v", "rawvideo",
          "-strict", "-1", "-allow_raw_vfw", "1", path], data)
    options = {} if size == (w, h) else {"resize": size}
    assert _nvdec_error(path, **options) < 4


# --- nvJPEG -----------------------------------------------------------------


def _segment(jpeg, marker, payload):
    """Insert a marker segment right after SOI."""
    return jpeg[:2] + bytes([0xFF, marker]) + (len(payload) + 2).to_bytes(2, "big") + payload + jpeg[2:]


def _jpeg(image, subsampling="444"):
    image = torch.from_numpy(image.astype(np.uint8).copy())
    return bytes(nelux.encode_image(image, format="jpeg", quality=100, subsampling=subsampling).numpy())


def _patch_sof(jpeg, offset, value):
    start = jpeg.index(b"\xff\xc0") + 4
    return jpeg[:start + offset] + bytes([value]) + jpeg[start + offset + 1:]


def _ycc_as_rgb():
    """The chart as a JPEG whose three components are R, G and B, without the marker that says so."""
    w, h = 256, 160
    # The encoder converts to YCbCr; hand it the image whose YCbCr is the chart's
    # RGB. Only the patches inside the YCbCr gamut survive that.
    y, cb, cr = np.moveaxis(_image(w, h), 2, 0)
    rgb = np.stack([y + 1.402 * (cr - 128), y - .344136 * (cb - 128) - .714136 * (cr - 128),
                    y + 1.772 * (cb - 128)], 2)
    inside = ((rgb >= 0) & (rgb <= 255)).all(2)
    image = np.where(inside[..., None], np.floor(rgb.clip(0, 255) + .5), 128)
    want = np.where(inside[..., None], _image(w, h), 128)
    return _jpeg(image), torch.from_numpy(want.astype(np.uint8))


def test_adobe_rgb_jpeg_on_cuda():
    ycc, want = _ycc_as_rgb()
    rgb = _segment(ycc, 0xEE, b"Adobe\0\x64\0\0\0\0\0")
    want = _centres(want)
    # Alone, in a batch next to an ordinary JPEG, and as a region.
    plain = _jpeg(_image(256, 160))
    first, second = nelux.decode_images([rgb, plain], device="cuda")
    assert first.is_cuda and second.is_cuda
    assert _error(first, want) < 4
    assert _error(second) < 4
    region = nelux.decode_image(rgb, device="cuda", region=(33, 17, 100, 90))
    assert torch.equal(region, first[17:107, 33:133])


def test_rgb_component_ids_jpeg_on_cuda():
    jpeg, want = _ycc_as_rgb()
    scan = jpeg.index(b"\xff\xda") + 4
    jpeg = bytearray(jpeg)
    for i, name in enumerate(b"RGB"):
        jpeg[jpeg.index(b"\xff\xc0") + 10 + 3 * i] = name
        jpeg[scan + 1 + 2 * i] = name
    assert _error(nelux.decode_image(bytes(jpeg), device="cuda"), _centres(want)) < 4


def test_limited_range_jpeg_on_cuda():
    # The comment FFmpeg's encoder writes, and its decoder honours.
    jpeg = _segment(_jpeg(_image(256, 160)), 0xFE, b"CS=ITU601\0")
    reference = nelux.decode_image(jpeg)
    assert reference[40, 80].tolist() == [0, 0, 0]  # 16 is black here
    assert torch.equal(nelux.decode_image(jpeg, device="cuda").cpu(), reference)


def test_441_jpeg_on_cuda():
    # A flat 4:2:0 image re-labelled as 4:4:1 has the same number of blocks per
    # MCU, and at 64x32 the same number of MCUs. nvJPEG returned solid green.
    colour = [200, 120, 90]
    image = np.broadcast_to(np.array(colour, np.uint8), (32, 64, 3))
    jpeg = _patch_sof(_jpeg(image, "420"), 7, 0x14)
    got = nelux.decode_image(jpeg, device="cuda").cpu().float()
    assert (got - torch.tensor(colour)).abs().max() < 4


@pytest.mark.parametrize("shape", [(32, 48), (32, 48, 1)])
def test_grayscale_cuda_tensor_encodes_to_jpeg(shape):
    image = torch.arange(48, dtype=torch.uint8).mul(5).expand(32, 48).reshape(shape)
    assert torch.equal(nelux.encode_image(image.cuda(), format="jpeg"),
                       nelux.encode_image(image, format="jpeg"))


def test_a_batch_comes_from_the_readers_stream(tmp_path):
    """decode_batch used to open the default stream, whichever was asked for."""
    path = tmp_path / "two.mkv"
    subprocess.run([_FFMPEG, "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=red:s=256x144:r=25:d=0.2",
                    "-f", "lavfi", "-i", "color=blue:s=256x144:r=25:d=0.2",
                    "-map", "0", "-map", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                   check=True)
    reader = nelux.VideoReader(str(path), decode_accelerator="nvdec", stream_index=1)
    batch = reader.decode_batch([0, 2]).cpu()
    assert (batch[..., 2] > 200).all() and (batch[..., 0] < 50).all()
