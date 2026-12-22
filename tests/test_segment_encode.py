"""Encoding on several contexts: segments (x264, x265, VP9) and rate-controlled mjpeg.

A segment is 128 frames up to 1440p. The first one is coded by the context the
encoder opened, so a clip that fits in it must come out as it always did.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

import nelux
from nelux import VideoEncoder, VideoReader

FFBIN = Path(__file__).resolve().parents[1] / "external" / "ffmpeg" / "bin"
W, H = 320, 192
CPUS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def splits(codec):
    """Whether this machine has the cores for two contexts."""
    return CPUS >= (6 if codec == "libvpx-vp9" else 12)


@pytest.fixture(autouse=True, scope="module")
def one_torch_thread():
    """The small torch ops that draw the frames wake a spinning thread per
    core; under pytest-xdist the pools of two workers stall each other."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def probe_tool():
    for name in ("ffprobe", "ffprobe.exe"):
        if (FFBIN / name).is_file():
            return str(FFBIN / name)
    pytest.skip("no bundled ffprobe")


def frame(i, w=W, h=H):
    """A moving gradient whose top-left 64x64 block spells i in brightness."""
    x = torch.arange(w).view(1, w, 1)
    y = torch.arange(h).view(h, 1, 1)
    f = ((x * 2 + y + i * 3) % 200 + 20).expand(h, w, 3).to(torch.uint8).clone()
    f[:64, :32] = 16 + (i % 16) * 14
    f[:64, 32:64] = 16 + (i // 16 % 16) * 14
    f[:64, 64:96] = 16 + (i // 256 % 16) * 14
    return f


def index_of(f):
    d = [round((float(f[8:56, 8 + 32 * k:24 + 32 * k].float().mean()) - 16) / 14) for k in range(3)]
    return d[0] + 16 * d[1] + 256 * d[2]


def encode(path, n, codec="libx264", w=W, h=H, make=frame, **kw):
    if codec in ("libx264", "libx265"):
        kw.setdefault("preset", 1)
    elif codec == "libvpx-vp9":
        kw.setdefault("options", {"deadline": "good", "cpu-used": "8"})
    with VideoEncoder(str(path), codec=codec, width=w, height=h, fps=30, **kw) as enc:
        for i in range(n):
            enc.encode_frame(make(i, w, h))
    return path


def md5(path):
    """Of the video packets and their times: matroska files carry a random UID."""
    pk = packets(path)
    assert pk
    return hashlib.md5(repr([(p["pts"], p.get("dts"), p["flags"], p["data_hash"])
                             for p in pk]).encode()).hexdigest()


def packets(path):
    out = subprocess.run(
        [probe_tool(), "-v", "error", "-select_streams", "v", "-show_entries",
         "packet=pts,dts,flags,size,data_hash", "-show_data_hash", "md5", "-of", "json", str(path)],
        capture_output=True, text=True, check=True)
    assert not out.stderr, out.stderr
    return json.loads(out.stdout)["packets"]


def check_stream(path, n):
    pk = packets(path)
    assert len(pk) == n
    dts = [int(p["dts"]) for p in pk if "dts" in p]
    assert all(a < b for a, b in zip(dts, dts[1:])), "dts must rise"
    assert all(int(p["dts"]) <= int(p["pts"]) for p in pk if "dts" in p)
    pts = sorted(int(p["pts"]) for p in pk)
    steps = {b - a for a, b in zip(pts, pts[1:])}
    assert max(steps) - min(steps) <= 1, "constant rate"
    return pk


@pytest.mark.parametrize("n", [1, 127, 128])
def test_one_segment_is_unchanged(tmp_path, n):
    a = encode(tmp_path / "a.mp4", n, encode_workers=1)
    b = encode(tmp_path / "b.mp4", n, encode_workers=4)
    assert md5(a) == md5(b)


@pytest.mark.parametrize("codec,ext", [
    ("libx264", "mp4"), ("libx264", "mkv"), ("libx264", "ts"),
    ("libx265", "mp4"), ("libx265", "mkv"), ("libvpx-vp9", "webm"), ("libvpx-vp9", "mp4")])
@pytest.mark.parametrize("n", [129, 257, 387])
def test_every_frame_in_order(tmp_path, codec, ext, n):
    path = encode(tmp_path / f"a.{ext}", n, codec, encode_workers=4)
    pk = check_stream(path, n)
    if splits(codec):
        assert sum("K" in p["flags"] for p in pk) >= 1 + (n - 1) // 128
    got = [index_of(f) for f in VideoReader(str(path), decode_accelerator="cpu")]
    assert got == list(range(n))


@pytest.mark.parametrize("codec", ["libx264", "libx265"])
def test_bytes_do_not_depend_on_the_count(tmp_path, codec):
    two = encode(tmp_path / "2.mkv", 400, codec, encode_workers=2)
    four = encode(tmp_path / "4.mkv", 400, codec, encode_workers=4)
    again = encode(tmp_path / "4b.mkv", 400, codec, encode_workers=4)
    assert md5(two) == md5(four) == md5(again)


def test_segments_are_whole_gops(tmp_path):
    path = encode(tmp_path / "a.mp4", 400, encode_workers=4,
                  options={"g": "60", "sc_threshold": "0"})
    pk = sorted(check_stream(path, 400), key=lambda p: int(p["pts"]))
    assert [i for i, p in enumerate(pk) if "K" in p["flags"]] == list(range(0, 400, 60))


def test_g_is_read_as_libavcodec_reads_it(tmp_path):
    path = encode(tmp_path / "a.mp4", 300, encode_workers=4,
                  options={"g": "2*30", "sc_threshold": "0"})
    pk = sorted(check_stream(path, 300), key=lambda p: int(p["pts"]))
    assert [i for i, p in enumerate(pk) if "K" in p["flags"]] == list(range(0, 300, 60))


@pytest.mark.skipif(not splits("libx264"), reason="needs 12 logical CPUs")
def test_no_key_frame_lands_right_before_a_segment(tmp_path):
    """Two IDR frames in a row could share an idr_pic_id."""
    def cuts(i, w, h):
        return frame(i, w, h) if i < 60 else 255 - frame(i, w, h) if i < 127 else frame(i, w, h).flip(1)
    path = encode(tmp_path / "a.mp4", 200, make=cuts, encode_workers=2, options={"bf": "0"},
                  preset="medium")
    keys = [i for i, p in enumerate(check_stream(path, 200)) if "K" in p["flags"]]
    assert 128 in keys and 127 not in keys


@pytest.mark.parametrize("options", [
    {"threads": "4"}, {"maxrate": "2M", "bufsize": "2M"}, {"tune": "zerolatency"},
    {"x264-params": "keyint=100"}, {"flags": "+cgop"}])
def test_options_that_keep_one_context(tmp_path, options):
    one = encode(tmp_path / "1.mkv", 300, encode_workers=1, options=options)
    four = encode(tmp_path / "4.mkv", 300, encode_workers=4, options=options)
    assert md5(one) == md5(four)


def test_x264_and_x265_do_not_segment_by_default(tmp_path):
    for codec in ("libx264", "libx265", "libvpx-vp9"):
        auto = encode(tmp_path / "a.mkv", 300, codec)
        one = encode(tmp_path / "b.mkv", 300, codec, encode_workers=1)
        assert md5(auto) == md5(one)


def test_vp9_at_a_constant_quality_keeps_its_key_frames_and_size(tmp_path):
    auto = encode(tmp_path / "a.webm", 300, "libvpx-vp9", cq=40, encode_workers=4)
    one = encode(tmp_path / "b.webm", 300, "libvpx-vp9", cq=40, encode_workers=1)
    keys = [[i for i, p in enumerate(check_stream(f, 300)) if "K" in p["flags"]]
            for f in (auto, one)]
    assert keys[0] == keys[1] == [0, 128, 256]
    assert abs(auto.stat().st_size / one.stat().st_size - 1) < 0.02


def test_vp9_crf_with_a_zero_rate_is_constant_quality(tmp_path):
    zero = encode(tmp_path / "a.webm", 200, "libvpx-vp9", options={"crf": "40", "b": "0"}, encode_workers=4)
    none = encode(tmp_path / "b.webm", 200, "libvpx-vp9", options={"crf": "40"}, encode_workers=4)
    assert md5(zero) == md5(none)


def test_memory_output_matches_the_file(tmp_path):
    path = encode(tmp_path / "a.mkv", 300, encode_workers=3)
    with VideoEncoder(None, format="mkv", codec="libx264", width=W, height=H, fps=30,
                      preset=1, encode_workers=3) as enc:
        for i in range(300):
            enc.encode_frame(frame(i))
    (tmp_path / "m.mkv").write_bytes(bytes(enc.get_encoded_data().numpy()))
    assert md5(tmp_path / "m.mkv") == md5(path)


def test_filters_with_segments(tmp_path):
    path = encode(tmp_path / "a.mp4", 300, encode_workers=3, filters="hflip,hflip")
    check_stream(path, 300)
    got = [index_of(f) for f in VideoReader(str(path), decode_accelerator="cpu")]
    assert got == list(range(300))


@pytest.mark.parametrize("n", [1, 100, 200, 600])
def test_dropped_without_close(tmp_path, n):
    enc = VideoEncoder(str(tmp_path / "a.mkv"), codec="libx264", width=W, height=H, fps=30,
                       preset=1, encode_workers=3)
    for i in range(n):
        enc.encode_frame(frame(i))
    del enc


def test_transcode_forwards_it_and_keeps_every_time(tmp_path):
    src = encode(tmp_path / "src.mkv", 400)
    nelux.transcode(str(src), str(tmp_path / "one.mp4"), codec="libx264", preset=1)
    nelux.transcode(str(src), str(tmp_path / "four.mp4"), codec="libx264", preset=1,
                    encode_workers=4)
    one, four = (sorted(int(p["pts"]) for p in check_stream(tmp_path / f, 400))
                 for f in ("one.mp4", "four.mp4"))
    assert one == four


def test_encode_video_forwards_it(tmp_path):
    clip = torch.stack([frame(i) for i in range(200)])
    nelux.encode_video(clip, str(tmp_path / "v.mkv"), codec="libx264", fps=30, preset=1,
                       encode_workers=2)
    assert md5(tmp_path / "v.mkv") == md5(encode(tmp_path / "e.mkv", 200, encode_workers=2))


@pytest.mark.parametrize("bad", [0, -1])
def test_rejects_counts_below_one(tmp_path, bad):
    with pytest.raises(ValueError, match="encode_workers"):
        VideoEncoder(str(tmp_path / "a.mkv"), codec="libx264", width=W, height=H,
                     encode_workers=bad)


# --- mjpeg at a bit rate ----------------------------------------------------------------

def noisy(i, w, h, amount=60):
    g = torch.Generator().manual_seed(i % 8)
    n = torch.randint(0, amount, (h, w, 3), generator=g, dtype=torch.uint8)
    return frame(i, w, h) // 2 + n


def test_mjpeg_lands_on_its_rate_and_repeats(tmp_path):
    a = encode(tmp_path / "a.mkv", 300, "mjpeg", 640, 480, noisy, bit_rate=20_000_000, encode_workers=16)
    b = encode(tmp_path / "b.mkv", 300, "mjpeg", 640, 480, noisy, bit_rate=20_000_000, encode_workers=3)
    assert md5(a) == md5(b)
    assert abs(a.stat().st_size * 8 / 10 / 20e6 - 1) < 0.05
    assert len(packets(a)) == 300


def test_mjpeg_recovers_its_rate_after_a_cut(tmp_path):
    def cut(i, w, h):
        return noisy(i, w, h, 10 if i < 200 else 120)
    pk = packets(encode(tmp_path / "a.mkv", 600, "mjpeg", 640, 480, cut, bit_rate=20_000_000, encode_workers=8))
    tail = sum(int(p["size"]) for p in pk[400:]) * 8 * 30 / 200
    assert abs(tail / 20e6 - 1) < 0.1


@pytest.mark.parametrize("period", [17, 45])
def test_mjpeg_holds_its_rate_through_cuts(tmp_path, period):
    def cuts(i, w, h):
        return noisy(i, w, h, 10 if i // period % 2 else 120)
    path = encode(tmp_path / "a.mkv", 450, "mjpeg", 640, 480, cuts, bit_rate=16_000_000, encode_workers=8)
    assert abs(path.stat().st_size * 8 / 15 / 16e6 - 1) < 0.15


@pytest.mark.parametrize("kw", [{"options": {"threads": "1"}}, {"options": {"qmin": "3"}}])
def test_mjpeg_options_keep_libavcodecs_rate_control(tmp_path, kw):
    auto = encode(tmp_path / "a.mkv", 60, "mjpeg", 640, 480, noisy, bit_rate=20_000_000,
                  encode_workers=8, **kw)
    one = encode(tmp_path / "b.mkv", 60, "mjpeg", 640, 480, noisy, bit_rate=20_000_000,
                 encode_workers=1, **kw)
    assert md5(auto) == md5(one)


def test_small_mjpeg_is_unchanged(tmp_path):
    auto = encode(tmp_path / "a.mkv", 60, "mjpeg", W, H, noisy, bit_rate=8_000_000, encode_workers=8)
    one = encode(tmp_path / "b.mkv", 60, "mjpeg", W, H, noisy, bit_rate=8_000_000,
                 encode_workers=1)
    assert md5(auto) == md5(one)


def test_mjpeg_keeps_libavcodecs_rate_control_by_default(tmp_path):
    kw = dict(codec="mjpeg", w=640, h=480, make=noisy, bit_rate=20_000_000)
    auto = encode(tmp_path / "a.mkv", 60, **kw)
    assert md5(auto) == md5(encode(tmp_path / "b.mkv", 60, encode_workers=1, **kw))
    assert md5(auto) != md5(encode(tmp_path / "c.mkv", 60, encode_workers=4, **kw))


@pytest.mark.parametrize("workers", [None, 4])
@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("ext", ["mp4", "mov", "mkv", "ts"])
def test_a_very_short_x265_clip_keeps_its_packets(tmp_path, ext, n, workers):
    """x265 leaves its reorder delay unset under 3 frames: the dts then came
    from whatever was in memory, so it takes several encodes to see it."""
    for i in range(12):
        path = encode(tmp_path / f"{i}.{ext}", n, "libx265", encode_workers=workers)
        pk = packets(path)
        assert len(pk) == n
        # Matroska stores no dts.
        times = [(int(p.get("dts", p["pts"])), int(p["pts"])) for p in pk]
        assert all(-10**6 < d <= p < 10**6 for d, p in times), times
