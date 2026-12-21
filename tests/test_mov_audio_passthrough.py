"""MOV passthrough must choose copy or transcode before writing its header.

The MOV muxer reports some codecs as copyable during stream selection but
rejects them at header write. This is the case that makes TheAnimeScripter
fall back to its FFmpeg subprocess writer for otherwise Nelux-backed renders.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from nelux import VideoEncoder


def _tool(name: str) -> str | None:
    bundled = Path(__file__).resolve().parents[1] / "external" / "ffmpeg" / "bin"
    for candidate in (name, f"{name}.exe"):
        path = bundled / candidate
        if path.exists():
            return str(path)
    return shutil.which(name)


FFMPEG = _tool("ffmpeg")
FFPROBE = _tool("ffprobe")

pytestmark = pytest.mark.skipif(
    not FFMPEG or not FFPROBE, reason="FFmpeg tools needed to prepare/inspect fixtures"
)


def _audio_codecs(path: Path) -> list[str]:
    result = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=codec_name", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return [s["codec_name"] for s in json.loads(result.stdout)["streams"]]


def _audio_start_times(path: Path) -> list[float]:
    result = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=start_time", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return [float(s["start_time"]) for s in json.loads(result.stdout)["streams"]]


def _audio_durations(path: Path) -> list[float]:
    result = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return [float(s["duration"]) for s in json.loads(result.stdout)["streams"]]


@pytest.mark.parametrize("audio_codec", ["libopus", "libvorbis", "flac", "truehd"])
@pytest.mark.parametrize("allow_transcode, expected", [(True, ["aac"]), (False, [])])
def test_mov_passthrough_rejects_uncopyable_audio_before_header(
    tmp_path: Path, audio_codec: str, allow_transcode: bool, expected: list[str]
) -> None:
    source = tmp_path / f"source_{audio_codec}.mkv"
    generated = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
         "-c:a", audio_codec,
         *(["-strict", "-2"] if audio_codec == "truehd" else []), str(source)],
        capture_output=True, text=True, timeout=60,
    )
    if generated.returncode != 0 and "Unknown encoder" in generated.stderr:
        pytest.skip(f"{audio_codec} unavailable in this FFmpeg build")
    assert generated.returncode == 0, generated.stderr

    output = tmp_path / "output.mov"
    encoder = VideoEncoder(
        str(output), codec="libx264", width=64, height=64, fps=10.0,
        pixel_format="yuv420p", preset="ultrafast",
    )
    encoder.add_passthrough(
        str(source), audio=True, subtitles=False,
        allow_transcode=allow_transcode,
    )
    frame = torch.zeros((64, 64, 3), dtype=torch.uint8)
    for _ in range(10):
        encoder.encode_frame(frame)
    encoder.close()

    assert output.stat().st_size > 0
    assert _audio_codecs(output) == expected
    if expected:
        assert _audio_durations(output)[0] >= 0.99


def test_mov_transcode_preserves_offsets_of_multiple_audio_streams(tmp_path: Path) -> None:
    source = tmp_path / "staggered.mkv"
    generated = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
         "-itsoffset", "0.5", "-f", "lavfi", "-i",
         "sine=frequency=880:sample_rate=48000:duration=1",
         "-map", "0:a", "-map", "1:a", "-c:a", "libopus", str(source)],
        capture_output=True, text=True, timeout=60,
    )
    if generated.returncode != 0 and "Unknown encoder" in generated.stderr:
        pytest.skip("libopus unavailable in this FFmpeg build")
    assert generated.returncode == 0, generated.stderr
    source_starts = _audio_start_times(source)
    assert len(source_starts) == 2
    assert source_starts[1] - source_starts[0] == pytest.approx(0.5, abs=0.03)

    output = tmp_path / "staggered.mov"
    encoder = VideoEncoder(
        str(output), codec="libx264", width=64, height=64, fps=10.0,
        pixel_format="yuv420p", preset="ultrafast",
    )
    encoder.add_passthrough(str(source), audio=True, subtitles=False)
    frame = torch.zeros((64, 64, 3), dtype=torch.uint8)
    for _ in range(15):
        encoder.encode_frame(frame)
    encoder.close()

    assert _audio_codecs(output) == ["aac", "aac"]
    output_starts = _audio_start_times(output)
    assert output_starts[1] - output_starts[0] == pytest.approx(0.5, abs=0.04)


@pytest.mark.parametrize(
    "start, end",
    [(math.nan, None), (math.inf, None), (0.0, math.nan),
     (0.75, 0.5), (0.0, -2.0)],
)
def test_passthrough_rejects_invalid_trim_bounds(
    tmp_path: Path, start: float, end: float | None
) -> None:
    source = tmp_path / "source.mkv"
    generated = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "sine=duration=1", "-c:a", "aac", str(source)],
        capture_output=True, text=True, timeout=60,
    )
    assert generated.returncode == 0, generated.stderr
    encoder = VideoEncoder(
        str(tmp_path / "output.mov"), codec="libx264", width=64, height=64,
        fps=10.0, pixel_format="yuv420p", preset="ultrafast",
    )
    try:
        with pytest.raises(ValueError, match="start|end"):
            encoder.add_passthrough(
                str(source), audio=True, subtitles=False, start=start, end=end,
            )
    finally:
        encoder.close()


@pytest.mark.parametrize("container", ["mp4", "mov"])
def test_transcode_names_a_count_only_channel_layout(tmp_path: Path, container: str) -> None:
    # WMA in ASF carries "2 channels" with no named layout; aac refuses that,
    # and the track used to be dropped with only a log line (TAS issue 459).
    source = tmp_path / "source.wmv"
    generated = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
         "-ac", "2", "-c:a", "wmav2", "-b:a", "64k", str(source)],
        capture_output=True, text=True, timeout=60,
    )
    if generated.returncode != 0 and "Unknown encoder" in generated.stderr:
        pytest.skip("wmav2 unavailable in this FFmpeg build")
    assert generated.returncode == 0, generated.stderr

    output = tmp_path / f"output.{container}"
    encoder = VideoEncoder(
        str(output), codec="libx264", width=64, height=64, fps=10.0,
        pixel_format="yuv420p", preset="ultrafast",
    )
    encoder.add_passthrough(str(source), audio=True, subtitles=False, allow_transcode=True)
    frame = torch.zeros((64, 64, 3), dtype=torch.uint8)
    for _ in range(10):
        encoder.encode_frame(frame)
    encoder.close()

    probed = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=codec_name,channels,channel_layout", "-of", "json", str(output)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    streams = json.loads(probed.stdout)["streams"]
    assert [(s["codec_name"], s["channels"], s["channel_layout"]) for s in streams] == [
        ("aac", 2, "stereo")
    ]
    assert _audio_durations(output)[0] >= 0.99


def test_add_passthrough_reports_each_stream(tmp_path: Path) -> None:
    # A caller needs to know when a track did not make it into the output:
    # the encode itself succeeds either way.
    source = tmp_path / "source.mkv"
    subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
         "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=1",
         "-map", "0:a", "-map", "1:a", "-c:a:0", "aac", "-c:a:1", "libvorbis",
         str(source)],
        capture_output=True, text=True, check=True, timeout=60,
    )

    def modes(allow_transcode: bool) -> list[tuple[int, str, str, str]]:
        encoder = VideoEncoder(
            str(tmp_path / f"out_{allow_transcode}.mov"), codec="libx264", width=64,
            height=64, fps=10.0, pixel_format="yuv420p", preset="ultrafast",
        )
        report = encoder.add_passthrough(
            str(source), audio=True, subtitles=True, allow_transcode=allow_transcode,
        )
        encoder.encode_frame(torch.zeros((64, 64, 3), dtype=torch.uint8))
        encoder.close()
        return [(s["index"], s["type"], s["codec"], s["mode"]) for s in report]

    assert modes(True) == [(0, "audio", "aac", "copy"), (1, "audio", "vorbis", "transcode")]
    assert modes(False) == [(0, "audio", "aac", "copy"), (1, "audio", "vorbis", "skipped")]


def test_copy_names_a_count_only_channel_layout(tmp_path: Path) -> None:
    # Stereo PCM in WAV has no named layout either. It is stream-copied into
    # mp4, and the muxer used to write a sample entry no demuxer could read.
    source = tmp_path / "source.wav"
    subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
         "-ac", "2", "-c:a", "pcm_s16le", str(source)],
        capture_output=True, text=True, check=True, timeout=60,
    )
    output = tmp_path / "output.mp4"
    encoder = VideoEncoder(
        str(output), codec="libx264", width=64, height=64, fps=10.0,
        pixel_format="yuv420p", preset="ultrafast",
    )
    report = encoder.add_passthrough(str(source), audio=True, subtitles=False)
    frame = torch.zeros((64, 64, 3), dtype=torch.uint8)
    for _ in range(10):
        encoder.encode_frame(frame)
    encoder.close()

    assert [s["mode"] for s in report] == ["copy"]
    assert _audio_codecs(output) == ["pcm_s16le"]
    assert _audio_durations(output)[0] >= 0.99
