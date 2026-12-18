"""Paths outside the ANSI code page (TheAnimeScripter#457).

On Windows a std::filesystem::path built from a narrow string is read in the
ANSI code page, so a UTF-8 path with a character outside it (full-width or
Japanese characters in a Western locale) made VideoEncoder raise "No mapping
for the Unicode character exists in the target multi-byte code page" before
it opened anything. Every path here has such characters in both the
directory and the file name.
"""

import torch

from nelux import VideoEncoder, VideoReader

W, H = 64, 48
FRAMES = 3
# Full-width Latin letters, an ideographic space and katakana.
NAME = "Ｃｌｉｐｓ　テスト"


def _encode(path):
    frame = torch.randint(0, 256, (H, W, 3), dtype=torch.uint8)
    with VideoEncoder(str(path), codec="libx264", width=W, height=H, fps=30.0) as enc:
        for _ in range(FRAMES):
            enc.encode_frame(frame)


def test_encoder_writes_into_a_unicode_directory(tmp_path):
    directory = tmp_path / NAME
    directory.mkdir()
    output = directory / "映像.mp4"
    _encode(output)
    assert output.stat().st_size > 0
    assert len(list(VideoReader(str(output)))) == FRAMES


def test_encoder_creates_a_missing_unicode_directory(tmp_path):
    output = tmp_path / NAME / "出力" / "video.mp4"
    _encode(output)
    assert output.stat().st_size > 0


def test_encoder_resolves_a_relative_unicode_path(tmp_path, monkeypatch):
    directory = tmp_path / NAME
    directory.mkdir()
    monkeypatch.chdir(directory)
    _encode("相対.mp4")
    assert (directory / "相対.mp4").stat().st_size > 0


def test_frame_index_of_a_unicode_source_is_reusable(tmp_path):
    directory = tmp_path / NAME
    directory.mkdir()
    source = directory / "映像.mp4"
    _encode(source)
    index = VideoReader(str(source)).frame_index
    assert index.num_frames == FRAMES
    # Handing the index over compares the path it was made for.
    assert VideoReader(str(source), frame_index=index).frame_index.num_frames == FRAMES
