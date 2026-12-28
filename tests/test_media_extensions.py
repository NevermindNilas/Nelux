"""Media APIs compared with independent FFmpeg reference output."""

import io
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

import nelux

_BUNDLED_FFMPEG = Path(__file__).resolve().parents[1] / "external/ffmpeg/bin/ffmpeg.exe"
FFMPEG = str(_BUNDLED_FFMPEG) if _BUNDLED_FFMPEG.exists() else shutil.which("ffmpeg")
CUDA_AVAILABLE = nelux.__cuda_support__ and torch.cuda.is_available()


def ffmpeg(*args, input=None):
    if FFMPEG is None:
        pytest.skip("ffmpeg CLI required for the reference fixture")
    return subprocess.run([FFMPEG, "-v", "error", "-y", *map(str, args)],
                          input=input, check=True, capture_output=True, timeout=60).stdout


@pytest.mark.parametrize("angle", [90, 180, 270])
@pytest.mark.parametrize("accelerator", ["cpu", "nvdec"])
def test_video_display_rotation_matches_ffmpeg(tmp_path, angle, accelerator):
    if accelerator == "nvdec" and not CUDA_AVAILABLE:
        pytest.skip("requires CUDA")
    raw = tmp_path / "raw.mp4"
    rotated = tmp_path / "rotated.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=96x64:r=2", "-frames:v", "3",
           "-vf", "format=gray", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
           "-color_primaries", "bt709", "-color_trc", "bt709", raw)
    ffmpeg("-display_rotation", angle, "-i", raw, "-c", "copy", rotated)
    width, height = (64, 96) if angle in (90, 270) else (96, 64)
    expected = torch.from_numpy(np.frombuffer(ffmpeg("-i", rotated, "-f", "rawvideo",
               "-pix_fmt", "rgb24", "pipe:1"), dtype=np.uint8).copy()).reshape(3, height, width, 3)
    with nelux.VideoReader(rotated, num_threads=1, convert_workers=0,
                           decode_accelerator=accelerator, copy_frames=True) as reader:
        assert (reader.width, reader.height) == (width, height)
        assert reader.metadata.width == width
        actual = torch.stack(list(reader)).cpu()
        assert torch.equal(actual, expected) if accelerator == "cpu" else (actual.to(torch.int32) - expected).abs().max() <= 2
        sampled = reader.get_frames_at([2, 0]).data.cpu()
        assert torch.equal(sampled, actual[[2, 0]])
        assert torch.equal(reader.frame_at(1).cpu(), actual[1])
        assert reader.get_properties()["width"] == width
    with nelux.VideoReader(rotated, apply_rotation=False) as reader:
        assert reader.read_frame().shape == (64, 96, 3)


def test_display_reflection_matches_ffmpeg(tmp_path):
    raw, reflected = tmp_path / "raw.mp4", tmp_path / "reflected.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=96x64:r=1", "-frames:v", "1",
           "-c:v", "libx264", raw)
    ffmpeg("-display_rotation", "90", "-display_hflip", "-i", raw, "-c", "copy", reflected)
    expected = np.frombuffer(ffmpeg("-i", reflected, "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "pipe:1"), dtype=np.uint8).copy().reshape(96, 64, 3)
    with nelux.VideoReader(reflected, num_threads=1, convert_workers=0) as reader:
        assert reader.metadata.display_hflip
        assert torch.equal(reader.read_frame(), torch.from_numpy(expected))


def test_rejected_rotation_closes_spooled_source(tmp_path, monkeypatch):
    import nelux.sources
    raw, rotated = tmp_path / "raw.mp4", tmp_path / "rotated.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=96x64:r=1", "-frames:v", "1",
           "-c:v", "libx264", raw)
    ffmpeg("-display_rotation", "45", "-i", raw, "-c", "copy", rotated)
    directories = []
    original = nelux.sources.tempfile.TemporaryDirectory

    def temporary_directory(*args, **kwargs):
        owner = original(*args, **kwargs)
        directories.append(Path(owner.name))
        return owner

    monkeypatch.setattr(nelux.sources.tempfile, "TemporaryDirectory", temporary_directory)
    with pytest.raises(ValueError, match="right-angle"):
        nelux.VideoReader(rotated.read_bytes())
    assert directories and all(not directory.exists() for directory in directories)
    with nelux.VideoReader(rotated.read_bytes(), apply_rotation=False) as reader:
        assert reader.read_frame().shape == (64, 96, 3)
        reader.set_range(-1, 1)
        assert len(list(reader)) == 1


@pytest.mark.parametrize("format,magic", [("png", b"\x89PNG"), ("jpeg", b"\xff\xd8")])
def test_image_format_is_independent_of_destination_extension(tmp_path, format, magic):
    image = torch.full((32, 48, 3), 65, dtype=torch.uint8)
    for filename in ("image.bin", "extensionless"):
        destination = tmp_path / filename
        nelux.encode_image(image, destination, format=format)
        assert destination.read_bytes().startswith(magic)
        assert nelux.decode_image(destination).shape == image.shape


def _jpeg_test_image(height, width, channels=3):
    # Smooth gradients plus a texture: real images, not noise, so quality and
    # subsampling change the output measurably.
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    planes = [(x * 255 // max(width - 1, 1)), (y * 255 // max(height - 1, 1)),
              ((x // 7 + y // 5) % 2) * 96 + 64]
    image = torch.stack(planes[:channels], dim=-1).to(torch.uint8)
    return image[..., 0].contiguous() if channels == 1 else image.contiguous()


def _jpeg_markers(data):
    """Marker bytes up to SOS, then the restart markers inside the scan."""
    markers, pos = [], 2
    while data[pos] == 0xFF and data[pos + 1] != 0xDA:
        markers.append(data[pos + 1])
        pos += 2 + int.from_bytes(data[pos + 2:pos + 4], "big")
    restarts = sum(data.count(bytes([0xFF, 0xD0 + n])) for n in range(8))
    return markers, restarts


# 48x64 is one strip; 1100x1301 is several, with a ragged last strip and an
# odd width that pads the last MCU column.
@pytest.mark.parametrize("height,width", [(48, 64), (1100, 1301)])
@pytest.mark.parametrize("subsampling", ["444", "422", "420"])
def test_cpu_jpeg_decodes_like_libjpeg(height, width, subsampling):
    Image = pytest.importorskip("PIL.Image")
    image = _jpeg_test_image(height, width)
    encoded = nelux.encode_image(image, format="jpeg", quality=85, subsampling=subsampling)
    reference = io.BytesIO()
    Image.fromarray(image.numpy()).save(reference, "JPEG", quality=85,
                                        subsampling={"444": 0, "422": 1, "420": 2}[subsampling])
    decode = lambda data: np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    data = encoded.numpy().tobytes()
    np.testing.assert_array_equal(decode(data), decode(reference.getvalue()))
    markers, restarts = _jpeg_markers(data)
    if height * width > 1 << 16:
        assert 0xDD in markers and restarts > 0
    else:
        assert 0xDD not in markers and restarts == 0


def test_cpu_jpeg_bytes_do_not_depend_on_thread_count():
    image = _jpeg_test_image(1440, 2560)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        single = nelux.encode_image(image, format="jpeg").numpy().tobytes()
    finally:
        torch.set_num_threads(threads)
    assert nelux.encode_image(image, format="jpeg").numpy().tobytes() == single


def test_cpu_jpeg_quality_grayscale_and_chw():
    image = _jpeg_test_image(480, 640)
    sizes = [nelux.encode_image(image, format="jpeg", quality=q).numel() for q in (30, 75, 95)]
    assert sizes == sorted(sizes) and len(set(sizes)) == 3
    chw = nelux.encode_image(image.permute(2, 0, 1), format="jpeg", dimension_order="CHW")
    assert torch.equal(chw, nelux.encode_image(image, format="jpeg"))
    gray = nelux.encode_image(_jpeg_test_image(480, 640, channels=1), format="jpeg")
    data = gray.numpy().tobytes()
    sof = data.index(b"\xff\xc0")
    assert data[sof + 9] == 1  # one component
    with pytest.raises(ValueError):
        nelux.encode_image(image, format="jpeg", subsampling="411")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_restart_marker_jpeg_decodes_in_nelux(device):
    if device == "cuda" and not CUDA_AVAILABLE:
        pytest.skip("requires CUDA-enabled Nelux and PyTorch")
    # FFmpeg and nvJPEG use other IDCTs than libjpeg, so match libjpeg's decode
    # closely rather than exactly; a mishandled restart would shift whole strips.
    Image = pytest.importorskip("PIL.Image")
    encoded = nelux.encode_image(_jpeg_test_image(1100, 1301), format="jpeg", quality=95)
    reference = torch.from_numpy(np.asarray(Image.open(io.BytesIO(encoded.numpy().tobytes())).convert("RGB")).copy())
    difference = (nelux.decode_image(encoded, device=device).cpu().int() - reference.int()).abs()
    assert difference.float().mean() < 0.25 and difference.max() <= 4


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA-enabled Nelux and PyTorch")
def test_nvjpeg_process_shutdown_is_clean():
    code = """
import torch
import nelux
from concurrent.futures import ThreadPoolExecutor
def roundtrip(_):
    image = torch.full((32, 48, 3), 65, dtype=torch.uint8, device='cuda')
    encoded = nelux.encode_image(image, format='jpeg')
    assert nelux.decode_image(encoded, device='cuda').shape == image.shape
roundtrip(0)
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(roundtrip, range(4)))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr.decode(errors="replace")


def test_audio_samples_and_resampling_match_ffmpeg(tmp_path):
    path = tmp_path / "stereo.wav"
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.2",
           "-ac", "2", "-c:a", "pcm_s16le", path)
    expected = torch.from_numpy(np.frombuffer(ffmpeg("-i", path, "-ar", "24000",
        "-ac", "1", "-f", "f32le", "pipe:1"), dtype=np.float32).copy()).reshape(1, -1)
    with nelux.AudioReader(path.read_bytes(), sample_rate=24000, num_channels=1) as reader:
        result = reader.get_all_samples()
        assert result.sample_rate == 24000
        assert result.data.shape == (1, 4800)
        assert torch.equal(result.data, expected)
        assert reader.metadata.num_samples == 4800
        interval = reader.get_samples_played_in_range(0.05, 0.1)
        assert torch.equal(interval.data, expected[:, 1200:2400])
        assert interval.pts_seconds == pytest.approx(0.05)
        assert interval.duration_seconds == pytest.approx(0.05)
        result.data.zero_()
        assert torch.equal(reader.get_all_samples().data, expected)
    with pytest.raises(RuntimeError, match="closed"):
        reader.get_all_samples()


@pytest.mark.parametrize("codec,extension", [("aac", "m4a"), ("libmp3lame", "mp3"),
                                            ("libopus", "ogg"), ("flac", "flac")])
def test_compressed_audio_matches_ffmpeg(tmp_path, codec, extension):
    path = tmp_path / f"audio.{extension}"
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=760:sample_rate=48000:duration=0.2",
           "-c:a", codec, path)
    reference = torch.from_numpy(np.frombuffer(ffmpeg("-i", path, "-ar", "24000", "-f",
              "f32le", "pipe:1"), dtype=np.float32).copy()).reshape(1, -1)
    with nelux.AudioReader(path, sample_rate=24000) as reader:
        assert torch.equal(reader.get_all_samples().data, reference)
        for start, stop in ((-0.1, 0.1), (0.2, 0.1), (0, float("nan")), (0, 10)):
            with pytest.raises(ValueError):
                reader.get_samples_played_in_range(start, stop)


def test_audio_stream_selection(tmp_path):
    path = tmp_path / "streams.mkv"
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=0.1",
           "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=24000:duration=0.1",
           "-map", "0:a", "-map", "1:a", "-c:a", "pcm_s16le", path)
    with nelux.AudioReader(path, stream_index=1) as reader:
        assert reader.metadata.sample_rate == 24000
        assert reader.metadata.stream_index == 1
        assert reader.metadata.num_samples == 2400
    with pytest.raises(ValueError):
        nelux.AudioReader(path, stream_index=2)


def test_memory_and_filelike_video_destinations_roundtrip():
    frames = torch.empty((3, 32, 48, 3), dtype=torch.uint8)
    for index in range(3):
        frames[index].fill_(index * 60)
    options = dict(format="mkv", codec="ffv1", pixel_format="bgr0", fps=10)
    encoded = nelux.encode_video(frames, **options)
    assert encoded.dtype == torch.uint8 and encoded.ndim == 1
    with nelux.VideoReader(encoded, num_threads=1, convert_workers=0) as reader:
        assert torch.equal(reader.get_batch([0, 1, 2]), frames)
    destination = io.BytesIO()
    with nelux.VideoEncoder(destination, width=48, height=32, **options) as encoder:
        for frame in frames:
            encoder.encode_frame(frame)
    length = destination.tell()
    encoder.close()
    assert destination.tell() == length
    with nelux.VideoReader(destination.getvalue()) as reader:
        assert torch.equal(reader.get_batch([0, 1, 2]), frames)


def test_mp4_memory_and_short_writes_are_finalized():
    class ShortWriter(io.BytesIO):
        def write(self, data):
            return super().write(data[:11])
    destination = ShortWriter()
    frames = torch.full((3, 32, 48, 3), 90, dtype=torch.uint8)
    nelux.encode_video(frames.permute(0, 3, 1, 2), destination, dimension_order="CHW", fps=10)
    with nelux.VideoReader(destination.getvalue()) as reader:
        assert reader.frame_count == 3
        assert reader.width == 48 and reader.height == 32


def test_filelike_concurrent_close_writes_once():
    class SlowWriter(io.BytesIO):
        def write(self, data):
            time.sleep(0.005)
            return super().write(data[:512])

    destination = SlowWriter()
    encoder = nelux.VideoEncoder(destination, format="mkv", codec="ffv1",
                                 pixel_format="bgr0", width=48, height=32)
    encoder.encode_frame(torch.full((32, 48, 3), 70, dtype=torch.uint8))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: encoder.close(), range(4)))
    reference = nelux.encode_video(torch.full((1, 32, 48, 3), 70, dtype=torch.uint8),
                                   format="mkv", codec="ffv1", pixel_format="bgr0")
    assert len(destination.getvalue()) == reference.numel()
    with nelux.VideoReader(destination.getvalue()) as reader:
        assert reader.frame_count == 1


def test_filelike_failed_write_can_resume_without_duplicate_prefix():
    # A stream that cannot seek gets the finished container at close; a
    # seekable one is written while encoding (tests/test_filelike_streaming.py).
    class InterruptedWriter(io.BytesIO):
        interrupted = False

        def seekable(self):
            return False

        def write(self, data):
            if self.tell() and not self.interrupted:
                self.interrupted = True
                raise OSError("interrupted write")
            return super().write(data[:23])

    destination = InterruptedWriter()
    encoder = nelux.VideoEncoder(destination, format="mkv", codec="ffv1",
                                 pixel_format="bgr0", width=48, height=32)
    encoder.encode_frame(torch.full((32, 48, 3), 70, dtype=torch.uint8))
    with pytest.raises(OSError, match="interrupted write"):
        encoder.close()
    encoder.close()
    assert destination.getvalue() == encoder.get_encoded_data().numpy().tobytes()


@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint16])
def test_png_memory_roundtrip_preserves_native_depth_and_alpha(channels, dtype):
    image = (torch.arange(32 * 48 * channels, dtype=torch.int32) * 7).reshape(32, 48, channels).to(dtype)
    encoded = nelux.encode_image(image)
    decoded = nelux.decode_image(encoded, color_format={1: "gray", 3: "rgb", 4: "rgba"}[channels])
    assert decoded.dtype == dtype
    assert torch.equal(decoded, image)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA-enabled Nelux and PyTorch")
def test_nvjpeg_batch_decode_encode_and_error_recovery():
    encoded, expected = [], []
    for width, height in ((89, 83), (32, 40)):
        pixels = np.empty((height, width, 3), dtype=np.uint8)
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        pixels[:, :, 0] = (x * 13 + y * 3) % 256
        pixels[:, :, 1] = (x * 2 + y * 7) % 256
        pixels[:, :, 2] = (x * 5 + y * 11) % 256
        jpeg = ffmpeg("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-i", "pipe:0", "-frames:v", "1", "-c:v", "mjpeg", "-pix_fmt", "yuvj444p",
            "-q:v", "2", "-f", "image2pipe", "pipe:1", input=pixels.tobytes())
        encoded.append(jpeg)
        reference = np.frombuffer(ffmpeg("-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "pipe:1", input=jpeg), dtype=np.uint8).copy().reshape(height, width, 3)
        expected.append(torch.from_numpy(reference))
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        with torch.cuda.stream(stream):
            decoded = nelux.decode_images(encoded, device="cuda", dimension_order="CHW")
            for image, reference in zip(decoded, expected):
                assert image.is_cuda and image.shape == reference.permute(2, 0, 1).shape
                assert (image.cpu().permute(1, 2, 0).to(torch.int32) - reference).abs().max() <= 3
            jpeg = nelux.encode_image(decoded[0], format="jpeg", quality=100, dimension_order="CHW")
            assert jpeg.device.type == "cpu" and jpeg.dtype == torch.uint8
            restored = nelux.decode_image(jpeg, device="cuda")
            assert (restored.to(torch.int32) - decoded[0].permute(1, 2, 0)).abs().float().mean() < 1
    with pytest.raises(RuntimeError):
        nelux.decode_image(b"broken JPEG", device="cuda")
    with pytest.raises(RuntimeError):
        nelux.decode_image(encoded[0][:len(encoded[0]) // 2], device="cuda")
    assert nelux.decode_image(encoded[0], device="cuda").shape == expected[0].shape


def _textured_jpeg(height, width, quality=95, subsampling="444", channels=3, seed=0):
    # Noise over the gradients: at these sizes the bitstream passes 128 KiB, so
    # large images take nvJPEG's GPU Huffman decoder rather than the batched one.
    generator = torch.Generator().manual_seed(seed)
    image = _jpeg_test_image(height, width, channels).to(torch.int16)
    image += torch.randint(-40, 41, image.shape, generator=generator, dtype=torch.int16)
    image = image.clamp(0, 255).to(torch.uint8)
    return nelux.encode_image(image, format="jpeg", quality=quality, subsampling=subsampling).numpy().tobytes()


def _with_exif_thumbnail(jpeg, thumbnail):
    payload = b"Exif\x00\x00" + thumbnail
    return jpeg[:2] + b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload + jpeg[2:]


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA-enabled Nelux and PyTorch")
def test_nvjpeg_backends_and_regions_match_libjpeg_and_whole_decodes():
    Image = pytest.importorskip("PIL.Image")
    small = _textured_jpeg(83, 89)
    large = _textured_jpeg(1100, 1301)
    progressive = io.BytesIO()
    Image.open(io.BytesIO(large)).save(progressive, "JPEG", quality=95, subsampling=0, progressive=True)
    encoded = [small, large, _textured_jpeg(1440, 2560, subsampling="420", seed=1),
               progressive.getvalue(), _textured_jpeg(1100, 1301, channels=1, seed=2)]
    assert len(small) < 128 << 10 and all(len(data) > 128 << 10 for data in encoded[1:])
    whole = nelux.decode_images(encoded, device="cuda")
    for index, (data, image) in enumerate(zip(encoded, whole)):
        # libjpeg upsamples 4:2:0 chroma differently, which on noise is far
        # beyond IDCT rounding, so only the others are held to its output.
        if index != 2:
            reference = torch.from_numpy(np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).copy())
            difference = (image.cpu().int() - reference.int()).abs()
            assert difference.float().mean() < 0.25 and difference.max() <= 4
        assert torch.equal(nelux.decode_image(data, device="cuda"), image)
        height, width = image.shape[:2]
        for left, top, w, h in ((0, 0, width, height), (0, 0, 1, 1), (width - 1, height - 1, 1, 1),
                                (width // 3 + 1, height // 3 + 1, width // 3, height // 4),
                                (1, height - 2, width - 1, 2), (width - 3, 0, 3, height)):
            region = nelux.decode_image(data, device="cuda", region=(left, top, w, h))
            assert torch.equal(region, image[top:top + h, left:left + w])
    regions = [(5, 7, 64, 32), None, (1000, 600, 300, 200), None, (3, 3, 10, 10)]
    picked = nelux.decode_images(encoded, device="cuda", region=regions, dimension_order="CHW")
    for image, region, chw in zip(whole, regions, picked):
        left, top, w, h = region or (0, 0, image.shape[1], image.shape[0])
        assert torch.equal(chw, image[top:top + h, left:left + w].permute(2, 0, 1))
    # Each thread decodes with its own nvJPEG state.
    region = (17, 33, 301, 257)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: nelux.decode_image(encoded[2], device="cuda", region=region), range(8)))
    assert all(torch.equal(result, whole[2][33:290, 17:318]) for result in results)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA-enabled Nelux and PyTorch")
@pytest.mark.parametrize("height,width", [(83, 89), (1100, 1301)])
def test_nvjpeg_rejects_truncation_past_a_thumbnail_eoi(height, width):
    # A cut-off camera file still holds its EXIF thumbnail's EOI. nvJPEG would
    # fill the missing scan with gray, so the decode must fail instead.
    thumbnail = nelux.encode_image(_jpeg_test_image(16, 16), format="jpeg").numpy().tobytes()
    data = _with_exif_thumbnail(_textured_jpeg(height, width), thumbnail)
    assert nelux.decode_image(data, device="cuda").shape == (height, width, 3)
    with pytest.raises(RuntimeError, match="complete JPEG"):
        nelux.decode_image(data[:len(data) * 2 // 3], device="cuda")
    with pytest.raises(RuntimeError, match="complete JPEG"):
        nelux.decode_image(data[:len(data) * 2 // 3], device="cuda", region=(0, 0, 8, 8))
    assert nelux.decode_image(data, device="cuda", region=(1, 2, 3, 4)).shape == (4, 3, 3)


@pytest.fixture
def torch_threads():
    before = torch.get_num_threads()
    yield torch.set_num_threads
    torch.set_num_threads(before)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA-enabled Nelux and PyTorch")
def test_nvjpeg_batch_is_the_same_at_any_thread_count_and_from_paths(tmp_path, torch_threads):
    # Small images (batched decoder), large ones (GPU Huffman) and regions, mixed.
    encoded = [_textured_jpeg(40 + 9 * i, 200 - 7 * i, subsampling=("444", "422", "420")[i % 3], seed=i)
               for i in range(20)]
    encoded[3:3] = [_textured_jpeg(1100, 1301, seed=50), _textured_jpeg(1440, 2560, subsampling="420", seed=51)]
    encoded.append(_textured_jpeg(900, 1300, seed=52))
    regions = [None] * len(encoded)
    regions[0], regions[4], regions[10] = (5, 7, 30, 20), (1000, 600, 300, 200), (1, 2, 3, 4)
    paths = []
    for i, data in enumerate(encoded):
        paths.append(tmp_path / f"im\u00e4ge {i}.jpg")
        paths[-1].write_bytes(data)
    mixed = [str(p) if i % 3 == 0 else p if i % 3 == 1 else encoded[i] for i, p in enumerate(paths)]
    torch_threads(1)
    single = nelux.decode_images(encoded, device="cuda", region=regions)
    for i in (0, 3, 4, 10, 22):
        assert torch.equal(nelux.decode_image(encoded[i], device="cuda", region=regions[i]), single[i])
    for threads in (2, 3, 16):
        torch_threads(threads)
        for sources in (encoded, paths, mixed):
            images = nelux.decode_images(sources, device="cuda", region=regions)
            assert all(torch.equal(a, b) for a, b in zip(images, single, strict=True))
    # Batches of changing size from several threads, each on its own CUDA stream.
    def decode(seed):
        with torch.cuda.stream(torch.cuda.Stream()):
            count = 1 + seed * 5 % len(encoded)
            images = nelux.decode_images(paths[:count], device="cuda", region=regions[:count])
            return all(torch.equal(a, b) for a, b in zip(images, single))
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(decode, range(12)))


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA-enabled Nelux and PyTorch")
def test_nvjpeg_batch_errors_name_the_first_bad_source(tmp_path, torch_threads):
    torch_threads(4)
    good = tmp_path / "good.jpg"
    good.write_bytes(_textured_jpeg(120, 90))
    cut = tmp_path / "cut.jpg"
    cut.write_bytes(good.read_bytes()[:900])
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    missing = tmp_path / "missing.jpg"
    want = nelux.decode_image(good, device="cuda")
    for _ in range(5):
        with pytest.raises(FileNotFoundError) as error:
            nelux.decode_images([good] * 6 + [missing, cut, good], device="cuda")
        assert error.value.filename == str(missing)
        with pytest.raises(RuntimeError, match="complete JPEG"):
            nelux.decode_images([good, cut] + [good] * 6, device="cuda", region=[None, None, (0, 0, 91, 1)] + [None] * 5)
        with pytest.raises(ValueError, match="outside the 90x120"):
            nelux.decode_images([good, good, cut], device="cuda", region=[None, (0, 0, 91, 1), None])
    with pytest.raises(OSError):
        nelux.decode_image(tmp_path, device="cuda")
    with pytest.raises(RuntimeError, match="complete JPEG"):
        nelux.decode_image(empty, device="cuda")
    with pytest.raises(ValueError, match="null"):
        nelux.decode_images([good.read_bytes(), "a\0b"], device="cuda")
    # Headers that pass, Huffman tables that do not: nvJPEG fails mid-batch.
    for size in ((120, 90), (1100, 1301)):
        broken = bytearray(_textured_jpeg(*size))
        table = broken.index(b"\xff\xc4")
        broken[table + 5:table + 21] = b"\xff" * 16
        for _ in range(3):
            with pytest.raises(RuntimeError, match="nvJPEG"):
                nelux.decode_images([good] * 5 + [bytes(broken)] + [good] * 5, device="cuda")
            assert all(torch.equal(image, want) for image in nelux.decode_images([good] * 11, device="cuda"))
    assert all(torch.equal(image, want) for image in nelux.decode_images([good] * 9, device="cuda"))


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA-enabled Nelux and PyTorch")
def test_nvjpeg_lanes_follow_the_thread_count_and_image_size(torch_threads):
    from nelux.images import _image_cache
    small, uhd = _textured_jpeg(64, 64), _textured_jpeg(2160, 3840, subsampling="420")
    device = torch.cuda.current_device()

    def lanes(threads, sources):
        torch_threads(threads)
        nelux.decode_images(sources, device="cuda")
        return _image_cache().lanes(device)

    _image_cache().clear()
    assert lanes(4, [small]) == 1
    assert lanes(8, [uhd] * 6) == 4
    assert lanes(4, [small] * 9) == 4
    assert lanes(16, [small] * 9) == 8
    assert lanes(1, [small] * 9) == 1


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA-enabled Nelux and PyTorch")
def test_cuda_decodes_rgb_jpegs_from_files_and_pipes(tmp_path):
    # An Adobe marker with transform 0: RGB samples, which the CPU decodes.
    jpeg = _textured_jpeg(64, 80)
    rgb = jpeg[:2] + b"\xff\xee\x00\x0eAdobe\x00\x64\x00\x00\x00\x00\x00" + jpeg[2:]
    want = nelux.decode_image(rgb, device="cuda")
    assert not torch.equal(want, nelux.decode_image(jpeg, device="cuda"))
    path = tmp_path / "rgb.jpg"
    path.write_bytes(rgb)
    images = nelux.decode_images([jpeg, path, str(path)], device="cuda")
    assert torch.equal(images[1], want) and torch.equal(images[2], want)
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "fifo.jpg"
        os.mkfifo(fifo)
        # In a child process, so that a second read of the pipe fails the test, not hangs it.
        code = ("import sys, threading, pathlib, torch, nelux; p = pathlib.Path(sys.argv[1]);"
                "threading.Thread(target=p.write_bytes, args=(pathlib.Path(sys.argv[2]).read_bytes(),), daemon=True).start();"
                "a = nelux.decode_image(p, device='cuda'); b = nelux.decode_image(sys.argv[2], device='cuda');"
                "assert torch.equal(a, b)")
        subprocess.run([sys.executable, "-c", code, str(fifo), str(path)], check=True, timeout=60,
                       cwd=Path(__file__).resolve().parents[1])


def test_decode_region_copies_out_and_rejects_bad_regions():
    image = _jpeg_test_image(48, 64)
    for encoded in (nelux.encode_image(image, format="jpeg", quality=90), nelux.encode_image(image)):
        whole = nelux.decode_image(encoded)
        part = nelux.decode_image(encoded, region=(3, 5, 20, 10))
        assert torch.equal(part, whole[5:15, 3:23])
        assert part.untyped_storage().nbytes() == part.numel()  # Not a view of the whole image.
        chw = nelux.decode_image(encoded, region=(3, 5, 20, 10), dimension_order="CHW")
        assert torch.equal(chw, part.permute(2, 0, 1))
        assert torch.equal(nelux.decode_image(encoded, region=(0, 0, 64, 48)), whole)
    jpeg = nelux.encode_image(image, format="jpeg")
    for device in ["cpu"] + (["cuda"] if CUDA_AVAILABLE else []):
        for region in ((0, 0, 65, 48), (0, 1, 64, 48), (-1, 0, 1, 1), (0, 0, 0, 1),
                       (0, 0, 1.5, 1), (0, 0, 1), "abcd"):
            with pytest.raises(ValueError):
                nelux.decode_image(jpeg, device=device, region=region)
        with pytest.raises(ValueError, match="2 sources"):
            nelux.decode_images([jpeg, jpeg], device=device, region=[(0, 0, 1, 1)])
        both = nelux.decode_images([jpeg, jpeg], device=device, region=[None, (1, 1, 2, 2)])
        assert both[0].shape == (48, 64, 3) and both[1].shape == (2, 2, 3)
