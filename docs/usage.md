# NeLux Usage Guide

This comprehensive guide covers all NeLux APIs for high-performance video processing.

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [VideoReader](#videoreader)
  - [Constructor Parameters](#constructor-parameters)
    - [Decoder-Side Resize](#decoder-side-resize)
    - [Alpha and Grayscale Output](#alpha-and-grayscale-output)
  - [Video Properties](#video-properties)
  - [Reading Frames](#reading-frames)
  - [Motion Vectors](#motion-vectors)
  - [Random Access](#random-access)
  - [Batch Frame Reading](#batch-frame-reading)
  - [Frame Ranges](#frame-ranges)
  - [Multiple Segments](#multiple-segments-inout-point-lists)
  - [Prefetch API](#prefetch-api)
  - [Decoder Reconfiguration](#decoder-reconfiguration)
  - [Hardware Acceleration (NVDEC)](#hardware-acceleration-nvdec)
- [VideoEncoder](#videoencoder)
  - [Encoder-Side Resize](#encoder-side-resize)
  - [Accepted Input Frames](#accepted-input-frames)
  - [Audio / Subtitle Passthrough](#audio--subtitle-passthrough)
  - [Transcoding](#transcoding)
- [Logging](#logging)
- [Module Attributes and Helpers](#module-attributes-and-helpers)
- [Complete Example: ML Inference Pipeline](#complete-example-ml-inference-pipeline)
- [Troubleshooting](#troubleshooting)

---

## Installation

```bash
# Install from PyPI (published as 'nelux', imports as 'nelux')
pip install nelux

# Or install from wheel (Linux)
pip install ./nelux-*.whl
```

**Requirements:**
- Python 3.13+
- PyTorch 2.14 or newer. Wheels use only PyTorch's stable ABI, so the same
  wheel runs under every torch release from 2.14 on (CPU or CUDA build).
  `import nelux` imports torch itself; importing it first is not required.

FFmpeg is **bundled in the wheel** — nothing to install, nothing to put on
`PATH`. `nelux.__ffmpeg_version__` reports which build is actually loaded.

---

## Quick Start

```python
from nelux import VideoReader, VideoEncoder

# Basic video reading
reader = VideoReader("input.mp4")
for frame in reader:
    # frame is a torch.Tensor with shape (H, W, 3); dtype is uint8 for 8-bit
    # sources and uint16 for 10/12/16-bit ones (force_8bit=True pins uint8)
    print(frame.shape, frame.dtype)

# With context manager
with VideoReader("input.mp4") as reader:
    for frame in reader:
        process(frame)
```

---

## VideoReader

The `VideoReader` class provides high-performance video decoding with multiple backends and hardware acceleration support.

### Constructor Parameters

```python
VideoReader(
    input_path: str,
    num_threads: int = 0,
    force_8bit: bool = False,
    backend: Literal["pytorch", "numpy"] = "pytorch",
    decode_accelerator: Literal["cpu", "nvdec"] = "cpu",
    cuda_device_index: int = 0,
    resize: tuple[int, int] | None = None,
    prefetch: bool = False,
    convert_workers: int | None = None,
    color_format: Literal["rgb", "gray", "rgba"] = "rgb",
    resize_filter: str = "bilinear",
    motion_vectors: bool = False,
)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input_path` | `str` | Required | Path to the video file |
| `num_threads` | `int` | `0` (ffmpeg auto) | Number of decoder threads; 0 = auto-detect |
| `force_8bit` | `bool` | `False` | Force 8-bit output regardless of source bit depth |
| `backend` | `str` | `"pytorch"` | Output format: `"pytorch"` (torch.Tensor) or `"numpy"` (ndarray) |
| `decode_accelerator` | `str` | `"cpu"` | Decode method: `"cpu"` (software) or `"nvdec"` (NVIDIA hardware) |
| `cuda_device_index` | `int` | `0` | GPU index for NVDEC decoding |
| `resize` | `tuple[int, int] \| None` | `None` | Decoder-side resize to `(width, height)`. See [Decoder-Side Resize](#decoder-side-resize) |
| `prefetch` | `bool` | `False` | Decode on a background thread. Off by default: the queue handoff costs ~2.5× more than the parallelism saves at typical decode speeds |
| `convert_workers` | `int \| None` | `None` | YUV→RGB libswscale pool size. `None` = `min(hw_concurrency, 16)`; `0` disables the pool (single-threaded convert, lowest CPU); a positive int pins the count |
| `color_format` | `str` | `"rgb"` | Output color: `"rgb"` → `[H, W, 3]`; `"gray"` (aliases `"grayscale"`, `"l"`) → `[H, W, 1]` luma; `"rgba"` → `[H, W, 4]` with the source alpha plane. `"gray"` and `"rgba"` are CPU-decode only including `decode_batch()` |
| `resize_filter` | `str` | `"bilinear"` | libswscale kernel for the decoder-side resize; only used when `resize` is set. CPU-decode only |
| `motion_vectors` | `bool` | `False` | Enable per-frame motion-vector export. See [Motion Vectors](#motion-vectors) |

**Example:**

```python
from nelux import VideoReader

# CPU decoding with PyTorch tensors (default)
reader = VideoReader("video.mp4")

# CPU decoding with NumPy arrays
reader = VideoReader("video.mp4", backend="numpy")

# NVDEC hardware decoding (frames stay on GPU)
reader = VideoReader("video.mp4", decode_accelerator="nvdec", cuda_device_index=0)

# Force 8-bit output from 10-bit source
reader = VideoReader("hdr_video.mp4", force_8bit=True)

# Lower CPU footprint (single-threaded convert)
reader = VideoReader("video.mp4", convert_workers=0)
```

#### Decoder-Side Resize

`resize=(width, height)` scales frames as part of the decode, so no
`F.interpolate` / `cv2.resize` pass is needed afterwards. The CPU path scales in
libswscale; the NVDEC path uses cuvid's `resize=WxH` option for GPU-side
scaling. For MPEG-1/2/4 and VC-1, whose cuvid scaler returns broken frames,
NVDEC decodes at the source size and the CPU path's scaler does the resize; the
result is uploaded, which costs CPU time and two copies per frame. Every reported property and frame shape reflects the resize target.

```python
# 4K source decoded straight to 1080p tensors
reader = VideoReader("uhd.mp4", resize=(1920, 1080), resize_filter="lanczos")
reader.width, reader.height          # 1920, 1080
```

`resize_filter` picks the scaling kernel, using ffmpeg's `-sws_flags` names:
`"fast_bilinear"`, `"bilinear"` (default), `"bicubic"`, `"experimental"`,
`"neighbor"`, `"area"`, `"bicublin"`, `"gauss"`, `"sinc"`, `"lanczos"`,
`"spline"`. Cost scales with tap count (bilinear < bicubic < lanczos); it
affects spatial rescaling only, never color conversion. It is CPU-decode only —
the NVDEC path uses cuvid's hardware scaler and rejects a non-default value.

`decode_batch()` uses the same resize settings.

#### Alpha and Grayscale Output

```python
# 4-channel output, carrying the source alpha plane
reader = VideoReader("prores4444.mov", color_format="rgba")
reader.channels                      # 4

# Single channel: the source's own luma, expanded to full range
reader = VideoReader("video.mp4", color_format="gray")
reader.channels                      # 1
```

`"rgba"` colour is straight, not premultiplied: ProRes and PNG store it that way,
and frames flagged as premultiplied (OpenEXR) are divided by their alpha. A
source without an alpha plane yields a fully opaque one, matching
`ffmpeg -pix_fmt rgba`. Sources with alpha include ProRes 4444 / 4444 XQ, PNG,
WebP, HEVC with an alpha layer, and VP8/VP9 in WebM or Matroska whose stream is
marked `alpha_mode=1` (those are then decoded by libvpx). The alpha of an AVIF is a second video
stream, which Nelux does not merge in, so AVIF comes out opaque.

`"gray"` returns the Y plane of a YUV source, whatever its matrix. RGB and
palette sources are weighted with BT.601 (0.299, 0.587, 0.114), as in ffmpeg.

Both require `decode_accelerator="cpu"` and work with `decode_batch()`.

#### Colour Matrix, Range and Depth

- The matrix comes from the stream's tag; an untagged YUV stream is BT.601 at
  every size, as in ffmpeg. `chroma-derived-nc` follows the primaries, and YCgCo
  is decoded. `bt2020c`, `ictcp`, `chroma-derived-c`, `smpte2085`, `ipt-c2`,
  `ycgco-re` and `ycgco-ro` are not supported: the reader warns
  (`RuntimeWarning`) and the colours are off.
- Untagged YUV is limited range. Untagged gray, `yuvj*` and untagged YCgCo are
  full range; gray tagged limited is expanded like YUV.
- Tags are read from the decoded frame. Where the container's tag and the
  codec's differ, the codec's wins, as in ffmpeg. MagicYUV gray is the exception:
  its decoder flags every frame as limited, so the container's range counts, and
  full range when it has none.
- Up to 8 bits per component give `uint8`, more give `uint16` with full scale at
  65535, 32-bit float included. Transfer and primaries are never converted, so
  HDR and wide-gamut video keeps its own.
- Size and dtype are those of the opened stream: a frame that differs, or a
  stream that changes on the way, is scaled and converted to them.
- Container cropping (MOV clean aperture, Matroska pixel crop) and the EXIF
  orientation of stills are not applied: frames have the coded size and
  orientation.

---

### Video Properties

All properties are read-only and provide metadata about the loaded video.

```python
reader = VideoReader("video.mp4")

# Dimensions
reader.width          # int: Video width in pixels
reader.height         # int: Video height in pixels
reader.channels       # int: 3 for "rgb", 4 for "rgba", 1 for "gray"
reader.aspect_ratio   # float: Storage aspect ratio, width / height. NOT the
                      #   display aspect ratio on anamorphic sources — that is
                      #   properties["display_aspect_ratio"]

# Timing
reader.fps            # float: Frames per second (avg_frame_rate)
reader.min_fps        # float: Always equal to fps today — no per-frame rate
reader.max_fps        # float:   envelope is measured. For VFR, read
                      #   properties["is_vfr"] / properties["r_frame_rate"]
reader.duration       # float: Total duration in seconds
reader.total_frames   # int: nb_frames when the container has it, else an
                      #   fps × duration estimate (see get_frame_count below)

# Format
reader.pixel_format   # str: Source pixel format (e.g., "yuv420p")
reader.bit_depth      # int: Bits per component, the largest one (8, 10, 12, etc.)
reader.codec          # str: Video codec name (e.g., "h264", "hevc")
reader.frame_type     # str: Type of the last decoded frame: "I", "P", "B", ""

# Audio
reader.has_audio      # bool: True if source has an audio track

# File info
reader.file_path      # str: Path to currently loaded video

# Get all properties as dict
reader.properties     # dict: All properties in a dictionary
reader.get_properties()  # Same as above
```

#### Full metadata dict

`reader.properties` returns an ffprobe-equivalent superset of container and
stream metadata, read in-process from libav (no `ffprobe` subprocess). It is a
strict superset of the individual read-only attributes above:

```python
p = reader.properties

# Dimensions / aspect
p["width"], p["height"]                 # int
p["aspect_ratio"]                       # float: width / height
p["sample_aspect_ratio"]                # str:  e.g. "1:1"  (SAR)
p["display_aspect_ratio"]               # str:  e.g. "16:9" (DAR)

# Frame rates (exact — never rounded)
p["fps"], p["min_fps"], p["max_fps"]    # float: avg_frame_rate as a double
p["avg_frame_rate"]                     # str:  "24000/1001"
p["r_frame_rate"]                       # str:  "24000/1001"
p["avg_frame_rate_num"], p["avg_frame_rate_den"]  # int
p["r_frame_rate_num"], p["r_frame_rate_den"]      # int
p["is_vfr"]                             # bool: r_frame_rate != avg_frame_rate

# Timing / counts
p["duration"]                           # float: seconds
p["start_time"]                         # float: seconds
p["total_frames"]                       # int:  nb_frames, else fps*duration estimate
p["nb_frames"]                          # int:  raw container count (0 if absent)

# Codec
p["codec"]                              # str:  decoder impl name (e.g. "libdav1d")
p["codec_name"]                         # str:  canonical codec  (e.g. "av1")
p["codec_long_name"]                    # str
p["profile"], p["level"]                # str, int
p["pixel_format"]                       # str:  e.g. "yuv420p"
p["bit_depth"]                          # int
p["field_order"]                        # str:  progressive/tt/bb/tb/bt/unknown

# Color
p["color_primaries"]                    # str:  e.g. "bt709"
p["color_transfer"]                     # str:  e.g. "bt709" / "smpte2084"
p["color_space"]                        # str:  e.g. "bt709" / "bt2020nc"
p["color_range"]                        # str:  "tv" / "pc" / "unknown"

# Bitrate / container
p["bit_rate"]                           # int:  video stream bits/s (0 if unknown)
p["format_bit_rate"]                    # int:  whole-container bits/s
p["format_name"], p["format_long_name"] # str:  demuxer
p["nb_streams"]                         # int

# Audio (first audio stream; empty/0 if none)
p["has_audio"]                          # bool
p["audio_codec"]                        # str
p["audio_sample_rate"]                  # int
p["audio_channels"]                     # int
p["audio_channel_layout"]               # str:  e.g. "stereo", "5.1"
p["audio_bit_rate"]                     # int

# Subtitles (all subtitle streams, in container order)
p["subtitle_codecs"]                    # list[str]: e.g. ["subrip", "ass"]
```

#### Metadata-only: `nelux.probe()`

If you only need metadata and are **not** going to decode frames, use
`nelux.probe(path)` instead of constructing a `VideoReader`. It returns the same
dict as `properties`, but opens the container and reads stream info only, with no
decoder init, no resolution-sized buffer allocation, and no worker threads:

```python
import nelux

meta = nelux.probe("video.mp4")   # dict, same keys as VideoReader.properties
print(meta["r_frame_rate"], meta["color_space"], meta["nb_frames"])
```

This is faster than a full open (it strips nelux's per-open decode setup) and
avoids the subprocess spawn an external `ffprobe` call pays, so it is
consistently faster than `ffprobe` for metadata-only reads. The residual open
cost is `libav`'s stream analysis (it briefly inspects the stream to report an
exact frame rate and pixel format); `ffprobe` performs the same analysis.

> **Exact frame count.** `total_frames` (and `p["total_frames"]`) is fast but
> falls back to an `fps × duration` **estimate** when the container omits
> `nb_frames` (common for MKV / WebM / VFR). For an **exact** count in those
> cases, call `reader.get_frame_count()` or `len(reader)` — they perform a
> demux-only packet pass (no decoding, cached) that matches
> `ffprobe -count_packets`. Use `p["nb_frames"] > 0` to tell whether the
> container-reported count is authoritative without triggering the pass.
>
> **Demuxer opt-ins (flags only, defaults unchanged).** Full probe stays the
> default for TS / raw / VFR. Two env vars opt into a leaner path, and only
> for MP4/MOV that already carry `nb_frames > 0`:
>
> - `NELUX_AVIO_KB=N` — cap the AVIO probe buffer to N KiB for the open.
> - `NELUX_FULL_PROBE=1` — force the full `find_stream_info` pass even where
>   the fast path would apply (escape hatch for odd files).
>
> Same-file re-iteration uses seek + flush for zero-based MP4/MOV; other
> inputs reopen to preserve their initial frames and decoder pre-roll. Negative
> range bounds resolve via the cached `get_frame_count()` demux pass, not a
> full decode. `probe()` and `VideoReader.properties` share
> `extractVideoProperties`, so metadata agrees either way.

---

### Reading Frames

#### Sequential Iteration

```python
reader = VideoReader("video.mp4")

# Using iterator
for frame in reader:
    # frame: torch.Tensor, shape (H, W, C), uint8 (uint16 for >8-bit sources)
    process(frame)

# Using read_frame()
reader.reset()  # Reset to beginning
while True:
    try:
        frame = reader.read_frame()
        process(frame)
    except StopIteration:
        break
```

NVDEC sequential frames share output storage; use `frame.clone()` to retain a
frame across reads. Copies queued on the read's Torch stream finish before that
storage is reused, including when the next read uses a different stream. Work
queued on another stream needs an explicit stream handoff before the next read.

#### Context Manager

```python
with VideoReader("video.mp4") as reader:
    for frame in reader:
        process(frame)
# Reader automatically cleaned up
```

---

### Motion Vectors

```python
# Motion-vector export is opt-in (off by default for decode speed).
reader = VideoReader("video.mp4", decode_accelerator="cpu", motion_vectors=True)

frame, vectors = reader.read_frame_with_motion_vectors()
frame_type = reader.frame_type   # "I" | "P" | "B", or "" if unknown
```

Each vector is a dict with `source`, `w`, `h`, `src_x`, `src_y`, `dst_x`,
`dst_y`, `flags`, `motion_x`, `motion_y`, and `motion_scale`. This uses FFmpeg
decoder side-data; codecs or decoder builds that do not export motion vectors
return an empty list. `read_frame_with_motion_vectors()` is the single
motion-vector reader — it requires `motion_vectors=True` at construction and
raises a clear error otherwise; the last frame's type is on the separate
`frame_type` property.

---

### Random Access

#### Single Frame Access

```python
reader = VideoReader("video.mp4")

# By frame index
frame = reader.frame_at(100)      # Get frame at index 100

# By timestamp (seconds)
frame = reader.frame_at(5.5)      # Get frame at 5.5 seconds

# Using __getitem__ (also supports seeking)
frame = reader[100]               # Frame at index 100
frame = reader[5.5]               # Frame at 5.5 seconds
```

> **Note:** `frame_at()` uses a secondary decoder and does not interrupt sequential iteration.

#### Length and Frame Count

```python
reader = VideoReader("video.mp4")

len(reader)              # Exact whole-file frame count (same as get_frame_count())
reader.total_frames      # Fast count: nb_frames, else an fps × duration estimate
reader.get_frame_count() # Exact count, cached. Reads nb_frames when present;
                         #   exact mode lazily scans decoded frames without RGB conversion
reader.shape             # (frame_count, height, width, channels)
```

> `total_frames` and `get_frame_count()` are **not** interchangeable: on
> containers that omit `nb_frames` (MKV/WebM, most VFR files) `total_frames` is
> an estimate, while `get_frame_count()` / `len(reader)` match
> decoded presentation frame order. Exact mode lazily scans decoded frames
> without RGB conversion; `seek_mode="approximate"` keeps the header/packet estimate.
>
> None of the three is range-aware: `len(reader)` counts the whole file whether
> or not `set_range`/`set_ranges` is active. Size a bounded loop from the range
> you passed in (`reader.ranges`), not from `len()`.

---

### Batch Frame Reading

See [Exact indexing, timing, clip sampling, and owned CUDA outputs](indexed-video.md)
for the presentation-aware APIs and startup tradeoffs. Resize and gray/RGBA
settings apply to populated batches as well as streaming reads.

Efficiently decode multiple frames at once with automatic optimization.

```python
reader = VideoReader("video.mp4")

# Get specific frames
batch = reader.get_batch([0, 10, 20])        # Returns [3, H, W, C] tensor

# Using range objects
batch = reader.get_batch(range(0, 100, 10))  # Every 10th frame → [10, H, W, C]

# Helper method
batch = reader.get_batch_range(0, 100, 10)   # Same as above

# Slice notation
batch = reader[0:100:10]                      # Every 10th frame in range

# Negative indexing
batch = reader[[-3, -2, -1]]                  # Last 3 frames

# Duplicates are handled efficiently
batch = reader.get_batch([5, 10, 5, 20])      # Decodes each unique frame once

# Alternatively, use decode_batch — the C++ path get_batch calls after
# normalizing. It bounds-checks, but does not resolve negative indices, so
# pass absolute ones
batch = reader.decode_batch([0, 50, 100])     # [3, H, W, C] tensor
```

**Performance Features:**
- **Deduplication**: Duplicate frame indices are decoded once and copied
- **Smart Seeking**: Only seeks when necessary (backward jumps or gaps > 30 frames)
- **Sequential Optimization**: Consecutive frames decoded without extra seeks

**Slice and index rules:**

Slices follow Python container semantics rather than clamping:

```python
reader[:0]                 # empty batch
reader[:-1]                # every frame but the last
reader[-10:]               # the last ten frames
reader[::-1]               # reversed
reader[0:len(reader) + 1]  # IndexError — a bound past the end raises, it does
                           #   not clamp. Keep the overshoot small: the index
                           #   list is materialised before it is validated, so
                           #   an absurd bound (reader[0:10**9]) allocates
                           #   before it raises
```

A batch always comes back as a `torch.Tensor`, including under
`backend="numpy"`. An empty request returns a `[0, H, W, C]` tensor with the
dtype and device a populated batch would have had, without building the index.
Populated batches support resize and CPU gray/RGBA output.

---

### Frame Ranges

Restrict reading to a specific portion of the video.

```python
reader = VideoReader("video.mp4")

# Set range by frame indices
reader.set_range(100, 200)  # Frames 100-199 (end is exclusive)

# Set range by timestamps (seconds)
reader.set_range(5.0, 10.0)  # Frame presentation times >= 5s and < 10s

# Set range by timecode string
reader.set_range("0:00:05", "0:00:10")

# Using __call__ syntax
reader([100, 200])       # Frame range
reader([5.0, 10.0])      # Timestamp range (both must be same type)

# Rewind to the start of the active range (the range stays set)
reader.reset()

# Drop the range and iterate the whole file again
reader.clear_ranges()
```

**Important:** Start and end must be the same type (both `int`, both `float`, or
both timecode strings).

---

### Multiple Segments (in/out point lists)

`set_ranges` takes a list of `(in, out)` pairs so one pass over the file can
cover several disjoint sections — useful when different parts of a clip need
different processing.

```python
reader = VideoReader("video.mp4")

reader.set_ranges([(0, 1000), (5000, 6000)])                       # frame indices
reader.set_ranges([(0.0, 7200.0), (10800.0, 14400.0)])             # seconds
reader.set_ranges([("0:00:00", "2:00:00"), ("3:00:00", "4:00:00")])  # timecodes

reader([(0, 1000), (5000, 6000)])   # __call__ shorthand, returns self
```

`iter_segments()` yields `(segment_index, frame)` so each section can take its
own path:

```python
reader.set_ranges([("0:00:00", "2:00:00"), ("3:00:00", "4:00:00")])

for segment, frame in reader.iter_segments():
    out = grade_daylight(frame) if segment == 0 else grade_night(frame)
```

Plain iteration is unchanged — it yields bare frames, with every segment's frames
back to back. `current_segment` exposes the same index if you prefer a plain loop:

```python
for frame in reader:
    print(reader.current_segment)   # 0, then 1, ...
```

Introspection and teardown:

```python
reader.ranges          # [(0, 1000), (5000, 6000)] — frame ends stay exclusive
reader.current_segment # index into reader.ranges; -1 when no range is set
reader.clear_ranges()  # back to iterating the whole file
```

**Rules:**

- Every pair uses the same units. Mixing frame indices with times, inside a pair
  or across the list, raises `ValueError`.
- Segments must be **ascending and non-overlapping**. A segment may start exactly
  where the previous one ends (`[(0, 100), (100, 200)]` is fine); going backwards
  or overlapping raises. Playback proceeds in one forward pass.
- Both frame and time ranges use **`[start, end)`**. Adjacent segments do not
  repeat a boundary frame. Time outpoints no longer include the historical
  extra frame of slack.
- Frame indices count actual decoded frames in presentation order, including
  VFR inputs and streams with missing timestamps. No `frame / fps` approximation
  is used. Bounds beyond the real EOF return the available frames, or nothing
  if the entire range lies past EOF.
- Seconds and timecodes are relative to the **first decoded frame's presentation
  timestamp**, rather than the container's raw timestamp origin. They select
  frames whose presentation times satisfy `start <= time < end`; they do not
  include an earlier frame merely because its display duration overlaps `start`.
  Floating-point conversion roundoff is tolerated at boundaries. Non-finite
  bounds are rejected. Missing or decreasing frame timestamps raise a
  `RuntimeError` when encountered; use integer frame ranges for those streams.
  A raw elementary stream without source timestamps cannot supply exact time cuts.
- NVDEC VP9 time ranges use a small software decoder to obtain display
  timestamps because CUVID can misassign timestamps after VP9 superframes.
  Output frames remain on the GPU. This adds CPU decode work to VP9 time cuts;
  integer frame ranges do not need that timing decoder.
- Skipped portions are decoded forward on CPU and NVDEC to preserve frame
  identity. **Large inpoints and gaps cost linear decode time.** Replaying
  restores the input's real beginning and decoder pre-roll: zero-based
  MP4/MOV uses seek + flush, and other inputs reopen.
- Negative frame indices count back from the real decoded EOF. Resolving them
  requires a separate full decode, without changing the main reader's position.
  Prefer non-negative bounds when startup latency matters.

These guarantees concern range selection on inputs the chosen decoder can read.
They do not add codec/profile support to NVDEC or to the bundled FFmpeg build.
The regression matrix in `tests/test_range_edgecases.py` checks frame identity
against sequential decoding and time boundaries against ffprobe timestamps;
unsupported hardware combinations are reported as skips. `frame_at`, indexing,
and batch random access have their own seeking behavior and are not covered by
these range guarantees.

**Timecode format:** `"H:MM:SS[.ms]"`, `"MM:SS[.ms]"` or `"SS[.ms]"` — e.g.
`"1:30:05.5"`, `"90:00"`, `"12.5"`. Any number of hour digits.

---

### Prefetch API

Enable background frame buffering for near-zero latency in ML pipelines.

```python
reader = VideoReader("video.mp4")

# Start prefetching with default buffer (16 frames)
reader.start_prefetch()

# Custom buffer size
reader.start_prefetch(buffer_size=32)

# Delayed start (starts on first frame access)
reader.start_prefetch(buffer_size=16, start_immediately=False)

# Check prefetch status
reader.is_prefetching       # bool: Is prefetch thread running?
reader.prefetch_buffered    # int: Frames currently in buffer
reader.prefetch_size        # int: Maximum buffer capacity

# Iterate with prefetched frames
for frame in reader:
    # Frames returned near-instantly from buffer
    result = model.inference(frame)

# Stop prefetching (frees resources)
reader.stop_prefetch()
```

**When to use prefetch:**
- ML inference pipelines where GPU is busy processing
- Any workflow where decode time > processing time
- Streaming scenarios requiring consistent frame timing

**Recommended buffer sizes:**
- 8-16: Typical ML pipelines
- 32+: Variable processing times or slow storage

#### Overlap pattern and Pareto report (no auto-tuner)

`examples/inference_overlap.py` shows a reader created with `prefetch=True`,
`start_prefetch(8-16)` into a bounded queue, and per-frame reads stacked into
BHWC batches. Inference runs on a dedicated `torch.cuda.Stream` with `Event`
handoff. Decoder-side `resize=` works with this streaming path; NVDEC frames
are cloned before the reader reuses its output tensor. The hot path avoids
`.numpy()`.

Throughput vs memory is a report, never an auto-selection. Run the matrix:

```bash
python tests/comprehensive_bench.py --tag current --pareto --skip-quality
# -> tests/output/comprehensive/current/pareto_1080p.csv (+ .png plot)
# columns: fps_best/fps_median/fps_iqr, rss_peak_mb, cpu_median_pct,
#          cpu_user/system_s, gpu_scope, MB_per_fps (= rss_peak_mb / fps_median)
```

`nelux.suggest_config(path)` returns `(workers, prefetch, expected)` as a
report only — it never changes a reader default. Knee on 1080p-class content:
`workers=4, prefetch=False` reaches ~60% of peak fps at ~30% of peak RSS;
more workers buy diminishing fps for linear RSS, and prefetch only pays when
per-frame consumer work outweighs the queue handoff cost.

Bench harness notes (`tests/utils/bench_harness.py`, shared by
`comprehensive_bench` and `bench_thread_modes`): warmup iter0 discarded,
median ± IQR **and** best reported (best kept for history), 15 ms sampler
(10–20 ms band), `cpu_times` user+system deltas, ≥20 samples per rep (else
extend the clip), per-process NVML when `GetProcessUtilization` exists else
explicitly `host-global`, each clip floored to ≥2 s wall. `--tag check`
gates on `stdev/median < 5%`. No thermal sleeps, no auto-tuner.

---

### Decoder Reconfiguration

Reuse the decoder instance for multiple files, avoiding initialization overhead.

```python
reader = VideoReader("video1.mp4")

# Process first video
for frame in reader:
    process(frame)

# Switch to new file (10-50x faster than creating new reader)
reader.reconfigure("video2.mp4")

# Properties automatically updated
print(reader.width, reader.height)  # New video dimensions

# Process second video
for frame in reader:
    process(frame)
```

**After reconfiguration:**
- All video properties reflect the new file
- Iterator resets to the beginning
- Prefetch buffer is cleared and restarted (if active)
- Any set ranges are cleared

**Ideal for:**
- Batch processing of many video files
- Workflows with similar video properties
- Reducing total processing time in pipelines

---

### Hardware Acceleration (NVDEC)

Decode video on NVIDIA GPU using NVDEC hardware decoder.

```python
from nelux import VideoReader

# Enable NVDEC decoding
reader = VideoReader(
    "video.mp4",
    decode_accelerator="nvdec",
    cuda_device_index=0  # GPU 0
)

for frame in reader:
    # frame is a CUDA tensor on GPU!
    print(frame.device)  # cuda:0
    
    # Direct GPU processing (no CPU transfer needed)
    result = model(frame)
```

**Supported codecs:**
- H.264 (AVC)
- H.265 (HEVC) including 4:4:4 on Ampere+ GPUs
- VP8, VP9
- AV1
- MPEG-1, MPEG-2, MPEG-4
- VC1

**Supported color formats** (NVDEC surface formats, FFmpeg 9 names):
- NV12 (8-bit 4:2:0)
- P010 / P012 (10/12-bit 4:2:0)
- YUV444P (8-bit 4:4:4)
- YUV444P10MSB / YUV444P12MSB (10/12-bit 4:4:4)

4:2:2 surfaces (NV16 / P210 / P212) are not supported by the CUDA colour
conversion and raise; decode those with `decode_accelerator="cpu"`. So does
monochrome H.264 and HEVC. Monochrome AV1 decodes to equal R, G and B. A video
that changes its frame size, bit depth or chroma format part way through raises
at the change, up to a few frames early, because NVDEC returns garbage there; the
CPU path converts every frame to the first size and depth. Two changes are not
noticed, and the pictures behind them are wrong: with `resize`, one of less than
64 pixels, and H.264 that goes from 8 to 10 bits on a GPU without 10-bit H.264.

**Colours** follow the same rules as the CPU path: the matrix and range are the
ones FFmpeg's software decoder reports (including tags only the container
carries, for the codecs that keep them), untagged video is BT.601 limited range
at every frame size, and untagged monochrome is full range. Two differences
remain:

- 10/12-bit 4:2:0 repeats each chroma sample for its 2x2 pixels, as every 8-bit
  path does, while the CPU path interpolates chroma above 8 bits. Flat areas
  agree; pixels next to a sharp colour edge can differ visibly.
- When the colour tags of a stream change part way through (spliced H.264 or
  HEVC), the last few frames before the change already get the new tags.

Some sources are decoded in software and uploaded, because cuvid has no decoder
for them or returns broken frames: rawvideo, VP8 with an odd width or height,
and MPEG-1/2 with a width that is not a multiple of 16.

**Requirements:**
- NVIDIA GPU with NVDEC support, compute capability 7.5+ (Turing or newer) for the published wheels. Pre-Turing cards with NVDEC (Maxwell/Pascal/Volta) need a source build against CUDA 12.x, since CUDA 13 no longer targets those architectures.
- CUDA toolkit installed
- NeLux wheel built with CUDA support (`nelux.__cuda_support__ == True`)

---

## VideoEncoder

Encode video frames to a file.

### Constructor

```python
VideoEncoder(
    output_path: str,
    codec: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    bit_rate: Optional[int] = None,
    fps: Optional[float] = None,
    preset: Optional[Union[int, str]] = None,
    cq: Optional[int] = None,
    pixel_format: Optional[str] = None,
    options: Optional[Dict[str, str]] = None,
    resize: bool = False,
    resize_filter: str = "bilinear",
    muxer_options: Optional[Dict[str, str]] = None,
    filters: Optional[str] = None,
    strict: bool = False,
    encode_workers: Optional[int] = None,
)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `output_path` | `str` | Required | Output file path |
| `codec` | `str` | Container-aware | First of `libx264`, `libopenh264`, then the platform encoder (`h264_mf` on Windows, `h264_videotoolbox` on macOS) that exists in this build **and** fits the container inferred from `output_path`; failing that, the container's own default (`.webm` → VP9, `.gif` → gif, `.ogv` → VP8). Raises for containers with no encodable default (`.ogg`, `.wav`) |
| `width` | `int` | `1920` | Output width |
| `height` | `int` | `1080` | Output height |
| `bit_rate` | `int` | `4000000` | Video bitrate (bits/s). Not applied when a quality target replaces it: a `crf`/`qp`/`cq`/`global_quality` key in `options` (except VP8, whose crf needs the rate as its ceiling), `cq` on libsvtav1, libaom-av1 or VP9, `dnxhd` (DNxHR profile for the pixel format) and `vc2` (which needs far more). Those run at the codec's own default rate |
| `fps` | `float` | `30.0` | Output frame rate, tagged as an exact rational (see below) |
| `preset` | `int \| str` | Auto | `int`: 1..N mapped per codec, always **low = faster** (libx264/libx265 `1=ultrafast..9=veryslow`, libsvtav1 `1..9` → SVT `12..4`, i.e. fastest to slowest, libaom-av1, libvpx and libvpx-vp9 `1..9` → `cpu-used 8..0`, NVENC `1..7` → `p1..p7`). `str`: forwarded straight to ffmpeg (`"veryfast"`, `"medium"`, `"p4"`) |
| `cq` | `int` | Auto | Constant quality (0-51, or 0-63 depending on codec); lower is better |
| `pixel_format` | `str` | `"yuv420p"` | Output pixel format. `rgb24` for `.tif` and `.jp2` images, and the codec's own format where it has no `yuv420p` (`rgb24` for `.png`) |
| `options` | `dict[str, str]` | `None` | Extra AVOption pairs applied **after** the built-in options, so they override them: `options={"tune": "film", "x264-params": "ref=3"}` |
| `resize` | `bool` | `False` | Accept input frames of any size and scale them to `width`×`height` |
| `resize_filter` | `str` | `"bilinear"` | Scaling kernel for the encoder-side resize (ffmpeg `-sws_flags` names) |
| `muxer_options` | `dict[str, str]` | `None` | AVOption pairs for the container: `muxer_options={"movflags": "+faststart"}`. Set at construction, so a value the option cannot take raises there |
| `filters` | `str` | `None` | An ffmpeg `-vf` filter graph run on every frame between the RGB conversion and the codec: `filters="hqdn3d,unsharp=5:5:0.8"` (see [Filters](#filters)) |
| `strict` | `bool` | `False` | Raise instead of ignoring an unknown `options` / `muxer_options` key or falling back from a `pixel_format` the encoder cannot take (see below) |
| `encode_workers` | `int` | `None` | Codec contexts coding at once. `None` = several only for still-image codecs, `1` = one, `2`+ also for libx264, libx265, libvpx-vp9 and mjpeg (see [Parallel encoding](#parallel-encoding)) |

**`bit_rate=0` forces no bit rate.** Like the ffmpeg CLI without `-b:v`, the
codec keeps its own default rate control: libx264 and libx265 run their default
CRF, mpeg4 its 200 kb/s. `bit_rate=None` is the 4 Mb/s default described above.
`nelux.describe_encoder(codec)["default_bit_rate"]` is the rate `0` leaves in
place.

**Pixel formats.** `pixel_format` must be a name FFmpeg knows; anything else
raises `ValueError`. A format the encoder cannot take (libx264 with `rgb24`,
libsvtav1 with `yuv444p10le`) falls back to one it can. The read-only
properties `encoder.pixel_format`, `encoder.width` and `encoder.height` report
what the encoder opened with, and stay readable after `close()`. With
`filters`, `width` and `height` are the size the graph delivers.

NVENC takes neither planar 10-bit YUV nor planar RGB nor gray. In their place it
gets the closest format it has that this GPU opens: `p010le` for 10-bit 4:2:0,
4:2:2, gray and RGB, `yuv444p10msble` or `yuv444p` for 4:4:4 YUV, `nv12` for the
rest. `h264_nvenc` stays at 8 bits.

`codec="rawvideo"` raises `RuntimeError` for a `pixel_format` the container has
no code for (`rgb24` in `.avi`): the file would read back as another format. The
message names the containers that take it.

### Color Matrix, Range and Tags

You pass RGB; the encoder picks the YUV matrix and range and tags the file with
them, so that readers get the same colors back:

| Output | Matrix | Range | Primaries, transfer |
|--------|--------|-------|---------------------|
| YUV, up to 576 lines | BT.601 | limited (`yuvj*`: full) | BT.709 |
| YUV, above 576 lines | BT.709 | limited (`yuvj*`: full) | BT.709 |
| RGB, palette | RGB | full | not tagged |
| gray, gray + alpha | none; RGB input takes the BT.601 weights | full | not tagged |

- Where the file cannot say BT.709, HD is written as BT.601 too, which is what
  readers of an untagged file assume. That holds for mjpeg, VP8, WebP, speedhq
  and YUV TIFF or JPEG 2000 images everywhere, and for codecs that leave the
  matrix to the container (mpeg4, ffv1, rawvideo, ...) in containers without a
  field for it: AVI, NUT, MPEG-TS, Y4M, WMV, FLV. `dnxhd` is always BT.709.
- `h264_nvenc` and `hevc_nvenc` convert RGB surfaces (`bgr0`, `rgba`, ...)
  themselves, always to BT.601 limited range, and the file is tagged so. For
  BT.709 pass a YUV `pixel_format`.
- `options={"colorspace": ..., "color_range": ..., "color_primaries": ...,
  "color_trc": ...}` override all of this; the conversion follows the first two.
  `colorspace` can be `bt709`, `bt470bg`, `smpte170m`, `smpte240m`, `fcc` or
  `bt2020nc` for YUV; any other one raises `ValueError`.
- A `colorspace` or `color_range` the file cannot carry (`color_range="pc"` with
  ProRes, mpeg2video or VP8, `color_range="tv"` with gray) gives a
  `RuntimeWarning`, since readers would show other colors. It comes before the
  output file is opened, and `strict=True` does not turn it into an error;
  `warnings.simplefilter("error", RuntimeWarning)` does.
- RGB output is tagged RGB and full range whatever the options say. PNG, GIF,
  BMP, TIFF and other files without a field for a YUV matrix or a limited range
  drop those two silently, so one set of options does for every format; where
  the file has the field (H.264, MKV, MP4, ...) asking for them gives the warning.

### Strict Mode and Muxer Options

By default an `options` key the encoder does not have is dropped (with a
warning the logger shows at `LogLevel.warn`), and so are CLI spellings that are
not AVOption names: `b:v`, `crf:v`, `pix_fmt`, `vf`. With `strict=True` the
constructor raises `RuntimeError` instead, before it opens anything:

```python
VideoEncoder("out.mp4", codec="libx264", options={"b:v": "500k"}, strict=True)
# RuntimeError: options: 'b:v' is not an option of the libx264 encoder ...

VideoEncoder("out.mkv", codec="libsvtav1", pixel_format="yuv444p10le", strict=True)
# RuntimeError: The libsvtav1 encoder does not take pixel_format 'yuv444p10le'.
#               It takes: yuv420p, yuv420p10le ...

VideoEncoder("out.mp4", codec="libx264", muxer_options={"faststart": "1"}, strict=True)
# RuntimeError: muxer_options: 'faststart' is not an option of the mp4 muxer ...
```

`strict` holds the encoder only to a `pixel_format` that was passed: with none,
`codec="prores_ks"` or a `.png` path still opens with the codec's own format.
A value an option cannot parse (`options={"preset": "warpspeed"}`,
`muxer_options={"movflags": "+nosuchflag"}`) raises with or without `strict`.

```python
# moov atom ahead of the media, as `ffmpeg -movflags +faststart` writes it
with VideoEncoder("out.mp4", codec="libx264", width=1920, height=1080,
                  muxer_options={"movflags": "+faststart"}) as enc:
    ...
```

`+faststart` needs an output path: the muxer reopens the finished file to move
its index, so a memory or stream destination raises at construction. Use
`{"movflags": "+frag_keyframe+empty_moov"}` for a streamable MP4 there.
`encode_video` and `transcode` forward `strict` and `muxer_options`.

### Filters

`filters` takes what the ffmpeg CLI takes after `-vf`: a chain of libavfilter
filters, applied to every frame.

```python
with VideoEncoder("out.mp4", codec="libx264", width=1920, height=1080, fps=24,
                  filters="hqdn3d=2:1:3:3,unsharp=5:5:0.6,scale=1280:720") as enc:
    print(enc.width, enc.height, enc.pixel_format)   # 1280 720 yuv420p
    for frame in frames:                              # still 1920x1080 RGB tensors
        enc.encode_frame(frame)
```

**Where the graph sits.** After the encoder's own RGB conversion and before
the codec. The filters therefore see what `ffmpeg -i unfiltered.mkv -vf ...`
would see: frames in the encoder's `pixel_format` (`yuv420p` unless you pass
one, 10-bit when you ask for a 10-bit format and send uint16 or float), at the
constructor's `width` x `height`, one per `encode_frame` at `fps`, carrying the
encoder's matrix and range. Encoding without `filters` into a lossless codec
and running the CLI's `-vf` over that file gives the same frames, bit for bit;
`filters="null"` writes the same file as no filters at all.

**What the graph decides.**

- *Size.* `scale`, `crop`, `pad`, `hstack` after a `split`: the graph's output
  size is the encoded size. `encoder.width` / `encoder.height` report it;
  `encode_frame` keeps taking frames of the constructor's size.
- *Frame rate and count.* `fps=12` halves a 24 fps stream: the output is
  tagged 12 fps, holds half the frames and lasts as long. `fps=48` doubles it.
  A filter that drops frames without declaring a new rate (`mpdecimate`) leaves
  the survivors at their original times.
  Frames are written at increasing times only: one the graph times at or
  before the frame written last, or before zero (`setpts=0.5*PTS`,
  `setpts=PTS-5`, a filter that repeats a time), is dropped, as
  `ffmpeg -fps_mode cfr` drops it, and `close()` logs how many. A graph that
  ends the stream itself (`trim=end_frame=5`) ends the file there; frames sent
  after that are ignored.
- *Pixel aspect.* Frames enter with none (as an image or raw input has none
  for the CLI), so a `scale` alone tags none. `setsar` / `setdar` in the graph
  name one and it reaches the stream.
- *Not the pixel format.* A `format=` inside the graph (or a filter that only
  works in another format, where libavfilter inserts a conversion itself)
  changes what the *following filters* see. A format filter appended to the
  graph's end converts back to the encoder's pixel format, matrix and range,
  so the codec always gets what it was opened with and `encoder.pixel_format`
  is unchanged. Inserted conversions use bicubic, like the CLI's.

**Frames a filter holds back** (temporal denoisers, deinterlacers, `tmix`,
`reverse`) are flushed into the codec at `close()`, before the codec itself is
flushed: frames in equals frames out unless the graph changes the count.

**What is refused**, by the constructor and before the output is opened:

| Graph | Raises |
|-------|--------|
| does not parse, or a filter option is wrong | `ValueError` |
| names a filter this build does not have | `ValueError` (the filter is named) |
| leaves other than one video input and one video output open (`overlay`, `split`, a source such as `color`, an audio filter) | `ValueError` |
| uses a hardware filter (`hwupload*`, `*_cuda`, `*_vaapi`, `*_qsv`, `*_vulkan`, `*_opencl`, `*_npp`) | `ValueError` |
| leaves the output without a fixed frame rate | `ValueError` |
| cannot be configured for these frames (a crop larger than the frame) | `RuntimeError`, with libavfilter's own message on stderr |
| together with `resize=True` | `ValueError`: scale in the graph |

A graph with labelled branches is fine as long as one input and one output
stay open: `"split[a][b];[a]hflip[c];[b][c]hstack"`.
`nelux.get_available_filters()` lists the one-in, one-out video filters and
`nelux.describe_filter(name)` a filter's options and whether it is a hardware
one.

**While encoding.** The graph runs on the encoder's submit thread, in frame
order, after `encode_frame` has returned. A failure inside it is raised by a
later `encode_frame` and by `close()`, as a codec failure is. Every encoder
owns its graph; encoders in different threads do not share anything.

**Cost.** With `filters`, every frame is converted on the CPU and handed to
the graph as a host frame. A CUDA tensor is downloaded first (the fused
CUDA RGB→NVENC path is off), and an NVENC encoder uploads the filtered frame
itself. `add_passthrough`, memory and stream destinations, `strict`,
`muxer_options`, image sequences, single images and gray formats all work with
it. `nelux.transcode` does not take `filters` (it sends decoded frames to the
codec as they are); `encode_video` forwards it.

**Frame rate is exact.** `fps` is tagged as a rational, never rounded to an
integer: NTSC abbreviations snap to their true fraction (23.976 → 24000/1001,
29.97 → 30000/1001, 47.952 → 48000/1001) and any other value becomes the exact
fraction it denotes (47.96 → 1199/25). The codec time base is the inverse, so
this sets the real timeline, not just the container tag. The one exception is
the legacy `mpeg4` encoder, whose time base denominator cannot exceed 65535; a
finer rate is approximated there to within ~1e-8 while the stream is still
tagged with the exact rate.

### Encoder-Side Resize

With `resize=True` the encoder scales input frames to `width`×`height` inside
the libswscale pass it already runs — one fused scale+convert per frame, no
separate resize stage, and the result is byte-identical to
`ffmpeg -vf scale=WxH:flags=bilinear`. The input size is read from the first
frame's shape and locked for the encode; frames must use an explicit HWC
layout (`[H,W,3]`, `[H,W,4]`, `[H,W,1]` or `[H,W]`).

```python
# 4K in, 1080p out — no F.interpolate, no extra buffer
with VideoEncoder("out.mp4", width=1920, height=1080, fps=30.0,
                  resize=True, resize_filter="lanczos") as encoder:
    for frame in frames_2160p:            # (2160, 3840, 3) uint8
        encoder.encode_frame(frame)
```

A CUDA tensor whose size differs from the output takes the CPU staging path
(the GPU convert does not scale); same-size CUDA input converts on the GPU.

### Basic Usage

```python
from nelux import VideoEncoder
import torch

# Create encoder manually
encoder = VideoEncoder(
    "output.mp4",
    width=1920,
    height=1080,
    fps=30.0,
    codec="libx264"
)

# Encode frames
for frame in frames:
    encoder.encode_frame(frame)  # (H, W, 3) RGB, (H, W, 4) RGBA, or
                                 #   (H, W, 1)/(H, W) grayscale

encoder.close()

# With a grayscale output pixel_format ("gray"/"gray16le"/"grayf32le") this is a verbatim,
# full-range data path: single-channel values are stored exactly (up to true
# 16-bit, lossless ffv1 round-trip) — ideal for depth maps/masks. For gray16le and
# grayf32le, integers other than uint8 are read as 0-65535. With a color
# pixel_format the gray input is replicated to RGB instead.
```

### Accepted Input Frames

`encode_frame` takes a 3-channel RGB frame (`H×W×3`), a 4-channel RGBA frame
(`H×W×4`) or a single-channel frame (`H×W` or `H×W×1`).

dtype decides precision. `uint8` takes the 8-bit path unchanged. When the output
`pixel_format` stores more than 8 bits per component (`yuv422p10le`,
`yuva444p10le`, `yuv420p10le`, `p010`, …) a `uint16` tensor is carried through at
full 16-bit precision instead of being narrowed to 8 bits first, and a float
tensor in `[0, 1]` scales to the full 16-bit range rather than to 0-255.
`int16`/`int32`/`int64` keep their 0-255 meaning, as do the other integer types;
values outside are clamped, and `bool` is black and white. The same holds for a
grayscale frame into a color format.

A 4-channel frame's alpha reaches the file only if the output `pixel_format` has
an alpha plane (`yuva444p10le` with ProRes 4444 / 4444 XQ); otherwise it is
dropped, as `ffmpeg -pix_fmt rgba` does. Alpha is straight. OpenEXR stores color
multiplied by alpha, so the `exr` encoder multiplies it.

A CUDA tensor is converted to YUV on the GPU — 8- or 16-bit, RGB or RGBA, into
`yuv420p`/`yuvj420p`, `nv12`, `yuv422p`, `yuv444p`, their 10-bit forms and
`p010` — by kernels that write the bytes the CPU path writes, so a CUDA tensor
and the same pixels as a CPU tensor give the same file, NVENC and software
encoders alike. NVENC gets the frame without leaving the GPU; a software encoder
gets only the YUV planes back (half the bytes of RGB at 4:2:0), downloaded on
nelux's own copy stream into page-locked frames while `encode_frame` returns
(at most the frames in flight + 2, plus those a frame-threaded codec holds,
and 256 MiB per encoder, released at `close()`). Other
destinations (gray, RGB, 12-bit, alpha planes) stage the tensor through the
CPU instead. The convert is queued on the current CUDA stream when
`encode_frame` is called, so anything queued on that stream afterwards (writing
into the same tensor, an NVDEC reader recycling its frame buffer) runs after
the frame has been read. Work on another stream needs the usual stream handoff.
The kernels read the tensor through its strides, so a CHW view
(`chw.permute(1, 2, 0)`) or a frame with padded rows needs no `.contiguous()`
first: nelux does not copy it either.

A packed (HWC, contiguous) CPU tensor into NVENC goes the same way: it is
uploaded as RGB and converted by those kernels, which leaves the CPU only the
upload, for the same bitstream. `encode_frame` has read the tensor when it
returns, pinned (`pin_memory()`) or not. This applies at even sizes without
resize or a non-bilinear `resize_filter`, at any size (4K `h264_nvenc`:
about 1.8 instead of 3.7 ms of CPU a frame, same fps); `uint16`/float
tensors into a 10-bit format take it with CHW and padded-row layouts
included. Other CPU frames (8-bit CHW views, float into
8 bits) convert on the CPU. If torch has not
initialised CUDA, the first such frame creates the CUDA runtime's primary
context on device 0, about 224 MiB of VRAM that stays until the process exits
(`NELUX_NVENC_CONTEXT_CACHE=0` does not free it); with CUDA torch in use it is
torch's own context and costs nothing extra.

### Parallel encoding

`encode_workers` is how many codec contexts may code at once.

- **`None` (default)** uses several only for the still-image codecs, which code
  each frame alone: the bytes are the same.
- **`1`** always codes on one context.
- **`2` or more** also codes **libx264, libx265 and libvpx-vp9** in runs of
  128 frames (64 above 2560x1440, whole GOPs with `options={"g": ...}`), side
  by side: at most 4 at once for x264 and x265 and 8 for VP9, fewer with large
  frames or few cores (one per 6 logical CPUs for x264 and x265, one per 3 for
  VP9). Under 12 logical CPUs, or 6 for VP9, that leaves one: nothing is split.
- **`2` or more** also codes **mjpeg at a bit rate** on that many threads (at
  most 16), for frames above 320x240. libavcodec's mjpeg rate control runs on one
  thread, so nelux picks each frame's quantizer itself. The bit rate
  holds on most clips, but one that alternates long easy and detailed stretches
  can come out some 20% under it, and the bytes are not those of the `ffmpeg` CLI. libavcodec overspends for
  the first 40 frames or so and this does not, so short clips come out smaller,
  at a lower quality: -37% at 24 frames, -13% at 96, the same size at 900.

```python
with VideoEncoder("out.mp4", codec="libx265", width=1920, height=1080, fps=24,
                  cq=22, encode_workers=4) as enc:
    ...
```

This uses idle cores; it does not make the codec cheaper. A frame takes 10 to
30% more CPU time (mjpeg about 50%), so it helps one encode on a free machine
and not several encodes that already share the cores.

What splitting costs in the file, on 900 frames of 720p film:

| Codec | Rate control | Size | PSNR-Y | First 10 frames of a run |
|-------|--------------|------|--------|--------------------------|
| libvpx-vp9 | `cq=30` | same | same | same |
| libx265 | `cq=24` | +7% | -0.07 dB | same |
| libx264 | `cq=22` | +5% | -0.15 dB | -0.3 dB |
| libx265 | 4 Mb/s | +6% | -0.18 dB | -1.8 dB |
| libx264 | 4 Mb/s | -3% | -0.55 dB | -1.4 dB |
| libvpx-vp9 | 4 Mb/s | -9% | -0.38 dB | -3.9 dB |

At a bit rate every run starts its rate control afresh, hence the dips: prefer
`cq` with `encode_workers`. It also takes up to 3 GiB for waiting frames and
the extra contexts, and `close()` has more
queued frames to finish, also after an exception.

Clips of one run or less come out unchanged (x264: unless a scene cut falls on
frame 128 exactly), and the output does not depend on the number of workers, as
long as there are at least two. These options keep one context: `threads`, `flags`,
`maxrate`, `minrate`, `bufsize`, `rc-lookahead`, `lag-in-frames`,
`intra-refresh`, `x264-params`, `x265-params`, `tune=zerolatency`,
`deadline=realtime` and others that size the threads, tie frames together or
ask for low delay. NVENC and the remaining codecs ignore `encode_workers`.

### Encoder Tuning Knobs (opt-in; defaults unchanged)

Defaults are kept: libx264/libx265 `medium`, NVENC `p4` (balanced), PNG stills
`compression_level=1` + `pred=up`, JPEG standard Huffman tables. Each knob
below is opt-in via `preset`/`options` and never flips a default:

```python
# x264 veryfast + lookahead for lower latency at a small quality cost.
# Default medium is kept; pass this only when you want the trade.
with VideoEncoder("out.mp4", codec="libx264", width=1920, height=1080,
                  fps=30.0, preset="veryfast",
                  options={"rc-lookahead": "20"}) as enc:
    ...

# NVENC: p4 is the default and stays. Pin another preset explicitly if needed:
with VideoEncoder("out.mp4", codec="h264_nvenc", preset="p7", ...) as enc:
    ...  # p1 fastest … p7 slowest/best; omit preset for p4

# PNG stills default to level 1 + up (fast lossless). Smaller file, slower
# encode — opt in per call:
with VideoEncoder("still.png", codec="png", width=640, height=360,
                  pixel_format="rgb24",
                  options={"compression_level": "6"}) as enc:
    enc.encode_frame(frame)

# JPEG quality: q:v=2 opt-in (matches ffmpeg -q:v 2). The yuvj444p +
# qmin/flags/global_quality recipe above stays the lossless-ish default path.
with VideoEncoder("frames_%08d.jpg", codec="mjpeg", width=640, height=360,
                  pixel_format="yuvj444p",
                  options={"qmin": "2", "qmax": "2",
                           "flags": "+qscale", "global_quality": "160"}) as enc:
    ...
```

### Image Sequences and Single Images

The output extension selects the `image2` muxer for PNG and JPEG. A `%d`
pattern in the path writes one file per `encode_frame` call; FFmpeg's default
sequence number starts at 1:

```python
with VideoEncoder("frames_%08d.png", codec="png", width=640, height=360,
                  pixel_format="rgb24") as encoder:
    for frame in frames:  # H×W×3 uint8 RGB
        encoder.encode_frame(frame)
# frames_00000001.png, frames_00000002.png, ...
```

The files are created and written by background writer threads, so the
encoder does not wait on each file's open and close. Every file is complete
once `close()` (or the `with` block) returns; a file that cannot be written
is logged and the rest are still written.

PNG can preserve 16-bit RGB data. Pass an HWC `torch.uint16` frame with
`pixel_format="rgb48be"`; requesting `rgb48le` can fall back to 8-bit
`rgb24`, since the PNG encoder accepts big-endian 16-bit RGB.
For single-channel depth maps, pass an HW `torch.uint16` frame with
`pixel_format="gray16be"`; `VideoReader(..., color_format="gray")` preserves
the samples exactly when no resize is requested.

```python
with VideoEncoder("depth_%08d.png", codec="png", width=640, height=360,
                  pixel_format="rgb48be") as encoder:
    encoder.encode_frame(rgb16)
```

For JPEG, use `codec="mjpeg"` and `pixel_format="yuvj444p"` to retain full
chroma resolution. The options below match FFmpeg's `-qmin 1 -q:v 1` quality
setting. Image2 JPEG output uses the BT.601 color matrix at every resolution,
including HD frames:

```python
with VideoEncoder("frames_%08d.jpg", codec="mjpeg", width=640, height=360,
                  pixel_format="yuvj444p",
                  options={"qmin": "1", "flags": "+qscale",
                           "global_quality": "118"}) as encoder:
    for frame in frames:
        encoder.encode_frame(frame)
```

To write one still image, use a plain `still.png` or `still.jpg` path and
encode exactly one frame. Still images can report `total_frames=0` in header
metadata; `get_frame_count()`, `frame_at(0)`, and integer indexing resolve the
actual one-frame count.

Plain still paths encode synchronously without starting the video worker pool.
For those paths, PNG defaults to fast lossless compression
(`compression_level=1`, `pred=up`); nearly incompressible RGB stills use
stored PNG blocks to avoid costly compression attempts. JPEG defaults to one
codec thread with standard Huffman tables. Explicit compression/filter
`options` disable PNG's content-based choice and override the defaults.
Numbered sequences keep the throughput-oriented worker pipeline. To favor a
smaller still PNG over encode speed, pass a higher `compression_level`.

### With Context Manager

```python
with VideoEncoder("output.mp4", width=1920, height=1080, fps=30.0) as encoder:
    for frame in frames:
        encoder.encode_frame(frame)
# Automatically closed
```

Outside a `with` block, `close()` must be called explicitly — it flushes the
encoder and writes the trailers, and a file left unclosed is unplayable.
`encoder.is_hardware_encoder` reports whether the chosen codec resolved to a
hardware encoder (NVENC).

When torch's CUDA context on device 0 is live (any CUDA tensor,
`torch.cuda.init()`, a CUDA decoder), an NVENC encoder runs in it, on a CUDA
stream of its own: no second context, nothing kept after `close()`. An encoder
whose CPU RGB frames will take the GPU convert (even size, `resize`
off) creates that context at open and runs in it too, rather than
next to it. Otherwise an NVENC encoder runs on a CUDA context of its own. When it closes, that
context is kept for the next NVENC encoder instead of being destroyed, so one
encoder per short clip does not pay to create and destroy one every time
(about 50 ms: a 30-frame 1080p `h264_nvenc` clip takes ~139 ms instead of
~190 ms, the bitstream unchanged). Encoders open at the same time each get
their own, and one at most stays idle, holding ~220 MiB of VRAM and ~390 MB of
committed memory until the process exits. An encoder that raised keeps none.
Set `NELUX_NVENC_CONTEXT_CACHE=0` before the first NVENC encoder to free each
context with its encoder. (The CUDA runtime's primary context, which CPU
frames into NVENC create when torch has not, is separate and stays; see
[Accepted Input Frames](#accepted-input-frames).)

### Creating Encoder from Reader

```python
reader = VideoReader("input.mp4")

# The reader's size and frame rate; anything else as for VideoEncoder
with reader.create_encoder("output.mp4") as encoder:
    for frame in reader:
        # Process frame
        processed = some_filter(frame)
        encoder.encode_frame(processed)
```

`create_encoder(output_path=None, *, format="mp4", **options)` passes `options`
to `VideoEncoder`; a `width`, `height` or `fps` among them replaces the reader's.
The source's pixel format, primaries, transfer and HDR metadata are not taken
over. For an HDR source (PQ or HLG, BT.2020) whose frames you encode without
tone-mapping, name them yourself, or the file plays flat and dull:
`create_encoder(path, codec="libx265", pixel_format="yuv420p10le",
options={"colorspace": "bt2020nc", "color_primaries": "bt2020", "color_trc":
"smpte2084"})`. `nelux.transcode` keeps them.

### Audio / Subtitle Passthrough

For video and audio already downloaded as separate files, use `merge_streams`:

```python
import torch
import nelux

nelux.merge_streams("video_only.mp4", "audio_only.m4a", "merged.mp4")
```

This copies the primary video and audio streams into the container named by
the output extension. It does not decode or re-encode either stream. Each
input's stream start time is normalized to zero; packet spacing, frame rate,
and stream tags are preserved. The completed file replaces the output
only after the container trailer is written. The source codecs must both fit
the destination container (for example, H.264 + AAC in MP4 or VP9 + Opus in
WebM); an incompatible codec raises an error naming it. Use `VideoEncoder`
when transcoding is needed.

`merge_streams` is for local file paths and copies one video and one audio
stream. It does not select alternate tracks, subtitles, or trim ranges. An
empty selected track or packets without timestamps raise an error before the
output is replaced.

`add_passthrough` copies (or transcodes) audio and subtitle streams from a
source file into the encoded output, with an optional `[start, end)` trim.

```python
encoder.add_passthrough(
    source: str,                     # file to copy audio/subtitle streams from
    audio: bool = True,              # copy audio streams
    subtitles: bool = True,          # copy subtitle streams
    start: float = 0.0,              # trim window start (seconds), rebased to t=0
    end: Optional[float] = None,     # trim window end (seconds); None = source end
    allow_transcode: bool = True,    # re-encode streams the container can't stream-copy
)
```

Returns a list with one dict per requested audio/subtitle stream of the
source: `index`, `type` (`"audio"`/`"subtitle"`), `codec` and `mode`
(`"copy"`, `"transcode"` or `"skipped"`). A `"skipped"` stream is not in
the output; the encode still succeeds, so check it when a missing track matters.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `source` | `str` | Required | File to copy audio/subtitle streams from |
| `audio` | `bool` | `True` | Copy audio streams |
| `subtitles` | `bool` | `True` | Copy subtitle streams |
| `start` | `float` | `0.0` | Trim window start in seconds; copied streams rebase to `t=0` |
| `end` | `float` | `None` | Trim window end in seconds (`None` = to source end) |
| `allow_transcode` | `bool` | `True` | Re-encode streams the output container cannot stream-copy (e.g. AAC→WebM, Opus/FLAC/TrueHD→MOV, SubRip→MP4) instead of dropping them |

**Rules:**
- Must be called **before** the first `encode_frame`. Calling it afterward raises `RuntimeError`.
- Only **one** passthrough source per encoder; a second call raises `RuntimeError`.
- Match the `[start, end)` window to the video frames you actually push.
- MOV audio from Opus, Vorbis, FLAC, or TrueHD sources is encoded as AAC. MOV rejects or writes an incompatible direct copy despite its codec query reporting support; `allow_transcode=False` omits that audio.
- `start` must be finite and nonnegative. `end` must be finite and at least `start`; use `None` for no end point.

```python
import torch
from nelux import VideoReader

reader = VideoReader("input.mp4")

# Copy all audio + subtitle streams unchanged:
with reader.create_encoder("output.mp4") as encoder:
    encoder.add_passthrough("input.mp4")
    for frame in reader:
        encoder.encode_frame(frame)

# Trim 2..6s, keep audio only, rebased to t=0:
reader.set_range(2.0, 6.0)                 # both float → seconds
with reader.create_encoder("clip.mp4") as encoder:
    encoder.add_passthrough("input.mp4", audio=True, subtitles=False,
                            start=2.0, end=6.0)
    for frame in reader:
        encoder.encode_frame(frame)
```

### Transcoding

`nelux.transcode(source, output_path=None, *, format="mp4", start=0.0, end=None,
audio=True, subtitles=True, allow_transcode=True, **encoder_options)` re-encodes
a file's video without the RGB round trip of a `VideoReader` -> `encode_frame`
loop. That loop converts every decoded frame to RGB and the encoder converts it
back; `transcode` decodes the source (on NVDEC for NVENC, see below) and hands
each frame to the codec as it came out of the decoder, or through one
libswscale pass when the encoder needs another pixel format, range or
colorspace (yuv420p -> ProRes' yuv422p10le, for example). The output is the stream `ffmpeg -i source -c:v <codec> <same options>`
writes (without `encode_workers`): identical packets for libx264 (at a fixed `threads`), utvideo, ffv1,
prores_ks and rawvideo in the tests.

```python
import nelux

nelux.transcode("input.mp4", "output.mp4", codec="libx264", preset="veryfast",
                options={"crf": "23"})

# 2..6 s into ProRes, audio copied and trimmed to match
nelux.transcode("input.mp4", "clip.mov", codec="prores_ks", start=2.0, end=6.0)

encoded = nelux.transcode("input.mp4", None, format="mkv", codec="ffv1")
```

- `encoder_options` are `VideoEncoder` keywords. They default to the source's
  displayed size and frame rate, its pixel format when the codec takes it (else the
  one the ffmpeg CLI's format negotiation picks among the codec's: a pal8 source
  counts as opaque, ties go to the first in FFmpeg's pixel-format order, so DPX
  is big-endian; NVENC excepted, below),
  and its colour tags,
  chroma location and sample aspect ratio. Anything you pass wins; `options`
  entries are merged over the source's tags. A `pixel_format` the codec does
  not take becomes the closest one it does, as with the CLI's `-pix_fmt`
  (`strict=True` raises instead); the colour tags are for that one.
- The colour tags are the container's. When it has some and leaves others
  open, the first frame's are taken, as the CLI takes them, and HDR10 metadata
  comes from there too unless the container has it.
- Colour tags follow the CLI's format negotiation where the output's format
  is in another colour model than the source's: an RGB or gray output is
  full range with the RGB matrix (gray none), a YUV output from an RGB or
  gray source has no matrix (swscale's default converts) and the encoder's
  first range (limited for libx264 and prores_ks, full for mjpeg, none for
  rawvideo). The source's matrix and range carry over only between YUV
  formats, and from gray into the same gray format (an untagged one is full
  range). Primaries and transfer always carry over.
- Limited-range gray stays as it is only where a reader learns that it is
  limited: H.264, HEVC and AV1, and other codecs in Matroska, MXF or y4m. In
  the rest (PNG, TIFF, JPEG 2000, avi, mp4, ...) gray is read as full range,
  so its samples are expanded to that. The CLI writes them unchanged, washed
  out.
- As in the CLI, a YUV output keeps the source's matrix also where the output
  cannot say so and its readers assume another. JPEG, WebP, TIFF, JPEG 2000,
  VP8, y4m and MPEG-4 in avi are read as BT.601, so greens and reds of a BT.709 or
  BT.2020 source shift: pass `options={"colorspace": "bt470bg"}` to convert
  it. DNxHD/DNxHR is always read as BT.709: pass `options={"colorspace":
  "bt709"}` for a BT.601 (SD) source. Only a `colorspace` or `color_range` you
  pass yourself warns when the output cannot carry it, as with `VideoEncoder`.
- Limited-range gray (monochrome HEVC, AV1) converted to another format is
  expanded to that format's range, and a `grayf32le` output is 0.0 for black
  to 1.0 for white. The CLI's scaler reads every gray frame as full range and
  writes float gray in 16..235, so both come out washed out there.
- YUV with a matrix libswscale has no coefficients for (YCgCo, ICtCp,
  constant-luminance or chroma-derived BT.2020, ...) keeps its components and
  its tag between YUV formats. Into RGB or another matrix it raises
  `ValueError`: decode it with `VideoReader` instead.
- Alpha is stored the way the format defines it: colour is premultiplied into
  EXR, and an EXR source is un-premultiplied into PNG, as in the CLI.
- Into NVENC, the format is picked among those nelux can upload as CUDA
  frames: an RGB source takes bgr0 where the CLI takes gbrp (lossless 4:4:4,
  which NVENC is only given from system memory), so it is coded 4:2:0 as
  `-pix_fmt bgr0` codes it. Pass `pixel_format="yuv444p"` for 4:4:4. A
  `pixel_format` NVENC does not take is replaced as `VideoEncoder` replaces it
  (`yuv420p10le` by `p010le`), an RGB one always by 4:2:0. `h264_nvenc` codes a
  deeper source in 8 bits, since few GPUs code 10-bit H.264: pass
  `pixel_format="p010le"` on one that does.
- The frame rate is the one the CLI gives its encoder, exactly: the source's
  (`av_guess_frame_rate`: 1199/40 stays 1199/40, a phone's 5400000/179267
  stays that), the nearest one mpeg1video/mpeg2video list, bounded to 65535
  for MPEG-4, and 25 fps for a source without one into a format without
  timestamps. `fps=` replaces it, read as `VideoEncoder` reads it.
- Each frame keeps its source time, counted from where the source starts and
  rounded to ticks of 1/fps, so a
  variable-frame-rate source keeps its timing and stays in sync with the copied
  audio; a constant-rate one gets 0, 1, 2, ... ticks. As with the CLI, the
  source starts with its earliest stream, also one that is not copied, and
  before 0 too (an MPEG-TS counts only the video stream, from its first
  packet even when that one cannot be decoded, and the copied tracks, as the
  CLI counts it). So when the audio begins before the first
  frame (an MKV or phone MP4 often leads with it), the video starts that much
  later, with the audio copied or not; either way the tracks keep their source
  offset, wherever the source's timestamps start. Copied packets before that
  start (an AAC priming packet, the second of pre-roll that a stream-copy cut
  such as `ffmpeg -ss 10 -i in.mp4 -c copy` leaves behind its edit list) keep
  their negative times, as the CLI's do, and the muxer hides them again (an
  edit list in mp4/mov). Copied audio is retimed into the output's time base
  in samples, as the CLI's muxer does it. Each frame carries the stream's
  sample aspect ratio (the container's when it has one), as the CLI's
  decoder gives it, which ffv1 codes into its slice headers. With `start`, the output
  starts with the first frame or copied packet from there. Which frames are kept, on which tick and for how long is
  decided as in the CLI's `vfr` mode (mp4, mkv, webm, ...): a frame that
  starts before the next free tick but ends after it is moved onto it, one
  that ends 0.6 tick or more before it is dropped (counted in a warning),
  one 0.6 tick or more past it moves the next free tick to its own, and each
  frame's duration reaches its packet. So a source whose timestamps wobble
  (a capture clock) keeps the frames the CLI keeps. Formats that carry no
  timestamps (y4m, raw `.h264`/`.hevc`, numbered image sequences, ...) take
  the CLI's `cfr` mode instead, as it picks it for them: every tick gets a
  frame, so a frame that ends more than 1.1 ticks before the next free one
  is dropped, gaps are filled by repeating frames (the first frame over the
  time the source's audio leads it, and the last frame at the end as the CLI
  repeats it), and a variable-frame-rate source plays at its own speed
  (`vscfr` for a source of one stream: no repeats in front of a late first
  frame). avi keeps `vfr`, as in the CLI.
- A timestamp splice (joined MPEG-TS or HLS segments: a jump of over 10 s, or
  a step back of over 0.1 s) is corrected as the CLI corrects it: the track that shows it
  first carries on where it was heading, and the other tracks take the same
  offset, so the copied audio stays with the video across the splice (the
  CLI's packets and times). A smaller step back, where joined segments
  overlap by a frame or two, is no splice: the frames that end before the
  next free tick are dropped, as the CLI drops them. Re-encoded audio (AAC into WebM, say) is joined
  sample to sample instead, so each splice can move it by up to an audio
  frame against the video.
- A source with a display rotation (phone video) is turned upright with the
  filters the CLI's autorotate inserts (transpose, hflip/vflip, rotate), so the
  output is the size `VideoReader` shows, with the CLI's frames and no
  rotation left on the stream. A quarter turn swaps the width and height
  (`width`/`height` default to the turned size) and the sample aspect ratio.
  As in the CLI's graph, the filters end in the encoder's format, so the
  frames are converted once, where the CLI converts them: in front of a
  transpose for a 4:2:2 or 4:1:1 source (transpose takes neither), in front
  of the flips for an RGB one. The encoder's default format is the one that
  graph settles on (ffv1 keeps a turned 4:2:2 source in 4:4:4, libsvtav1
  takes it in 10-bit 4:2:0), as the CLI's is. A rotated source decodes on
  the CPU, also into NVENC.
- `start`/`end` are seconds on the source's timestamps; frames from `start` up
  to, not including, `end` are encoded, and the same values trim the
  passthrough audio and subtitles (see above).
- Into `h264_nvenc` / `hevc_nvenc`, a source NVDEC decodes exactly (H.264,
  HEVC, VP8 or VP9 in 8-bit 4:2:0, HEVC or VP9 in 10-bit 4:2:0, or HEVC 8-bit
  4:4:4, encoded in that format) is decoded on the GPU, on the encoder's own
  CUDA device, and its frames reach NVENC without a copy to the CPU: `ffmpeg -hwaccel cuda
  -hwaccel_output_format cuda`. Other sources decode on the CPU and the
  encoder uploads them, among them AV1 (FFmpeg decodes it with libdav1d,
  which has no NVDEC path, the CLI too), H.264 High 10 (no NVDEC up to
  Ada decodes it) and 4:2:0 VP8/VP9 at an odd width or height (NVDEC hands
  those out at its even surface size, and at an odd height with the chroma a
  row off where FFmpeg points at it). Both routes give the CLI's bitstream;
  at 1080p the NVDEC route costs about 0.3 ms of CPU a frame, the CPU route
  about 3.8 ms.
  QSV encoders take system-memory frames like a software encoder. Other
  hardware encoders (AMF, Vulkan, D3D12) are refused.
- A source that changes size mid-stream is scaled to the first size (bicubic,
  vf_scale's default).
- HDR10 metadata (mastering display, content light level) and the ambient
  viewing environment reach the encoder and the container as with the CLI,
  taken from the first frame of a PQ, HLG or BT.2020 source. Not when
  `options` name other primaries or another transfer. Other frame side data
  (captions, Dolby Vision, HDR10+) is not carried over.
- Called on the main thread, it stops on Ctrl+C between two frames (it
  checks every 100 ms) with `KeyboardInterrupt`, and the output is closed with the frames coded so
  far, as a `VideoReader` -> `encode_frame` loop stops.
- Not supported, raising `ValueError`: hardware encoders other than NVENC and
  QSV (AMF, Vulkan, D3D12, ...), `resize`/`resize_filter`, a `width`/`height`
  other than the source's, a single-image output path, and pixel formats
  libswscale cannot write (pal8). Use a `VideoReader` -> `encode_frame` loop
  for those.

On a 300-frame 1080p h264 clip into libx264 veryfast crf 23, this runs at the
ffmpeg CLI's wall time (610-616 ms against the loop's 643-653 ms) with about 5-8
ms less CPU per frame than the loop, and it skips the loop's lossy RGB step:
+1.8 dB luma PSNR against the source for libx264 at the same crf, +9.5 dB for
prores_ks.

---

## Logging

Control NeLux's logging verbosity.

```python
import nelux
from nelux import LogLevel

# Available log levels
LogLevel.trace     # Most verbose
LogLevel.debug     # Debug information
LogLevel.info      # General info (default)
LogLevel.warn      # Warnings only
LogLevel.error     # Errors only
LogLevel.critical  # Critical errors only
LogLevel.off       # Disable logging

# Set log level
nelux.set_log_level(LogLevel.debug)  # Enable debug output
nelux.set_log_level(LogLevel.off)    # Silence all output
```

---

## Module Attributes and Helpers

```python
import nelux

nelux.__version__        # str:  Library version (e.g., "0.28.0")
nelux.__cuda_support__   # bool: True if CUDA/NVDEC support is compiled in
nelux.__torch_abi__      # str:  oldest torch this wheel runs under (stable ABI), "2.14"
nelux.__ffmpeg_version__ # str:  FFmpeg loaded at runtime, e.g. "9.0.2-tas"
```

```python
from nelux import (probe, get_available_encoders, get_nvenc_encoders,
                   diagnose_runtime_dlls)

probe("video.mp4")        # dict: decode-free metadata (see probe() above)
get_available_encoders()  # [{"name", "long_name", "is_hardware"}, ...]
get_nvenc_encoders()      # NVENC-only subset of the above
diagnose_runtime_dlls()   # Windows: report runtime DLLs that failed to load

reader.supported_codecs() # list[str]: decoders the linked libavcodec provides
```

### Describing Encoders, Pixel Formats, Filters and Muxers

What the bundled FFmpeg offers, read from its own tables. Nothing is opened, so
these are cheap and `h264_nvenc` is described on a machine without a GPU; each
returns `None` for a name the build does not have.

```python
import nelux

enc = nelux.describe_encoder("libx264")
enc["pixel_formats"]      # ["yuv420p", "yuvj420p", "yuv422p", ..., "gray10le"]
enc["default_bit_rate"]   # 0: what bit_rate=0 encodes with (libx264: CRF)
enc["is_hardware"]        # False
enc["options"][0]
# {"name": "preset", "help": "Set the encoding preset (cf. x264 --fullhelp)",
#  "type": "string", "min": 0.0, "max": 0.0, "default": "medium",
#  "constants": [], "private": True}

nelux.describe_pixel_format("yuv422p10le")
# {"name": "yuv422p10le", "bits": 10, "components": 3, "is_rgb": False,
#  "is_gray": False, "has_alpha": False, "is_hwaccel": False, "chroma": "422",
#  "full_range_default": False}

nelux.describe_filter("scale")
# {"name": "scale", "description": "...", "inputs": 1, "outputs": 1,
#  "video_inputs": 1, "video_outputs": 1, "is_hardware": False,
#  "options": ["w", "width", "h", "height", "flags", ...]}
nelux.get_available_filters()   # ["addroi", ..., "scale", ...]: one video in, one out

nelux.describe_muxer("out.mkv")  # by short name ("matroska"), else by file name
# {"name": "matroska", "long_name": "Matroska", "extensions": ["mkv"],
#  "options": ["reserve_index_space", "cues_to_front", ...]}
```

- `describe_encoder`: `options` holds every AVOption that applies to encoding
  video, the encoder's own first (`"private": True`), then the generic
  `AVCodecContext` ones (`b`, `g`, `bf`, `flags`, `colorspace`, ...). `type` is
  one of `int`, `int64`, `uint`, `uint64`, `float`, `double`, `string`, `bool`,
  `flags`, `rational`, `dict`, `binary`, `duration`, `image_size`, `video_rate`,
  `pixel_fmt`, `sample_fmt`, `color`, `chlayout`, `other`. `default` is a string
  (the constant's name where the value has one, as `"p4"` for NVENC's preset) or
  `None`. `constants` are the named values the option accepts. `pixel_formats`
  leaves out hardware surface formats (`cuda`, `vaapi`, ...) and is empty when
  the codec lists none, which means any. These are exactly the keys
  `VideoEncoder(options=..., strict=True)` accepts.
- `describe_pixel_format`: `bits` is the deepest component; `chroma` is `"420"`,
  `"422"`, `"444"`, `"411"`, `"410"`, `"440"`, or `""` for RGB, gray and
  everything else; `full_range_default` is True for the `yuvj*` formats.
- `describe_filter`: `inputs` / `outputs` count the pads the filter declares, and
  are `-1` when it declares none and creates them from its arguments (`concat`'s
  inputs, `split`'s outputs). `is_hardware` is True for a filter that needs a
  hardware device or works on hardware surfaces (`hwupload`, `*_cuda`,
  `*_vaapi`, `*_qsv`, `*_vulkan`, `*_opencl`, `*_npp`).
- `describe_muxer`: `options` are the muxer's own options followed by the
  generic format options that apply to writing: the keys `muxer_options`
  accepts.

---

## Complete Example: ML Inference Pipeline

```python
from nelux import VideoReader, VideoEncoder
import torch

def process_video(input_path: str, output_path: str, model):
    """Process video through ML model with optimal performance."""
    
    # Open reader with NVDEC if available
    reader = VideoReader(
        input_path,
        decode_accelerator="nvdec" if torch.cuda.is_available() else "cpu"
    )
    
    # Start prefetching for smooth inference
    reader.start_prefetch(buffer_size=16)
    
    # Create matching encoder
    with reader.create_encoder(output_path) as encoder:
        for frame in reader:
            # Frame is already on GPU if using NVDEC
            result = model(frame.unsqueeze(0))
            processed = postprocess(result)
            
            # Move to CPU for encoding if needed
            if processed.device.type == 'cuda':
                processed = processed.cpu()
            
            encoder.encode_frame(processed)

    reader.stop_prefetch()
    print(f"Processed {reader.total_frames} frames")

# Batch processing with reconfigure
def batch_process(video_paths: list, model):
    """Process multiple videos efficiently using reconfigure."""
    
    reader = VideoReader(video_paths[0])
    reader.start_prefetch()
    
    for i, path in enumerate(video_paths):
        if i > 0:
            reader.reconfigure(path)  # Fast switch to new file
        
        for frame in reader:
            result = model(frame)
            # ...
    
    reader.stop_prefetch()
```

---

## Troubleshooting

### FFmpeg Not Found
Released wheels bundle FFmpeg next to the extension module, so this should not
happen on a `pip install nelux`. When it does:

- Check `nelux.__ffmpeg_version__`. The expected value is the one pinned in
  `tools/ffmpeg.lock` (`9.0.2-tas`). `'unknown'` means one of two things: the
  built extension predates the attribute (rebuild it), or — on Windows — no
  FFmpeg could be loaded at all, which the extension reports as `'unknown'`
  rather than killing the interpreter mid-import. Any *other* string means
  another FFmpeg of the same soname was loaded into the process first — common
  on Windows, where one DLL of a given name serves every consumer in the
  process.
- On a self-built wheel, confirm it was built with
  `NELUX_BUNDLE_FFMPEG_DLLS=ON`; `python tools/verify_wheel_ffmpeg.py <wheel>`
  answers that directly.
- To force an external FFmpeg instead, call `os.add_dll_directory(...)`
  (Windows) or set `DYLD_LIBRARY_PATH` (macOS) before importing nelux. It must
  be FFmpeg 9.x — avcodec 63 / avutil 61 / avformat 63 / avfilter 12 /
  swscale 10 / swresample 7. The released Linux wheel cannot be overridden this
  way: `auditwheel` renames the vendored libraries to `libavcodec-<hash>.so.63`
  and rewrites the extension's `DT_NEEDED` to match, so `LD_LIBRARY_PATH` is
  never consulted for the plain soname. Use a wheel built with
  `NELUX_BUNDLE_FFMPEG_DLLS=OFF` if you need to supply your own.

### CUDA Not Available
- Check `nelux.__cuda_support__` is `True`
- Verify CUDA drivers are installed
- Ensure you installed the CUDA-enabled wheel

### Slow Decoding
- Try `decode_accelerator="nvdec"` for GPU decode
- Use `start_prefetch()` to buffer frames
- Increase `num_threads` for CPU decode

### Memory Issues
- Reduce `prefetch_size` if memory constrained
- Use `force_8bit=True` to reduce frame size
- Process frames in batches rather than loading all at once
- `NELUX_NVENC_CONTEXT_CACHE=0` frees the ~220 MiB of VRAM the last NVENC
  encoder's own CUDA context keeps after it closes, in a process where torch
  has not started CUDA (see
  [With Context Manager](#with-context-manager))
