#include "VideoEncoder.hpp"
#include "VideoReader.hpp"
#include "Transcode.hpp"
#include "Introspection.hpp"
#include <spdlog/spdlog.h>
#include "StreamMuxer.hpp"
#include "AudioDecoder.hpp"
#include "ImageCodec.hpp"
#include "ImageDecode.hpp"
#include "JpegCodec.hpp"
#include <cerrno>
#include <optional>
#include <utility>
#include <variant>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>
#include <TensorCaster.hpp>

#ifdef NELUX_ENABLE_CUDA
#include <CudaStream.hpp>
#endif

extern "C"
{
#include <libavutil/avutil.h>
}

#ifdef _WIN32
#include <excpt.h>  // EXCEPTION_EXECUTE_HANDLER, for loadedFFmpegVersion() below
#endif

namespace py = pybind11;
#define PYBIND11_DETAILED_ERROR_MESSAGES
#ifndef NELUX_TORCH_ABI
#define NELUX_TORCH_ABI "unknown"
#endif

// Helper function to convert string to Backend enum
Backend backendFromString(const std::string& backend_str)
{
    if (backend_str == "pytorch")
    {
        return Backend::PyTorch;
    }
    else if (backend_str == "numpy")
    {
        return Backend::NumPy;
    }
    else
    {
        throw std::invalid_argument("Invalid backend: '" + backend_str +
                                    "'. Must be 'pytorch' or 'numpy'.");
    }
}

namespace
{
// One end of a range, resolved to either a frame index or a time in seconds.
struct RangeEndpoint
{
    bool isFrame = true;
    int frame = 0;
    double seconds = 0.0;
};

// int -> frame index; float or "H:MM:SS[.ms]" string -> seconds. numpy scalars
// are accepted too: np.float64 subclasses Python float, and np.int64 exposes
// __index__ even though it is not an int subclass.
RangeEndpoint parseRangeEndpoint(py::handle o)
{
    if (py::isinstance<py::str>(o))
        return {false, 0, neluxParseTimecode(o.cast<std::string>())};
    if (py::isinstance<py::float_>(o))
        return {false, 0, o.cast<double>()};
    // bool passes PyIndex_Check, and True-as-frame-1 is never what anyone meant.
    if (!py::isinstance<py::bool_>(o) && PyIndex_Check(o.ptr()))
    {
        py::object idx = py::reinterpret_steal<py::object>(PyNumber_Index(o.ptr()));
        if (!idx)
            throw py::error_already_set();
        return {true, idx.cast<int>(), 0.0};
    }
    throw std::invalid_argument(
        "Range bounds must be an int (frame index), a float (seconds) or a "
        "\"H:MM:SS\" timecode string, got " +
        py::cast<std::string>(py::str(py::type::handle_of(o).attr("__name__"))) + ".");
}

// Resolve one (start, end) pair, enforcing that both ends use the same units.
std::pair<RangeEndpoint, RangeEndpoint> parseRangePair(py::handle pair,
                                                       const std::string& where)
{
    if (!py::isinstance<py::list>(pair) && !py::isinstance<py::tuple>(pair))
        throw std::invalid_argument(where + "expected a (start, end) list or tuple.");
    auto seq = py::reinterpret_borrow<py::sequence>(pair);
    if (py::len(seq) != 2)
        throw std::invalid_argument(where + "expected exactly 2 elements, got " +
                                    std::to_string(py::len(seq)) + ".");
    RangeEndpoint a = parseRangeEndpoint(seq[0]);
    RangeEndpoint b = parseRangeEndpoint(seq[1]);
    if (a.isFrame != b.isFrame)
        throw std::invalid_argument(
            where + "start and end must use the same units -- both frame indices "
                    "(int) or both times (float seconds / timecode string).");
    return {a, b};
}

// Apply a sequence of (start, end) pairs as the reader's segment list. The whole
// list must use one unit; mixing frame-based and time-based segments is an error
// because the two are bounded by different machinery inside the reader.
void applyRangeSequence(VideoReader& self, py::handle seq)
{
    std::vector<std::pair<int, int>> framePairs;
    std::vector<std::pair<double, double>> secondPairs;
    bool haveUnits = false;
    bool byFrames = false;
    size_t i = 0;

    for (py::handle item : seq)
    {
        const std::string where = "segment " + std::to_string(i) + ": ";
        auto [a, b] = parseRangePair(item, where);
        if (!haveUnits)
        {
            haveUnits = true;
            byFrames = a.isFrame;
        }
        else if (byFrames != a.isFrame)
            throw std::invalid_argument(
                where + "every segment must use the same units -- either frame "
                        "indices (int) throughout or times (float seconds / timecode "
                        "string) throughout.");

        if (a.isFrame)
            framePairs.emplace_back(a.frame, b.frame);
        else
            secondPairs.emplace_back(a.seconds, b.seconds);
        ++i;
    }

    if (!haveUnits)
        throw std::invalid_argument(
            "set_ranges requires at least one (start, end) pair; use clear_ranges() to "
            "iterate the whole file.");

    if (byFrames)
        self.setRangesByFrames(framePairs);
    else
        self.setRangesByTimestamps(secondPairs);
}

// True when the argument looks like a list OF pairs rather than a single pair,
// which is how __call__ tells reader([(0, 10), (20, 30)]) from reader([0, 10]).
bool looksLikeSegmentList(py::handle seq)
{
    if (py::len(seq) == 0)
        return false;
    py::object first = py::reinterpret_borrow<py::sequence>(seq)[0];
    return py::isinstance<py::list>(first) || py::isinstance<py::tuple>(first);
}

// The version string is read at module init, and every FFmpeg import here is
// delay-loaded, so this one call is what decides whether `import nelux` needs
// avutil present at all. When the loader cannot resolve it (an FFmpeg-less
// install, or a wheel built with NELUX_BUNDLE_FFMPEG_DLLS=OFF and no FFmpeg on
// the search path) the MSVC delay-load helper raises a Win32 SEH exception
// instead of returning, and CPython does not translate that into an ImportError:
// the interpreter dies inside PyInit__nelux with no traceback, so none of the
// Python-level diagnostics in nelux/__init__.py can run and the module cannot
// even be imported to be inspected. Catch it and degrade to "unknown", which
// __init__.py already tolerates. Kept in its own function with nothing to
// unwind, which is what __try requires.
const char* loadedFFmpegVersion()
{
#ifdef _WIN32
    __try
    {
        return av_version_info();
    }
    __except (EXCEPTION_EXECUTE_HANDLER)
    {
        return "unknown";
    }
#else
    return av_version_info();
#endif
}
} // namespace

PYBIND11_MODULE(_nelux, m)
{
    // torch is imported first (nelux/__init__.py); cache its tensor type.
    nelux::python::initTensorInterop();
    nelux::python::registerTorchErrorTranslator();
    // Bytes are decoded in place, which their immutability allows; the argument
    // holds them until the call returns. Paths are read by the decoder's threads.
    m.def("_decode_jpegs_cuda", [](const std::vector<std::variant<py::bytes, std::filesystem::path>>& encoded,
                                   const std::vector<std::optional<std::array<int, 4>>>& regions, int device,
                                   nelux::ImageCodecCache& cache) {
        std::vector<nelux::EncodedImage> sources;
        sources.reserve(encoded.size());
        for (const auto& source : encoded) {
            if (const auto* bytes = std::get_if<py::bytes>(&source))
                sources.push_back({{PyBytes_AS_STRING(bytes->ptr()), static_cast<size_t>(PyBytes_GET_SIZE(bytes->ptr()))}, std::nullopt});
            else
                sources.push_back({{}, std::get<std::filesystem::path>(source)});
        }
        try {
            py::gil_scoped_release release;
            return nelux::decodeJpegsCUDA(sources, regions, device, cache);
        } catch (const nelux::FileReadError& error) {
            // The OSError subclass that open() would raise.
            const py::str name(py::cast(error.path));
            errno = error.code ? error.code : EIO;
            PyErr_SetFromErrnoWithFilenameObject(PyExc_OSError, name.ptr());
            throw py::error_already_set();
        }
    });
    m.def("_decode_image_cpu", [](std::optional<py::bytes> encoded, const std::string& source, int channels, bool force8Bit) {
        std::optional<std::string> data;
        if (encoded) data = std::string(*encoded);
        py::gil_scoped_release release;
        return nelux::decodeImageCPU(data, source, channels, force8Bit);
    });
    m.def("_encode_jpeg_cuda", &nelux::encodeJpegCUDA, py::call_guard<py::gil_scoped_release>());
    m.def("_encode_jpeg_cpu", &nelux::encodeJpegCPU, py::call_guard<py::gil_scoped_release>());
    // Test hook (tests/test_nvenc_context_cache.py): which CUDA device, if
    // any, is idle for the next NVENC encoder.
    m.def("_nvenc_idle_device", &nelux::Encoder::idleHardwareDeviceId);
    // Test hook (tests/test_simd_rgb_to_yuv.py, tests/test_simd_rgb_to_rgb.py):
    // one encode-side RGBToAutoConverter pass over a packed RGB buffer into
    // any destination, with its AVX2 kernels allowed or not. Returns the
    // destination's visible bytes, tightly packed, and whether a kernel ran.
    m.def("_convert_rgb_to_yuv", [](const py::bytes& src, const std::string& srcFmt,
                                    const std::string& dstFmt, int width, int height,
                                    int colorspace, int colorRange, bool simd, int align) {
        const AVPixelFormat srcPixFmt = av_get_pix_fmt(srcFmt.c_str());
        const AVPixelFormat dstPixFmt = av_get_pix_fmt(dstFmt.c_str());
        if (srcPixFmt == AV_PIX_FMT_NONE || dstPixFmt == AV_PIX_FMT_NONE)
            throw std::invalid_argument("unknown pixel format");
        std::string input = src;
        if (static_cast<int>(input.size()) !=
            av_image_get_buffer_size(srcPixFmt, width, height, 1))
            throw std::invalid_argument("source size does not match format and geometry");

        nelux::Frame frame;
        frame.get()->format = dstPixFmt;
        frame.get()->width = width;
        frame.get()->height = height;
        frame.allocateBuffer(align);
        nelux::conversion::cpu::RGBToAutoConverter converter(
            width, height, dstPixFmt, static_cast<AVColorSpace>(colorspace),
            static_cast<AVColorRange>(colorRange));
        converter.setSimdEnabled(simd);
        {
            py::gil_scoped_release release;
            converter.convert(frame, input.data(), srcPixFmt);
        }

        std::string out(av_image_get_buffer_size(dstPixFmt, width, height, 1), '\0');
        av_image_copy_to_buffer(reinterpret_cast<uint8_t*>(out.data()),
                                static_cast<int>(out.size()), frame.get()->data,
                                frame.get()->linesize, dstPixFmt, width, height, 1);
        return py::make_tuple(py::bytes(out), converter.usesSimd());
    });
    // Test hook: encode_frame's row loader on one [H, W, 3|4] CPU tensor, as
    // packed uint8. Returns None for a dtype or layout it does not read.
    m.def("_load_rows_u8", [](const nelux::Tensor& frame, bool simd) -> py::object {
        nelux::conversion::cpu::RowSource rows;
        if (!nelux::rowSourceFor(frame, rows))
            return py::none();
        const int h = static_cast<int>(frame.size(0));
        const int w = static_cast<int>(frame.size(1));
        nelux::Tensor out = nelux::empty({h, w, rows.channels}, nelux::kUInt8);
        {
            py::gil_scoped_release release;
            const ptrdiff_t stride = static_cast<ptrdiff_t>(w) * rows.channels;
            if (simd)
                nelux::conversion::cpu::loadRowsU8(rows, w, 0, h, out.data_ptr<uint8_t>(), stride);
            else
                nelux::conversion::cpu::loadRowsU8Reference(rows, w, 0, h,
                                                            out.data_ptr<uint8_t>(), stride);
        }
        return py::cast(out);
    });
    // Test hook: the same for a 10-16-bit destination, as packed uint16.
    m.def("_load_rows_u16", [](const nelux::Tensor& frame, bool simd) -> py::object {
        nelux::conversion::cpu::RowSource rows;
        if (!nelux::rowSourceFor(frame, rows) ||
            rows.type == nelux::conversion::cpu::SampleType::U8)
            return py::none();
        const int h = static_cast<int>(frame.size(0));
        const int w = static_cast<int>(frame.size(1));
        nelux::Tensor out = nelux::empty({h, w, rows.channels}, nelux::kUInt16);
        {
            py::gil_scoped_release release;
            auto* dst = static_cast<uint8_t*>(out.data_ptr());
            const ptrdiff_t stride = static_cast<ptrdiff_t>(w) * rows.channels * 2;
            if (simd)
                nelux::conversion::cpu::loadRowsU16(rows, w, 0, h, dst, stride);
            else
                nelux::conversion::cpu::loadRowsU16Reference(rows, w, 0, h, dst, stride);
        }
        return py::cast(out);
    });
#ifdef NELUX_ENABLE_CUDA
    // Test hook (tests/test_cuda_encode_exact.py): the exact CUDA kernels'
    // float narrowing alone on a contiguous 1-D CUDA float32 / float16 /
    // bfloat16 tensor, as the 8- or 16-bit samples they read, in uint16.
    m.def("_narrow_cuda_samples", [](const nelux::Tensor& x, int bits) {
        using nelux::backends::cuda::ExactElement;
        ExactElement element;
        switch (x.scalar_type())
        {
        case nelux::kFloat32:  element = ExactElement::Float32;  break;
        case nelux::kFloat16:  element = ExactElement::Float16;  break;
        case nelux::kBFloat16: element = ExactElement::BFloat16; break;
        default: throw std::invalid_argument("expected float32, float16 or bfloat16");
        }
        if (!x.is_cuda() || x.dim() != 1 || !x.is_contiguous())
            throw std::invalid_argument("expected a contiguous 1-D CUDA tensor");
        nelux::Tensor out = nelux::empty({x.numel()}, x.options().dtype(nelux::kUInt16));
        const cudaError_t err = nelux::backends::cuda::RgbToYuvExactNarrow(
            element, bits, x.data_ptr(), x.numel(), static_cast<uint16_t*>(out.data_ptr()),
            nelux::currentCudaStream(static_cast<int>(x.device().index())));
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("narrow failed: ") + cudaGetErrorString(err));
        return out;
    });
#else
    // Bound in every build, so the stub's module surface is one list.
    m.def("_narrow_cuda_samples", [](const nelux::Tensor&, int) -> nelux::Tensor {
        throw std::runtime_error("nelux was built without CUDA");
    });
#endif
    py::class_<nelux::ImageCodecCache>(m, "_ImageCodecCache")
        .def(py::init<>())
        .def("clear", &nelux::ImageCodecCache::clear, py::call_guard<py::gil_scoped_release>())
        .def("lanes", &nelux::ImageCodecCache::lanes); // Test hook.
    py::class_<nelux::AudioDecoder>(m, "_AudioDecoder")
        .def(py::init<const std::string&, int, int, int, int>(),
             py::call_guard<py::gil_scoped_release>())
        .def("samples", &nelux::AudioDecoder::samples, py::call_guard<py::gil_scoped_release>())
        .def("metadata", &nelux::AudioDecoder::metadata, py::call_guard<py::gil_scoped_release>())
        .def("close", &nelux::AudioDecoder::close, py::call_guard<py::gil_scoped_release>());
    m.doc() = "nelux – lightspeed video decoding into tensors";
    m.attr("__version__") = "0.28.0";
    m.attr("__torch_abi__") = NELUX_TORCH_ABI;

    // Identity of the FFmpeg actually loaded into this process, not the one we
    // compiled against. Wheels bundle the TAS-FFMPEG build, which is tagged
    // --extra-version=tas, so this reads "9.0.2-tas" and no distro, gyan or
    // BtbN build can forge it. A different string means some other FFmpeg won
    // the load — on Windows that is a real possibility, since a DLL of the same
    // name already in the process serves everyone. Reads "unknown" when no
    // FFmpeg can be loaded at all (see loadedFFmpegVersion).
    m.attr("__ffmpeg_version__") = loadedFFmpegVersion();

    // Expose CUDA build status
#ifdef NELUX_ENABLE_CUDA
    m.attr("__cuda_support__") = true;
#else
    m.attr("__cuda_support__") = false;
#endif

    m.attr("__all__") =
        py::make_tuple("__version__", "__torch_abi__", "__cuda_support__",
                       "__ffmpeg_version__", "VideoReader", "VideoEncoder",
                       "set_log_level", "LogLevel");
    py::enum_<spdlog::level::level_enum>(m, "LogLevel")
        .value("trace", spdlog::level::trace)
        .value("debug", spdlog::level::debug)
        .value("info", spdlog::level::info)
        .value("warn", spdlog::level::warn)
        .value("error", spdlog::level::err)
        .value("critical", spdlog::level::critical)
        .value("off", spdlog::level::off)
        .export_values();

    m.def("set_log_level", &nelux::Logger::set_level, "Set the logging level for Nelux",
          py::arg("level"));
    // ---------- VideoReader -----------
    py::class_<nelux::IndexedDecoder::Index, std::shared_ptr<nelux::IndexedDecoder::Index>>(m, "FrameIndex")
        .def_property_readonly("num_frames", [](const nelux::IndexedDecoder::Index& index) {
            return index.pts.size();
        })
        .def_property_readonly("duration_seconds", [](const nelux::IndexedDecoder::Index& index) {
            return index.timing.empty() ? 0.0 : index.timing.back().first + index.timing.back().second - index.timing.front().first;
        });

    py::class_<VideoReader, std::shared_ptr<VideoReader>>(m, "VideoReader")
        .def(py::init(
                 [](const std::string& input_path, int num_threads, bool force_8bit,
                    const std::string& backend, const std::string& decode_accelerator,
                    int cuda_device_index,
                    std::optional<std::pair<int, int>> resize, bool prefetch,
                    std::optional<int> convert_workers,
                    const std::string& color_format,
                    const std::string& resize_filter, bool motion_vectors, std::optional<int> stream_index)
                 {
                     if (stream_index.has_value() && *stream_index < 0)
                         throw std::invalid_argument("stream_index must be non-negative or None");
                     int rw = 0, rh = 0;
                     if (resize.has_value())
                     {
                         rw = resize->first;
                         rh = resize->second;
                         if (rw <= 0 || rh <= 0)
                         {
                             throw std::invalid_argument(
                                 "resize must be a (width, height) tuple with both "
                                 "values > 0, or None to disable");
                         }
                     }
                     int cw = -1;  // sentinel: keep auto-tuned default
                     if (convert_workers.has_value())
                     {
                         cw = *convert_workers;
                         if (cw < 0)
                         {
                             throw std::invalid_argument(
                                 "convert_workers must be a non-negative int "
                                 "(0 = single-thread fallback) or None to use the "
                                 "auto-tuned default");
                         }
                     }
                     // Opening a reader is milliseconds of pure FFmpeg work
                     // (avformat_open_input + find_stream_info + avcodec_open2,
                     // ~4.7 ms for a 1080p mp4) with no Python involvement, so
                     // holding the GIL across it stalls every other thread in
                     // the process. Arguments are already unpacked to C++ types
                     // above; the exception translation on the way out
                     // re-acquires the GIL by itself.
                     py::gil_scoped_release release;
                     return std::make_shared<VideoReader>(
                         input_path, num_threads, force_8bit,
                         backendFromString(backend), decode_accelerator,
                         cuda_device_index, rw, rh, prefetch, cw, color_format,
                         resize_filter, motion_vectors, stream_index.value_or(-1));
                 }),
             py::arg("input_path"),
             py::arg("num_threads") = 0,
             py::arg("force_8bit") = false, py::arg("backend") = "pytorch",
             py::arg("decode_accelerator") = "cpu", py::arg("cuda_device_index") = 0,
             py::arg("resize") = py::none(), py::arg("prefetch") = false,
             py::arg("convert_workers") = py::none(),
             py::arg("color_format") = "rgb",
             py::arg("resize_filter") = "bilinear",
             py::arg("motion_vectors") = false, py::arg("stream_index") = py::none(),
             R"doc(Open a video file for reading.

Args:
    input_path (str): Path to the video file.
    num_threads (int, optional): Number of threads for decoding. 0 = ffmpeg auto-detect
        (default; matches torchcodec semantics). Pass a positive integer to pin.
    force_8bit (bool, optional): Force 8-bit output regardless of source bit depth. Defaults to False.
    backend (str, optional): Output backend type. Either "pytorch" (default) or "numpy".
        - "pytorch": Returns frames as torch.Tensor
        - "numpy": Returns frames as numpy.ndarray (preserving dtype, e.g., uint8)
    decode_accelerator (str, optional): Decode acceleration type. Either "cpu" (default) or "nvdec".
        - "cpu": Software decoding on CPU (default)
        - "nvdec": NVIDIA hardware decoding via NVDEC. Frames remain on GPU as CUDA tensors.
    cuda_device_index (int, optional): CUDA device index for NVDEC. Defaults to 0.
    resize (tuple[int, int], optional): Decoder-side resize target as (width, height).
        When set, frames are scaled during decode:
        - CPU path: libswscale performs the resize in the conversion step.
        - NVDEC path: the cuvid decoder's "resize=WxH" option scales on the GPU.
        properties.width/height, width/height, and returned frame shapes all reflect
        the resized dimensions. Pass None (default) to disable.
        Batch decoding uses the same resize configuration.
    prefetch (bool, optional): If True, decode frames in a background thread.
        Default False: producer/consumer queue handoff costs ~2.5x more than the
        parallelism saves at typical decode speeds. Enable only for workloads where
        per-frame consumer work is heavy enough to amortize the queue cost.
    convert_workers (int | None, optional): Override the convert worker pool size
        (YUV→RGB libswscale parallelism). None (default) uses min(hw_concurrency, 16)
        for max throughput. Pass an explicit positive int to pin the pool size;
        pass 0 to disable the worker pool entirely (single-threaded convert, polite
        mode that matches torchcodec's CPU footprint at the cost of fanout fps).
        Smaller values lower CPU usage with a corresponding fps drop.
    color_format (str, optional): Output color format. "rgb" (default) returns a
        3-channel HWC RGB frame; "gray" (aliases: "grayscale", "l") returns a
        single-channel HWC luma frame (shape H×W×1): a YUV source's own luma
        expanded to full range, an RGB source weighted with BT.601; "rgba"
        returns a 4-channel HWC frame carrying the source alpha plane (ProRes
        4444 / 4444 XQ, PNG, WebP, HEVC with an alpha layer, or VP8/VP9 in
        WebM/Matroska marked alpha_mode=1). Alpha is straight: ProRes stores it
        that way, and a frame
        flagged as premultiplied (OpenEXR) is divided by it. A source without an
        alpha plane yields a fully opaque one, matching
        ``ffmpeg -pix_fmt rgba``. Both "gray" and "rgba" are CPU-decode only
        (decode_accelerator="cpu"), including batch decoding.
    resize_filter (str, optional): libswscale scaling kernel used for the
        decoder-side resize. Only takes effect when resize is set. Accepts the
        same scaler names as ffmpeg's -sws_flags: "fast_bilinear", "bilinear"
        (default), "bicubic", "experimental", "neighbor", "area", "bicublin",
        "gauss", "sinc", "lanczos", "spline". Cost scales with the kernel's tap
        count (bilinear < bicubic < lanczos); the choice only affects spatial
        rescaling, never the color conversion. CPU-decode only — the NVDEC path
        scales with cuvid's own hardware scaler and rejects a non-default value.
    motion_vectors (bool, optional): Enable per-frame motion-vector export.
        Defaults to False. When False, the decoder skips libavcodec's motion-
        vector side-data construction — a real decode-time cost that grows with
        resolution (~+25% throughput at 4K) — and read_frame_with_motion_vectors()
        (the single motion-vector reader) raises a clear error. Set True to use it.
        Enabling it never changes the decoded pixels, only whether motion vectors
        are available. CPU-decode only: combining motion_vectors=True with
        decode_accelerator='nvdec' is rejected, since NVDEC does not export MVs.
)doc")
        .def("read_frame", &VideoReader::readFrame,
             "Decode and return the next frame as a H×W×3 array (tensor or ndarray "
             "based on backend).")
        .def("read_frame_with_motion_vectors", &VideoReader::readFrameWithMotionVectors,
             "Decode the next frame and return (frame, motion_vectors), where "
             "motion_vectors is a list of per-block dicts. The single motion-"
             "vector reader; requires motion_vectors=True at construction. Read "
             "the last frame's type separately via the frame_type property.")
        .def_property_readonly("frame_type", &VideoReader::getFrameType,
             "Frame type for the last decoded frame: I, P, B, or empty if unknown.")
        .def_property_readonly("properties", &VideoReader::getProperties)
        .def_property_readonly("width", &VideoReader::getWidth)
        .def_property_readonly("height", &VideoReader::getHeight)
        .def_property_readonly(
            "channels", &VideoReader::getChannels,
            "Channels in a decoded frame, following color_format: 3 for 'rgb', "
            "4 for 'rgba', 1 for 'gray'.")
        .def_property_readonly("fps", &VideoReader::getFps)
        .def_property_readonly("min_fps", &VideoReader::getMinFps)
        .def_property_readonly("max_fps", &VideoReader::getMaxFps)
        .def_property_readonly("duration", &VideoReader::getDuration)
        .def_property_readonly("total_frames", &VideoReader::getTotalFrames)
        .def_property_readonly("pixel_format", &VideoReader::getPixelFormat)
        .def_property_readonly("has_audio", &VideoReader::getHasAudio)
        .def_property_readonly("bit_depth", &VideoReader::getBitDepth)
        .def_property_readonly("aspect_ratio", &VideoReader::getAspectRatio)
        .def_property_readonly("codec", &VideoReader::getCodec)
           .def("supported_codecs", &VideoReader::supportedCodecs)
           .def("get_properties", &VideoReader::getProperties)
           .def("create_encoder", &VideoReader::createEncoder, py::arg("output_path"),
               "Create a nelux::VideoEncoder configured to this reader's video settings.")
        .def("__getitem__", &VideoReader::operator[])
        .def("__len__", &VideoReader::length)
        .def(
            "__iter__", [](VideoReader& self) -> VideoReader& { return self.iter(); },
            py::return_value_policy::reference_internal)
        .def("__next__", &VideoReader::next)
        .def("frame_at", [](VideoReader& self, py::object position)
             {
                 // Some pybind/torch combinations accept integers in the
                 // floating overload's first pass. Dispatch by numeric kind
                 // explicitly so frame_at(5) can never mean five seconds.
                 // __index__ also preserves NumPy integer-scalar support.
                 if (PyIndex_Check(position.ptr()))
                 {
                     py::object index = py::reinterpret_steal<py::object>(
                         PyNumber_Index(position.ptr()));
                     if (!index)
                         throw py::error_already_set();
                     return self.frameAt(index.cast<int>());
                 }
                 if (PyNumber_Check(position.ptr()))
                     return self.frameAt(position.cast<double>());
                 throw py::type_error("frame_at expects an integer frame index or a floating timestamp");
             }, py::arg("pos"),
             R"doc(Return a frame by integer index or floating timestamp (seconds).
Uses the secondary decoder; does not disturb iteration.)doc")
        .def("get_frame_count", &VideoReader::getFrameCount,
             "Exact decoded frame count. Lazily builds a cached presentation index.")
        .def("_get_approximate_frame_count", &VideoReader::getApproximateFrameCount)
        .def("_unsupported_matrix", &VideoReader::unsupportedMatrix)
        .def("_get_frame_index", &VideoReader::getFrameIndex)
        .def("_set_frame_index", &VideoReader::setFrameIndex)
        .def("_enable_async_frames", &VideoReader::enableAsyncFrames)
        .def("_get_sampling_stats", &VideoReader::getSamplingStats)
        .def("_decode_timed_batch", &VideoReader::decodeTimedBatch)
        .def("_decode_batch_played_at", &VideoReader::decodeBatchPlayedAt)
        .def("_decode_clips_played_at", &VideoReader::decodeClipsPlayedAt)
        .def("_get_frame_indices_played_at", &VideoReader::getFrameIndicesPlayedAt)
        .def("_get_metadata_snapshot", &VideoReader::getMetadataSnapshot)
        .def("_set_apply_rotation", &VideoReader::setApplyRotation)
        .def("_decode_batch_approximate", &VideoReader::decodeBatchApproximate)
        .def("_get_frame_timing", &VideoReader::getFrameTiming,
             "Raw presentation timestamps and durations in decoded frame order.")
        .def(
            "decode_batch", &VideoReader::decodeBatch, py::arg("indices"),
            "Decode a batch of frames at specified indices, returning [B,H,W,C] tensor")

        .def(
            "__enter__",
            [](VideoReader& self) -> VideoReader&
            {
                self.enter();
                return self;
            },
            py::return_value_policy::reference_internal)
        .def("__exit__", &VideoReader::exit)
        .def("reset", &VideoReader::reset)
        .def("close", &VideoReader::close)
        .def("set_range", &VideoReader::setRange, py::arg("start"), py::arg("end"),
             "Set the range using either frame numbers (int) or timestamps (float).")
        .def(
            "set_range",
            [](VideoReader& self, const std::string& start, const std::string& end)
            { self.setRangeByTimestamps(neluxParseTimecode(start),
                                        neluxParseTimecode(end)); },
            py::arg("start"), py::arg("end"),
            "Set the range from \"H:MM:SS[.ms]\" timecode strings.")
        .def(
            "set_ranges",
            [](VideoReader& self, py::object ranges) { applyRangeSequence(self, ranges); },
            py::arg("ranges"),
            R"doc(Restrict iteration to several in/out segments, played back in order.

Takes a sequence of (start, end) pairs with an EXCLUSIVE end, in one unit:

    reader.set_ranges([(0, 1000), (5000, 6000)])                     # frames
    reader.set_ranges([(0.0, 7200.0), (10800.0, 14400.0)])           # seconds
    reader.set_ranges([("0:00:00", "2:00:00"), ("3:00:00", "4:00:00")])  # timecode

Segments must be ascending and non-overlapping; a segment may start exactly
where the previous one ends. Mixing frame indices and times, in one pair or
across the list, raises ValueError.

Iterating then yields every segment's frames back to back. Use
``iter_segments()`` to get ``(segment_index, frame)`` tuples, or read
``current_segment`` after pulling a frame.

Both frame and time ranges use [start, end): adjacent segments never repeat a
boundary frame. Times are presentation timestamps relative to the first decoded
frame; missing or decreasing timestamps raise RuntimeError. Frame ranges count
decoded frames, including on VFR inputs. Skipped portions are decoded forward,
so large gaps cost decode time. Negative indices require a separate full decode
to locate the real end of the stream.
)doc")
        .def("clear_ranges", &VideoReader::clearRanges,
             "Drop every configured range so iteration covers the whole file.")
        .def_property_readonly(
            "ranges", &VideoReader::getRanges,
            R"doc(Configured segments as a list of (start, end) tuples (read-only).

Frame segments report the exclusive end that was passed in; time segments report
seconds. Empty when no range is set.)doc")
        .def_property_readonly(
            "current_segment", &VideoReader::getCurrentSegment,
            R"doc(Index of the segment the last emitted frame came from (read-only).

-1 when no range is configured. Read it straight after pulling a frame;
iter_segments() wraps this into (segment_index, frame) tuples.)doc")
        .def(
            "__call__",
            [](VideoReader& self, py::object arg) -> VideoReader&
            {
                if (py::isinstance<py::list>(arg) || py::isinstance<py::tuple>(arg))
                {
                    // A sequence of pairs is a segment list; a flat pair is the
                    // single range this call has always accepted.
                    if (looksLikeSegmentList(arg))
                    {
                        applyRangeSequence(self, arg);
                        return self;
                    }
                    // Flat pair: ints => frames, floats/timecode strings => seconds.
                    auto [start, end] = parseRangePair(arg, "range: ");
                    if (start.isFrame)
                        self.setRangeByFrames(start.frame, end.frame);
                    else
                        self.setRangeByTimestamps(start.seconds, end.seconds);
                }
                else
                {
                    throw std::runtime_error(
                        "Argument must be a list or tuple of two elements");
                }
                return self;
            },
            py::return_value_policy::reference_internal)
        // -------------------
        // Prefetch Control API
        // -------------------
        .def(
            "start_prefetch", &VideoReader::startPrefetch, py::arg("buffer_size") = 16,
            py::arg("start_immediately") = true,
            R"doc(Start background frame prefetching for improved iteration performance.

Prefetching decodes frames in a background thread, filling a buffer.
When iterating, frames are returned from the buffer for near-zero latency.
This is especially useful for ML pipelines where the GPU is busy with
inference while the CPU can be decoding the next frames.

Args:
    buffer_size (int, optional): Number of frames to buffer ahead. Default is 16.
        Larger values use more memory but provide more tolerance for variable
        processing times. Recommended: 8-32 for typical ML pipelines.
    start_immediately (bool, optional): If True (default), start the background
        decode thread immediately. If False, prefetching starts on first frame access.

Example:
    >>> reader = VideoReader("video.mp4")
    >>> reader.start_prefetch(buffer_size=16)  # Start buffering
    >>> for frame in reader:  # Frames returned near-instantly from buffer
    ...     result = model.inference(frame)
    >>> reader.stop_prefetch()
)doc")
        .def("stop_prefetch", &VideoReader::stopPrefetch,
             R"doc(Stop background prefetching and clear the buffer.

Call this when:
- Switching to random access mode (frame_at)
- Done iterating and want to free resources
- Need to seek to a different position
)doc")
        .def_property_readonly(
            "prefetch_buffered", &VideoReader::getPrefetchBufferedCount,
            "Number of frames currently in the prefetch buffer (read-only)")
        .def_property_readonly(
            "is_prefetching", &VideoReader::isPrefetching,
            "True if the background prefetch thread is currently running (read-only)")
        .def_property_readonly(
            "prefetch_size", &VideoReader::getPrefetchSize,
            "Maximum number of frames that can be buffered (read-only)")

        // -------------------
        // Decoder Reconfiguration API
        // -------------------
        .def("reconfigure", &VideoReader::reconfigure, py::arg("file_path"),
             R"doc(Reconfigure the reader to use a new video file.

This method reuses the existing decoder instance for a different file,
which is significantly faster than creating a new VideoReader (10-50x speedup).

After reconfiguration:
- All video properties are updated to reflect the new file
- The output dtype follows the new file's bit depth (up to 8 bits -> uint8,
  more, 32-bit float included -> uint16), unless force_8bit was set
- Frame iterator is reset to the beginning
- Prefetch buffer is cleared and restarted
- Any set ranges are cleared

This is especially useful for batch processing workflows where you need to
process many video files with similar properties.

Args:
    file_path (str): Path to the new video file.

Raises:
    RuntimeError: If the new file cannot be opened or decoded, or if its bit
        depth is not one the reader supports (the same depths the constructor
        accepts). The reader is CLOSED when reconfigure raises: the decoder has
        already switched by then, so the reader cannot be left describing one
        file while buffered for another. Build a new VideoReader to recover.

Example:
    >>> reader = VideoReader("video1.mp4")
    >>> # Process video1...
    >>> reader.reconfigure("video2.mp4")  # ~10-50x faster than creating new reader
    >>> # Process video2...
)doc")
        .def_property_readonly("file_path", &VideoReader::getFilePath,
                               "Path to the currently loaded video file (read-only)");

    // ---------- nelux::VideoEncoder -----------
    py::class_<nelux::VideoEncoder, std::shared_ptr<nelux::VideoEncoder>>(
        m, "VideoEncoder")
        .def(py::init(
                 [](const std::string& output_path,
                    std::optional<std::string> codec,
                    std::optional<int> width, std::optional<int> height,
                    std::optional<int> bit_rate, std::optional<double> fps,
                    py::object preset, std::optional<int> cq,
                    std::optional<std::string> pixel_format,
                    std::optional<std::map<std::string, std::string>> options,
                    bool resize, const std::string& resize_filter,
                    std::optional<std::map<std::string, std::string>> muxer_options,
                    std::optional<std::string> filters,
                    bool strict, std::optional<int> encode_workers,
                    bool memory_output, py::object destination,
                    std::optional<std::pair<int, int>> frame_rate,
                    std::optional<std::map<std::string, std::string>> decoded_frames,
                    std::string source_side_data)
                 {
                     // Dispatch `preset` on Python type: int → existing 1..N
                     // mapping table per codec; str → forwarded straight to
                     // av_dict_set("preset", ...); None → encoder picks default.
                     std::optional<int> presetInt;
                     std::optional<std::string> presetStr;
                     if (!preset.is_none())
                     {
                         try
                         {
                             presetInt = preset.cast<int>();
                         }
                         catch (const py::cast_error&)
                         {
                             try
                             {
                                 presetStr = preset.cast<std::string>();
                             }
                             catch (const py::cast_error&)
                             {
                                 throw std::invalid_argument(
                                     "preset must be int, str, or None");
                             }
                         }
                     }

                     std::map<std::string, std::string> extraOptions;
                     if (options.has_value())
                         extraOptions = std::move(*options);

                     return std::make_shared<nelux::VideoEncoder>(
                         output_path, codec, width, height, bit_rate, fps,
                         presetInt, cq, pixel_format, presetStr,
                         std::move(extraOptions), resize, resize_filter, memory_output,
                         std::move(destination), frame_rate,
                         muxer_options ? std::move(*muxer_options)
                                       : std::map<std::string, std::string>{},
                         strict, std::move(filters), encode_workers,
                         std::move(decoded_frames), std::move(source_side_data));
                 }),
             py::arg("output_path"), py::arg("codec") = py::none(),
             py::arg("width") = py::none(), py::arg("height") = py::none(),
             py::arg("bit_rate") = py::none(), py::arg("fps") = py::none(),
             py::arg("preset") = py::none(),
             py::arg("cq") = py::none(), py::arg("pixel_format") = py::none(),
             py::arg("options") = py::none(),
             py::arg("resize") = false,
             py::arg("resize_filter") = "bilinear",
             py::arg("muxer_options") = py::none(),
             py::arg("filters") = py::none(),
             py::arg("strict") = false,
             py::arg("encode_workers") = py::none(),
             py::arg("_memory_output") = false,
             py::arg("_destination") = py::none(),
             py::arg("_frame_rate") = py::none(),
             py::arg("_decoded_frames") = py::none(),
             py::arg("_source_side_data") = "",
             R"doc(Create a video encoder.

Args:
    output_path (str): Path to the output video file.
    codec (str, optional): Video codec name. Defaults to the first of
        "libx264", "libopenh264", then the platform encoder (h264_mf on
        Windows, h264_videotoolbox on macOS) that both exists in this build
        and is known to fit the container inferred from output_path; if none
        does, the container's own default video codec (so "out.webm" gets VP9,
        "out.gif" gets gif and "out.ogv" gets VP8). Raises if the container has
        no default this build can encode, as ".ogg" and ".wav" do not.
        NVENC codecs: "h264_nvenc", "hevc_nvenc", "av1_nvenc"
    width (int, optional): Frame width. Defaults to 1920.
    height (int, optional): Frame height. Defaults to 1080.
    bit_rate (int, optional): Video bitrate in bps. Defaults to 4000000 (4 Mbps)
        unless a quality target replaces it: a crf/qp/cq/global_quality key in
        options (except on VP8, whose crf needs the rate as its ceiling), cq on
        libsvtav1, libaom-av1 or VP9, and dnxhd, which picks the DNxHR profile
        for the pixel format. Those run at the codec's own default rate, and
        so does vc2, which 4 Mb/s ruins.
        0 forces no bit rate at all, like the ffmpeg CLI without ``-b:v``: the
        codec keeps its own default rate control (libx264 and libx265 their
        CRF, mpeg4 its 200 kb/s), and ``options`` can still name one ("b",
        "crf", ...).
    fps (float, optional): Frames per second. Defaults to 30. Tagged as an
        exact rational, never rounded to an integer: NTSC abbreviations snap to
        their true fraction (23.976 -> 24000/1001, 29.97 -> 30000/1001, 47.952
        -> 48000/1001) and any other value becomes the exact fraction it
        denotes (47.96 -> 1199/25). The codec time base is the inverse of this,
        so it sets the timeline itself, not just the container tag. The one
        exception is the legacy "mpeg4" encoder, whose time base denominator
        cannot exceed 65535; a finer rate is approximated there to within
        ~1e-8 while the stream is still tagged with the exact rate.
    preset (int | str, optional): Encoding preset.
        - int: 1..N mapped through a per-codec table, low = faster throughout:
            * libx264/libx265: 1=ultrafast..9=veryslow
            * libsvtav1: 1=fastest..9=slowest (mapped to SVT 12..4, where SVT's
              own scale runs 0=slowest to 13=fastest)
            * libaom-av1: maps to cpu-used 0..8
            * NVENC: 1..7 mapped to p1..p7
        - str: passed straight through to ``av_dict_set("preset", value)``,
          accepts exact ffmpeg names ("medium", "veryfast", "p4", "8", ...).
          Use this for parity with ``ffmpeg -preset <name>``.
    cq (int, optional): Constant quality mode (0-51 / 0-63 depending on codec).
        Lower = better quality. Disables bitrate mode where required.
    pixel_format (str, optional): Output pixel format (e.g., "yuv420p", "nv12",
        "yuv444p", "gray", "gray16le"). Grayscale formats ("gray", "gray16le",
        etc.) are supported natively only by software encoders such as
        "libx264"/"libx265". A name FFmpeg does not know raises ValueError. A
        format the encoder cannot take falls back to one it can (read the
        ``pixel_format`` property for the result) unless ``strict=True``: with
        NVENC codecs to the closest the GPU codes, e.g. p010le for 10-bit
        4:2:0.
    options (dict[str, str], optional): Extra AVOption key/value pairs forwarded
        to ``avcodec_open2`` as ``av_dict_set(...)`` entries. Applied AFTER the
        built-in options (preset, crf, ...), so entries here override any of
        them. Lets you reach codec-specific knobs nelux doesn't wrap explicitly:
        ``options={"tune": "film", "x264-params": "ref=3", "cpu-used": "8"}``.
    resize (bool, optional): When True, ``encode_frame`` accepts input frames of
        any spatial size and scales them to ``width`` x ``height`` inside the
        libswscale pass the encoder already runs — one fused scale+convert, no
        separate resize stage or intermediate buffer. The input size is read
        from the first frame's shape and locked for the encode; a later frame
        with a different size raises. Input must then be an explicit HWC layout
        ([H,W,3], [H,W,4], [H,W,1] or [H,W]) — flat 1-D buffers carry no shape
        to read the size from. A CUDA tensor whose size differs from the output
        takes the CPU staging path (the fused NVENC GPU kernel converts but
        does not scale). Defaults to False: input must match ``width`` x
        ``height`` exactly, as before.
    resize_filter (str, optional): libswscale scaling kernel for the
        encoder-side resize; only takes effect when ``resize=True`` and the
        input size differs from the output. Same names as the reader's
        ``resize_filter`` / ffmpeg's ``-sws_flags``: "fast_bilinear", "bilinear"
        (default), "bicubic", "experimental", "neighbor", "area", "bicublin",
        "gauss", "sinc", "lanczos", "spline".
    muxer_options (dict[str, str], optional): AVOption key/value pairs for the
        container, what the ffmpeg CLI takes as output options:
        ``muxer_options={"movflags": "+faststart"}``. They are set when the
        encoder is constructed, so a value the option cannot take raises
        RuntimeError there. A key the muxer does not have is ignored with a
        warning, or raises under ``strict=True``. ``nelux.describe_muxer``
        lists a muxer's options.
    filters (str, optional): An ffmpeg ``-vf`` filter graph run on every frame,
        e.g. ``filters="hqdn3d,unsharp=5:5:0.8"``. It sits after the encoder's
        own RGB conversion and before the codec, so the filters see frames in
        the encoder's ``pixel_format`` (yuv420p by default), at ``width`` x
        ``height``, one per ``encode_frame`` at ``fps``, tagged with the
        encoder's matrix and range. The graph's output is what gets encoded:
        ``scale``, ``crop`` and ``pad`` change the encoded size (the ``width``
        and ``height`` properties report it, while ``encode_frame`` keeps
        taking the constructor's size) and ``fps`` changes the frame rate and
        frame count. Whatever the graph converts to in between, a format
        filter at its end returns the encoder's pixel format, and the encoder
        keeps its colour tags. Frames a filter holds back are encoded at
        ``close()``. The graph must be a simple one, one video input and one
        video output, of software filters (``nelux.get_available_filters()``,
        ``nelux.describe_filter``): a string that does not parse, an unknown
        or hardware filter, or several inputs or outputs raise ValueError from
        the constructor, a graph libavfilter cannot configure RuntimeError.
        A failure inside the graph while encoding raises from a later
        ``encode_frame`` or from ``close()``. With filters, frames are
        converted on the CPU and an NVENC encoder uploads the filtered frame,
        so a CUDA tensor is downloaded first. Not with ``resize=True`` (scale
        in the graph), and not for ``nelux.transcode``. Defaults to None.
    strict (bool, optional): When True, nothing is settled quietly: an
        ``options`` key the encoder does not have raises RuntimeError naming
        the key and the encoder, a ``muxer_options`` key the muxer does not
        have raises RuntimeError naming it, and a ``pixel_format`` the encoder
        cannot take raises RuntimeError listing the ones it takes, all from
        the constructor. Defaults to False: such keys are ignored with a
        warning and the pixel format falls back. A colour option (matrix or
        range) the file cannot carry gives a RuntimeWarning either way.
    encode_workers (int, optional): How many codec contexts may code at once.
        None uses several only for the still-image codecs, which code every
        frame alone. 1 always uses one. 2 or
        more also codes libx264, libx265 and libvpx-vp9 in runs of 128 frames
        (64 above 2560x1440), up to this many side by side (at most 4, 4 and
        8; no split under 12, 12 and 6 logical CPUs). Each run starts with a key frame, it
        takes up to 3 GiB of memory, and at a bit rate (not ``cq``)
        quality dips for a few frames after each start. Options that size the
        threads or tie frames together (``threads``, ``maxrate``,
        ``x264-params``, ...) keep one context. mjpeg at a bit rate codes on
        this many threads (at most 16) with nelux's own rate control: other
        bytes, more CPU time per frame. Below 1 raises ValueError.
        Defaults to None.
)doc")
        .def("encode_frame", &nelux::VideoEncoder::encodeFrame, py::arg("frame"),
             R"doc(Encode one video frame.

Accepts H×W×3 (RGB), H×W×4 (RGBA) or H×W / H×W×1 (grayscale), HWC. Without
``resize=True`` the size must match the encoder's ``width`` x ``height``
exactly; with it, any spatial size is accepted (locked by the first frame)
and scaled to the output size inside the convert pass.

dtype decides precision. uint8 takes the 8-bit path unchanged. When the output
``pixel_format`` stores more than 8 bits per component (ProRes' yuv422p10le /
yuva444p10le, yuv420p10le, p010, ...) a uint16 tensor is carried through at full
16-bit precision instead of being narrowed to 8 bits first, and a float tensor
in [0, 1] is scaled to the full 16-bit range rather than to 0-255. int16/int32/
int64 keep their documented 0-255 meaning.

A 4-channel frame's alpha reaches the file only if the output ``pixel_format``
has an alpha plane (``yuva444p10le`` with ProRes 4444/4444 XQ); otherwise it is
dropped, exactly as ``ffmpeg -pix_fmt rgba`` does.

A CUDA tensor that is deep or 4-channel takes the CPU staging path rather than
the zero-copy GPU convert, whose fused kernel is 8-bit RGB-only -- correctness
over throughput, so a p010 NVENC encode keeps its extra bits whichever device
the tensor came from.)doc")
        .def(
            "add_passthrough",
            [](nelux::VideoEncoder& e, const std::string& source, bool audio,
               bool subtitles, double start, std::optional<double> end,
               bool allow_transcode)
            {
                py::list streams;
                for (const auto& s : e.addPassthrough(source, audio, subtitles,
                                                      start, end.value_or(-1.0),
                                                      allow_transcode))
                {
                    py::dict d;
                    d["index"] = s.index;
                    d["type"] = s.type;
                    d["codec"] = s.codec;
                    d["mode"] = s.mode;
                    streams.append(d);
                }
                return streams;
            },
            py::arg("source"), py::arg("audio") = true,
            py::arg("subtitles") = true, py::arg("start") = 0.0,
            py::arg("end") = py::none(), py::arg("allow_transcode") = true,
            R"doc(Copy audio and/or subtitle streams from a source file into the output.

Equivalent to ffmpeg ``-c:a copy -c:s copy`` (stream copy / remux, no
re-encode). Must be called BEFORE the first ``encode_frame`` — the container
header is written on the first frame and all streams must exist by then.

The copied streams are packet-gated by ``start``/``end`` (seconds) and rebased
so ``start`` maps to output t=0, aligning with the first video frame you push.
Trim is packet-granular (cut at the nearest packet boundary), matching
``ffmpeg -c:a copy -ss``. You remain responsible for pushing only the video
frames in the desired range.

Args:
    source (str): Path to the file to copy audio/subtitle streams from.
    audio (bool): Copy audio streams. Defaults to True.
    subtitles (bool): Copy subtitle streams. Defaults to True.
    start (float): Trim start in seconds (the ``-ss`` value). Defaults to 0.
    end (float, optional): Trim end in seconds (the ``-to`` value). None =
        copy through the end of the source.
    allow_transcode (bool): When True (default), a stream whose codec cannot be
        stream-copied into the output container is decoded and re-encoded to
        the container's default codec (audio -> e.g. aac/opus; text subtitles
        -> e.g. mov_text/webvtt) instead of being dropped. Set False to force
        copy-only (drop incompatible streams), matching ffmpeg ``-c copy``.

Notes:
    With allow_transcode=False the output container must accept the source
    codec for stream copy (AAC into mp4 ok; AC3 into webm not) — incompatible
    streams are skipped with a warning. With allow_transcode=True they are
    re-encoded instead. Bitmap subtitles (PGS/DVD/DVB) cannot be turned into
    text and are always skipped (would require OCR).

    Only one passthrough source is supported per encoder: calling
    add_passthrough a second time raises RuntimeError. Pass a single source
    that carries all the audio/subtitle streams you want copied.

Returns:
    list[dict]: One entry per requested audio/subtitle stream of the source,
    in source order: ``index`` (its stream index in the source), ``type``
    (``"audio"`` or ``"subtitle"``), ``codec`` (the source codec name) and
    ``mode`` (``"copy"``, ``"transcode"`` or ``"skipped"``). A ``"skipped"``
    stream is not in the output; check for it when a missing track matters.

Example:
    >>> enc = nelux.VideoEncoder("out.mp4", codec="libx264", width=3840,
    ...                          height=2160, fps=23.98, preset="veryfast",
    ...                          cq=15, pixel_format="yuv420p")
    >>> enc.add_passthrough("input.mp4", start=0.0, end=10.0)
    >>> for f in frames:  # push only the 0-10s frames
    ...     enc.encode_frame(f)
    >>> enc.close()
)doc")
        .def("_transcode_from", &nelux::VideoEncoder::transcodeFrom,
             py::arg("source"), py::arg("start") = 0.0, py::arg("end") = -1.0,
             py::arg("gpu_decode") = true,
             R"doc(nelux.transcode's encode loop: decode ``source`` and send its
frames to this encoder without the RGB round trip. Into NVENC, H.264, HEVC,
VP8 and VP9 sources decode on NVDEC unless gpu_decode=False. Returns
``(frames sent as decoded, frames converted)``. Use nelux.transcode.)doc")
        .def("get_encoded_data", &nelux::VideoEncoder::getEncodedData)
        .def("close", &nelux::VideoEncoder::close,
             "Finalize file and flush video streams.")
        .def_property_readonly("is_hardware_encoder",
                               &nelux::VideoEncoder::isHardwareEncoder,
                               "True if using hardware-accelerated encoding (NVENC).")
        .def_property_readonly("pixel_format", &nelux::VideoEncoder::pixelFormatName,
                               "The pixel format the encoder opened with, e.g. "
                               "\"yuv420p\". Differs from the one asked for when "
                               "the encoder could not take that.")
        .def_property_readonly("width", &nelux::VideoEncoder::encodedWidth,
                               "Width of the encoded video in pixels: the "
                               "constructor's width, or the width the filters "
                               "graph delivers (scale, crop, pad).")
        .def_property_readonly("height", &nelux::VideoEncoder::encodedHeight,
                               "Height of the encoded video in pixels: the "
                               "constructor's height, or the height the filters "
                               "graph delivers (scale, crop, pad).")
        .def(
            "__enter__", [](nelux::VideoEncoder& e) -> nelux::VideoEncoder&
            { return e; }, py::return_value_policy::reference_internal)
        .def("__exit__",
             [](nelux::VideoEncoder& e, py::object, py::object, py::object)
             {
                 e.close();
                 return false;
             });

    // ---------- Module-level functions -----------
    m.def("_transcode_settings", &nelux::transcodeSettings, py::arg("source"),
          py::arg("output_path"), py::arg("codec") = py::none(),
          py::arg("pixel_format") = py::none(),
          "VideoEncoder arguments that re-encode source's video like the ffmpeg CLI "
          "(nelux.transcode).");
    m.def(
        "merge_streams",
        [](const std::string& video_source, const std::string& audio_source,
           const std::string& output)
        {
            py::gil_scoped_release release;
            nelux::mergeStreams(video_source, audio_source, output);
        },
        py::arg("video_source"), py::arg("audio_source"), py::arg("output"),
        R"doc(Copy the primary video and audio streams from separate files into one output.

The streams are interleaved without decoding or re-encoding. Their own start
timestamps are normalized to zero, preserving packet spacing for separate
downloaded tracks. Stream tags are copied, and output is replaced only
after the container trailer is successfully written. The output extension
selects the container. Incompatible codecs raise ValueError.
)doc");

    m.def(
        "probe",
        [](const std::string& path) -> py::dict
        {
            // Decode-free metadata probe: opens the container and reads stream
            // info only (no decoder, no resolution-sized buffer, no threads).
            // Returns the same dict as VideoReader.properties.
            //
            // probeFile is ~4 ms of avformat_open_input +
            // avformat_find_stream_info and touches nothing Python; only the
            // dict construction afterwards needs the GIL back.
            nelux::Decoder::VideoProperties props;
            {
                py::gil_scoped_release release;
                props = nelux::probeFile(path);
            }
            return videoPropertiesToDict(props);
        },
        py::arg("path"),
        "Read full video metadata without decoding. Returns the same dict as "
        "VideoReader.properties but skips decoder init, frame-buffer allocation, "
        "and thread startup, and avoids the process spawn an external ffprobe "
        "call pays, so it is much faster for metadata-only opens.");

    m.def(
        "get_available_encoders",
        []() -> py::list
        {
            py::list encoders;
            void* it = nullptr;
            const AVCodec* codec = nullptr;
            while ((codec = av_codec_iterate(&it)))
            {
                if (av_codec_is_encoder(codec) && codec->type == AVMEDIA_TYPE_VIDEO)
                {
                    py::dict info;
                    info["name"] = codec->name;
                    info["long_name"] = codec->long_name ? codec->long_name : "";
                    info["is_hardware"] =
                        (codec->capabilities & AV_CODEC_CAP_HARDWARE) != 0 ||
                        std::string(codec->name).find("nvenc") != std::string::npos ||
                        std::string(codec->name).find("qsv") != std::string::npos ||
                        std::string(codec->name).find("amf") != std::string::npos;
                    encoders.append(info);
                }
            }
            return encoders;
        },
        "Get a list of available video encoders with their properties.");

    m.def(
        "get_nvenc_encoders",
        []() -> py::list
        {
            py::list nvenc;
            void* it = nullptr;
            const AVCodec* codec = nullptr;
            while ((codec = av_codec_iterate(&it)))
            {
                if (av_codec_is_encoder(codec) && codec->type == AVMEDIA_TYPE_VIDEO &&
                    std::string(codec->name).find("nvenc") != std::string::npos)
                {
                    py::dict info;
                    info["name"] = codec->name;
                    info["long_name"] = codec->long_name ? codec->long_name : "";
                    nvenc.append(info);
                }
            }
            return nvenc;
        },
        "Get a list of available NVENC hardware encoders.");

    nelux::bindIntrospection(m);
}
