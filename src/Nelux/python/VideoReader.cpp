#include <spdlog/spdlog.h>
// Python/VideoReader.cpp
#include "python/VideoReader.hpp"
#include <cpu/ResizeFilter.hpp>
#include <algorithm> // For std::transform
#include <cstring> // For std::memcpy
#include <exception>
#include <iostream>
#include <cmath>
#include <cctype>
#include <limits>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <TensorCaster.hpp>

// Include CUDA decoder for ML mode support
#ifdef NELUX_ENABLE_CUDA
#include "backends/cuda/Decoder.hpp"
#endif

namespace py = pybind11;
#define CHECK_TENSOR(tensor)                                                           \
    if (!tensor.defined() || tensor.numel() == 0)                                      \
    {                                                                                  \
        throw std::runtime_error("Invalid tensor: undefined or empty");                \
    }

namespace
{
// The scaler-name -> SWS_* flag mapping lives in <cpu/ResizeFilter.hpp> so the
// encoder-side resize accepts the same vocabulary.
using nelux::conversion::cpu::swsFlagFromResizeFilter;
} // namespace

double neluxParseTimecode(const std::string& timecode)
{
    // Split on ':' -- 1 to 3 components, coarsest first: "SS[.ms]",
    // "MM:SS[.ms]" or "H:MM:SS[.ms]" (any number of hour digits).
    std::vector<std::string> parts;
    std::string cur;
    for (char c : timecode)
    {
        if (c == ':')
        {
            parts.push_back(cur);
            cur.clear();
        }
        else
            cur.push_back(c);
    }
    parts.push_back(cur);

    const std::string hint =
        "'. Expected a timecode like '0:00:00', '1:30:05.5', '90:00' or '12.5'.";
    if (parts.size() > 3)
        throw std::invalid_argument("Invalid timecode '" + timecode + hint);

    double total = 0.0;
    for (size_t i = 0; i < parts.size(); ++i)
    {
        const std::string& p = parts[i];
        if (p.empty())
            throw std::invalid_argument("Invalid timecode '" + timecode + hint);
        // Digits only, plus at most one '.' and only in the seconds component.
        size_t dots = 0;
        for (char c : p)
        {
            if (c == '.')
            {
                ++dots;
                if (dots > 1 || i + 1 != parts.size())
                    throw std::invalid_argument("Invalid timecode '" + timecode + hint);
            }
            else if (!std::isdigit(static_cast<unsigned char>(c)))
                throw std::invalid_argument("Invalid timecode '" + timecode + hint);
        }
        // Coarsest component first, so each step promotes what came before it:
        // H:MM:SS folds to ((H * 60) + MM) * 60 + SS.
        total = total * 60.0 + std::stod(p);
    }
    return total;
}

VideoReader::VideoReader(const std::string& filePath, int numThreads, bool force_8bit,
                         Backend backend, const std::string& decode_accelerator,
                         int cuda_device_index, int resizeWidth, int resizeHeight,
                         bool prefetch, int convertWorkers,
                         const std::string& color_format,
                         const std::string& resize_filter, bool motion_vectors, int stream_index)
        : decoder(nullptr), rand_decoder(nullptr), currentIndex(0), current_timestamp(0.0),
            nvdecTimestampOffset_(0.0), nvdecTimestampOffsetInitialized_(false),
      start_frame(0), end_frame(-1), start_time(-1.0), end_time(-1.0),
      filePath(filePath), numThreads(numThreads), force_8bit(force_8bit),
      backend(backend),
      decodeAccelerator(nelux::stringToDecodeAccelerator(decode_accelerator)),
      cudaDeviceIndex(cuda_device_index),
      resizeWidth_((resizeWidth > 0 && resizeHeight > 0) ? resizeWidth : 0),
      resizeHeight_((resizeWidth > 0 && resizeHeight > 0) ? resizeHeight : 0),
      prefetch(prefetch)
{
    streamIndex_ = stream_index;
    motionVectorsEnabled_ = motion_vectors;
    NELUX_INFO(
        "VideoReader constructor called with filePath: {}, decode_accelerator: {}, resize={}x{}",
        filePath, decode_accelerator, resizeWidth_, resizeHeight_);

    // Motion-vector export is a CPU-decode feature: NVDEC/cuvid does not produce
    // AV_FRAME_DATA_MOTION_VECTORS side-data, so reject the combination up front
    // rather than silently returning empty vectors (mirrors the grayscale+nvdec
    // and resize_filter+nvdec rejections below).
    if (motion_vectors && decodeAccelerator == nelux::DecodeAccelerator::NVDEC)
        throw std::invalid_argument(
            "motion_vectors=True is only supported with decode_accelerator='cpu'; "
            "the NVDEC decode path does not export motion vectors.");

    if (numThreads > std::thread::hardware_concurrency())
        throw std::invalid_argument(
            "Number of threads cannot exceed hardware concurrency");

    if ((resizeWidth > 0) != (resizeHeight > 0))
        throw std::invalid_argument(
            "resize must be a (width, height) pair with both > 0, or (0, 0) to disable");

    // Resolve the output color format. "rgb" (default) = 3-channel HWC RGB;
    // "gray"/"grayscale" = single-channel HWC luma; "rgba" = 4-channel HWC with
    // the source alpha plane (ProRes 4444/4444 XQ, VP9/PNG with alpha; an opaque
    // plane is synthesised when the source has none, exactly as
    // `ffmpeg -pix_fmt rgba` does). Both non-RGB formats are CPU-decode
    // features: the NVDEC fused-convert kernels only emit RGB, so reject the
    // combination up front rather than silently returning RGB.
    {
        std::string cf = color_format;
        std::transform(cf.begin(), cf.end(), cf.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        if (cf == "rgb" || cf == "rgb24" || cf.empty())
            outChannels_ = 3;
        else if (cf == "gray" || cf == "grey" || cf == "grayscale" ||
                 cf == "greyscale" || cf == "gray8" || cf == "l")
            outChannels_ = 1;
        else if (cf == "rgba" || cf == "rgb32" || cf == "rgba64")
            outChannels_ = 4;
        else
            throw std::invalid_argument(
                "Unknown color_format: '" + color_format +
                "'. Valid options: 'rgb' (aliases: 'rgb24'), 'gray' (aliases: "
                "'grey', 'grayscale', 'greyscale', 'gray8', 'l') and 'rgba' "
                "(aliases: 'rgb32', 'rgba64').");
    }
    if (outChannels_ != 3 && decodeAccelerator == nelux::DecodeAccelerator::NVDEC)
        throw std::invalid_argument(
            "color_format='" + color_format +
            "' is only supported with decode_accelerator='cpu'; "
            "NVDEC decode outputs RGB.");

    // Resolve the scaling kernel. resize_filter selects the libswscale scaler
    // used for the decoder-side resize on the CPU path. NVDEC scales with
    // cuvid's own internal hardware scaler, which is not swscale and exposes no
    // algorithm knob — so a non-default filter with nvdec is rejected up front
    // rather than silently ignored (mirrors the grayscale+nvdec rejection).
    resizeFilter_ = swsFlagFromResizeFilter(resize_filter);
    if (resizeFilter_ != SWS_BILINEAR &&
        decodeAccelerator == nelux::DecodeAccelerator::NVDEC)
        throw std::invalid_argument(
            "resize_filter is only supported with decode_accelerator='cpu'; the "
            "NVDEC path scales via cuvid's internal hardware scaler, which cannot "
            "select a swscale algorithm. Use the default 'bilinear' with nvdec.");

    try
    {
        nelux::Device torchDevice =
            (decodeAccelerator == nelux::DecodeAccelerator::NVDEC)
                ? nelux::Device(nelux::kCUDA, cuda_device_index)
                : nelux::Device(nelux::kCPU);

        // Main sequential decoder. NVDEC failures are surfaced as hard errors
        // rather than silently downgraded to CPU: the caller explicitly asked
        // for hardware decode and silent fallback has historically masked
        // configuration mistakes (wrong device, missing codec support, etc.).
        // Set decode_accelerator='cpu' explicitly to opt into software decode.
        const bool syncMode =
            !prefetch && decodeAccelerator == nelux::DecodeAccelerator::CPU;
        // The channel count is passed into createDecoder so the CPU decoder
        // configures it before the producer thread can start (avoids a race on
        // the channel count when prefetch=true). It is only ever non-3 on the
        // CPU path (NVDEC + gray/rgba is rejected above).
        decoder = nelux::createDecoder(
            filePath, numThreads, decodeAccelerator, cuda_device_index,
            resizeWidth_, resizeHeight_, syncMode, outChannels_, resizeFilter_,
            motionVectorsEnabled_, force_8bit, convertWorkers, streamIndex_);
        NELUX_INFO("Main decoder created successfully with accelerator: {}",
                   decode_accelerator);

        // Random-access decoder is now lazy-loaded in ensureRandDecoder()

        properties = decoder->getVideoProperties();

        // Always use HWC format with native dtype (uint8/int16):
        // - No BCHW conversion
        // - No floating point conversion
        // - Native bit depth preserved
        nelux::Dtype torchDataType = findTypeFromBitDepth();
        tensor = nelux::empty(
            {properties.height, properties.width, outChannels_},
            nelux::TensorOptions().dtype(torchDataType).device(torchDevice));
        CHECK_TENSOR(tensor);
        
        NELUX_INFO("VideoReader initialized with HWC format, dtype={}", 
                   torchDataType == nelux::kUInt8 ? "UInt8" : "UInt16");
    }
    catch (const std::exception& ex)
    {
        NELUX_ERROR("Exception in VideoReader constructor: {}", ex.what());
        throw;
    }
}

void VideoReader::close()
{
    NELUX_INFO("Closing VideoReader");

    // Teardown is thread joins and FFmpeg frees: stopping the producer, joining
    // up to min(hw_concurrency,16) convert workers, then avcodec_free_context
    // (which joins libavcodec's own frame threads) and avformat_close_input.
    // Measured ~6.8 ms for a 1080p reader — all of it with no Python state
    // involved, so the GIL is dead weight that stalls every other thread. The
    // release is guarded because this also runs from ~VideoReader, which can
    // fire from a non-Python thread or during interpreter finalisation.
    //
    // Swap the owners out AND tear them down under the lifecycle lock, in one
    // critical section.
    //
    // Doing only the swap under the lock is not enough. Every other operation
    // reaches its FFmpeg contexts through that lock, so releasing it before
    // Decoder::close() lets a waiting seek acquire the lock and drive contexts
    // that this thread is in the middle of freeing. Holding it across teardown
    // makes the exclusion total: whoever is waiting acquires the lock only
    // after teardown has finished, finds a null member and raises.
    //
    // The cost is that close() waits for whatever is in flight, which is the
    // semantics callers expect. The GIL is dropped for all of it, so other
    // Python threads keep running.
    auto closeAll = [this]
    {
        std::unique_lock<std::shared_mutex> lk(lifecycleMu_);
        std::shared_ptr<nelux::Decoder> dec, randDec, timingDec;
        dec.swap(decoder);
        randDec.swap(rand_decoder);
        indexed_decoder_.reset();
        timingDec.swap(rangeTimingDecoder_);
        randLastTs_.store(-1.0, std::memory_order_relaxed);
        if (dec)
            dec->close();
        if (randDec)
            randDec->close();
        if (timingDec)
            timingDec->close();
    };

    if (PyGILState_Check())
    {
        py::gil_scoped_release release;
        closeAll();
    }
    else
    {
        closeAll();
    }

    NELUX_INFO("All decoders closed");
}

VideoReader::~VideoReader()
{
    NELUX_INFO("VideoReader destructor called");
    close();
}

void VideoReader::setRange(std::variant<int, double> start,
                           std::variant<int, double> end)
{
    // Check if both start and end are of the same type
    if (start.index() != end.index())
    {

        throw std::invalid_argument("Start and end must be of the same type.");
    }

    // Set the range based on the type of start and end
    if (std::holds_alternative<int>(start) && std::holds_alternative<int>(end))
    {
        int startFrame = std::get<int>(start);
        int endFrame = std::get<int>(end);
        setRangeByFrames(startFrame, endFrame);
    }
    else if (std::holds_alternative<double>(start) &&
             std::holds_alternative<double>(end))
    {
        double startTime = std::get<double>(start);
        double endTime = std::get<double>(end);
        setRangeByTimestamps(startTime, endTime);
    }
    else
    {

        throw std::invalid_argument("Unsupported type for start and end.");
    }
}

void VideoReader::setRangeByFrames(int startFrame, int endFrame)
{
    NELUX_INFO("Setting frame range: start={}, end={}", startFrame, endFrame);

    const int total = (startFrame < 0 || endFrame < 0) ? exactRangeFrameCount() : 0;
    // Handle negative indices using the actual decoded frame count.
    if (startFrame < 0)
    {
        startFrame = total + startFrame;
        NELUX_INFO("Adjusted start_frame to {}", startFrame);
    }
    if (endFrame < 0)
    {
        endFrame = total + endFrame;
        NELUX_INFO("Adjusted end_frame to {}", endFrame);
    }

    // Validate the adjusted frame range
    if (startFrame < 0 || endFrame < 0)
    {
        NELUX_ERROR("Frame indices out of range after adjustment: start={}, end={}",
                    startFrame, endFrame);
        throw std::runtime_error("Frame indices out of range after adjustment.");
    }
    if (endFrame <= startFrame)
    {
        NELUX_ERROR("Invalid frame range: end_frame ({}) must be greater than "
                    "start_frame ({}) after adjustment.",
                    endFrame, startFrame);
        throw std::runtime_error(
            "end_frame must be greater than start_frame after adjustment.");
    }

    // Make end_frame exclusive by subtracting one
    endFrame = endFrame - 1;
    NELUX_INFO("Adjusted end_frame to be exclusive: {}", endFrame);

    start_frame = startFrame;
    end_frame = endFrame;
    // Mirror the range into the segment list so iteration has a single code
    // path: one range is just a one-element segment list.
    RangeSegment seg;
    seg.byFrames = true;
    seg.startFrame = startFrame;
    seg.endFrame = endFrame; // already made inclusive above
    segments_ = {seg};
    rangeFinished_ = false;
    currentSegment_ = 0;
    NELUX_INFO("Frame range set: start_frame={}, end_frame={}", start_frame, end_frame);
}

void VideoReader::setRangeByTimestamps(double startTime, double endTime)
{
    NELUX_INFO("Setting timestamp range: start={}, end={}", startTime, endTime);

    if (!std::isfinite(startTime) || !std::isfinite(endTime))
        throw std::invalid_argument("Time range bounds must be finite.");
    // Validate the timestamp range
    if (startTime < 0 || endTime < 0)
    {
        NELUX_ERROR("Timestamps cannot be negative: start={}, end={}", startTime,
                    endTime);
        throw std::invalid_argument("Timestamps cannot be negative.");
    }
    if (endTime <= startTime)
    {
        NELUX_ERROR("Invalid timestamp range: end ({}) must be greater than start ({})",
                    endTime, startTime);
        throw std::invalid_argument("end must be greater than start.");
    }

    // Set the timestamp range
    start_time = startTime;
    end_time = endTime;
    RangeSegment seg;
    seg.byFrames = false;
    seg.startTime = startTime;
    seg.endTime = endTime;
    segments_ = {seg};
    rangeFinished_ = false;
    currentSegment_ = 0;
    NELUX_INFO("Timestamp range set: start_time={}, end_time={}", start_time, end_time);
}

void VideoReader::setRangesByFrames(const std::vector<std::pair<int, int>>& ranges)
{
    if (ranges.empty())
        throw std::invalid_argument(
            "set_ranges requires at least one (start, end) pair; use clear_ranges() to "
            "iterate the whole file.");

    const bool needsCount = std::any_of(ranges.begin(), ranges.end(),
        [](const auto& r) { return r.first < 0 || r.second < 0; });
    const int total = needsCount ? exactRangeFrameCount() : 0;
    std::vector<RangeSegment> segs;
    segs.reserve(ranges.size());
    int prevEnd = 0; // exclusive end of the previous segment, in input space

    for (size_t i = 0; i < ranges.size(); ++i)
    {
        int startFrame = ranges[i].first;
        int endFrame = ranges[i].second;

        // Negative indices count back from the end, as set_range() does.
        if (startFrame < 0)
            startFrame += total;
        if (endFrame < 0)
            endFrame += total;

        const std::string where = "segment " + std::to_string(i) + ": ";
        if (startFrame < 0 || endFrame < 0)
            throw std::invalid_argument(where + "frame indices out of range after "
                                               "negative-index adjustment (start=" +
                                       std::to_string(startFrame) + ", end=" +
                                       std::to_string(endFrame) + ").");
        if (endFrame <= startFrame)
            throw std::invalid_argument(where + "end (" + std::to_string(endFrame) +
                                       ") must be greater than start (" +
                                       std::to_string(startFrame) + ").");
        if (i > 0 && startFrame < prevEnd)
            throw std::invalid_argument(
                where + "segments must be ascending and non-overlapping, but it starts "
                        "at " +
                std::to_string(startFrame) + " while segment " +
                std::to_string(i - 1) + " ends at " + std::to_string(prevEnd) + ".");
        prevEnd = endFrame;

        RangeSegment seg;
        seg.byFrames = true;
        seg.startFrame = startFrame;
        seg.endFrame = endFrame - 1; // end is exclusive on input, inclusive internally
        segs.push_back(seg);
    }

    segments_ = std::move(segs);
    rangeFinished_ = false;
    currentSegment_ = 0;
    applySegment(0);
    NELUX_INFO("Frame segments set: {} segment(s), first=[{}, {}]", segments_.size(),
               segments_.front().startFrame, segments_.front().endFrame);
}

void VideoReader::setRangesByTimestamps(
    const std::vector<std::pair<double, double>>& ranges)
{
    if (ranges.empty())
        throw std::invalid_argument(
            "set_ranges requires at least one (start, end) pair; use clear_ranges() to "
            "iterate the whole file.");

    std::vector<RangeSegment> segs;
    segs.reserve(ranges.size());
    double prevEnd = 0.0;

    for (size_t i = 0; i < ranges.size(); ++i)
    {
        const double startTime = ranges[i].first;
        const double endTime = ranges[i].second;
        const std::string where = "segment " + std::to_string(i) + ": ";

        if (!std::isfinite(startTime) || !std::isfinite(endTime))
            throw std::invalid_argument(where + "time range bounds must be finite.");
        if (startTime < 0.0 || endTime < 0.0)
            throw std::invalid_argument(where + "timestamps cannot be negative (start=" +
                                       std::to_string(startTime) + ", end=" +
                                       std::to_string(endTime) + ").");
        if (endTime <= startTime)
            throw std::invalid_argument(where + "end (" + std::to_string(endTime) +
                                       ") must be greater than start (" +
                                       std::to_string(startTime) + ").");
        if (i > 0 && startTime < prevEnd)
            throw std::invalid_argument(
                where + "segments must be ascending and non-overlapping, but it starts "
                        "at " +
                std::to_string(startTime) + "s while segment " +
                std::to_string(i - 1) + " ends at " + std::to_string(prevEnd) + "s.");
        prevEnd = endTime;

        RangeSegment seg;
        seg.byFrames = false;
        seg.startTime = startTime;
        seg.endTime = endTime;
        segs.push_back(seg);
    }

    segments_ = std::move(segs);
    rangeFinished_ = false;
    currentSegment_ = 0;
    applySegment(0);
    NELUX_INFO("Time segments set: {} segment(s), first=[{}s, {}s]", segments_.size(),
               segments_.front().startTime, segments_.front().endTime);
}

void VideoReader::clearRanges()
{
    segments_.clear();
    currentSegment_ = -1;
    start_frame = 0;
    end_frame = -1;
    start_time = -1.0;
    end_time = -1.0;
    rangeTimeOrigin_.reset();
    rangeLastTimestamp_.reset();
    rangeTimestampError_ = false;
    rangeFinished_ = false;
    NELUX_INFO("Ranges cleared; iteration will cover the whole file");
}

py::list VideoReader::getRanges() const
{
    py::list out;
    for (const RangeSegment& seg : segments_)
    {
        if (seg.byFrames)
            // Report the exclusive end the caller passed in, not the inclusive
            // one stored internally.
            out.append(py::make_tuple(seg.startFrame, seg.endFrame + 1));
        else
            out.append(py::make_tuple(seg.startTime, seg.endTime));
    }
    return out;
}

void VideoReader::applySegment(size_t index)
{
    const RangeSegment& seg = segments_.at(index);
    if (seg.byFrames)
    {
        start_frame = seg.startFrame;
        end_frame = seg.endFrame;
        // Deactivate the timestamp range so the frame branch is the one taken.
        start_time = -1.0;
        end_time = -1.0;
    }
    else
    {
        start_time = seg.startTime;
        end_time = seg.endTime;
        // Deactivate the frame range.
        start_frame = 0;
        end_frame = -1;
    }
}

int VideoReader::classifyAgainstActiveRange() const
{
    if (start_time >= 0.0 && end_time > 0.0)
    {
        // Only absorb floating-point roundoff from seconds conversion and
        // origin subtraction. A fixed nanosecond would move real boundaries
        // that a caller places just above/below a frame's timestamp.
        const double tolerance = 8 * std::numeric_limits<double>::epsilon() *
            std::max({1.0, std::abs(current_timestamp),
                      std::abs(rangeTimeOrigin_.value_or(0.0))});
        if (rangeTimestamp_ + tolerance < start_time)
            return -1;
        if (rangeTimestamp_ + tolerance >= end_time)
            return 1;
        return 0;
    }
    if (start_frame >= 0 && end_frame >= 0)
    {
        // currentIndex has already advanced past the frame just decoded, so the
        // frame in hand is currentIndex - 1. end_frame is inclusive.
        const int idx = currentIndex - 1;
        if (idx < start_frame)
            return -1;
        if (idx > end_frame)
            return 1;
        return 0;
    }
    return 0; // No range configured: every frame is in range.
}

bool VideoReader::advanceToNextSegment()
{
    if (currentSegment_ < 0 ||
        static_cast<size_t>(currentSegment_) + 1 >= segments_.size())
        return false;

    ++currentSegment_;
    applySegment(static_cast<size_t>(currentSegment_));
    NELUX_DEBUG("Advancing to segment {} of {}", currentSegment_, segments_.size());

    // next() keeps the boundary frame buffered and reclassifies it against
    // each following segment. Decoding forward preserves its true ordinal,
    // including VFR, absent timestamps, and gaps within an open GOP.
    return true;
}

void VideoReader::rewindForFreshIteration()
{
    if (!streamTouched_)
        return;

    // Seek + flush for zero-based MP4/MOV; reopen other inputs to restore
    // their real beginning and decoder pre-roll, including negative PTSs.
    underReaderLock([&](nelux::Decoder& d) {
        if (!d.rewindToStart())
            d.reconfigure(filePath);
        return 0;
    });
    currentIndex = 0;
    current_timestamp = 0.0;
    streamTouched_ = false;
}

nelux::Tensor VideoReader::decodeRangeFrame()
{
    if (rangeTimestampError_)
        throw std::runtime_error("Time range requires finite, nondecreasing frame "
                                 "timestamps; use frame-index ranges for this input.");
    nelux::Tensor frame = decodeFrame();
    if (!segments_.empty() && !segments_.front().byFrames)
    {
        double timestamp = current_timestamp;
        if (decodeAccelerator == nelux::DecodeAccelerator::NVDEC)
        {
            const bool first = !rangeTimeOrigin_;
            timestamp = underReaderLock([&](nelux::Decoder& d)
            {
                if (d.getCtx()->codec_id != AV_CODEC_ID_VP9)
                    return timestamp;
                const bool haveFrame = frame.defined() && frame.numel() > 0;
                if (!haveFrame && !rangeTimingDecoder_)
                    return timestamp;
                if (first || !rangeTimingDecoder_)
                {
                    // This is a timing sidecar only: output stays on NVDEC.
                    // Scale the unused software pixels down and keep its pool
                    // small. Unlike FPS inference it preserves VFR, duplicate
                    // timestamps, missing timing, and superframe display order.
                    rangeTimingDecoder_ = nelux::createDecoder(
                        filePath, 2, nelux::DecodeAccelerator::CPU, 0, 32, 32,
                        true, 1, SWS_BILINEAR, false, true, 1, streamIndex_);
                }
                double stamp = 0.0;
                auto timingFrame = rangeTimingDecoder_->decodeNextFrameTensorSync(&stamp);
                if (timingFrame.defined() != haveFrame)
                    throw std::runtime_error("VP9 hardware/software frame counts disagree; "
                                             "cannot establish accurate time range timestamps.");
                return stamp;
            });
        }
        if (!frame.defined() || frame.numel() == 0)
            return frame;
        if (!std::isfinite(timestamp) ||
            (rangeLastTimestamp_ && timestamp < *rangeLastTimestamp_))
        {
            rangeTimestampError_ = true;
            throw std::runtime_error("Time range requires finite, nondecreasing frame "
                                     "timestamps; use frame-index ranges for this input.");
        }
        if (!rangeTimeOrigin_)
            rangeTimeOrigin_ = timestamp;
        rangeLastTimestamp_ = timestamp;
        rangeTimestamp_ = timestamp - *rangeTimeOrigin_;
    }
    return frame;
}

int VideoReader::exactRangeFrameCount()
{
    // Negative bounds need a decoded frame count. Container nb_frames can
    // survive truncation, and packet counts can differ from frame counts.
    // Count through an independent reader so the live position and buffered
    // frames remain untouched; decode errors must propagate before a range
    // setter mutates the reader's state.
    const std::string path = filePath;
    const auto source = pinDecoder();
    if (!source)
        throw std::runtime_error("VideoReader is closed");
    VideoReader counter(path, numThreads, true, Backend::PyTorch,
                        decodeAccelerator == nelux::DecodeAccelerator::NVDEC
                            ? "nvdec" : "cpu",
                        cudaDeviceIndex, 0, 0, false, 0, "rgb", "bilinear", false,
                        streamIndex_);
    counter.setApplyRotation(false);
    int64_t count = 0;
    for (;;)
    {
        nelux::Tensor frame = counter.decodeFrame();
        if (!frame.defined() || frame.numel() == 0)
            break;
        if (++count > std::numeric_limits<int>::max())
            throw std::overflow_error("Too many decoded frames for integer range bounds");
    }
    if (pinDecoder() != source || filePath != path)
        throw std::runtime_error("VideoReader changed while resolving negative bounds");
    return static_cast<int>(count);
}

nelux::Tensor VideoReader::decodeFrameNogilLocked(double* frame_timestamp)
{
    // Assumes the GIL is released and lifecycleMu_ is held EXCLUSIVE.
    // Single-frame body shared by decodeFrame() and the batched
    // seek/operator[]/range-discard loops (one release+lock for N frames).
    std::shared_ptr<nelux::Decoder> dec = decoder;
    if (!dec)
        throw std::runtime_error("VideoReader is closed");
    nelux::Tensor outTensor;
    double ts = 0.0;
    try
    {
        if (decodeAccelerator == nelux::DecodeAccelerator::CPU)
        {
            outTensor = prefetch
                            ? dec->decodeNextFrameTensor(&ts)
                            : dec->decodeNextFrameTensorSync(&ts);
        }
        else
        {
            const bool ok = dec->decodeNextFrame(tensor.data_ptr(), &ts);
            if (ok)
                outTensor = tensor;
        }
    }
    catch (const std::exception& ex)
    {
        NELUX_ERROR("decodeFrame(): decoder failed: {}. "
                    "Set decode_accelerator='cpu' to use software decode.",
                    ex.what());
        throw;
    }
    if (frame_timestamp)
        *frame_timestamp = ts;
    return orientFrameLocked(outTensor);
}

nelux::Tensor VideoReader::decodeRangeFrameNogilLocked()
{
    // Assumes exclusive lock + released GIL (see above). Mirrors
    // decodeRangeFrame() without re-locking: the NVDEC VP9 timing sidecar is
    // driven directly since the lock is already held (underReaderLock would
    // deadlock: lifecycleMu_ is not recursive).
    if (rangeTimestampError_)
        throw std::runtime_error("Time range requires finite, nondecreasing frame "
                                 "timestamps; use frame-index ranges for this input.");
    double ts = 0.0;
    nelux::Tensor frame = decodeFrameNogilLocked(&ts);
    // Caller updates current_timestamp/currentIndex/streamTouched_ GIL-held.
    // Range timestamp bookkeeping needs the raw ts + NVDEC VP9 sidecar:
    if (!segments_.empty() && !segments_.front().byFrames)
    {
        double timestamp = ts;
        if (decodeAccelerator == nelux::DecodeAccelerator::NVDEC)
        {
            // Direct (no underReaderLock): lock already held.
            if (decoder && decoder->getCtx() &&
                decoder->getCtx()->codec_id == AV_CODEC_ID_VP9)
            {
                const bool haveFrame = frame.defined() && frame.numel() > 0;
                if (haveFrame || rangeTimingDecoder_)
                {
                    if (!rangeTimingDecoder_)
                    {
                        rangeTimingDecoder_ = nelux::createDecoder(
                            filePath, 2, nelux::DecodeAccelerator::CPU, 0, 32, 32,
                            true, 1, SWS_BILINEAR, false, true, 1, streamIndex_);
                    }
                    double stamp = 0.0;
                    auto timingFrame = rangeTimingDecoder_->decodeNextFrameTensorSync(&stamp);
                    if (timingFrame.defined() != haveFrame)
                        throw std::runtime_error("VP9 hardware/software frame counts disagree; "
                                                 "cannot establish accurate time range timestamps.");
                    timestamp = stamp;
                }
            }
        }
        if (!frame.defined() || frame.numel() == 0)
            return frame;
        // Stash raw timestamp in rangeTimestamp_ via a side channel: the caller
        // (decodeRangeFrame wrapper / batched loops) finishes the bookkeeping
        // GIL-held. Here we only validate finiteness/monotonicity against
        // stored state (relaxed atomics not needed: lock held).
        if (!std::isfinite(timestamp) ||
            (rangeLastTimestamp_ && timestamp < *rangeLastTimestamp_))
        {
            rangeTimestampError_ = true;
            throw std::runtime_error("Time range requires finite, nondecreasing frame "
                                     "timestamps; use frame-index ranges for this input.");
        }
        if (!rangeTimeOrigin_)
            rangeTimeOrigin_ = timestamp;
        rangeLastTimestamp_ = timestamp;
        rangeTimestamp_ = timestamp - *rangeTimeOrigin_;
        // NOTE: current_timestamp update is the caller's job (GIL-held).
        // Store raw ts in a member the caller reads? Use current_timestamp as
        // scratch while lock held is unsafe (GIL discipline). Instead return
        // frame and let the wrapper set current_timestamp=ts GIL-held; the
        // rangeTimestamp_ above is already final.
        // To keep decodeRangeFrame() compatible, also stash ts for the wrapper:
        current_timestamp = timestamp; // lock-held write; wrapper re-sets GIL-held (same value)
    }
    else
    {
        current_timestamp = ts; // same note as above
    }
    return frame;
}

nelux::Tensor VideoReader::decodeFrame()
{
    NELUX_TRACE("decodeFrame() called");

    // Release the GIL, THEN take the lock, and keep it for the whole decode.
    //
    // EXCLUSIVE: one AVCodecContext and one AVFormatContext per reader, so two
    // threads decoding the same reader at once is not merely interleaved
    // frames, it aborts the process on FFmpeg's internal
    // "Assertion fctx->async_lock failed". The GIL used to make that
    // impossible; now that the decode drops it, the lock has to. Concurrent
    // decoding of ONE reader was never meaningful — separate readers still run
    // fully in parallel, which is what the GIL release buys.
    //
    // Holding it only long enough to copy the shared_ptr would also be too
    // weak for teardown: that keeps the Decoder object alive but does not stop
    // close() from calling Decoder::close() concurrently, freeing the very
    // contexts this decode is using. close() takes the same lock, so it now
    // waits for an in-flight decode instead.
    //
    // The ORDER of these two is load-bearing and must not be swapped. Locals
    // are destroyed in reverse, so the lock is released while the GIL is still
    // dropped, and only then is the GIL re-acquired. The other way round, this
    // thread would want the GIL back while still holding the lock, and close()
    // -- which reaches its own lock holding the GIL -- would deadlock against
    // it.
    double frame_timestamp = 0.0;
    bool success = false;
    nelux::Tensor outTensor;  // populated by zero-copy CPU path

    {
        py::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(lifecycleMu_);

        outTensor = decodeFrameNogilLocked(&frame_timestamp);
        success = outTensor.defined();
    }
    // Scope ends here deliberately: the reader-level counters below are updated
    // with the GIL HELD and the lock released, which is where iter(), next() and
    // reset() also read and write them. Updating them inside the GIL-free region
    // would race those callers on plain int/double fields.

    if (!success)
    {
        NELUX_WARN("Decoding failed or no more frames available");
        return nelux::Tensor(); // Return an empty tensor if decoding failed
    }

    // Update current timestamp
    current_timestamp = frame_timestamp;
    currentIndex++;
    streamTouched_ = true;

    NELUX_TRACE("Frame decoded successfully index={}, timestamp={}", currentIndex - 1,
                current_timestamp);
    // CPU path returns a per-frame tensor (zero-copy from decoder pool).
    // GPU path still returns the shared `tensor` member.
    return outTensor.defined() ? outTensor : tensor;
}

py::object VideoReader::readFrame()
{
    NELUX_TRACE("readFrame() called");
    nelux::Tensor frame = decodeFrame();
    return tensorToOutput(frame);
}

py::tuple VideoReader::readFrameWithMotionVectors()
{
    requireMotionVectors();
    // Single locked nogil section for Tensor+MVs: decode and fetch vectors
    // under one release+exclusive lock so close() cannot tear the decoder
    // down between the two (the old two-lock version had that window).
    nelux::Tensor frame;
    std::vector<nelux::Decoder::MotionVector> mvs;
    {
        py::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(lifecycleMu_);
        if (!decoder)
            throw std::runtime_error("VideoReader is closed");
        double ts = 0.0;
        frame = decodeFrameNogilLocked(&ts);
        // Reader counters GIL-held below (decodeFrame discipline).
        if (frame.defined() && frame.numel() != 0)
            mvs = decoder->getLastMotionVectors();
        // Stash ts for the GIL-held update below.
        if (frame.defined() && frame.numel() != 0)
            current_timestamp = ts; // lock-held; re-set GIL-held below (same value)
        // currentIndex/streamTouched_ updated GIL-held below.
        frame = frame; // keep for GIL section
        // Remember success for counter update.
        if (frame.defined() && frame.numel() != 0)
        {
            // Defer counter bump to GIL section to keep the GIL discipline:
            // mark via a local; actual bump below.
        }
    }
    py::list vectors;

    for (const auto& mv : mvs)
    {
        py::dict item;
        item["source"] = mv.source;
        item["w"] = static_cast<int>(mv.w);
        item["h"] = static_cast<int>(mv.h);
        item["src_x"] = mv.src_x;
        item["src_y"] = mv.src_y;
        item["dst_x"] = mv.dst_x;
        item["dst_y"] = mv.dst_y;
        item["flags"] = mv.flags;
        item["motion_x"] = mv.motion_x;
        item["motion_y"] = mv.motion_y;
        item["motion_scale"] = static_cast<int>(mv.motion_scale);
        vectors.append(item);
    }

    if (frame.defined() && frame.numel() != 0)
    {
        // GIL-held counter update (matches decodeFrame() discipline).
        currentIndex++;
        streamTouched_ = true;
    }
    return py::make_tuple(tensorToOutput(frame), vectors);
}

std::string VideoReader::getFrameType() const
{
    char t = underReaderLockRead([](nelux::Decoder* d)
                                 { return d ? d->getLastFrameType() : '?'; });
    return t == '?' ? "" : std::string(1, t);
}

py::object VideoReader::tensorToOutput(const nelux::Tensor& t) const
{
    if (!t.defined() || t.numel() == 0)
    {
        // Return empty tensor/array based on backend with proper shape
        if (backend == Backend::NumPy)
        {
            // Match the dtype of non-empty frames: uint16 for >8-bit sources
            // (unless force_8bit), else uint8 — so the EOF sentinel doesn't
            // silently differ from the frames that preceded it.
            const bool sixteen = (!force_8bit && properties.bitDepth > 8);
            py::dtype dt =
                sixteen ? py::dtype::of<uint16_t>() : py::dtype::of<uint8_t>();
            return py::array(dt, {0, properties.width, outChannels_});
        }
        return py::cast(nelux::Tensor());
    }

    if (backend == Backend::NumPy)
    {
        // Convert nelux::Tensor to numpy array.
        //
        // Only ONE decode path hands back reused storage: the hardware path
        // writes in place into the shared `tensor` member (decodeFrame() ->
        // decoder->decodeNextFrame(tensor.data_ptr(), ...)), and a NumPy view
        // over that would appear to mutate as later frames arrive. Every CPU
        // path already returns a per-frame tensor that nothing else can touch —
        // Decoder::tensorFromPooledBuffer wraps a pooled buffer whose deleter
        // only recycles it once the last reference dies, and the non-pooled
        // fallbacks allocate a fresh tensor per frame — and `.cpu()` on a CUDA
        // tensor likewise materialises a private host copy. So a blanket
        // clone() was one full W*H*C copy per frame that no path actually needed.
        //
        // The check below is defence in depth, not the thing that makes NVDEC
        // safe: `tensor` lives on torchDevice, which is CUDA exactly when the
        // accelerator is NVDEC, so today `.cpu()` has already copied and the
        // comparison is host-pointer vs device-pointer and never matches. It
        // exists for the case the enum grows a CPU-resident in-place backend
        // (the shape a QSV/xpu decode path would take), where `t` really would
        // be the shared member on the host and a view would alias it.
        // Split: D2H + contiguous under release (torch-only, no Python),
        // capsule/array under GIL. Only the capsule/array needs the GIL.
        nelux::Tensor cpu_tensor;
        {
            py::gil_scoped_release release;
            if (t.device().is_cpu() && t.is_contiguous())
                cpu_tensor = t;
            else
                cpu_tensor = t.cpu().contiguous();
        }
        if (tensor.defined() && cpu_tensor.data_ptr() == tensor.data_ptr())
            cpu_tensor = cpu_tensor.clone();

        // Determine numpy dtype based on torch dtype
        py::dtype numpy_dtype;
        switch (cpu_tensor.scalar_type())
        {
        case nelux::kUInt8:
            numpy_dtype = py::dtype::of<uint8_t>();
            break;
        case nelux::kInt8:
            numpy_dtype = py::dtype::of<int8_t>();
            break;
        case nelux::kInt16:
            numpy_dtype = py::dtype::of<int16_t>();
            break;
        case nelux::kUInt16:
            numpy_dtype = py::dtype::of<uint16_t>();
            break;
        case nelux::kInt32:
            numpy_dtype = py::dtype::of<int32_t>();
            break;
        case nelux::kUInt32:
            numpy_dtype = py::dtype::of<uint32_t>();
            break;
        case nelux::kInt64:
            numpy_dtype = py::dtype::of<int64_t>();
            break;
        case nelux::kFloat32:
            numpy_dtype = py::dtype::of<float>();
            break;
        case nelux::kFloat64:
            numpy_dtype = py::dtype::of<double>();
            break;
        default:
            NELUX_WARN("Unhandled torch dtype {}, defaulting to uint8",
                       static_cast<int>(cpu_tensor.scalar_type()));
            numpy_dtype = py::dtype::of<uint8_t>();
            break;
        }

        // Get tensor shape
        std::vector<py::ssize_t> shape;
        for (int64_t dim : cpu_tensor.sizes())
        {
            shape.push_back(static_cast<py::ssize_t>(dim));
        }

        // Expose the cloned tensor's CPU buffer via NumPy and keep it alive.
        std::vector<py::ssize_t> strides;
        strides.reserve(static_cast<size_t>(cpu_tensor.dim()));
        const auto elem_size = static_cast<py::ssize_t>(cpu_tensor.element_size());
        for (int64_t stride_elems : cpu_tensor.strides())
        {
            strides.push_back(static_cast<py::ssize_t>(stride_elems) * elem_size);
        }

        auto* owner = new nelux::Tensor(cpu_tensor);
        py::capsule base(owner,
                         [](void* p) { delete reinterpret_cast<nelux::Tensor*>(p); });

        return py::array(numpy_dtype, shape, strides, cpu_tensor.data_ptr(), base);
    }

    // Default: return as nelux::Tensor
    return py::cast(t);
}

nelux::Tensor VideoReader::makeLikeOutputTensor() const
{
    // 128 elements of slack: at some widths swscale stores whole SIMD registers
    // past the last pixel.
    const int64_t elements =
        static_cast<int64_t>(properties.height) * properties.width * outChannels_;
    return nelux::empty({elements + 128},
                        nelux::TensorOptions().dtype(tensor.dtype()).device(tensor.device()))
        .narrow(0, 0, elements)
        .view({properties.height, properties.width, outChannels_});
}

bool VideoReader::seek(double timestamp)
{
    NELUX_TRACE("Seeking to timestamp: {}", timestamp);

    if (timestamp < 0 || timestamp > properties.duration)
    {
        NELUX_ERROR("Timestamp out of range: {}", timestamp);
        return false;
    }

    // Single release+exclusive lock for the seek + the discard loop that
    // follows it (was 1 lock for the seek + N locks for N decoded frames).
    // Counters (current_timestamp/currentIndex/streamTouched_) are updated
    // GIL-held after the locked section (decodeFrame discipline).
    bool success = false;
    int64_t discarded = 0;
    double lastTs = 0.0;
    {
        py::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(lifecycleMu_);
        if (!decoder)
            throw std::runtime_error("VideoReader is closed");
        success = decoder->seekToNearestKeyframe(timestamp);
        if (success)
        {
            // Decode forward under the same lock until the target.
            // Timestamps come from the decoder directly; current_timestamp
            // (GIL discipline) is only the loop condition snapshot taken
            // before the lock. Re-check against live decoded ts.
            double liveTs = current_timestamp;
            // If already satisfied, no discard needed.
            while (liveTs < timestamp)
            {
                double ts = 0.0;
                nelux::Tensor f = decodeFrameNogilLocked(&ts);
                if (!f.defined() || f.numel() == 0)
                    break;
                liveTs = ts;
                ++discarded;
            }
            lastTs = liveTs;
        }
    }
    // Mark the stream moved HERE (see old comment): even when the discard
    // loop above runs zero iterations, the demuxer was repositioned.
    streamTouched_ = true;

    if (!success)
    {
        NELUX_WARN("Seek to keyframe failed at timestamp {}", timestamp);
        return false;
    }

    if (discarded > 0)
    {
        current_timestamp = lastTs;
        currentIndex += static_cast<int>(discarded);
    }

    NELUX_TRACE("Exact seek to timestamp {} successful", timestamp);
    return true;
}

std::vector<std::string> VideoReader::supportedCodecs()
{
    NELUX_TRACE("supportedCodecs() called");
    std::vector<std::string> codecs = underReaderLockRead(
        [](nelux::Decoder* d) -> std::vector<std::string>
        {
            if (!d)
                throw std::runtime_error("VideoReader is closed");
            return d->listSupportedDecoders();
        });
    NELUX_INFO("Number of supported decoders: {}", codecs.size());
    for (const auto& codec : codecs)
    {
        NELUX_TRACE("Supported decoder: {}", codec);
    }
    return codecs;
}
py::dict videoPropertiesToDict(const nelux::Decoder::VideoProperties& properties)
{
    py::dict props;
    props["width"] = properties.width;
    props["height"] = properties.height;
    props["fps"] = properties.fps;
    props["min_fps"] = properties.min_fps; // New property
    props["max_fps"] = properties.max_fps; // New property
    props["duration"] = properties.duration;
    props["total_frames"] = properties.totalFrames;
    props["pixel_format"] = ([&]() -> const char* {
        const char* n = av_get_pix_fmt_name(properties.pixelFormat);
        return n ? n : "Unknown";
    })();
    props["has_audio"] = properties.hasAudio;
    props["bit_depth"] = properties.bitDepth;
    props["aspect_ratio"] = properties.aspectRatio; // New property
    props["codec"] = properties.codec;

    // --- Extended metadata (ffprobe-equivalent, read straight from libav) ---
    props["codec_name"] = properties.codecName; // canonical (ffprobe codec_name)
    props["codec_long_name"] = properties.codecLongName;
    props["profile"] = properties.profile;
    props["level"] = properties.level;

    // Exact rates: expose both the reduced string ("24000/1001") and the raw
    // numerator/denominator so callers can feed encoders without float drift.
    // Frame rates use ffmpeg's "num/den" convention; aspect ratios use the
    // "num:den" convention that ffprobe reports (e.g. "16:9").
    auto ratStr = [](int num, int den) {
        return std::to_string(num) + "/" + std::to_string(den);
    };
    auto aspectStr = [](int num, int den) {
        return std::to_string(num) + ":" + std::to_string(den);
    };
    props["avg_frame_rate"] = ratStr(properties.avgFrameRateNum, properties.avgFrameRateDen);
    props["r_frame_rate"] = ratStr(properties.rFrameRateNum, properties.rFrameRateDen);
    props["avg_frame_rate_num"] = properties.avgFrameRateNum;
    props["avg_frame_rate_den"] = properties.avgFrameRateDen;
    props["r_frame_rate_num"] = properties.rFrameRateNum;
    props["r_frame_rate_den"] = properties.rFrameRateDen;
    props["is_vfr"] = properties.isVfr;
    props["rotation_degrees"] = properties.rotationDegrees;
    props["display_hflip"] = properties.displayHFlip;
    props["nb_frames"] = properties.nbFrames;

    // Color metadata
    props["color_primaries"] = properties.colorPrimaries;
    props["color_transfer"] = properties.colorTransfer;
    props["color_space"] = properties.colorSpace;
    props["color_range"] = properties.colorRange;

    // Aspect ratios
    props["sample_aspect_ratio"] = aspectStr(properties.sarNum, properties.sarDen);
    props["display_aspect_ratio"] = aspectStr(properties.darNum, properties.darDen);

    // Bitrates / timing / container
    props["bit_rate"] = properties.bitRate;
    props["format_bit_rate"] = properties.formatBitRate;
    props["start_time"] = properties.startTime;
    props["field_order"] = properties.fieldOrder;
    props["format_name"] = properties.formatName;
    props["format_long_name"] = properties.formatLongName;
    props["nb_streams"] = properties.nbStreams;

    // First audio stream
    props["audio_codec"] = properties.audioCodec;
    props["audio_sample_rate"] = properties.audioSampleRate;
    props["audio_channels"] = properties.audioChannels;
    props["audio_channel_layout"] = properties.audioChannelLayout;
    props["audio_bit_rate"] = properties.audioBitRate;
    props["subtitle_codecs"] = py::cast(properties.subtitleCodecs);

    return props;
}

py::dict VideoReader::getProperties() const
{
    NELUX_TRACE("getProperties() called");
    auto snapshot = underReaderLockRead([&](nelux::Decoder*) {
        auto value = properties;
        value.width = getWidth();
        value.height = getHeight();
        return value;
    });
    return videoPropertiesToDict(snapshot);
}

py::object VideoReader::operator[](py::object key)
{
    const double dt = frameDuration();              // seconds per frame
    const double tol = (dt > 0.0) ? dt * 1.1 : 0.0; // ~1 frame tolerance
    const double half = (dt > 0.0) ? 0.5 * dt : 0.0;

    auto clamp_ts = [&](double ts) -> double
    {
        if (ts < 0.0)
            ts = 0.0;
        const double eps = std::max(1e-3, half); // guard near tail
        if (properties.duration > 0.0)
            ts = std::min(ts, std::max(0.0, properties.duration - eps));
        return ts;
    };

    auto norm_idx = [&](long long idx) -> long long
    {
        if (idx < 0)
            idx = static_cast<long long>(getFrameCount()) + idx;
        return idx;
    };

    auto check_idx_range = [&](long long idx)
    {
        // Exact ordinals must reject an overestimated header count before the
        // forward optimization can consume the streaming iterator.
        if (idx < 0 || idx >= getFrameCount())
        {
            throw py::index_error("Frame index out of range: " + std::to_string(idx));
        }
    };

    auto check_ts_range = [&](double ts)
    {
        if (ts < 0.0 || (properties.duration > 0.0 && ts > properties.duration))
        {
            throw py::value_error("Timestamp out of range: " + std::to_string(ts));
        }
    };

    auto is_tail = [&](double ts) -> bool
    {
        const double eps = std::max(1e-3, half);
        return (properties.duration > 0.0) && (ts >= properties.duration - eps);
    };

    const double smart_seek_threshold_sec = 5.0;

    // ----- int index -----
    if (py::isinstance<py::int_>(key))
    {
        long long req = norm_idx(key.cast<long long>());
        check_idx_range(req);

        // Calculate distance in frames and time
        long long diff_frames = req - currentIndex;
        double diff_sec =
            (properties.fps > 0.0) ? (double)diff_frames / properties.fps : 0.0;

        // Smart Seek Check:
        // If we are moving forward and it's within threshold, use main decoder
        // sequentially. Otherwise, use random access (could be backwards or a large
        // forward jump).
        if (diff_frames >= 0 && diff_sec <= smart_seek_threshold_sec)
        {
            // Single release+exclusive lock for the whole forward walk
            // (was N releases+locks for N frames).
            nelux::Tensor f;
            double lastTs = 0.0;
            int64_t steps = 0;
            std::exception_ptr decodeFailure;
            {
                py::gil_scoped_release release;
                std::unique_lock<std::shared_mutex> lk(lifecycleMu_);
                try
                {
                    if (!decoder)
                        throw std::runtime_error("VideoReader is closed");
                    for (long long i = 0; i <= diff_frames; ++i)
                    {
                        double ts = 0.0;
                        f = decodeFrameNogilLocked(&ts);
                        if (!f.defined() || f.numel() == 0)
                        {
                            throw std::runtime_error(
                                "Failed to decode frame near index " + std::to_string(req) +
                                " (last successful index: " + std::to_string(currentIndex + steps - 1) +
                                ")");
                        }
                        lastTs = ts;
                        ++steps;
                    }
                }
                catch (...)
                {
                    decodeFailure = std::current_exception();
                }
            }
            // The decoder can advance before EOF or an exception. Publish
            // that progress with the GIL held, then propagate the failure.
            if (steps > 0)
                current_timestamp = lastTs;
            currentIndex += static_cast<int>(steps);
            streamTouched_ = true;
            if (decodeFailure)
                std::rethrow_exception(decodeFailure);
            return tensorToOutput(f);
        }

        // Fallback to random decoder
        return frameAt(static_cast<int>(req));
    }

    // ----- float timestamp -----
    if (py::isinstance<py::float_>(key))
    {
        double ts = key.cast<double>();
        check_ts_range(ts);
        ts = clamp_ts(ts);

        // Use a similar logic for timestamps: calculate approximate distance
        const double diff = ts - current_timestamp;

        if (diff >= -tol && diff <= smart_seek_threshold_sec)
        {
            // For timestamps, we reuse the existing advance lambda or inline logic.
            // Given the complexity of PTS matching, we use the timestamp-based loop
            // here.

            // Reuse logic from old advance_until_timestamp lambda
            const int cap =
                (properties.fps > 0.0)
                    ? static_cast<int>(properties.fps * smart_seek_threshold_sec) + 8
                    : 150;

            // Single release+exclusive lock for the whole timestamp walk.
            nelux::Tensor f;
            double liveTs = current_timestamp;
            int64_t steps = 0;
            bool hit = false;
            std::exception_ptr decodeFailure;
            {
                py::gil_scoped_release release;
                std::unique_lock<std::shared_mutex> lk(lifecycleMu_);
                try
                {
                    if (!decoder)
                        throw std::runtime_error("VideoReader is closed");
                    for (int i = 0; i < cap; ++i)
                    {
                        double dts = 0.0;
                        nelux::Tensor cur = decodeFrameNogilLocked(&dts);
                        if (!cur.defined() || cur.numel() == 0)
                            break;
                        liveTs = dts;
                        ++steps;
                        f = cur;
                        if (liveTs + 1e-9 >= ts - half)
                        {
                            hit = true;
                            break;
                        }
                    }
                }
                catch (...)
                {
                    decodeFailure = std::current_exception();
                }
            }
            if (steps > 0)
                current_timestamp = liveTs;
            currentIndex += static_cast<int>(steps);
            streamTouched_ = true;
            if (decodeFailure)
                std::rethrow_exception(decodeFailure);
            if (hit)
                return tensorToOutput(f);
            // If loop fails, fall back
        }
        return frameAt(ts);
    }

    throw std::invalid_argument(
        "__getitem__ expects int (frame index) or float (timestamp seconds).");
}

void VideoReader::reset()
{
    NELUX_TRACE("reset() called: Resetting VideoReader state");
    if (std::shared_ptr<nelux::Decoder> dec = pinDecoder())
    {
        rewindForFreshIteration();
    }
    currentIndex = 0;
    current_timestamp = 0.0;
    nvdecTimestampOffset_ = 0.0;
    nvdecTimestampOffsetInitialized_ = false;
    rangeTimeOrigin_.reset();
    rangeLastTimestamp_.reset();
    rangeTimestampError_ = false;
    rangeFinished_ = false;
    hasBufferedFrame = false;
    // Configured ranges are kept; only iteration state resets. Rewind to the
    // first segment so a following iter() replays the segment list from the top.
    if (!segments_.empty())
    {
        currentSegment_ = 0;
        applySegment(0);
    }
}

void VideoReader::ensureRandDecoder()
{
    // Retry loop, because the file this reader reads is not fixed: reconfigure()
    // rewrites filePath under the lock, and the open below runs outside it. The
    // path is snapshotted under the lock, and the snapshot is re-checked against
    // the member before the finished decoder is published, so a reconfigure that
    // lands in that window makes this build again instead of publishing a
    // random-access decoder opened on the previous file. Every other constructor
    // argument here is written once in the VideoReader constructor and never
    // again, so only the path needs the snapshot.
    for (;;)
    {
        std::string path;
        {
            std::shared_lock<std::shared_mutex> lk(lifecycleMu_);
            if (rand_decoder)
                return;
            if (!decoder)
                throw std::runtime_error("VideoReader is closed");
            path = filePath;
        }

        NELUX_INFO("Initializing random-access decoder (lazy load)");
        // No silent NVDEC->CPU fallback for the random-access decoder either.
        // A failure here surfaces as a hard error consistent with the main
        // decoder path; use decode_accelerator='cpu' for software decode.
        //
        // Force sync mode. Random access decodes one frame at a time via
        // decodeNextFrame(void*), which drains convertedQueue/frameQueue. The
        // async fanout producer instead routes every frame to the convert-worker
        // map (syncConvertOutMap_, only decodeNextFrameTensor reads it), so those
        // queues never fill and frame_at() deadlocks. Sync mode disables fanout.
        // Match the main decoder's channel count (caller buffers are sized for
        // outChannels_). Passed into the ctor for the same reason as the main
        // decoder — no post-construction channel switch.
        // Constructed OUTSIDE the lock (opening a file is slow and would block
        // close()) and with the GIL dropped — this is a full container open,
        // find_stream_info and codec open, the same FFmpeg-only work the reader
        // constructor releases the GIL for. Published under the lock; the
        // re-check covers two threads racing to create it, and the loser's
        // decoder is simply dropped.
        std::shared_ptr<nelux::Decoder> fresh;
        {
            // Guarded like underReaderLock's: decodeFrameAt() re-enters this
            // after a reconfigure stole the decoder, and it is already inside
            // its own gil_scoped_release by then.
            std::optional<py::gil_scoped_release> release;
            if (PyGILState_Check())
                release.emplace();
            fresh = nelux::createDecoder(
                path, numThreads, decodeAccelerator, cudaDeviceIndex,
                resizeWidth_, resizeHeight_, /*syncMode=*/true, outChannels_,
                resizeFilter_, motionVectorsEnabled_, force_8bit, -1, streamIndex_);
        }

        {
            std::unique_lock<std::shared_mutex> lk(lifecycleMu_);
            // Re-check that the reader is still open: close() may have run while
            // the decoder above was being built, and publishing now would
            // resurrect random access on a closed reader.
            if (!decoder)
                throw std::runtime_error("VideoReader is closed");
            if (rand_decoder)
                return; // another thread won the race; drop ours below
            if (filePath == path)
            {
                rand_decoder = std::move(fresh);
                return;
            }
        }
        // reconfigure() pointed the reader somewhere else while this was
        // opening. Dropped outside the lock — the teardown joins threads and
        // must not block close() — and the loop opens the new file.
        NELUX_DEBUG("Discarding random-access decoder for '{}'; reader moved on",
                    path);
    }
}

nelux::Tensor VideoReader::decodeFrameAt(double timestamp_seconds)
{
    // EXCLUSIVE for the whole call. Random access seeks and flushes one shared
    // rand_decoder, so two concurrent frame_at() calls on the same reader would
    // interleave seeks on one FFmpeg context. Same ordering rule as
    // decodeFrame(): GIL first so the lock is dropped before the GIL is taken
    // back, otherwise close() (which holds the GIL while it waits for its own
    // unique lock) deadlocks against this.
    py::gil_scoped_release release;
    std::unique_lock<std::shared_mutex> lk(lifecycleMu_, std::defer_lock);

    // Build-then-lock, retried: ensureRandDecoder() takes the lock itself to
    // publish (lifecycleMu_ is not recursive, so it cannot run under ours), and
    // reconfigure() takes the random-access decoder away under the same lock.
    // A single ensure-then-lock therefore has a window where the decoder this
    // call was promised is already gone, which surfaced as a spurious
    // "Random-access decoder not initialized" from a perfectly legal
    // frame_at() racing a reconfigure(). Rebuild instead of failing; a closed
    // reader still throws, out of ensureRandDecoder().
    std::shared_ptr<nelux::Decoder> rdec;
    for (;;)
    {
        ensureRandDecoder();
        lk.lock();
        rdec = rand_decoder;
        if (rdec)
            break;
        lk.unlock();
    }

    const double half = 0.5 * ((properties.fps > 0) ? 1.0 / properties.fps : 0.0);

    // Rebase the zero-based presentation time onto the container's raw
    // timeline. Frame indices (and decodeFrameAt(int)'s t = idx/fps) count
    // from the start of the stream, but seeks and frame PTSs live in raw
    // container stamps; on a container that starts at a non-zero timestamp
    // (MPEG-TS, raw captures, open-GOP cuts) the two disagree by start_time.
    // 0 for ordinary zero-based files, i.e. no behavior change there.
    const double ptsOrigin = ptsOriginSeconds();
    const double seekTs = timestamp_seconds + ptsOrigin;

    // 1. Seek to nearest keyframe before/at target — unless the decoder is
    //    already parked just behind the target. Walking indices forward
    //    (reader[i] in a loop, frame_at over an increasing schedule) otherwise
    //    seeks back to the keyframe and re-decodes the GOP prefix on every
    //    single call. The two guards are what make skipping safe:
    //      * strictly beyond the frame already returned (> last + half), so a
    //        repeat request for the SAME timestamp still seeks rather than
    //        handing back the following frame;
    //      * within one second of it, mirroring the seek-vs-decode-forward
    //        threshold for sequential random access, so a long
    //        forward jump still pays for a seek instead of decoding the gap.
    //      * the stream's timestamps and its frame indices share an origin —
    //        on a container that starts at a non-zero timestamp the seeking
    //        path and this one disagree about which frame a request names, and
    //        frame_at() must stay a pure function of its argument.
    //    randLastTs_ is stored in the RAW container domain (hit_ts below), so
    //    the forward window compares the rebased target against it.
    const double lastTs = randLastTs_.load(std::memory_order_relaxed);
    const bool decodeForward = lastTs >= 0.0 &&
                               seekTs > lastTs + half &&
                               (seekTs - lastTs) <= 1.0 &&
                               rdec->hasZeroBasedTimeline();
    // Position is unknown until this call re-establishes it: any throw or
    // partial decode below must leave the next call re-seeking.
    randLastTs_.store(-1.0, std::memory_order_relaxed);

    if (!decodeForward)
    {
        if (!rdec->seekToNearestKeyframe(seekTs, ptsOrigin))
        {
            double backoff = std::max(ptsOrigin, seekTs - 2.0);
            NELUX_WARN("seekToNearestKeyframe({}) failed; retrying with {}",
                       seekTs, backoff);
            if (!rdec->seekToNearestKeyframe(backoff, ptsOrigin))
            {
                // Raw inputs, MPEG-TS and open-GOP cuts can all refuse
                // keyframe seeks on a demuxer that has already errored or
                // drifted. Reopen the file once (full demuxer/decoder reset)
                // and retry the original target before giving up — this
                // recovers positions a bare re-seek cannot reach.
                NELUX_WARN("seekToNearestKeyframe({}) failed twice; "
                           "reopening '{}' and retrying",
                           seekTs, filePath);
                rdec->reconfigure(filePath);
                if (!rdec->seekToNearestKeyframe(seekTs, ptsOrigin))
                {
                    throw std::runtime_error("Failed to seek in random decoder");
                }
            }
        }
    }

    // 2. Decode forward until we reach the requested timestamp
    nelux::Tensor out_frame;
    double hit_ts = -1.0;
    int safety = 0, cap = static_cast<int>(properties.fps * 3) + 16;

    // Allocate buffer once outside the loop
    nelux::Tensor buf = makeLikeOutputTensor();

    while (true)
    {
        double ts = 0.0;
        bool ok = rdec->decodeNextFrame(buf.data_ptr(), &ts);
        if (!ok)
            break;

        if (ts + 1e-9 >= seekTs - half)
        {
            out_frame = buf;
            hit_ts = ts;
            break;
        }
        if (++safety > cap)
        {
            NELUX_WARN("decodeFrameAt(): safety cap hit while advancing to ts={}",
                       seekTs);
            break;
        }
    }

    if (!out_frame.defined() || out_frame.numel() == 0)
        throw std::runtime_error("Failed to decode frame at requested timestamp");

    // Position is known again: the decoder has just emitted the frame at hit_ts.
    randLastTs_.store(hit_ts, std::memory_order_relaxed);

    NELUX_DEBUG("decodeFrameAt(): hit ts={}", hit_ts);
    return orientFrameLocked(out_frame);
}

nelux::Tensor VideoReader::decodeFrameAt(int frame_index)
{
    return decodeBatch({frame_index})[0];
}

py::object VideoReader::frameAt(double timestamp_seconds)
{
    nelux::Tensor frame = decodeFrameAt(timestamp_seconds);
    return tensorToOutput(frame);
}

py::object VideoReader::frameAt(int frame_index)
{
    nelux::Tensor frame = decodeFrameAt(frame_index);
    return tensorToOutput(frame);
}

VideoReader& VideoReader::iter()
{
    // Pinned for the whole function: the discard loops below call decodeFrame(),
    // which releases the GIL, so a concurrent close() could otherwise swap the
    // decoder out between two `decoder->` uses here.
    std::shared_ptr<nelux::Decoder> dec = pinDecoder();
    if (!dec)
        throw std::runtime_error("VideoReader is closed");

    NELUX_TRACE("iter() called: Preparing VideoReader for iteration");

    // Reset iterator state
    currentIndex = 0;
    current_timestamp = 0.0;
    bufferedFrame = nelux::Tensor(); // Clear any old buffered frame
    hasBufferedFrame = false;

    // Start from the first configured segment. A single set_range() stores one
    // segment, so this branch also covers the single-range case; the positioning
    // code below then only ever deals with one active range.
    if (!segments_.empty())
    {
        currentSegment_ = 0;
        applySegment(0);
    }
    else
        currentSegment_ = -1;

    rangeTimeOrigin_.reset();
    rangeLastTimestamp_.reset();
    rangeTimestamp_ = 0.0;
    rangeTimestampError_ = false;
    rangeFinished_ = false;

    if (!segments_.empty())
    {
        // Without an ordinal index, neither frame/fps nor a container's VFR
        // flag proves the identity of a frame after a seek. Start from the
        // real beginning and count decoded frames, preserving display order.
        // Reopen a touched decoder: even a seek to zero can skip initial frames
        // in MPEG-TS/open GOPs. A fresh reader already has the right pre-roll.
        rewindForFreshIteration();
        currentIndex = 0;
        current_timestamp = 0.0;

        // Preserve iter()'s positioning contract: the first selected frame is
        // buffered for next(), including when the first range lies past EOF.
        for (;;)
        {
            nelux::Tensor frame = decodeRangeFrame();
            if (!frame.defined() || frame.numel() == 0)
                break;
            if (classifyAgainstActiveRange() >= 0)
            {
                bufferedFrame = frame;
                hasBufferedFrame = true;
                break;
            }
        }
    }
    else
    {
        // No range set; start from the beginning
        NELUX_INFO("No range set; starting from the beginning");
        rewindForFreshIteration();
        current_timestamp = 0.0;
    }

    // Return self for iterator protocol
    return *this;
}

py::object VideoReader::next()
{
    NELUX_TRACE("next() called: Retrieving next frame");
    if (rangeFinished_ && !segments_.empty())
        throw py::stop_iteration();

    // Loop rather than return straight away: finishing a segment is not
    // necessarily the end of iteration, and the frame that ended it has to be
    // re-tested against the segment that follows.
    while (true)
    {
        // For frame bounds we already know the next ordinal. Finish before
        // decoding beyond the outpoint (which may lie in a damaged tail).
        if (!hasBufferedFrame && end_frame >= 0 && currentIndex > end_frame)
        {
            if (!advanceToNextSegment())
            {
                rangeFinished_ = true;
                throw py::stop_iteration();
            }
            continue;
        }
        // If we have a buffered frame from the discard loop, consume it first.
        nelux::Tensor frame;
        if (hasBufferedFrame)
        {
            frame = bufferedFrame;
            hasBufferedFrame = false;
            // current_timestamp is already set by decodeFrame() earlier.
        }
        else
        {
            // Otherwise decode the next frame
            frame = decodeRangeFrame();
            if (!frame.defined() || frame.numel() == 0)
            {
                NELUX_INFO("No more frames available (decode returned empty).");
                rangeFinished_ = true;
                throw py::stop_iteration();
            }
        }

        // -- Now place the decoded frame relative to the active range.
        const int rel = classifyAgainstActiveRange();
        if (rel < 0)
        {
            // Pre-roll: still short of the segment start, keep decoding.
            NELUX_TRACE("Discarding frame index={} before segment start",
                        currentIndex - 1);
            continue;
        }
        if (rel > 0)
        {
            NELUX_DEBUG("Segment {} exhausted at frame index={}, timestamp={}",
                        currentSegment_, currentIndex - 1, current_timestamp);
            // Hold the frame: the next segment may start exactly here, since
            // adjacent ranges share their seam frame.
            bufferedFrame = frame;
            hasBufferedFrame = true;
            if (!advanceToNextSegment())
            {
                rangeFinished_ = true;
                hasBufferedFrame = false;
                bufferedFrame = nelux::Tensor();
                throw py::stop_iteration();
            }
            continue;
        }

        NELUX_TRACE("next() returning frame index={}, timestamp={}", currentIndex - 1,
                    current_timestamp);
        return tensorToOutput(frame);
    }
}

void VideoReader::enter()
{
    NELUX_TRACE("enter() called: VideoReader entering context manager");
    // Resources are already initialized in the constructor
    NELUX_INFO("VideoReader is ready for use in context manager");
}

void VideoReader::exit(const py::object& exc_type, const py::object& exc_value,
                       const py::object& traceback)
{
    NELUX_TRACE("exit() called: VideoReader exiting context manager");
    close(); // Close the video reader and free resources
    NELUX_INFO("VideoReader resources have been cleaned up in context manager");
}

int VideoReader::length() const
{
    return static_cast<int>(getFrameCount());
}

// The bit-depth -> dtype rule on its own, with no locking and no reader state,
// so it can also be applied from inside a critical section that already holds
// the lifecycle lock (reconfigure()). Throws on a depth the reader cannot
// represent, which is what keeps an unsupported depth out of every entry point
// rather than only out of the constructor.
static nelux::ScalarType scalarTypeFromBitDepth(int bit_depth)
{
    if (bit_depth < 1)
    {
        NELUX_WARN("Unsupported bit depth: {}", bit_depth);
        throw std::runtime_error("Unsupported bit depth: " + std::to_string(bit_depth));
    }
    // Every conversion writes 8- or 16-bit samples; 32-bit float sources come
    // out as uint16 too.
    return bit_depth <= 8 ? nelux::kUInt8 : nelux::kUInt16;
}

nelux::ScalarType VideoReader::findTypeFromBitDepth()
{
    if (force_8bit)
    {
        NELUX_DEBUG("Forcing tensor data type to nelux::kUInt8 (force_8bit={})",
                    force_8bit);
        return nelux::kUInt8;
    }
    // getBitDepth() dereferences formatCtx/streams, so it is read under the
    // lock rather than through a pin.
    int bit_depth = underReaderLockRead(
        [](nelux::Decoder* d) -> int
        {
            if (!d)
                throw std::runtime_error("VideoReader is closed");
            return d->getBitDepth();
        });
    NELUX_INFO("Bit depth of video: {}", bit_depth);
    return scalarTypeFromBitDepth(bit_depth);
}

namespace
{
    // The source's frame rate as a double that av_d2q can turn back into the
    // container's exact fraction. avg_frame_rate first (it is what a CFR
    // transcode should carry), r_frame_rate as the fallback for containers
    // that leave the average unset.
    double frameRateOf(const nelux::Decoder::VideoProperties& p)
    {
        if (p.avgFrameRateNum > 0 && p.avgFrameRateDen > 0)
            return av_q2d(AVRational{p.avgFrameRateNum, p.avgFrameRateDen});
        if (p.rFrameRateNum > 0 && p.rFrameRateDen > 0)
            return av_q2d(AVRational{p.rFrameRateNum, p.rFrameRateDen});
        return p.fps;
    }
} // namespace

std::shared_ptr<nelux::VideoEncoder>
VideoReader::createEncoder(const std::string& outputPath) const
{
    return std::make_shared<nelux::VideoEncoder>(
        outputPath,
        /* codec          */ std::nullopt,
        /* width          */ properties.width,
        /* height         */ properties.height,
        /* bitRate        */ std::nullopt,
        // Hand over the source's own rational rather than properties.fps.
        // properties.fps is av_q2d(avg_frame_rate) and a double round-trip of
        // 24000/1001 is recoverable, but going through the container's exact
        // num/den keeps a transcode's tagged rate identical to the input's by
        // construction instead of by floating-point luck.
        /* fps            */ frameRateOf(properties),
        /* preset         */ std::nullopt,
        /* cq             */ std::nullopt,
        /* pixelFormat    */ std::nullopt);
}

std::string VideoReader::getPixelFormat() const
{
    const char* name = av_get_pix_fmt_name(properties.pixelFormat);
    return name ? std::string(name) : "Unknown";
}

nelux::IndexedDecoder& VideoReader::indexedDecoderLocked() const
{
    if (!decoder) throw std::runtime_error("VideoReader is closed");
    if (!indexed_decoder_) {
        auto device = decodeAccelerator == nelux::DecodeAccelerator::CPU
            ? nelux::Device(nelux::kCPU) : nelux::Device(nelux::kCUDA, cudaDeviceIndex);
        indexed_decoder_ = std::make_unique<nelux::IndexedDecoder>(
            nelux::IndexedDecoder::Config{filePath, numThreads, properties.width,
                properties.height, outChannels_, force_8bit, resizeFilter_,
                scalarTypeFromBitDepth(force_8bit ? 8 : properties.bitDepth), device,
                decoder->getVideoStreamIndex(), asyncFrames_});
    }
    return *indexed_decoder_;
}

int VideoReader::rotationQuarterTurns() const
{
    if (!applyRotation_) return 0;
    const double angle = properties.rotationDegrees;
    if (!std::isfinite(angle) || std::abs(angle / 90.0 - std::round(angle / 90.0)) > 1e-4)
        throw std::invalid_argument("Only right-angle display rotations are supported; use apply_rotation=False for coded pixels");
    return (static_cast<int>(std::llround(angle / 90.0)) % 4 + 4) % 4;
}

void VideoReader::setApplyRotation(bool enable)
{
    underReaderLock([&](nelux::Decoder&) {
        applyRotation_ = enable;
        rotationQuarterTurns();
    });
}

nelux::Tensor VideoReader::orientFrameLocked(nelux::Tensor frame, bool batch) const
{
    if (!frame.defined() || !applyRotation_) return frame;
    const int first = batch ? 1 : (frame.dim() == 4 ? 2 : 0);
    const int turns = rotationQuarterTurns();
    if (turns) frame = nelux::rot90(frame, turns, {first, first + 1});
    if (properties.displayHFlip) frame = frame.flip({first + 1});
    return frame;
}

int64_t VideoReader::getFrameCount() const
{
    py::gil_scoped_release release;
    std::unique_lock<std::shared_mutex> lock(lifecycleMu_);
    return indexedDecoderLocked().size();
}

int64_t VideoReader::getApproximateFrameCount() const
{
    return underReaderLockRead([](nelux::Decoder* decoder) -> int64_t {
        if (!decoder) throw std::runtime_error("VideoReader is closed");
        return decoder->get_frame_count();
    });
}

py::dict VideoReader::getMetadataSnapshot(bool exact) const
{
    nelux::Decoder::VideoProperties snapshot;
    int64_t count;
    {
        py::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lock(lifecycleMu_);
        if (!decoder) throw std::runtime_error("VideoReader is closed");
        snapshot = properties;
        snapshot.width = getWidth();
        snapshot.height = getHeight();
        count = exact ? indexedDecoderLocked().size() : decoder->get_frame_count();
    }
    py::dict result;
    result["width"] = snapshot.width;
    result["height"] = snapshot.height;
    result["fps"] = snapshot.fps;
    result["duration"] = snapshot.duration;
    result["num_frames"] = count;
    result["bit_depth"] = snapshot.bitDepth;
    result["codec"] = snapshot.codec;
    result["is_vfr"] = snapshot.isVfr;
    result["rotation_degrees"] = snapshot.rotationDegrees;
    result["display_hflip"] = snapshot.displayHFlip;
    return result;
}

std::vector<std::pair<double, double>> VideoReader::getFrameTiming() const
{
    py::gil_scoped_release release;
    std::unique_lock<std::shared_mutex> lock(lifecycleMu_);
    return indexedDecoderLocked().timing();
}

std::shared_ptr<nelux::IndexedDecoder::Index> VideoReader::getFrameIndex() const
{
    py::gil_scoped_release release;
    std::unique_lock<std::shared_mutex> lock(lifecycleMu_);
    return indexedDecoderLocked().getIndex();
}

void VideoReader::setFrameIndex(std::shared_ptr<nelux::IndexedDecoder::Index> index)
{
    py::gil_scoped_release release;
    std::unique_lock<std::shared_mutex> lock(lifecycleMu_);
    indexedDecoderLocked().setIndex(std::move(index));
}

std::string VideoReader::unsupportedMatrix() const
{
    // These need more than a 3x3 matrix, or a definition swscale does not have.
    static constexpr const char* names[] = {"bt2020c", "ictcp",   "chroma-derived-c", "smpte2085",
                                            "ipt-c2",  "ycgco-re", "ycgco-ro"};
    return underReaderLockRead([&](nelux::Decoder*) {
        const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(properties.pixelFormat);
        const bool yuv = desc && desc->nb_components >= 3 &&
                         !(desc->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_XYZ));
        for (const char* name : names)
            if (yuv && properties.colorSpace == name)
                return properties.colorSpace;
        return std::string();
    });
}

void VideoReader::enableAsyncFrames()
{
    underReaderLock([&](nelux::Decoder& decoder) {
#ifdef NELUX_ENABLE_CUDA
        auto* cudaDecoder = dynamic_cast<nelux::backends::cuda::Decoder*>(&decoder);
        if (!cudaDecoder) throw std::invalid_argument("async_frames requires NVDEC");
        cudaDecoder->enableAsyncFrameRelease();
        asyncFrames_ = true;
        indexed_decoder_.reset();
#else
        throw std::invalid_argument("async_frames requires a CUDA build");
#endif
    });
}

std::array<int64_t, 5> VideoReader::getSamplingStats() const
{
    py::gil_scoped_release release;
    std::unique_lock<std::shared_mutex> lock(lifecycleMu_);
    return indexedDecoderLocked().stats();
}

nelux::Tensor VideoReader::decodeBatch(const std::vector<int64_t>& indices)
{
    py::gil_scoped_release release;
    std::unique_lock<std::shared_mutex> lock(lifecycleMu_);
    return orientFrameLocked(indexedDecoderLocked().decode(indices), true);
}

VideoReader::TimedBatch VideoReader::decodeTimedBatch(const std::vector<int64_t>& indices)
{
    py::gil_scoped_release release;
    std::unique_lock<std::shared_mutex> lock(lifecycleMu_);
    auto& sampling = indexedDecoderLocked();
    auto data = sampling.decode(indices);
    return {orientFrameLocked(data, true), sampling.timingFor(indices)};
}

VideoReader::TimedBatch VideoReader::decodeBatchPlayedAt(const std::vector<double>& seconds)
{
    py::gil_scoped_release release;
    std::unique_lock<std::shared_mutex> lock(lifecycleMu_);
    auto& sampling = indexedDecoderLocked();
    auto indices = sampling.indicesPlayedAt(seconds);
    auto data = sampling.decode(indices);
    return {orientFrameLocked(data, true), sampling.timingFor(indices)};
}

std::vector<int64_t> VideoReader::getFrameIndicesPlayedAt(const std::vector<double>& seconds) const
{
    py::gil_scoped_release release;
    std::unique_lock<std::shared_mutex> lock(lifecycleMu_);
    return indexedDecoderLocked().indicesPlayedAt(seconds);
}

VideoReader::TimedBatch VideoReader::decodeClipsPlayedAt(const std::vector<double>& starts,
                                                       int64_t length, double stride,
                                                       const std::string& policy)
{
    py::gil_scoped_release release;
    std::unique_lock<std::shared_mutex> lock(lifecycleMu_);
    auto& sampling = indexedDecoderLocked();
    auto indices = sampling.clipIndicesPlayedAt(starts, length, stride, policy);
    auto data = sampling.decode(indices);
    return {orientFrameLocked(data, true), sampling.timingFor(indices)};
}

nelux::Tensor VideoReader::decodeBatchApproximate(const std::vector<int64_t>& indices)
{
    if (!indices.empty()) streamTouched_ = true;
    return underReaderLock([&](nelux::Decoder& decoder) {
        return orientFrameLocked(decoder.decode_batch(indices), true);
    });
}

// ----------------------------------
// Prefetch Control API Implementation
// ----------------------------------

void VideoReader::startPrefetch(size_t buffer_size, bool start_immediately)
{
    NELUX_INFO("Starting prefetch with buffer size {} (immediate={})",
               buffer_size, start_immediately);

    // A reader built with prefetch=False decodes on the calling thread. Starting
    // the background producer as well puts two threads on one AVFormatContext:
    // the next read_frame() aborted the process with
    // "Assertion fctx->async_lock failed at pthread_frame.c". The decoder-level
    // guard makes that a no-op rather than a crash, but silently ignoring the
    // call is its own trap, so say what is wrong.
    if (!prefetch)
    {
        throw std::runtime_error(
            "start_prefetch() requires a reader created with prefetch=True. "
            "This reader decodes synchronously on the calling thread, and "
            "running a background decoder against the same stream corrupts it. "
            "Construct the reader as VideoReader(path, prefetch=True) instead.");
    }

    // These MUTATE the decoder: setPrefetchSize and startPrefetch spawn or
    // restart the producer thread on the shared AVFormatContext, and
    // stopPrefetch joins it and clears the queues. Pinning would only keep the
    // decoder alive; it would still let a producer be started or joined while a
    // decode or a decode_batch is driving the same context — two threads on one
    // AVFormatContext, or two threads joining one std::thread. They go through
    // the lock like every other mutation.
    underReaderLock(
        [&](nelux::Decoder& d)
        {
            if (buffer_size > 0)
                d.setPrefetchSize(buffer_size);
            if (start_immediately)
                d.startPrefetch();
            return 0;
        });
}

void VideoReader::stopPrefetch()
{
    NELUX_INFO("Stopping prefetch");
    underReaderLock(
        [](nelux::Decoder& d)
        {
            d.stopPrefetch();
            return 0;
        });
}

size_t VideoReader::getPrefetchBufferedCount() const
{
    // Locked: these read producer-thread state that start/stop_prefetch mutates
    // (isPrefetching inspects decodingThread.joinable(), which races a join).
    return underReaderLockRead([](nelux::Decoder* d) -> size_t
                               { return d ? d->getPrefetchBufferedCount() : 0; });
}

bool VideoReader::isPrefetching() const
{
    return underReaderLockRead([](nelux::Decoder* d)
                               { return d ? d->isPrefetching() : false; });
}

size_t VideoReader::getPrefetchSize() const
{
    return underReaderLockRead([](nelux::Decoder* d) -> size_t
                               { return d ? d->getPrefetchSize() : 0; });
}

// ----------------------------------
// Decoder Reconfiguration API Implementation
// ----------------------------------

void VideoReader::reconfigure(const std::string& newFilePath)
{
    NELUX_INFO("Reconfiguring VideoReader with new file: {}", newFilePath);
    
    // ONE exclusive critical section for the switch itself. Reconfiguring the
    // decoder and rewriting the state that describes it (properties, filePath,
    // the output tensor) has to be atomic with respect to everything else: a
    // decode holding the lock reads exactly those fields, and close() must not
    // be able to tear the decoder down half-way through. Taking the old
    // random-access decoder away here too mirrors the handoff close() performs.
    //
    // The reader's own counters are the exception: they are serialised by the
    // GIL (iter()/next()/reset() touch them holding nothing else), and
    // underReaderLock below drops it. Reset them here, before the switch —
    // a reconfigure that throws leaves the reader unusable anyway, so zeroing
    // early costs nothing and keeps every write to these fields on one
    // discipline.
    currentIndex = 0;
    current_timestamp = 0.0;
    nvdecTimestampOffset_ = 0.0;
    nvdecTimestampOffsetInitialized_ = false;
    hasBufferedFrame = false;
    bufferedFrame = nelux::Tensor();
    streamTouched_ = false;
    clearRanges();

    std::shared_ptr<nelux::Decoder> oldRand;
    underReaderLock(
        [&](nelux::Decoder& d)
        {
            oldRand.swap(rand_decoder);
            indexed_decoder_.reset();
            rangeTimingDecoder_.reset();
            randLastTs_.store(-1.0, std::memory_order_relaxed);

            try
            {
                d.reconfigure(newFilePath);

                // Read back from the decoder we just reconfigured, not through a
                // pointer pinned before the lock.
                properties = d.getVideoProperties();
                rotationQuarterTurns();
                filePath = newFilePath;

                // Reallocate the output tensor if the geometry, layout or dtype
                // changed. The layout has to follow the reader's mode, not be
                // assumed: only an ML reader emits {1, 3, H, W} float32, everyone
                // else emits native-depth HWC, which is what decodeFrame() fills.
                // Hardcoding BCHW float32 here handed ordinary readers a tensor of
                // the wrong shape and dtype with RGB24/RGB48 rows written into it.
                //
                // The dtype is re-derived from the NEW file rather than carried
                // over: reconfiguring from an 8-bit file to a 10-bit one has to move
                // uint8 -> uint16. scalarTypeFromBitDepth() is used instead of
                // findTypeFromBitDepth() because the latter takes the lifecycle
                // lock, which this critical section already holds and which is not
                // recursive. It also re-applies the constructor's depth validation,
                // closing reconfigure() as a second way in for depths the
                // constructor would have rejected.
                //
                // ML mode stays float32 whatever mlUseFP16_ says. The NV12 ML kernel
                // (launchRgba32ToBchw) writes float32 unconditionally and documents
                // that it ignores the flag, so honouring it here would hand a
                // 4-byte-per-element kernel a 2-byte-per-element tensor.
                const nelux::Device torchDevice = tensor.device();
                const nelux::Dtype torchDataType =
                    mlOutputMode_ ? nelux::kFloat32 // FP16 disabled
                                  : scalarTypeFromBitDepth(force_8bit ? 8
                                                                      : d.getBitDepth());
                const std::vector<int64_t> wantShape =
                    mlOutputMode_
                        ? std::vector<int64_t>{1, 3, properties.height, properties.width}
                        : std::vector<int64_t>{properties.height, properties.width,
                                               outChannels_};
                if (tensor.sizes() != nelux::IntArrayRef(wantShape) ||
                    tensor.dtype() != torchDataType)
                {
                    tensor = nelux::empty(
                        wantShape,
                        nelux::TensorOptions().dtype(torchDataType).device(torchDevice));
                    NELUX_DEBUG("Reallocated tensor for new dimensions: {}x{} ({})",
                                properties.width, properties.height,
                                mlOutputMode_ ? "BCHW" : "HWC");
                }
            }
            catch (...)
            {
                // Fail closed. By this point the decoder is already on the new
                // file and `properties`/`filePath` describe it, but `tensor`
                // still describes the old one -- and that pair is not merely
                // wrong, it is unsafe: makeLikeOutputTensor() (frame_at) sizes
                // its buffer from the NEW geometry and the STALE dtype, so an
                // 8-bit -> unsupported-depth switch would have the decoder write
                // 2 bytes per element into a 1-byte-per-element buffer.
                //
                // Leaving the reader open is not an option either: the caller
                // that writes `try: r.reconfigure(p) except: continue` would go
                // on reading frames from the very file this just rejected, out
                // of a reader the constructor would have refused to build.
                //
                // So tear the reader down and let every later call raise
                // "VideoReader is closed". Same teardown close() performs, done
                // inline because this already holds the lifecycle lock, which is
                // not recursive.
                NELUX_ERROR("Reconfigure to '{}' failed after the decoder had "
                            "switched; closing the reader",
                            newFilePath);
                std::shared_ptr<nelux::Decoder> dead;
                dead.swap(decoder);
                if (dead)
                    dead->close();
                throw;
            }
            return 0;
        });

    // Outside the lock: the old random-access decoder is ours alone now, and
    // its teardown joins threads.
    if (oldRand)
        oldRand->close();
    
    NELUX_INFO("VideoReader reconfigured successfully for: {}", newFilePath);
}

bool VideoReader::setMLOutputMode(bool enable, const std::vector<float>& mean, const std::vector<float>& std, bool useFP16)
{
#ifdef NELUX_ENABLE_CUDA
    // ML mode only works with CUDA/NVDEC decoder
    if (enable && decodeAccelerator != nelux::DecodeAccelerator::NVDEC)
    {
        NELUX_WARN("ML output mode requires NVDEC decoder. Current decoder is CPU.");
        return false;
    }
    
    // Cast to CUDA decoder to access ML mode
    auto* cudaDecoder = dynamic_cast<nelux::backends::cuda::Decoder*>(decoder.get());
    if (!cudaDecoder)
    {
        NELUX_WARN("Failed to cast decoder to CUDA decoder for ML mode");
        return false;
    }
    
    if (enable)
    {
        // Default ImageNet normalization if not provided
        float meanRGB[3] = {0.485f, 0.456f, 0.406f};
        float stdRGB[3] = {0.229f, 0.224f, 0.225f};
        
        if (mean.size() == 3)
        {
            meanRGB[0] = mean[0];
            meanRGB[1] = mean[1];
            meanRGB[2] = mean[2];
        }
        
        if (std.size() == 3)
        {
            stdRGB[0] = std[0];
            stdRGB[1] = std[1];
            stdRGB[2] = std[2];
        }
        
        cudaDecoder->setMLOutputMode(true, meanRGB, stdRGB);
        cudaDecoder->setMLUseFP16(useFP16);
        mlOutputMode_ = true;
        mlUseFP16_ = useFP16;
        mlMean_ = {meanRGB[0], meanRGB[1], meanRGB[2]};
        mlStd_ = {stdRGB[0], stdRGB[1], stdRGB[2]};
        
        // Reallocate tensor for BCHW format with appropriate dtype
        nelux::Dtype dtype = useFP16 ? nelux::kFloat16 : nelux::kFloat32;
        tensor = nelux::empty(
            {1, 3, properties.height, properties.width},
            nelux::TensorOptions().dtype(dtype).device(nelux::kCUDA, cudaDeviceIndex));
        
        NELUX_INFO("ML output mode enabled with {} mean=[{:.3f}, {:.3f}, {:.3f}], std=[{:.3f}, {:.3f}, {:.3f}]",
                   useFP16 ? "FP16" : "FP32",
                   meanRGB[0], meanRGB[1], meanRGB[2], stdRGB[0], stdRGB[1], stdRGB[2]);
    }
    else
    {
        cudaDecoder->setMLOutputMode(false);
        mlOutputMode_ = false;
        mlUseFP16_ = false;
        mlMean_.clear();
        mlStd_.clear();
        
        // Reallocate tensor for standard uint8 HWC format
        nelux::Dtype torchDataType = findTypeFromBitDepth();
        tensor = nelux::empty(
            {properties.height, properties.width, 3},
            nelux::TensorOptions().dtype(torchDataType).device(nelux::kCUDA, cudaDeviceIndex));
        
        NELUX_INFO("ML output mode disabled");
    }
    
    return true;
#else
    // CUDA not enabled - ML mode not available
    (void)enable;
    (void)mean;
    (void)std;
    (void)useFP16;
    NELUX_WARN("ML output mode requires CUDA support, which is not enabled in this build.");
    return false;
#endif
}
