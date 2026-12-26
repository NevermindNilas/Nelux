// CUDA Decoder.cpp - NVDEC Hardware Accelerated Decoder Implementation
#include "backends/cuda/Decoder.hpp"

#ifdef NELUX_ENABLE_CUDA

#include <cuda_fp16.h>

// (torch's current stream comes from CudaStream.hpp, through the stable ABI)

#include <CudaStream.hpp>
#include <CudaRuntimeGuard.hpp>
#include <H264Sps.hpp>

#include <BatchDecoder.hpp>
#include <Logger.hpp>
#include <spdlog/spdlog.h>
#include <chrono>
#include <cstdlib>
#include <error/CxException.hpp>
#include <stdexcept>
#include <thread>


extern "C"
{
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libavutil/opt.h>

}

using namespace nelux::error;

namespace nelux::backends::cuda
{


// Custom FFmpeg log callback to suppress noisy warnings
static void ffmpegLogCallback(void* ptr, int level, const char* fmt, va_list vl)
{
    // Suppress warnings and below (only show errors and fatal)
    // AV_LOG_ERROR = 16, AV_LOG_WARNING = 24, AV_LOG_INFO = 32
    if (level > AV_LOG_ERROR)
    {
        return; // Suppress warnings, info, verbose, debug, trace
    }

    // For errors, use our logger
    char buf[1024];
    vsnprintf(buf, sizeof(buf), fmt, vl);

    // Remove trailing newline if present
    size_t len = strlen(buf);
    if (len > 0 && buf[len - 1] == '\n')
    {
        buf[len - 1] = '\0';
    }

    // Only AV_LOG_ERROR and below get this far (see the early return above), and
    // fatal and error were being logged identically, so one call covers both.
    NELUX_ERROR("FFmpeg: {}", buf);
}

// Forward declarations of CUDA kernels (defined in NV12ToRGB.cu)
// NV12 (4:2:0, 8-bit)
extern void launchNv12ToRgb24Separate(const uint8_t* pY, const uint8_t* pUV,
                                      int nYPitch, int nUVPitch, uint8_t* pRgb,
                                      int nRgbPitch, int nWidth, int nHeight,
                                      int colorSpace, int colorRange,
                                      cudaStream_t stream);
// Separate Y/UV P016 launchers (bitDepth 10/12/16, real UV pointer, no
// pP016+surfaceHeight*pitch synthesis). Implemented in NV12ToRGB.cu.
extern void launchP016ToRgb24Separate(const uint8_t* pY, const uint8_t* pUV,
                                      int nYPitch, int nUVPitch, uint8_t* pRgb,
                                      int nRgbPitch, int nWidth, int nHeight,
                                      int colorSpace, int colorRange, int bitDepth,
                                      cudaStream_t stream);
extern void launchP016ToRgb48Separate(const uint8_t* pY, const uint8_t* pUV,
                                      int nYPitch, int nUVPitch, uint8_t* pRgb,
                                      int nRgbPitch, int nWidth, int nHeight,
                                      int colorSpace, int colorRange, int bitDepth,
                                      cudaStream_t stream);

// P016 (4:2:0, 10/16-bit)
extern void launchP016ToRgb24(const uint8_t* pP016, int nP016Pitch, uint8_t* pRgb,
                              int nRgbPitch, int nWidth, int nHeight, int colorSpace,
                              int colorRange, cudaStream_t stream);
// ... and the 16-bit-per-channel destination variant (RGB48LE layout), used
// when the output tensor is uint16.
extern void launchP016ToRgb48(const uint8_t* pP016, int nP016Pitch, uint8_t* pRgb,
                              int nRgbPitch, int nWidth, int nHeight, int colorSpace,
                              int colorRange, cudaStream_t stream);

// YUV444 (4:4:4, 8-bit planar) - for HEVC 4:4:4 on Ampere+
extern void launchYuv444ToRgb24(const uint8_t* pY, const uint8_t* pU, const uint8_t* pV,
                                int nYuvPitch, uint8_t* pRgb, int nRgbPitch, int nWidth,
                                int nHeight, int colorSpace, int colorRange,
                                cudaStream_t stream);

// YUV444P16 (4:4:4, 16-bit planar) - for HEVC 4:4:4 10/12-bit on Ampere+
extern void launchYuv444P16ToRgb24(const uint8_t* pY, const uint8_t* pU,
                                   const uint8_t* pV, int nYuvPitch, uint8_t* pRgb,
                                   int nRgbPitch, int nWidth, int nHeight,
                                   int colorSpace, int colorRange, cudaStream_t stream);
extern void launchYuv444P16ToRgb48(const uint8_t* pY, const uint8_t* pU,
                                   const uint8_t* pV, int nYuvPitch, uint8_t* pRgb,
                                   int nRgbPitch, int nWidth, int nHeight,
                                   int colorSpace, int colorRange, cudaStream_t stream);
extern void launchYuv444P16ToRgb24BD(const uint8_t* pY, const uint8_t* pU,
                                     const uint8_t* pV, int nYuvPitch, uint8_t* pRgb,
                                     int nRgbPitch, int nWidth, int nHeight,
                                     int colorSpace, int colorRange, int bitDepth,
                                     cudaStream_t stream);
extern void launchYuv444P16ToRgb48BD(const uint8_t* pY, const uint8_t* pU,
                                     const uint8_t* pV, int nYuvPitch, uint8_t* pRgb,
                                     int nRgbPitch, int nWidth, int nHeight,
                                     int colorSpace, int colorRange, int bitDepth,
                                     cudaStream_t stream);

// Color space constants (match ColorSpaceStandard enum in NV12ToRGB.cu)
enum ColorSpaceStandard
{
    ColorSpaceStandard_GBR = 0,
    ColorSpaceStandard_BT709 = 1,
    ColorSpaceStandard_Unspecified = 2,
    ColorSpaceStandard_FCC = 4,
    ColorSpaceStandard_BT470BG = 5,
    ColorSpaceStandard_BT601 = 6,
    ColorSpaceStandard_SMPTE240M = 7,
    ColorSpaceStandard_YCgCo = 8,
    ColorSpaceStandard_BT2020 = 9,
    ColorSpaceStandard_Gray = 256
};

// Color range constants
enum ColorRange
{
    ColorRange_Limited = 0,
    ColorRange_Full = 1
};

// Forward declarations for ML-optimized kernels (defined in NV12ToRGB.cu)
// BCHW output with normalization (float32)
extern void launchNv12ToBchwNormalized(const uint8_t* pY, const uint8_t* pUV,
                                       int nYPitch, int nUVPitch, float* pOutput,
                                       int nWidth, int nHeight, int colorSpace,
                                       int colorRange, float3 mean, float3 invStd,
                                       cudaStream_t stream);

// BCHW output with normalization (float16/half)
extern void launchNv12ToBchwNormalizedFP16(const uint8_t* pY, const uint8_t* pUV,
                                           int nYPitch, int nUVPitch, half* pOutput,
                                           int nWidth, int nHeight, int colorSpace,
                                           int colorRange, float3 mean, float3 invStd,
                                           cudaStream_t stream);

// Universal RGB24 to BCHW conversion (works with any format)
extern void launchRgb24ToBchw(const uint8_t* pRgb, int nRgbPitch, float* pOutput,
                              int nWidth, int nHeight, float3 mean, float3 invStd,
                              cudaStream_t stream);

extern void launchRgb24ToBchwFP16(const uint8_t* pRgb, int nRgbPitch, half* pOutput,
                                  int nWidth, int nHeight, float3 mean, float3 invStd,
                                  cudaStream_t stream);

// RGBA32 conversion (4 bytes/pixel for alignment safety)
extern void launchNv12ToRgba32Separate(const uint8_t* pY, const uint8_t* pUV,
                                       int nYPitch, int nUVPitch, uint8_t* pRgba,
                                       int nRgbaPitch, int nWidth, int nHeight,
                                       int colorSpace, int colorRange,
                                       cudaStream_t stream);

extern void launchRgba32ToBchw(const uint8_t* pRgba, int nRgbaPitch, float* pOutput,
                               int nWidth, int nHeight, float3 mean, float3 invStd,
                               cudaStream_t stream);

// Batch BCHW output with normalization
extern void launchNv12BatchToBchw(const uint8_t* pY[], const uint8_t* pUV[],
                                  const int nYPitch[], const int nUVPitch[],
                                  float* pOutput, int nWidth, int nHeight,
                                  int batchSize, int colorSpace, int colorRange,
                                  float3 mean, float3 invStd, cudaStream_t stream);

// The conversion constants for resolved tags (see Decoder::resolveColorTags).
// Untagged video is BT.601 at every size, as on the CPU path and in FFmpeg.
// swscale has no matrix for the ones not named here and falls back to the same.
static int mapColorSpace(AVColorSpace space, AVColorPrimaries primaries)
{
    switch (space)
    {
    case AVCOL_SPC_RGB:
        return ColorSpaceStandard_GBR;
    case AVCOL_SPC_BT709:
        return ColorSpaceStandard_BT709;
    case AVCOL_SPC_FCC:
        return ColorSpaceStandard_FCC;
    case AVCOL_SPC_SMPTE240M:
        return ColorSpaceStandard_SMPTE240M;
    case AVCOL_SPC_YCGCO:
        return ColorSpaceStandard_YCgCo;
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL:
        return ColorSpaceStandard_BT2020;
    case AVCOL_SPC_CHROMA_DERIVED_NCL:
        // The matrix follows from the primaries.
        return primaries == AVCOL_PRI_BT709    ? ColorSpaceStandard_BT709
               : primaries == AVCOL_PRI_BT2020 ? ColorSpaceStandard_BT2020
                                               : ColorSpaceStandard_BT601;
    default:
        return ColorSpaceStandard_BT601;
    }
}

// Helper to map FFmpeg color range
static int mapColorRange(AVColorRange cr)
{
    return (cr == AVCOL_RANGE_JPEG) ? ColorRange_Full : ColorRange_Limited;
}

static constexpr const char* kSizeChangeMessage =
    "NVDEC cannot decode a video that changes size or pixel format part way through; "
    "use decode_accelerator='cpu'";

static AVPixelFormat surfaceFormat(const AVFrame* hwFrame)
{
    return reinterpret_cast<const AVHWFramesContext*>(hwFrame->hw_frames_ctx->data)->sw_format;
}

// The colour tags at the start of a VP8 or VP9 key frame, read as FFmpeg's
// software decoders read them. False when the packet is not such a frame.
static bool readVpxColorTags(AVCodecID codec, const uint8_t* data, int size,
                             AVColorSpace& space, AVColorRange& range)
{
    if (size < 11)
        return false;
    if (codec == AV_CODEC_ID_VP8)
    {
        if (data[0] & 1)
            return false;
        // The boolean coder's first two equiprobable bits: color_space, then
        // clamping_type, which FFmpeg takes for the range.
        space = AVCOL_SPC_BT470BG;
        range = (data[10] >= 64 && data[10] < 128) ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
        return true;
    }
    int position = 0;
    const auto bits = [&](int count) {
        int value = 0;
        for (; count > 0; --count, ++position)
            value = (value << 1) | ((data[position >> 3] >> (7 - (position & 7))) & 1);
        return value;
    };
    if (bits(2) != 2) // frame marker
        return false;
    const int profileLow = bits(1);
    const int profile = profileLow | (bits(1) << 1);
    if (profile == 3)
        bits(1);
    // show_existing_frame, then frame_type (0 is a key frame)
    if (bits(1) || bits(1))
        return false;
    bits(2); // show_frame, error_resilient_mode
    if (bits(24) != 0x498342)
        return false;
    if (profile >= 2)
        bits(1); // bit depth
    static const AVColorSpace spaces[8] = {
        AVCOL_SPC_UNSPECIFIED, AVCOL_SPC_BT470BG,    AVCOL_SPC_BT709,    AVCOL_SPC_SMPTE170M,
        AVCOL_SPC_SMPTE240M,   AVCOL_SPC_BT2020_NCL, AVCOL_SPC_RESERVED, AVCOL_SPC_RGB};
    space = spaces[bits(3)];
    range = (space == AVCOL_SPC_RGB || bits(1)) ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
    return true;
}
// Thread-local device cache: cudaSetDevice only on change (verified against
// cudaGetDevice, since other code may have switched the device behind us).
static thread_local int t_cachedCudaDevice = -1;
static inline void ensureCudaDeviceOnThread(int dev)
{
    if (t_cachedCudaDevice == dev)
    {
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess && cur == dev)
            return;
    }
    cudaError_t err = cudaSetDevice(dev);
    if (err != cudaSuccess)
    {
        throw CxException(std::string("CUDA DECODER: Failed to set CUDA device: ") +
                          cudaGetErrorString(err));
    }
    t_cachedCudaDevice = dev;
}
static inline bool skipNvdecEntrySync()
{
    if (const char* env = std::getenv("NELUX_NVDEC_SKIP_ENTRY_SYNC"))
        return std::atoi(env) != 0;
    return false;
}
static inline bool skipNvdecExitSync()
{
    if (const char* env = std::getenv("NELUX_NVDEC_SKIP_EXIT_SYNC"))
        return std::atoi(env) != 0;
    return false;
}
static inline size_t nvdecQueueSizeDefault()
{
    // VRAM constraint: +N surfaces only if measured. Default keeps a single
    // surface in flight (maxQueueSize=1); set NELUX_NVDEC_SURFACES=N to allow
    // deeper overlap of producer/consumer.
    if (const char* env = std::getenv("NELUX_NVDEC_SURFACES"))
    {
        int v = std::atoi(env);
        if (v >= 1 && v <= 16)
            return static_cast<size_t>(v);
    }
    return 1;
}

// Kernel launches are asynchronous and report configuration/binary errors
// (notably cudaErrorNoKernelImageForDevice when the build's -gencode list omits
// this GPU's architecture) only via the sticky per-thread error.
// cudaStreamSynchronize does NOT surface them, so without this check the launch
// silently no-ops and every decoded frame comes back as a fully black image.
//
// Call it after every launch site; `what` names the group of launches the call
// follows. cudaGetLastError() returns the last error from ANY runtime call on
// this thread, so `what` is where the error was noticed, not a proof of which
// call produced it -- the error string is the authority.
static void throwOnKernelLaunchError(const char* what)
{
    cudaError_t launchErr = cudaGetLastError();
    if (launchErr == cudaSuccess)
    {
        return;
    }

    throw CxException(
        std::string("CUDA DECODER: ") + what +
        " kernel launch failed: " + cudaGetErrorString(launchErr) +
        (launchErr == cudaErrorNoKernelImageForDevice
             ? ". This build contains no CUDA binary for the current GPU "
               "architecture; rebuild with CMAKE_CUDA_ARCHITECTURES covering it."
             : ""));
}

// Extract cuvid's producer stream for this frame (may be NULL = default stream).
static cudaStream_t producerStreamForFrame(AVFrame* frame)
{
    if (!frame || !frame->hw_frames_ctx)
        return nullptr;
    auto* framesCtx = reinterpret_cast<AVHWFramesContext*>(frame->hw_frames_ctx->data);
    if (!framesCtx || !framesCtx->device_ctx)
        return nullptr;
    auto* cudaDevCtx =
        static_cast<AVCUDADeviceContext*>(framesCtx->device_ctx->hwctx);
    if (!cudaDevCtx)
        return nullptr;
    return reinterpret_cast<cudaStream_t>(cudaDevCtx->stream);
}

static bool isDeviceAccessiblePointer(const void* ptr)
{
    if (!ptr)
    {
        return false;
    }

    cudaPointerAttributes attrs{};
    cudaError_t attrErr = cudaPointerGetAttributes(&attrs, ptr);
    if (attrErr != cudaSuccess)
    {
        if (attrErr == cudaErrorInvalidValue || attrErr == cudaErrorInvalidDevice)
        {
            cudaGetLastError();
            return false;
        }

        throw CxException(std::string("CUDA DECODER: Failed to inspect output pointer: ") +
                          cudaGetErrorString(attrErr));
    }

#if CUDART_VERSION >= 10000
    return attrs.type == cudaMemoryTypeDevice || attrs.type == cudaMemoryTypeManaged;
#else
    return attrs.memoryType == cudaMemoryTypeDevice;
#endif
}
void Decoder::ensureCudaDevice() const
{
    ensureCudaDeviceOnThread(cudaDeviceIndex_);
}
void Decoder::waitForProducer(AVFrame* frame)
{
    if (skipNvdecEntrySync())
        return;
    cudaStream_t prod = producerStreamForFrame(frame);
    // Event-based ordering, no CPU sync: record cuvidDone on the producer
    // stream (NULL-safe: records on the default stream when cuvid left it
    // unset), then make our decode stream wait on it. This replaces the old
    // cudaDeviceSynchronize-at-entry + cudaStreamSynchronize(producer) pair.
    // Only correct because initHardwareContext shares the primary context.
    if (!producerDoneEvent_ || !cudaStream_)
    {
        // Fallback (should not happen after successful init): blocking wait.
        cudaError_t err = cudaStreamSynchronize(prod);
        if (err != cudaSuccess)
        {
            throw CxException(std::string("CUDA DECODER: Producer stream sync failed: ") +
                              cudaGetErrorString(err));
        }
        return;
    }
    cudaError_t err = cudaEventRecord(producerDoneEvent_, prod);
    if (err != cudaSuccess)
    {
        throw CxException(std::string("CUDA DECODER: cuvidDone record failed: ") +
                          cudaGetErrorString(err));
    }
    err = cudaStreamWaitEvent(cudaStream_, producerDoneEvent_, 0);
    if (err != cudaSuccess)
    {
        throw CxException(std::string("CUDA DECODER: decode stream wait failed: ") +
                          cudaGetErrorString(err));
    }
}
void Decoder::recordDecodeComplete()
{
    if (!decodeCompleteEvent_ || !cudaStream_)
        return;
    cudaError_t err = cudaEventRecord(decodeCompleteEvent_, cudaStream_);
    if (err != cudaSuccess)
    {
        throw CxException(std::string("CUDA DECODER: decodeComplete record failed: ") +
                          cudaGetErrorString(err));
    }
}
void Decoder::waitForTorchConsumer(bool synchronize)
{
    if (!hasTorchConsumer_)
        return;
    ensureCudaDeviceOnThread(cudaDeviceIndex_);
    const cudaStream_t current = nelux::currentCudaStream(cudaDeviceIndex_);
    const auto fence = [this](cudaStream_t consumer)
    {
        cudaError_t err = cudaEventRecord(consumerDoneEvent_, consumer);
        if (err != cudaSuccess)
            throw CxException(std::string("CUDA DECODER: consumer event record failed: ") +
                              cudaGetErrorString(err));
        err = cudaStreamWaitEvent(cudaStream_, consumerDoneEvent_, 0);
        if (err != cudaSuccess)
            throw CxException(std::string("CUDA DECODER: consumer event wait failed: ") +
                              cudaGetErrorString(err));
    };
    // The return stream may differ from the next call's stream. Protect both
    // before a conversion or device copy overwrites the shared output tensor.
    fence(torchConsumerStream_);
    if (current != torchConsumerStream_)
        fence(current);
    if (synchronize)
    {
        const cudaError_t err = cudaStreamSynchronize(cudaStream_);
        if (err != cudaSuccess)
            throw CxException(std::string("CUDA DECODER: consumer completion wait failed: ") +
                              cudaGetErrorString(err));
        hasTorchConsumer_ = false;
    }
}

void Decoder::orderTorchConsumer()
{
    const cudaStream_t consumer = nelux::currentCudaStream(cudaDeviceIndex_);
    const cudaError_t err = cudaStreamWaitEvent(consumer, decodeCompleteEvent_, 0);
    if (err != cudaSuccess)
        throw CxException(std::string("CUDA DECODER: torch stream wait failed: ") +
                          cudaGetErrorString(err));
    torchConsumerStream_ = consumer;
    hasTorchConsumer_ = true;
}

Decoder::Decoder(const std::string& filePath, int numThreads, int cudaDeviceIndex,
                 int resizeWidth, int resizeHeight, int streamIndex)
    : nelux::Decoder(numThreads, resizeWidth, resizeHeight),
      cudaDeviceIndex_(cudaDeviceIndex),
      cudaStream_(nullptr), decodeCompleteEvent_(nullptr),
      producerDoneEvent_(nullptr), consumerDoneEvent_(nullptr), hwDeviceCtx_(nullptr),
      hwPixFmt_(AV_PIX_FMT_CUDA),
      rgb24Buffer_(nullptr), rgb24BufferSize_(0), hwInitialized_(false),
      mlOutputMode_(false), mlUseFP16_(false), mlMean_{0.0f, 0.0f, 0.0f},
      mlInvStd_{1.0f / 255.0f, 1.0f / 255.0f, 1.0f / 255.0f}
{
    requestedVideoStreamIndex_ = streamIndex;
    // Nelux imports on a CPU-only PyTorch; fail clearly here if NVDEC is
    // reached without torch's CUDA runtime.
    nelux::requireCudaRuntime(cudaDeviceIndex);

    // Async fanout uses CPU libswscale convert workers; CUDA decoder produces
    // AV_PIX_FMT_CUDA frames that cannot be fed to libswscale on the host. Disable.
    asyncFanoutEnabled_ = false;
    // A queued AV_PIX_FMT_CUDA frame refers to an NVDEC-owned decode surface.
    // Keep a single surface in flight and release the producer only after the
    // consumer's conversion stream has finished reading it.  Waking the
    // producer as soon as the frame was popped allowed CUVID to recycle the
    // surface during conversion, yielding neighbouring or torn frames.
    // VRAM constraint: allow deeper overlap only when measured via
    // NELUX_NVDEC_SURFACES (default 1).
    maxQueueSize = nvdecQueueSizeDefault();
    NELUX_DEBUG("CUDA DECODER: Constructing with device index {}, resize={}x{}",
                cudaDeviceIndex, resizeWidth, resizeHeight);
    NELUX_INFO("CUDA DECODER BUILD: 2026-02-06T22:49:00 RGB24-BYTE-BY-BYTE-FIX-ACTIVE");

    // Suppress noisy FFmpeg/NVDEC warnings (e.g., "Invalid pkt_timebase")
    av_log_set_callback(ffmpegLogCallback);

    // Set CUDA device (thread-local cache: only calls cudaSetDevice on change).
    ensureCudaDeviceOnThread(cudaDeviceIndex_);
    cudaError_t err = cudaSuccess;

    // Create CUDA stream for decoder operations. Non-blocking so decode work
    // never implicitly syncs with unrelated torch NULL-stream ops on the same
    // device. Ordering with the consumer is still enforced via explicit events
    // (decodeCompleteEvent_/producerDoneEvent_) and the producer-block protocol.
    err = cudaStreamCreateWithFlags(&cudaStream_, cudaStreamNonBlocking);
    if (err != cudaSuccess)
    {
        throw CxException(std::string("Failed to create CUDA stream: ") +
                          cudaGetErrorString(err));
    }

    // Create CUDA event for tracking decode completion
    // cudaEventDisableTiming makes it more efficient since we only care about
    // synchronization
    err = cudaEventCreateWithFlags(&decodeCompleteEvent_, cudaEventDisableTiming);
    if (err != cudaSuccess)
    {
        throw CxException(std::string("Failed to create CUDA event: ") +
                          cudaGetErrorString(err));
    }

    err = cudaEventCreateWithFlags(&producerDoneEvent_, cudaEventDisableTiming);
    if (err != cudaSuccess)
    {
        throw CxException(std::string("Failed to create CUDA producer event: ") +
                          cudaGetErrorString(err));
    }

    err = cudaEventCreateWithFlags(&consumerDoneEvent_, cudaEventDisableTiming);
    if (err != cudaSuccess)
    {
        throw CxException(std::string("Failed to create CUDA consumer event: ") +
                          cudaGetErrorString(err));
    }

    initialize(filePath);
    cachedFilePath_ = filePath;

    // Enable ML output mode by default for optimal BCHW format
    // This will be configured with appropriate dtype (FP16/FP32) based on bit depth
    // by the VideoReader when it sets up the tensor
    setMLOutputMode(true, nullptr, nullptr);
}

Decoder::Decoder(const std::string& filePath, int numThreads, int cudaDeviceIndex)
    : Decoder(filePath, numThreads, cudaDeviceIndex, 0, 0)
{
}

Decoder::~Decoder()
{
    NELUX_DEBUG("CUDA DECODER: Destructor called");
    close();
}

Decoder::Decoder(Decoder&& other) noexcept
    : nelux::Decoder(std::move(other)), cudaDeviceIndex_(other.cudaDeviceIndex_),
      cudaStream_(other.cudaStream_), decodeCompleteEvent_(other.decodeCompleteEvent_),
      producerDoneEvent_(other.producerDoneEvent_),
      consumerDoneEvent_(other.consumerDoneEvent_),
      torchConsumerStream_(other.torchConsumerStream_),
      hasTorchConsumer_(other.hasTorchConsumer_),
      hwDeviceCtx_(other.hwDeviceCtx_), hwPixFmt_(other.hwPixFmt_),
      rgb24Buffer_(other.rgb24Buffer_), rgb24BufferSize_(other.rgb24BufferSize_),
      hwInitialized_(other.hwInitialized_),
      streamTags_(other.streamTags_), hostFrames_(other.hostFrames_),
      scaleOnHost_(other.scaleOnHost_),
      sizeWatch_(std::move(other.sizeWatch_)),
      hostConverter_(std::move(other.hostConverter_)),
      hostRgb_(std::move(other.hostRgb_))
{
    other.stopFrameReleaseWorker();
    other.cudaStream_ = nullptr;
    other.decodeCompleteEvent_ = nullptr;
    other.producerDoneEvent_ = nullptr;
    other.consumerDoneEvent_ = nullptr;
    other.torchConsumerStream_ = nullptr;
    other.hasTorchConsumer_ = false;
    other.hwDeviceCtx_ = nullptr;
    other.rgb24Buffer_ = nullptr;
    other.hwInitialized_ = false;
    other.hostFrames_ = false;
}

Decoder& Decoder::operator=(Decoder&& other) noexcept
{
    if (this != &other)
    {
        close();

        other.stopFrameReleaseWorker();
        nelux::Decoder::operator=(std::move(other));

        cudaDeviceIndex_ = other.cudaDeviceIndex_;
        cudaStream_ = other.cudaStream_;
        decodeCompleteEvent_ = other.decodeCompleteEvent_;
        producerDoneEvent_ = other.producerDoneEvent_;
        consumerDoneEvent_ = other.consumerDoneEvent_;
        torchConsumerStream_ = other.torchConsumerStream_;
        hasTorchConsumer_ = other.hasTorchConsumer_;
        hwDeviceCtx_ = other.hwDeviceCtx_;
        hwPixFmt_ = other.hwPixFmt_;
        rgb24Buffer_ = other.rgb24Buffer_;
        rgb24BufferSize_ = other.rgb24BufferSize_;
        hwInitialized_ = other.hwInitialized_;
        streamTags_ = other.streamTags_;
        hostFrames_ = other.hostFrames_;
        scaleOnHost_ = other.scaleOnHost_;
        sizeWatch_ = std::move(other.sizeWatch_);
        hostConverter_ = std::move(other.hostConverter_);
        hostRgb_ = std::move(other.hostRgb_);

        other.cudaStream_ = nullptr;
        other.decodeCompleteEvent_ = nullptr;
        other.producerDoneEvent_ = nullptr;
        other.consumerDoneEvent_ = nullptr;
        other.torchConsumerStream_ = nullptr;
        other.hasTorchConsumer_ = false;
        other.hwDeviceCtx_ = nullptr;
        other.rgb24Buffer_ = nullptr;
        other.hwInitialized_ = false;
        other.hostFrames_ = false;
    }
    return *this;
}

void Decoder::initialize(const std::string& filePath)
{
    NELUX_DEBUG("CUDA DECODER: Initializing with file: {}", filePath);

    // Open file and find video stream (base class functionality)
    openFile(filePath);
    findVideoStream();

    // Initialize hardware context before codec
    initHardwareContext();

    // Initialize codec context with hardware acceleration
    initCodecContextWithHwAccel();

    // Set properties
    setProperties();

    // No staging NV12 buffer is allocated here. Decoded frames stay in the
    // cuvid-owned hwframe and are read directly by the conversion kernels in
    // transferAndConvertFrame(), so a separate 1.5*W*H device buffer would
    // never be written or read — it only cost a synchronising cudaMalloc per
    // decoder plus 3.1 MB resident at 1080p / 12.4 MB at 4K.
    hwInitialized_ = true;

    NELUX_INFO("CUDA DECODER: Initialized with NVDEC, codec: {}, resolution: {}x{}",
               properties.codec, properties.width, properties.height);

    startDecodingThread();
}

void Decoder::initHardwareContext()
{
    NELUX_DEBUG("CUDA DECODER: Initializing hardware context");

    // Create a CUDA hardware device context
    char deviceStr[16];
    snprintf(deviceStr, sizeof(deviceStr), "%d", cudaDeviceIndex_);

    // Bind FFmpeg/cuvid to the *current* CUDA context — the primary context that
    // PyTorch and our own cudaStream_/cudaMalloc use. With flags=0 FFmpeg creates
    // a separate context, so cuvid decodes the output surface on a stream in that
    // other context and our event ordering never waits on
    // it; conversion then races cuvid's write and returns the previous or a torn
    // frame (the batch path exposed this). Priming the primary context via a
    // trivial runtime call makes it current, then USE_CURRENT_CONTEXT shares it.
    ensureCudaDeviceOnThread(cudaDeviceIndex_);
    cudaFree(nullptr); // force primary-context creation/binding on this thread

    int ret = av_hwdevice_ctx_create(&hwDeviceCtx_, AV_HWDEVICE_TYPE_CUDA, deviceStr,
                                     nullptr, AV_CUDA_USE_CURRENT_CONTEXT);
    if (ret < 0)
    {
        char errbuf[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(ret, errbuf, sizeof(errbuf));
        throw CxException(std::string("Failed to create CUDA hardware context: ") +
                          errbuf);
    }

    NELUX_DEBUG("CUDA DECODER: Hardware context created successfully");
}

AVPixelFormat Decoder::getHwFormat(AVCodecContext* ctx, const AVPixelFormat* pix_fmts)
{
    // This callback is called by FFmpeg to negotiate the output pixel format
    // We want CUDA frames (AV_PIX_FMT_CUDA)

    // cuviddec asks once when it opens, then for every sequence header. After a
    // change of size, depth or chroma it still hands out the pictures of a decoder
    // it has just destroyed, and with resize= it keeps the old decoder: both are garbage.
    // Taking no more CUDA frames marks them for decodeNextFrameSelective.
    auto& watch = *static_cast<SizeWatch*>(ctx->opaque);
    // The coded size is what shows a change under resize=, but encoders pad the
    // same picture differently (x265 codes 720 lines as 720, NVENC as 736), and
    // cuviddec copes with that. 64 is the largest block they pad to.
    const auto padded = [](int length) { return FFALIGN(length, 64); };
    const std::array<int, 4> size{padded(ctx->coded_width), padded(ctx->coded_height), ctx->width,
                                  ctx->height};
    if (++watch.calls == 2)
    {
        watch.first = size;
        watch.surface = pix_fmts[1];
    }
    // Below 128 pixels a side NVDEC drops the pictures without an error.
    const bool shrunk = watch.mayShrink && size[0] <= watch.first[0] &&
                        size[1] <= watch.first[1] &&
                        std::min(ctx->coded_width, ctx->coded_height) >= 128;
    if (watch.calls > 2 &&
        ((size != watch.first && !shrunk) || pix_fmts[1] != watch.surface))
        watch.changed = true;
    if (watch.changed)
        return pix_fmts[1];

    for (const AVPixelFormat* p = pix_fmts; *p != AV_PIX_FMT_NONE; p++)
    {
        if (*p == AV_PIX_FMT_CUDA)
        {
            NELUX_DEBUG("CUDA DECODER: Selected CUDA pixel format");
            return AV_PIX_FMT_CUDA;
        }
    }

    NELUX_ERROR("CUDA DECODER: CUDA pixel format not available");
    return AV_PIX_FMT_NONE;
}

void Decoder::initCodecContextWithHwAccel()
{
    NELUX_DEBUG("CUDA DECODER: Initializing codec context with hardware acceleration");

    // Reconfigure can switch between software-decoded and cuvid-backed codecs.
    hostConverter_.reset();
    hostFrames_ = false;
    scaleOnHost_ = false;
    sizeWatch_ = std::make_unique<SizeWatch>();

    const AVCodecParameters* par = formatCtx->streams[videoStreamIndex]->codecpar;
    AVCodecID codec_id = par->codec_id;

    // Find decoder that supports hardware acceleration
    // Try to find hardware decoder first (e.g., h264_cuvid, hevc_cuvid)
    const AVCodec* codec = nullptr;

    // Map codec to hardware decoder name
    const char* hw_decoder_name = nullptr;
    switch (codec_id)
    {
    case AV_CODEC_ID_H264:
        hw_decoder_name = "h264_cuvid";
        break;
    case AV_CODEC_ID_HEVC:
        hw_decoder_name = "hevc_cuvid";
        break;
    case AV_CODEC_ID_VP8:
        hw_decoder_name = "vp8_cuvid";
        break;
    case AV_CODEC_ID_VP9:
        hw_decoder_name = "vp9_cuvid";
        break;
    case AV_CODEC_ID_AV1:
        hw_decoder_name = "av1_cuvid";
        break;
    case AV_CODEC_ID_MPEG1VIDEO:
        hw_decoder_name = "mpeg1_cuvid";
        break;
    case AV_CODEC_ID_MPEG2VIDEO:
        hw_decoder_name = "mpeg2_cuvid";
        break;
    case AV_CODEC_ID_MPEG4:
        hw_decoder_name = "mpeg4_cuvid";
        break;
    case AV_CODEC_ID_VC1:
        hw_decoder_name = "vc1_cuvid";
        break;
    case AV_CODEC_ID_RAWVIDEO:
        // cuvid has no rawvideo codec (there is nothing to decode — rawvideo
        // is uncompressed pixels). We still want the NVDEC pipeline (GPU-
        // resident RGB output, ML tensor mode) for raw inputs, so we open the
        // FFmpeg software rawvideo decoder for parsing/framing. Raw software
        // frames stay on the producer queue; the consumer thread handles
        // RGB24 conversion + H2D upload. None of the cuvid setup below applies.
        initRawPassthrough();
        return;
    default:
        // No hardware decoder available, will use software with hwaccel
        break;
    }

    // If no NVDEC hardware decoder exists for this codec, fail fast so the
    // caller can fall back to CPU decoding instead of crashing later.
    if (!hw_decoder_name)
    {
        throw CxException(std::string("NVDEC does not support codec: ") +
                          avcodec_get_name(codec_id));
    }

    const bool mpeg12 =
        codec_id == AV_CODEC_ID_MPEG1VIDEO || codec_id == AV_CODEC_ID_MPEG2VIDEO;
    if ((codec_id == AV_CODEC_ID_VP8 && ((par->width | par->height) & 1)) ||
        (mpeg12 && (par->width & 15)))
    {
        // CUVID rounds an odd VP8 size down and drops the last column or row,
        // or fails outright, and leaves the columns of an MPEG-1/2 picture past
        // its last full macroblock unwritten. Decode those in software and
        // upload the frames.
        nelux::Decoder::initCodecContext();
        hostFrames_ = true;
        return;
    }

    initStreamColorTags();
    if (isMonochromeH264(par) || (streamTags_.gray && codec_id == AV_CODEC_ID_HEVC))
    {
        // cuvid has no monochrome surface for these; it fails on the first frame.
        throw CxException(std::string("NVDEC does not support monochrome ") +
                          avcodec_get_name(codec_id) +
                          "; use decode_accelerator='cpu'");
    }

    // If the hardware decoder wasn't found, fail fast so the caller can fall back.
    codec = avcodec_find_decoder_by_name(hw_decoder_name);
    if (!codec)
    {
        throw CxException(std::string("NVDEC hardware decoder not found for codec: ") +
                          avcodec_get_name(codec_id));
    }
    NELUX_INFO("CUDA DECODER: Using hardware decoder: {}", hw_decoder_name);

    // Allocate codec context
    AVCodecContext* codec_ctx = avcodec_alloc_context3(codec);
    if (!codec_ctx)
    {
        throw CxException("Could not allocate codec context");
    }
    codecCtx.reset(codec_ctx);

    // Copy codec parameters
    FF_CHECK_MSG(avcodec_parameters_to_context(
                     codecCtx.get(), formatCtx->streams[videoStreamIndex]->codecpar),
                 std::string("Failed to copy codec parameters:"));

    // Configure hardware acceleration
    codecCtx->hw_device_ctx = av_buffer_ref(hwDeviceCtx_);
    if (!codecCtx->hw_device_ctx)
    {
        throw CxException("Failed to reference hardware device context");
    }

    // Set the callback for pixel format selection. It gets the SizeWatch, not
    // this decoder, so that moving the decoder leaves it valid.
    codecCtx->get_format = getHwFormat;
    codecCtx->opaque = sizeWatch_.get();

    // NVDEC/CUVID decoders already manage decode parallelism internally.
    // Enabling FFmpeg frame threads on top can reorder surface ownership and
    // has been a recurring source of stutter/skipped frames on hardware paths.
    codecCtx->thread_count = 1;
    codecCtx->thread_type = 0;
    codecCtx->time_base = formatCtx->streams[videoStreamIndex]->time_base;
    // CUVID rescales packet PTS to its own clock and back using pkt_timebase,
    // not time_base. Leaving it unset can generate/reorder wrong timestamps.
    codecCtx->pkt_timebase = formatCtx->streams[videoStreamIndex]->time_base;

    // Build codec options. cuvid accepts "resize=WxH" for GPU-side scaling, but
    // for the MPEG family its scaler leaves part of the surface unwritten (green
    // or striped frames), so those decode at the source size and are scaled by
    // the CPU converter instead.
    // IndexedDecoder always passes a target, the source's size included.
    AVDictionary* opts = nullptr;
    const bool resizing = resizeWidth_ > 0 && resizeHeight_ > 0 &&
                          (resizeWidth_ != par->width || resizeHeight_ != par->height);
    scaleOnHost_ = resizing &&
                   (mpeg12 || codec_id == AV_CODEC_ID_MPEG4 || codec_id == AV_CODEC_ID_VC1);
    if (resizing && !scaleOnHost_)
    {
        // Even, as cuvid makes its surfaces: at an odd height cuviddec looks for
        // the chroma planes of a 4:4:4 one in the wrong rows. The conversion
        // leaves the extra row and column out.
        char resize_str[64];
        snprintf(resize_str, sizeof(resize_str), "%dx%d", (resizeWidth_ + 1) & ~1,
                 (resizeHeight_ + 1) & ~1);
        av_dict_set(&opts, "resize", resize_str, 0);
        // VP9 and AV1 change size without a new key frame, so cuvid's scaler
        // follows it, as long as the pictures fit the decoder it opened with.
        sizeWatch_->mayShrink = codec_id == AV_CODEC_ID_VP9 || codec_id == AV_CODEC_ID_AV1;
        NELUX_INFO("CUDA DECODER: Requesting cuvid GPU-side resize to {}", resize_str);
    }
    else if (codec_id != AV_CODEC_ID_H264 && ((par->width | par->height) & 1))
    {
        // cuvid stretches an odd-sized picture to the even size of its surface.
        // (Not in H.264, where only the container can say an odd size: that is
        // cut from the even picture, see needsHostScale.) A negative crop (top x bottom x left x right) shows the padding column
        // or row the decoder has anyway, and the picture stays as it is.
        char crop_str[32];
        snprintf(crop_str, sizeof(crop_str), "0x%dx0x%d", -(par->height & 1),
                 -(par->width & 1));
        av_dict_set(&opts, "crop", crop_str, 0);
    }

    // Open the codec
    int ret = avcodec_open2(codecCtx.get(), codec, &opts);
    av_dict_free(&opts);
    if (ret < 0)
    {
        char errbuf[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(ret, errbuf, sizeof(errbuf));
        throw CxException(std::string("Failed to open codec with hwaccel: ") + errbuf);
    }

    NELUX_DEBUG("CUDA DECODER: Codec opened with hardware acceleration");
}

// CUVID reports the tags of its own bitstream parser, not FFmpeg's: nothing for
// VP8, VP9 and MPEG-1, never the range of AV1, always BT.709 for MPEG-4, and
// never what only the container says. Work out here what the software decoder
// would report where the frames cannot tell.
void Decoder::initStreamColorTags()
{
    const AVStream* stream = formatCtx->streams[videoStreamIndex];
    const AVCodecParameters* par = stream->codecpar;
    StreamColorTags& tags = streamTags_;
    tags = StreamColorTags{};
    tags.space = par->color_space;
    tags.primaries = par->color_primaries;
    tags.range = par->color_range;
    const AVPixFmtDescriptor* desc =
        av_pix_fmt_desc_get(static_cast<AVPixelFormat>(par->format));
    tags.gray = desc && desc->nb_components < 3 &&
                !(desc->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PAL));

    switch (par->codec_id)
    {
    case AV_CODEC_ID_HEVC:
        // The bitstream alone decides; FFmpeg drops the container's tags.
        tags.liveSpace = tags.liveRange = true;
        tags.space = AVCOL_SPC_UNSPECIFIED;
        tags.primaries = AVCOL_PRI_UNSPECIFIED;
        tags.range = AVCOL_RANGE_MPEG;
        break;
    case AV_CODEC_ID_H264:
        // The container only fills in the fields the bitstream leaves out.
        tags.liveSpace = tags.liveRange = true;
        if (const auto sets = h264ParameterSets(par); !sets.empty())
        {
            if (sets.front().hasRange)
                tags.range = sets.front().range;
            if (sets.front().hasMatrix)
            {
                tags.space = sets.front().matrix;
                tags.primaries = sets.front().primaries;
            }
        }
        break;
    case AV_CODEC_ID_MPEG1VIDEO:
    case AV_CODEC_ID_MPEG2VIDEO:
        tags.liveSpace = true;
        tags.range = AVCOL_RANGE_MPEG;
        break;
    case AV_CODEC_ID_VC1:
        tags.liveSpace = true;
        break;
    case AV_CODEC_ID_AV1:
        tags.liveSpace = true;
        // The sequence header always states the range, and the container may
        // contradict it. MP4 and Matroska carry that header (after av1C's four
        // bytes); elsewhere codecpar already has the bitstream's value.
        if (par->extradata_size > 4 && par->extradata[0] == 0x81)
        {
            AVCodecParserContext* parser = av_parser_init(AV_CODEC_ID_AV1);
            AVCodecContext* parsed = avcodec_alloc_context3(nullptr);
            if (parser && parsed)
            {
                uint8_t* out = nullptr;
                int outSize = 0;
                av_parser_parse2(parser, parsed, &out, &outSize, par->extradata + 4,
                                 par->extradata_size - 4, AV_NOPTS_VALUE, AV_NOPTS_VALUE, 0);
                if (parsed->color_range != AVCOL_RANGE_UNSPECIFIED)
                    tags.range = parsed->color_range;
            }
            avcodec_free_context(&parsed);
            av_parser_close(parser);
        }
        break;
    case AV_CODEC_ID_VP8:
    case AV_CODEC_ID_VP9:
    {
        // The decoders ignore the container's tags, but codecpar may hold
        // them. If it claims anything, ask the first key frame. VP8 is BT.601
        // by definition, so there only the range can be in doubt.
        if (par->codec_id == AV_CODEC_ID_VP8)
            tags.space = AVCOL_SPC_BT470BG;
        if (tags.range == AVCOL_RANGE_UNSPECIFIED &&
            (par->codec_id == AV_CODEC_ID_VP8 || tags.space == AVCOL_SPC_UNSPECIFIED))
            break;
        // Only in a plain file: on a pipe, a file descriptor (fd:) or behind a
        // cache a second reader takes the data from the first, and a server may
        // not answer it. A FIFO is a file that cannot seek.
        const char* protocol = avio_find_protocol_name(formatCtx->url);
        if (!formatCtx->pb || !(formatCtx->pb->seekable & AVIO_SEEKABLE_NORMAL) || !protocol ||
            std::strcmp(protocol, "file") != 0)
            break;
        AVFormatContext* raw = nullptr;
        if (avformat_open_input(&raw, formatCtx->url, formatCtx->iformat, nullptr) < 0)
            break;
        AVFormatContextPtr probe(raw);
        AVPacketPtr packet(av_packet_alloc());
        while (packet && av_read_frame(probe.get(), packet.get()) >= 0)
        {
            if (packet->stream_index == videoStreamIndex)
            {
                readVpxColorTags(par->codec_id, packet->data, packet->size, tags.space,
                                 tags.range);
                break;
            }
            av_packet_unref(packet.get());
        }
        break;
    }
    default: // MPEG-4: codecpar
        break;
    }
}

void Decoder::resolveColorTags(const AVFrame* hwFrame, AVColorSpace& space,
                               AVColorPrimaries& primaries, AVColorRange& range) const
{
    const StreamColorTags& tags = streamTags_;
    space = hwFrame->colorspace;
    primaries = hwFrame->color_primaries;
    range = hwFrame->color_range;

    // CUVID says 0 (AVCOL_SPC_RGB) both for "G, B, R planes", which only a
    // 4:4:4 surface can be, and for "no description".
    bool planar444 = false;
    if (space == AVCOL_SPC_RGB)
    {
        const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(surfaceFormat(hwFrame));
        planar444 = desc && desc->log2_chroma_w == 0 && desc->log2_chroma_h == 0;
    }
    const bool described = tags.liveSpace && space != AVCOL_SPC_UNSPECIFIED &&
                           (space != AVCOL_SPC_RGB || planar444);
    if (!described)
    {
        space = tags.space == AVCOL_SPC_RGB ? AVCOL_SPC_UNSPECIFIED : tags.space;
        primaries = tags.primaries;
    }
    // "Limited" is also what CUVID says when the bitstream says nothing.
    if (!tags.liveRange || (!described && range != AVCOL_RANGE_JPEG))
        range = tags.range;
}

void Decoder::initRawPassthrough()
{
    NELUX_INFO("CUDA DECODER: rawvideo passthrough requested (no cuvid codec)");

    AVCodecParameters* par = formatCtx->streams[videoStreamIndex]->codecpar;
    NELUX_INFO("CUDA DECODER: rawvideo src_fmt={}",
               av_get_pix_fmt_name(static_cast<AVPixelFormat>(par->format)));

    // Open the FFmpeg software rawvideo decoder. It is a near-no-op decoder
    // (no entropy coding to undo) that just wraps the raw bytes into AVFrames
    // honoring width/height/format from the container.
    const AVCodec* codec = avcodec_find_decoder(AV_CODEC_ID_RAWVIDEO);
    if (!codec)
    {
        throw CxException("CUDA DECODER: FFmpeg rawvideo decoder not available");
    }

    AVCodecContext* codecCtxRaw = avcodec_alloc_context3(codec);
    if (!codecCtxRaw)
    {
        throw CxException("CUDA DECODER: Could not allocate rawvideo codec context");
    }
    codecCtx.reset(codecCtxRaw);

    FF_CHECK_MSG(avcodec_parameters_to_context(codecCtx.get(), par),
                 std::string("Failed to copy rawvideo codec parameters:"));

    // Software decode: no hw_device_ctx, no get_format callback. Keep threads
    // off — rawvideo is a trivial parser, threading only adds overhead.
    codecCtx->thread_count = 1;
    codecCtx->thread_type = 0;
    codecCtx->time_base = formatCtx->streams[videoStreamIndex]->time_base;

    int ret = avcodec_open2(codecCtx.get(), codec, nullptr);
    if (ret < 0)
    {
        char errbuf[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(ret, errbuf, sizeof(errbuf));
        throw CxException(std::string("Failed to open rawvideo codec: ") + errbuf);
    }

    hostFrames_ = true;

    // No hwframe pool needed: the consumer thread (decodeNextFrame /
    // decodeNextFrameML) converts to RGB24 and uploads it directly. This avoids
    // version-dependent hwframe API quirks (for example, CUDA hwcontexts that
    // do not support RGB software formats).
}

int Decoder::outputElemSize() const
{
    // VideoReader's rule for the tensor dtype: uint8 up to 8 bits, else uint16.
    return force_8bit || properties.bitDepth <= 8 ? 1 : 2;
}

bool Decoder::needsHostScale(const AVFrame* hwFrame) const
{
    // A stream of another size than its container says also ends up here.
    if (scaleOnHost_ || hwFrame->width < properties.width || hwFrame->height < properties.height)
        return true;
    // More than the picture is padding, which the converters leave out: a
    // column or row beside an odd size, and in H.264 the rest of a macroblock.
    // Some cameras write 1088 lines without a crop and say 1080 in the
    // container; libavcodec's decoder cuts those by the same rule.
    const int step = codecCtx->codec_id == AV_CODEC_ID_H264 ? 16 : 2;
    return FFALIGN(hwFrame->width, step) != FFALIGN(properties.width, step) ||
           FFALIGN(hwFrame->height, step) != FFALIGN(properties.height, step);
}

void Decoder::convertHostFrame(Frame& frame, void* outputBuffer, int outputPitch,
                               int elemSize)
{
    AVFrame* source = frame.get();
    const int width = properties.width;
    const int height = properties.height;
    const int rowBytes = width * 3 * elemSize;
    const uint8_t* rgb = source->data[0];
    int rgbPitch = source->linesize[0];

    // 16-bit destinations take RGB48LE, the same packed layout the CPU decode
    // path produces for a uint16 tensor. A source already in the output's
    // layout is uploaded as it is.
    const AVPixelFormat dstFmt = (elemSize == 2) ? AV_PIX_FMT_RGB48LE : AV_PIX_FMT_RGB24;
    if (source->format != dstFmt || source->width != width || source->height != height)
    {
        // The CPU path's converter, so tags, ranges, gray and odd widths come
        // out the same on both.
        if (!hostConverter_)
            hostConverter_ = std::make_unique<nelux::conversion::cpu::AutoToRGBConverter>();
        hostConverter_->setFixedOutput(width, height, elemSize == 1);
        // Slack for swscale's SIMD stores past the last pixel.
        const size_t needed = static_cast<size_t>(rowBytes) * height + 128;
        if (hostRgb_.size() < needed)
            hostRgb_.resize(needed);
        hostConverter_->convert(frame, hostRgb_.data());
        rgb = hostRgb_.data();
        rgbPitch = rowBytes;
    }

    // Pageable memory is staged before the call returns, so hostRgb_ may be
    // reused for the next frame at once.
    cudaError_t err = cudaMemcpy2DAsync(
        outputBuffer, outputPitch > 0 ? outputPitch : rowBytes, rgb, rgbPitch,
        rowBytes, height, cudaMemcpyHostToDevice, cudaStream_);
    if (err != cudaSuccess)
        throw CxException(std::string("CUDA DECODER: Host frame upload failed: ") +
                          cudaGetErrorString(err));
}

void Decoder::transferAndConvertFrame(Frame& frame, void* outputBuffer,
                                      int outputPitch, int elemSize)
{
    AVFrame* hwFrame = frame.get();

    // Input validation
    if (!hwFrame)
    {
        throw CxException("CUDA DECODER: Null hardware frame provided");
    }
    if (!outputBuffer)
    {
        throw CxException("CUDA DECODER: Null output buffer provided");
    }
    if (elemSize != 1 && elemSize != 2)
    {
        throw CxException("CUDA DECODER: Unsupported output element size " +
                          std::to_string(elemSize));
    }

    // hwFrame contains CUDA device pointers in data[0], data[1], etc.
    // For NV12: data[0] = Y plane, data[1] = UV plane (interleaved)
    // For YUV444: data[0] = Y, data[1] = U, data[2] = V (planar)

    if (hwFrame->format != AV_PIX_FMT_CUDA)
    {
        if (hostFrames_)
        {
            convertHostFrame(frame, outputBuffer, outputPitch, elemSize);
            return;
        }
        throw CxException(
            std::string("CUDA DECODER: Expected CUDA frame format, got ") +
            av_get_pix_fmt_name(static_cast<AVPixelFormat>(hwFrame->format)));
    }

    if (!hwFrame->hw_frames_ctx)
    {
        throw CxException("CUDA DECODER: Missing hardware frames context");
    }

    AVColorSpace space;
    AVColorPrimaries primaries;
    AVColorRange range;
    resolveColorTags(hwFrame, space, primaries, range);

    if (needsHostScale(hwFrame))
    {
        Frame host;
        if (av_hwframe_transfer_data(host.get(), hwFrame, 0) < 0)
            throw CxException("CUDA DECODER: Surface download for scaling failed");
        // An odd-sized picture has a padding column or row on its surface.
        const AVCodecParameters* par = formatCtx->streams[videoStreamIndex]->codecpar;
        if (host.get()->width == par->width + 1)
            host.get()->width = par->width;
        if (host.get()->height == par->height + 1)
            host.get()->height = par->height;
        host.get()->colorspace = space;
        host.get()->color_primaries = primaries;
        host.get()->color_range = range;
        convertHostFrame(host, outputBuffer, outputPitch, elemSize);
        return;
    }

    // The output's size, not the surface's. NVDEC's surfaces are even-sized,
    // so an odd-sized picture comes with a row or column more;
    // converted whole, the extra row landed past the caller's frame and the
    // extra column skewed every row.
    const int width = properties.width;
    const int height = properties.height;

    // Output RGB buffer pitch in BYTES (3 channels of elemSize bytes each,
    // contiguous or aligned).
    int rgbPitch = (outputPitch > 0) ? outputPitch : (width * 3 * elemSize);

    int colorSpace = streamTags_.gray ? static_cast<int>(ColorSpaceStandard_Gray)
                                      : mapColorSpace(space, primaries);
    // Untagged gray and YCgCo are full range, as on the CPU path (swsSourceRange).
    int colorRange = mapColorRange(range);
    if (range == AVCOL_RANGE_UNSPECIFIED && (streamTags_.gray || space == AVCOL_SPC_YCGCO))
        colorRange = ColorRange_Full;

    // Actual pixel format of the surface
    const AVPixelFormat swFormat = surfaceFormat(hwFrame);

    NELUX_TRACE("CUDA DECODER: Converting frame, sw_format={}, colorspace={}, range={}",
                av_get_pix_fmt_name(swFormat), colorSpace,
                colorRange == ColorRange_Full ? "full" : "limited");

    // A wider-than-8-bit destination is legal only for the formats that have an
    // RGB48 kernel in the switch below. Stated as an allowlist so that the
    // default for every format NOT named here is to throw — including formats
    // not yet wired into the switch at all, such as the 4:2:2 surfaces NVDEC
    // emits as NV16 / P210 / P212 on FFmpeg 9 (NV16 / P216 on 8.x).
    // Whoever adds such a case gets a loud error on the first 16-bit decode
    // instead of an 8-bit kernel writing half of a 16-bit frame, and does not
    // have to know this check exists. Adding a format that does have a wide
    // kernel means naming it here; forgetting is likewise loud, not silent.
    const bool hasWideKernel =
        (swFormat == AV_PIX_FMT_P010LE || swFormat == AV_PIX_FMT_P012LE ||
         swFormat == AV_PIX_FMT_P016LE || swFormat == AV_PIX_FMT_YUV444P10MSBLE ||
         swFormat == AV_PIX_FMT_YUV444P12MSBLE || swFormat == AV_PIX_FMT_YUV444P16LE);
    if (elemSize != 1 && !hasWideKernel)
    {
        throw CxException(std::string("CUDA DECODER: ") +
                          std::to_string(elemSize * 8) +
                          "-bit output requested for surface format '" +
                          av_get_pix_fmt_name(swFormat) +
                          "', which has no wider conversion kernel");
    }

    // Select appropriate kernel based on software format. The RGB48
    // (elemSize == 2) variants exist only for the >8-bit source formats,
    // because elemSize is 2 exactly when the source is >8-bit — see
    // outputElemSize().
    switch (swFormat)
    {
    // 4:2:0 formats (most common - NVDEC native output)
    case AV_PIX_FMT_NV12:
    {
        // 8-bit NV12: Y plane + interleaved UV plane
        const uint8_t* yPlane = hwFrame->data[0];
        const uint8_t* uvPlane = hwFrame->data[1];
        int yPitch = hwFrame->linesize[0];
        int uvPitch = hwFrame->linesize[1];

        launchNv12ToRgb24Separate(yPlane, uvPlane, yPitch, uvPitch,
                                  static_cast<uint8_t*>(outputBuffer), rgbPitch, width,
                                  height, colorSpace, colorRange, cudaStream_);
        break;
    }

    // FFmpeg 9 (FF_API_NVDEC_OLD_PIX_FMTS expired) labels 12-bit 4:2:0 NVDEC
    // surfaces P012 instead of P016. Both are MSB-aligned in 16-bit words, so
    // they share the P016 kernels; only the bit depth differs.
    case AV_PIX_FMT_P010LE:
    case AV_PIX_FMT_P012LE:
    case AV_PIX_FMT_P016LE:
    {
        // 10/12/16-bit 4:2:0: separate Y + interleaved UV device pointers.
        // Never synthesize UV as pY+surfaceHeight*pitch (ignores data[1]).
        const uint8_t* yPlane = hwFrame->data[0];
        const uint8_t* uvPlane = hwFrame->data[1];
        int yPitch = hwFrame->linesize[0];
        int uvPitch = hwFrame->linesize[1];
        int bitDepth = properties.bitDepth;
        if (swFormat == AV_PIX_FMT_P010LE)
            bitDepth = 10;
        else if (swFormat == AV_PIX_FMT_P012LE)
            bitDepth = 12;
        else if (bitDepth != 10 && bitDepth != 12 && bitDepth != 16)
            bitDepth = 16;
        if (elemSize == 2)
        {
            launchP016ToRgb48Separate(yPlane, uvPlane, yPitch, uvPitch,
                                      static_cast<uint8_t*>(outputBuffer),
                                      rgbPitch, width, height, colorSpace, colorRange,
                                      bitDepth, cudaStream_);
        }
        else
        {
            launchP016ToRgb24Separate(yPlane, uvPlane, yPitch, uvPitch,
                                      static_cast<uint8_t*>(outputBuffer),
                                      rgbPitch, width, height, colorSpace, colorRange,
                                      bitDepth, cudaStream_);
        }
        break;
    }

    // 4:4:4 formats (HEVC 4:4:4 on Ampere+)
    case AV_PIX_FMT_YUV444P:
    {
        // 8-bit YUV444: 3 separate planes
        const uint8_t* yPlane = hwFrame->data[0];
        const uint8_t* uPlane = hwFrame->data[1];
        const uint8_t* vPlane = hwFrame->data[2];
        int yuvPitch = hwFrame->linesize[0]; // Assuming same pitch for all planes

        NELUX_DEBUG("CUDA DECODER: Using YUV444 kernel (8-bit)");
        launchYuv444ToRgb24(yPlane, uPlane, vPlane, yuvPitch,
                            static_cast<uint8_t*>(outputBuffer), rgbPitch, width,
                            height, colorSpace, colorRange, cudaStream_);
        break;
    }

    // FFmpeg 9 labels 10/12-bit 4:4:4 NVDEC surfaces YUV444P10MSB /
    // YUV444P12MSB; FFmpeg 8 called the same MSB-aligned bytes YUV444P16.
    // The plain YUV444P10LE / YUV444P12LE formats are deliberately NOT here:
    // they are LSB-aligned (pixdesc shift 0) and these kernels assume samples
    // in the top bits, so they would decode near-black instead of throwing.
    // No NVDEC path emits them.
    case AV_PIX_FMT_YUV444P10MSBLE:
    case AV_PIX_FMT_YUV444P12MSBLE:
    case AV_PIX_FMT_YUV444P16LE:
    {
        // 10/12/16-bit YUV444: 3 separate 16-bit planes
        const uint8_t* yPlane = hwFrame->data[0];
        const uint8_t* uPlane = hwFrame->data[1];
        const uint8_t* vPlane = hwFrame->data[2];
        int yuvPitch = hwFrame->linesize[0];
        int bitDepth = (swFormat == AV_PIX_FMT_YUV444P10MSBLE)   ? 10
                       : (swFormat == AV_PIX_FMT_YUV444P12MSBLE) ? 12
                                                                 : 16;

        NELUX_DEBUG("CUDA DECODER: Using YUV444P16 kernel (10/12/16-bit), elemSize={}",
                    elemSize);
        if (elemSize == 2)
        {
            launchYuv444P16ToRgb48BD(yPlane, uPlane, vPlane, yuvPitch,
                                     static_cast<uint8_t*>(outputBuffer), rgbPitch, width,
                                     height, colorSpace, colorRange, bitDepth, cudaStream_);
        }
        else
        {
            launchYuv444P16ToRgb24BD(yPlane, uPlane, vPlane, yuvPitch,
                                     static_cast<uint8_t*>(outputBuffer), rgbPitch, width,
                                     height, colorSpace, colorRange, bitDepth, cudaStream_);
        }
        break;
    }

    default:
    {
        // Unsupported format - throw explicit error instead of silent fallback
        throw CxException(
            std::string("CUDA DECODER: Unsupported pixel format '") +
            av_get_pix_fmt_name(swFormat) +
            "' for GPU color conversion. "
            "Supported formats: NV12, P010LE, P012LE, P016LE, YUV444P, "
            "YUV444P10MSBLE, YUV444P12MSBLE, YUV444P16LE. "
            "Consider using CPU decoder for this format.");
    }
    }

    throwOnKernelLaunchError("color-conversion");

    // Note: We don't synchronize here - the stream ordering ensures
    // the conversion completes before the buffer is used
}

std::optional<Frame> Decoder::acquireDecodedFrame(double* frame_timestamp,
                                                  const char* logTag)
{
    (void)logTag;
    // Thread-local device: cudaSetDevice only on change.
    ensureCudaDeviceOnThread(cudaDeviceIndex_);
    waitForTorchConsumer();

    // Use the base class decoding thread infrastructure, but with our conversion
    if (!decodingThread.joinable())
    {
        startDecodingThread();
    }

    std::unique_lock<std::mutex> lock(queueMutex);
    queueCond.wait(lock, [this]
                   { return !frameQueue.empty() || isFinished || stopDecoding; });

    if (frameQueue.empty())
    {
        if (sizeWatch_->changed)
            throw CxException(kSizeChangeMessage);
        // The producer is the base class's decodingLoop, so a mid-stream
        // decode failure latches there and must surface here rather than
        // reading as a clean end of stream.
        throwIfDecodeFailed();
        return std::nullopt;
    }

    Frame frame = std::move(frameQueue.front());
    frameQueue.pop();
    producerBlocked_.store(true, std::memory_order_release);
    lock.unlock();
    // Entry ordering is now event-based (waitForProducer records cuvidDone on
    // the producer stream and makes cudaStream_ wait on it — no CPU sync).
    // The old cudaDeviceSynchronize-at-entry is removed; see waitForProducer.
    // NELUX_NVDEC_SKIP_ENTRY_SYNC=1 bypasses that event ordering (UNSAFE).
    if (frame_timestamp)
    {
        *frame_timestamp = getFrameTimestamp(frame.get());
    }

    return std::optional<Frame>(std::move(frame));
}

void Decoder::releaseDecodedFrame(Frame& frame)
{
    if (retireWorker_.joinable()) {
        recordDecodeComplete();
        {
            std::lock_guard<std::mutex> lock(retireMutex_);
            retiredFrame_.emplace(std::move(frame));
        }
        retireCond_.notify_one();
        return;
    }
    // Record the completion event so waitForDecodeComplete() remains functional
    // for external consumers. Unref-before-notify is preserved: the AVFrame
    // reference is dropped before the producer is released, otherwise a small
    // CUVID surface pool can advance/duplicate display output.
    if (decodeCompleteEvent_ && cudaStream_)
    {
        cudaError_t err = cudaEventRecord(decodeCompleteEvent_, cudaStream_);
        if (err != cudaSuccess)
        {
            throw CxException(std::string("CUDA DECODER: decodeComplete record failed: ") +
                              cudaGetErrorString(err));
        }
        // The AVFrame owns the CUVID output surface. Do not return it to the
        // decoder while the conversion stream may still read from it. Waiting
        // on this event is narrower than a device-wide synchronization.
        err = cudaEventSynchronize(decodeCompleteEvent_);
        if (err != cudaSuccess)
        {
            throw CxException(std::string("CUDA DECODER: conversion completion wait failed: ") +
                              cudaGetErrorString(err));
        }
    }

    // Conversion is complete and no longer reads the NVDEC surface. The
    // producer may now receive/decode the next frame and reuse that surface.
    // Drop the AVFrame reference before releasing the producer; otherwise a
    // small CUVID surface pool can advance/duplicate display output while the
    // just-consumed surface is still retained until the caller returns.
    av_frame_unref(frame.get());
    releaseProducer();
}

void Decoder::releaseProducer()
{
    {
        std::lock_guard<std::mutex> lock(queueMutex);
        producerBlocked_.store(false, std::memory_order_release);
    }
    producerCond.notify_one();
}

void Decoder::enableAsyncFrameRelease()
{
    if (retireWorker_.joinable()) return;
    retireStop_ = false;
    retireError_ = nullptr;
    retireWorker_ = std::thread([this] {
        for (;;) {
            std::unique_lock<std::mutex> lock(retireMutex_);
            retireCond_.wait(lock, [this] { return retireStop_ || retiredFrame_.has_value(); });
            if (retireStop_ && !retiredFrame_) return;
            Frame frame = std::move(*retiredFrame_);
            retiredFrame_.reset();
            retireBusy_ = true;
            lock.unlock();
            std::exception_ptr failure;
            try {
                ensureCudaDeviceOnThread(cudaDeviceIndex_);
                cudaError_t error = cudaEventSynchronize(decodeCompleteEvent_);
                if (error != cudaSuccess)
                    throw CxException(std::string("CUDA surface retirement failed: ") + cudaGetErrorString(error));
            } catch (...) { failure = std::current_exception(); }
            // The sole in-flight AVFrame owns the surface until conversion has
            // completed. Retirement happens off the Python calling thread.
            av_frame_unref(frame.get());
            releaseProducer();
            lock.lock();
            retireError_ = failure;
            retireBusy_ = false;
            lock.unlock();
            retireCond_.notify_all();
        }
    });
}

void Decoder::waitForRetiredFrame()
{
    if (!retireWorker_.joinable()) return;
    std::unique_lock<std::mutex> lock(retireMutex_);
    retireCond_.wait(lock, [this] { return !retiredFrame_ && !retireBusy_; });
    if (retireError_) std::rethrow_exception(retireError_);
}

void Decoder::stopFrameReleaseWorker()
{
    if (!retireWorker_.joinable()) return;
    {
        std::unique_lock<std::mutex> lock(retireMutex_);
        retireCond_.wait(lock, [this] { return !retiredFrame_ && !retireBusy_; });
        retireStop_ = true;
    }
    retireCond_.notify_one();
    retireWorker_.join();
}

void Decoder::ensureRgbBuffer(size_t bytes, const char* allocFailMessage)
{
    if (rgb24Buffer_ && rgb24BufferSize_ >= bytes)
    {
        return;
    }
    // Grow-only staging buffer. Prefer stream-ordered cudaMallocAsync (no CPU
    // sync, no device-wide stall); fall back to cudaMalloc when the pool is
    // unavailable. The old buffer is released with cudaFreeAsync when possible
    // so the free is also stream-ordered. Never freed on reconfigure — retained
    // across files (see reconfigure()).
    ensureCudaDeviceOnThread(cudaDeviceIndex_);
    void* newBuf = nullptr;
    cudaError_t err = cudaMallocAsync(&newBuf, bytes, cudaStream_);
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        newBuf = nullptr;
        err = cudaMalloc(&newBuf, bytes);
        if (err != cudaSuccess)
            throw CxException(allocFailMessage);
        if (rgb24Buffer_)
        {
            // Blocking free is rare (only on growth when async is unavailable).
            cudaFree(rgb24Buffer_);
        }
        rgb24Buffer_ = newBuf;
        rgb24BufferSize_ = bytes;
        return;
    }
    if (rgb24Buffer_)
    {
        cudaError_t ferr = cudaFreeAsync(rgb24Buffer_, cudaStream_);
        if (ferr != cudaSuccess)
        {
            cudaGetLastError();
            // Fall back to blocking free; still safe (only on growth).
            cudaFree(rgb24Buffer_);
        }
    }
    rgb24Buffer_ = newBuf;
    rgb24BufferSize_ = bytes;
}

bool Decoder::decodeNextFrame(void* buffer, double* frame_timestamp)
{
    return decodeNextFrameSelective(buffer, {}, frame_timestamp);
}

bool Decoder::decodeNextFrameSelective(void* buffer,
                                      const std::function<bool(int64_t)>& select,
                                      double* frame_timestamp)
{
    waitForRetiredFrame();
    if (!hwInitialized_)
    {
        NELUX_WARN("CUDA DECODER: Hardware not initialized");
        return false;
    }

    std::optional<Frame> frameOpt = acquireDecodedFrame(frame_timestamp, "CUDA DECODER");
    if (!frameOpt)
    {
        return false;
    }
    Frame& frame = *frameOpt;
    if (select)
    {
        const auto* raw = frame.get();
        int64_t pts = raw->best_effort_timestamp != AV_NOPTS_VALUE
            ? raw->best_effort_timestamp : raw->pts;
        bool selected = false;
        try { selected = select(pts); }
        catch (...) {
            av_frame_unref(frame.get());
            releaseProducer();
            throw;
        }
        if (!selected)
        {
            av_frame_unref(frame.get());
            releaseProducer();
            return true;
        }
    }
    ensureCudaDeviceOnThread(cudaDeviceIndex_);
    // Convert and transfer the frame
    // For hardware frames, we use our GPU-side conversion
    if (frame.get()->format == AV_PIX_FMT_CUDA || hostFrames_)
    {
        // Use intermediate aligned buffer to ensure kernel works correctly
        // and to support writing to unaligned host memory (CPU tensor)
        const int width = properties.width;
        const int height = properties.height;
        // Row size follows the destination element size: a >8-bit source (unless
        // force_8bit) is delivered as RGB48LE into a uint16 tensor, so every
        // pitch and copy extent below is 3 * elemSize bytes per pixel. Sizing
        // these as if the output were always RGB24 wrote only the first half of
        // a 16-bit tensor and left the rest of it uninitialised.
        const int elemSize = outputElemSize();
        const int rowBytes = width * 3 * elemSize;
        const bool outputOnDevice = isDeviceAccessiblePointer(buffer);
        if (!hostFrames_ && outputOnDevice)
        {
            // Direct-to-tensor fast path: device-accessible + contiguous
            // (pitch == rowBytes, which holds for VideoReader's HWC tensor).
            // Pass the tensor straight to the conversion kernel — no
            // rgb24Buffer_ staging, no D2D in Nsight (verify kernel dst == tensor).
            waitForProducer(frame.get());
            transferAndConvertFrame(frame, buffer, rowBytes, elemSize);
            // Keep the surface alive through conversion; releaseDecodedFrame
            // waits on the completion event before returning it to CUVID.
            releaseDecodedFrame(frame);
            orderTorchConsumer();
            return true;
        }
        int alignedPitch = (rowBytes + 255) & ~255;
        size_t alignedSize = static_cast<size_t>(alignedPitch) * height;
        {
            // Narrowed mutex: only the staging allocation needs serialisation.
            // Kernel launches + async copies on cudaStream_ are stream-ordered
            // and need no host-side lock.
            std::lock_guard<std::mutex> guard(cudaDecodeMutex_);
            ensureRgbBuffer(alignedSize, "CUDA DECODER: Alloc failed");
        }
        // Wait for cuvid's producer stream before reading the decode surface
        // (event-based, no CPU sync; skipped when SKIP_ENTRY_SYNC=1).
        if (!hostFrames_)
            waitForProducer(frame.get());
        // 1. Convert to aligned GPU buffer
        transferAndConvertFrame(frame, rgb24Buffer_, alignedPitch, elemSize);
        if (outputOnDevice)
        {
            // Staged device fallback (software-decoded or pitched layouts):
            // one D2D chain, completed before the decode surface is released.
            cudaError_t copy_err = cudaMemcpy2DAsync(
                buffer, rowBytes, rgb24Buffer_, alignedPitch, rowBytes, height,
                cudaMemcpyDeviceToDevice, cudaStream_);
            if (copy_err != cudaSuccess)
            {
                throw CxException(std::string("CUDA DECODER: Device copy failed: ") +
                                  cudaGetErrorString(copy_err));
            }
            releaseDecodedFrame(frame);
            orderTorchConsumer();
            return true;
        }
        else
        {
            // Host path: single cudaMemcpy2DAsync + Event, then one sync.
            // (The old code did stream-sync + blocking memcpy + second sync.)
            cudaError_t copy_err = cudaMemcpy2DAsync(
                buffer, rowBytes, rgb24Buffer_, alignedPitch, rowBytes, height,
                cudaMemcpyDeviceToHost, cudaStream_);
            if (copy_err != cudaSuccess)
            {
                throw CxException(std::string("CUDA DECODER: Host readback failed: ") +
                                  cudaGetErrorString(copy_err));
            }
            recordDecodeComplete();
            // Single exit sync for CPU visibility. Skipped when
            // NELUX_NVDEC_SKIP_EXIT_SYNC=1 (UNSAFE).
            if (!skipNvdecExitSync())
            {
                cudaError_t sync_err = cudaEventSynchronize(decodeCompleteEvent_);
                if (sync_err != cudaSuccess)
                {
                    throw CxException(std::string("CUDA DECODER: Event sync failed: ") +
                                      cudaGetErrorString(sync_err));
                }
            }
        }
    }
    else
    {
        // Do not attempt CPU conversion into a CUDA buffer.
        // Surface an error so the caller can fall back to a CPU decoder safely.
        av_frame_unref(frame.get());
        releaseProducer();
        throw CxException(kSizeChangeMessage);
    }

    releaseDecodedFrame(frame);

    return true;
}

bool Decoder::seek(double timestamp)
{
    waitForRetiredFrame();
    std::lock_guard<std::mutex> guard(cudaDecodeMutex_);

    // Stop decoding thread, clear queue, and seek
    stopDecodingThread();
    clearQueue();
    resetTimestampState();

    NELUX_TRACE("CUDA DECODER: Seeking to timestamp: {}", timestamp);
    if (timestamp < 0 || timestamp > properties.duration)
    {
        NELUX_WARN("CUDA DECODER: Timestamp out of bounds: {}", timestamp);
        startDecodingThread();
        return false;
    }

    int64_t ts = convertTimestamp(timestamp);
    int ret =
        av_seek_frame(formatCtx.get(), videoStreamIndex, ts, AVSEEK_FLAG_BACKWARD);

    if (ret < 0)
    {
        NELUX_DEBUG("CUDA DECODER: Seek failed to timestamp: {}", timestamp);
        startDecodingThread();
        return false;
    }

    avcodec_flush_buffers(codecCtx.get());
    sizeWatch_->changed = false;
    NELUX_TRACE("CUDA DECODER: Seek successful, codec buffers flushed");

    // A successful seek rebuilds the decoder's state from a keyframe, so a
    // failure latched against the old position no longer applies. This is the
    // only recovery point: clearQueue() must NOT clear it, or decode_batch
    // would launder a poisoned reader back into a silent short read.
    decodeError_.store(0, std::memory_order_relaxed);


    startDecodingThread();
    return true;
}

void Decoder::close()
{
    stopFrameReleaseWorker();
    NELUX_DEBUG("CUDA DECODER: Closing");

    std::lock_guard<std::mutex> guard(cudaDecodeMutex_);

    // Stop decoding thread first
    stopDecodingThread();

    // The reader may drop its output tensor immediately after close returns.
    // Finish queued consumer reads before that storage can be recycled.
    try
    {
        waitForTorchConsumer(true);
    }
    catch (const std::exception& ex)
    {
        NELUX_WARN("CUDA DECODER: consumer drain during close failed: {}", ex.what());
    }

    // Release RGB24 buffer (grow-only cache; freed only here, not on reconfigure)
    if (rgb24Buffer_)
    {
        if (cudaStream_)
        {
            cudaError_t aerr = cudaFreeAsync(rgb24Buffer_, cudaStream_);
            if (aerr != cudaSuccess)
            {
                cudaGetLastError();
                cudaFree(rgb24Buffer_);
            }
        }
        else
        {
            cudaFree(rgb24Buffer_);
        }
        rgb24Buffer_ = nullptr;
        rgb24BufferSize_ = 0;
    }

    hostConverter_.reset();
    hostFrames_ = false;

    // Release hardware device context
    if (hwDeviceCtx_)
    {
        av_buffer_unref(&hwDeviceCtx_);
        hwDeviceCtx_ = nullptr;
    }

    // Destroy CUDA event
    if (decodeCompleteEvent_)
    {
        cudaEventDestroy(decodeCompleteEvent_);
        decodeCompleteEvent_ = nullptr;
    }

    if (producerDoneEvent_)
    {
        cudaEventDestroy(producerDoneEvent_);
        producerDoneEvent_ = nullptr;
    }

    if (consumerDoneEvent_)
    {
        cudaEventDestroy(consumerDoneEvent_);
        consumerDoneEvent_ = nullptr;
    }
    torchConsumerStream_ = nullptr;
    hasTorchConsumer_ = false;

    // Destroy CUDA stream
    if (cudaStream_)
    {
        cudaStreamDestroy(cudaStream_);
        cudaStream_ = nullptr;
    }

    hwInitialized_ = false;

    // Call base class close
    nelux::Decoder::close();

    NELUX_DEBUG("CUDA DECODER: Closed");
}

bool Decoder::waitForDecodeComplete(unsigned int timeoutMs)
{
    if (!decodeCompleteEvent_)
    {
        NELUX_WARN("CUDA DECODER: waitForDecodeComplete called but event not created");
        return false;
    }
    if (timeoutMs == 0)
    {
        // Indefinite wait: single cudaEventSynchronize, no poll+sleep.
        cudaError_t err = cudaEventSynchronize(decodeCompleteEvent_);
        return (err == cudaSuccess);
    }
    // Bounded wait: poll via cudaEventQuery without sleeping (no 100us sleep).
    // Yields the thread instead of sleeping to avoid adding latency.
    cudaError_t err = cudaEventQuery(decodeCompleteEvent_);
    if (err == cudaSuccess)
        return true;
    auto start = std::chrono::steady_clock::now();
    while (true)
    {
        err = cudaEventQuery(decodeCompleteEvent_);
        if (err == cudaSuccess)
            return true;
        if (err != cudaErrorNotReady)
            return false;
        auto elapsed = std::chrono::steady_clock::now() - start;
        auto elapsedMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
        if (elapsedMs >= static_cast<long long>(timeoutMs))
            return false;
        std::this_thread::yield();
    }
}

bool Decoder::isOpen() const
{
    return hwInitialized_ && nelux::Decoder::isOpen();
}

void Decoder::setMLOutputMode(bool enable, const float meanRGB[3],
                              const float stdRGB[3])
{
    mlOutputMode_ = enable;

    if (enable && meanRGB && stdRGB)
    {
        // Pre-compute normalization constants
        // The kernels compute rgb * invStd - mean:
        // mean_cuda = mean / std
        // invStd_cuda = 1.0 / (std * 255.0)
        mlMean_.x = meanRGB[0] / stdRGB[0];
        mlMean_.y = meanRGB[1] / stdRGB[1];
        mlMean_.z = meanRGB[2] / stdRGB[2];

        mlInvStd_.x = 1.0f / (stdRGB[0] * 255.0f);
        mlInvStd_.y = 1.0f / (stdRGB[1] * 255.0f);
        mlInvStd_.z = 1.0f / (stdRGB[2] * 255.0f);

        NELUX_INFO("CUDA DECODER: ML output mode enabled with mean=[{:.3f}, {:.3f}, "
                   "{:.3f}], std=[{:.3f}, {:.3f}, {:.3f}]",
                   meanRGB[0], meanRGB[1], meanRGB[2], stdRGB[0], stdRGB[1], stdRGB[2]);
    }
    else if (enable)
    {
        // Default: no normalization (just convert to float and divide by 255)
        mlMean_.x = mlMean_.y = mlMean_.z = 0.0f;
        mlInvStd_.x = mlInvStd_.y = mlInvStd_.z = 1.0f / 255.0f;

        NELUX_INFO("CUDA DECODER: ML output mode enabled with default normalization "
                   "(divide by 255)");
    }
    else
    {
        NELUX_INFO("CUDA DECODER: ML output mode disabled");
    }
}

bool Decoder::decodeNextFrameML(void* buffer, double* frame_timestamp)
{
    waitForRetiredFrame();
    if (!hwInitialized_)
    {
        NELUX_WARN("CUDA DECODER: Hardware not initialized");
        return false;
    }

    if (!mlOutputMode_)
    {
        NELUX_WARN("CUDA DECODER: decodeNextFrameML called but ML mode not enabled");
        return false;
    }

    std::optional<Frame> frameOpt =
        acquireDecodedFrame(frame_timestamp, "CUDA DECODER ML");
    if (!frameOpt)
    {
        return false;
    }
    Frame& frame = *frameOpt;
    ensureCudaDeviceOnThread(cudaDeviceIndex_);
    // Convert and transfer the frame using unified two-step approach
    // (staging retained for the ML two-step by design).
    if (frame.get()->format == AV_PIX_FMT_CUDA || hostFrames_)
    {
        // Event-based producer ordering, no CPU sync.
        if (!hostFrames_)
            waitForProducer(frame.get());

        // Unified two-step conversion for ALL formats:
        // Step 1: Convert any format (NV12, P010, YUV444, etc.) to RGB24 using existing
        // kernels Step 2: Convert RGB24 (HWC) to BCHW with normalization
        //
        // Benefits:
        // - Single code path for all formats (simpler, easier to maintain)
        // - Consistent behavior across all codecs
        // - Negligible performance cost (~20 microseconds vs direct path)

        // Step 1: Check format and choose path
        AVPixelFormat swFormat = AV_PIX_FMT_NONE;
        if (frame.get()->format == AV_PIX_FMT_CUDA)
        {
            swFormat = surfaceFormat(frame.get());
        }

        // RGBA32 Path for NV12 (Fixes alignment stripes)
        if (swFormat == AV_PIX_FMT_NV12 && !streamTags_.gray && !needsHostScale(frame.get()))
        {
            int width = properties.width;
            int height = properties.height;
            int rgbaPitch = width * 4; // Always 256-byte aligned for 1920 (7680)
            size_t rgbaSize = rgbaPitch * height;

            { std::lock_guard<std::mutex> _g(cudaDecodeMutex_); ensureRgbBuffer(rgbaSize, "CUDA DECODER: RGBA Alloc failed"); }

            // NV12 -> RGBA32
            const uint8_t* yPlane = frame.get()->data[0];
            const uint8_t* uvPlane = frame.get()->data[1];
            int yPitch = frame.get()->linesize[0];
            int uvPitch = frame.get()->linesize[1];

            AVColorSpace space;
            AVColorPrimaries primaries;
            AVColorRange range;
            resolveColorTags(frame.get(), space, primaries, range);
            int colorSpace = mapColorSpace(space, primaries);
            int colorRange = mapColorRange(range);

            launchNv12ToRgba32Separate(
                yPlane, uvPlane, yPitch, uvPitch, static_cast<uint8_t*>(rgb24Buffer_),
                rgbaPitch, width, height, colorSpace, colorRange, cudaStream_);

            // RGBA32 -> BCHW Float32.
            // There is no launchRgba32ToBchwFP16 kernel: the NV12 ML branch
            // cannot honour mlUseFP16_, so fail loudly instead of silently
            // writing 4-byte floats into a 2-byte-per-element half tensor
            // (which would corrupt the output and overrun the buffer).
            // FP16 callers must go through the fallback RGB24 path below,
            // which does have an FP16 kernel.
            if (mlUseFP16_)
            {
                throw CxException("CUDA DECODER ML mode: FP16 output is not "
                                  "supported for NV12 input (no RGBA32->BCHW "
                                  "half-precision kernel exists). Use FP32 "
                                  "output for NV12 sources.");
            }
            launchRgba32ToBchw(static_cast<uint8_t*>(rgb24Buffer_), rgbaPitch,
                               static_cast<float*>(buffer), width, height, mlMean_,
                               mlInvStd_, cudaStream_);
            // No intra-branch sync: the outer stream sync below (or the event
            // barrier for async consumers) orders consumer work against the
            // conversion kernel without paying a second CPU stall per frame.
        }
        else
        {
            // Legacy/Fallback Path for P010, P016 etc.
            int width = properties.width;
            int height = properties.height;
            int rgbPitch = (width * 3 + 255) & ~255;
            size_t rgb24Size = rgbPitch * height;
            { std::lock_guard<std::mutex> _g(cudaDecodeMutex_); ensureRgbBuffer(rgb24Size, "CUDA DECODER: RGB Alloc failed"); }

            // ML output is always float32/float16 BCHW, produced from an 8-bit
            // RGB24 intermediate whatever the source depth, so this stays at
            // elemSize 1 even for a 10/12/16-bit source.
            transferAndConvertFrame(frame, rgb24Buffer_, rgbPitch, /*elemSize=*/1);

            if (mlUseFP16_)
            {
                launchRgb24ToBchwFP16(static_cast<uint8_t*>(rgb24Buffer_), rgbPitch,
                                      static_cast<half*>(buffer), width, height,
                                      mlMean_, mlInvStd_, cudaStream_);
            }
            else
            {
                launchRgb24ToBchw(static_cast<uint8_t*>(rgb24Buffer_), rgbPitch,
                                  static_cast<float*>(buffer), width, height, mlMean_,
                                  mlInvStd_, cudaStream_);
            }
        }

        // Both ML branches end in an unchecked BCHW launch (the NV12 branch also
        // launches the RGBA32 conversion; the fallback branch's RGB24 step is
        // checked inside transferAndConvertFrame). One check here covers every
        // launch above it — cudaStreamSynchronize below would not report any of
        // them, so an arch-mismatched build would otherwise hand back black
        // frames with no error at all.
        //
        // Note for whoever revives this path: decodeNextFrameML currently has no
        // caller anywhere in the repo (ML mode is not bound to Python either), so
        // this whole function is dead-stripped out of the shipped module and this
        // check has never executed. It is here so the path is not resurrected
        // without it, not because it is protecting anything today. The live NVDEC
        // path is decodeNextFrame -> transferAndConvertFrame, checked above.
        throwOnKernelLaunchError("ML color-conversion");

        // Complete the two-kernel chain before releasing the NVDEC surface.
        // Staging remains for the ML two-step by design.
        releaseDecodedFrame(frame);
        orderTorchConsumer();
        return true;
    }
    else
    {
        throw CxException("CUDA DECODER ML mode: Received non-CUDA frame.");
    }

    releaseDecodedFrame(frame);

    return true;
}

void Decoder::reconfigure(const std::string& filePath)
{
    waitForRetiredFrame();
    std::lock_guard<std::mutex> guard(cudaDecodeMutex_);

    NELUX_INFO("CUDA DECODER: Reconfiguring for new file: {}", filePath);

    // Stop decoding thread first
    stopDecodingThread();
    // Reconfigure may replace the reader's shared tensor. Drain its consumers
    // before returning control to that allocation change.
    waitForTorchConsumer(true);
    clearQueue();
    resetTimestampState();

    // Reset codec context (but keep hardware context!)
    if (codecCtx)
    {
        avcodec_flush_buffers(codecCtx.get());
        codecCtx.reset();
        NELUX_DEBUG("CUDA DECODER: Codec context reset");
    }

    // Reset format context
    if (formatCtx)
    {
        formatCtx.reset();
        NELUX_DEBUG("CUDA DECODER: Format context reset");
    }

    // Reset state
    videoStreamIndex = -1;
    isFinished = false;
    seekRequested = false;
    cachedFilePath_ = "";

    // Reset batch decoder if initialized
    if (batch_decoder_)
    {
        batch_decoder_.reset();
        cached_frame_count_ = -1;
    }

    // Re-initialize with new file
    // IMPORTANT: We keep hwDeviceCtx_, cudaStream_, and decodeCompleteEvent_
    openFile(filePath);
    findVideoStream();

    // Use hardware acceleration version, NOT the base class software version
    initCodecContextWithHwAccel();
    setProperties();

    // Grow-only staging buffer: retained across reconfigure to avoid
    // re-alloc stalls. It will grow on demand in ensureRgbBuffer; never freed
    // here (freed only in close()).

    // Re-enable ML output mode if it was enabled
    if (mlOutputMode_)
    {
        // Re-apply ML mode settings
        // Note: mlMean_ and mlInvStd_ are preserved from previous initialization
        // or from setMLOutputMode calls
        NELUX_DEBUG("CUDA DECODER: Re-enabling ML output mode after reconfigure");
        // No need to call setMLOutputMode again since settings are preserved
    }

    // Cache the file path
    cachedFilePath_ = filePath;

    // Restart decoding thread
    hwInitialized_ = true;
    // The new demuxer/codec opened successfully; errors from the previous file
    // must no longer poison EOF on this one. Match the software reconfigure.
    decodeError_.store(0, std::memory_order_relaxed);
    if (!syncMode_)
        startDecodingThread();

    NELUX_INFO("CUDA DECODER: Reconfigured successfully for: {}", filePath);
}

bool Decoder::rewindToStart()
{
    if (!canRewindViaSeek())
        return false;
    return seek(0.0);
}

nelux::Tensor Decoder::decode_batch(const std::vector<int64_t>& indices)
{
    NELUX_DEBUG("CUDA DECODER: decode_batch called with {} indices", indices.size());

    // Determine output properties. The empty-index early return uses the same
    // rule, so a zero-length batch has the dtype the caller would have got had
    // the batch been populated.
    const int elemSize = outputElemSize();
    const nelux::ScalarType dtype = (elemSize == 1) ? nelux::kUInt8 : nelux::kUInt16;

    if (indices.empty())
    {
        return nelux::empty({0, properties.height, properties.width, 3},
                            nelux::TensorOptions()
                                .dtype(dtype)
                                .device(nelux::kCUDA, cudaDeviceIndex_));
    }

    // Group requested positions by frame index (dedups, sorts, and records every
    // output slot each unique frame must be copied to).
    std::map<int64_t, std::vector<size_t>> position_map;
    for (size_t i = 0; i < indices.size(); i++)
    {
        position_map[indices[i]].push_back(i);
    }

    // Get sorted unique frames
    std::vector<int64_t> sorted_frames;
    sorted_frames.reserve(position_map.size());
    for (const auto& pair : position_map)
    {
        sorted_frames.push_back(pair.first);
    }

    // Allocate output tensor on GPU
    auto options =
        nelux::TensorOptions().dtype(dtype).device(nelux::kCUDA, cudaDeviceIndex_);
    nelux::Tensor output = nelux::empty(
        {static_cast<int64_t>(indices.size()), properties.height, properties.width, 3},
        options);

    // Direct-to-tensor batch: decode each requested frame straight into its
    // output slice (no frame_buffer staging). Skipped frames decode into one
    // discard buffer. Duplicates fan out via async D2D copies on the batch
    // decoder stream; the stream is drained before this local decoder dies.
    size_t frame_size_bytes = static_cast<size_t>(properties.width) *
                              static_cast<size_t>(properties.height) * 3 * elemSize;
    nelux::Tensor frame_buffer = nelux::empty(
        {properties.height, properties.width, 3}, options);

    // NVDEC seek/flush timestamps are not a reliable frame ordinal around
    // keyframe boundaries, and flushing the live CUVID context to zero can
    // duplicate an early display frame.  Use a fresh, isolated NVDEC decoder
    // and count its ordered outputs from frame zero, matching normal iteration
    // without disturbing this reader's streaming state.
    if (decodingThread.joinable())
    {
        stopDecodingThread();
        clearQueue();
    }
    // The constructor already ran initialize() on this exact path — opening the
    // container, running find_stream_info, opening the codec and starting the
    // producer. Reconfiguring to the same file immediately afterwards tore all
    // of that down and rebuilt it, doubling the cost of every decode_batch call
    // for identical resulting state (reconfigure preserves mlOutputMode_, and
    // ML mode only gates decodeNextFrameML, which this path never calls).
    Decoder batchDecoder(cachedFilePath_, numThreads, cudaDeviceIndex_,
                         resizeWidth_, resizeHeight_, requestedVideoStreamIndex_);
    batchDecoder.setForce8Bit(force_8bit);

    // Drive the isolated decoder through the same streaming decode+convert path
    // that normal iteration uses (decodeNextFrame). That path pops each frame
    // from the producer thread and, before converting, waits on cuvid's own
    // producer stream (see waitForFrameProducerStream) then synchronizes the
    // conversion — so every returned frame is complete and correct. Hand-driving
    // avcodec_receive_frame + transferAndConvertFrame here instead raced cuvid's
    // surface writes (previous/torn frames). Count ordered outputs from frame
    // zero and copy out the requested targets, duplicates included.
    int64_t decoded_frame = -1;
    double frame_ts = 0.0;

    cudaStream_t bstream = batchDecoder.getCudaStream();
    for (int64_t target_frame : sorted_frames)
    {
        const auto& positions = position_map[target_frame];
        // Advance through unrequested frames into the discard buffer.
        while (decoded_frame + 1 < target_frame)
        {
            if (!batchDecoder.decodeNextFrame(frame_buffer.data_ptr(), &frame_ts))
            {
                throw CxException("CUDA batch decode reached EOF before frame " +
                                  std::to_string(target_frame));
            }
            ++decoded_frame;
        }
        // Decode the requested frame directly into its first output slice
        // (direct-to-tensor: kernel dst == tensor, no staging D2D).
        {
            void* dst = output[positions[0]].data_ptr();
            if (!batchDecoder.decodeNextFrame(dst, &frame_ts))
            {
                throw CxException("CUDA batch decode reached EOF before frame " +
                                  std::to_string(target_frame));
            }
            ++decoded_frame;
        }
        // Fan out duplicates via a single async D2D chain on the decode stream.
        for (size_t k = 1; k < positions.size(); ++k)
        {
            cudaError_t copy_err = cudaMemcpyAsync(
                output[positions[k]].data_ptr(), output[positions[0]].data_ptr(),
                frame_size_bytes, cudaMemcpyDeviceToDevice, bstream);
            if (copy_err != cudaSuccess)
            {
                throw CxException(std::string("CUDA batch copy failed: ") +
                                  cudaGetErrorString(copy_err));
            }
        }
    }
    // The batch decoder owns bstream and destroys it on return. Recording that
    // short-lived external stream with PyTorch's allocator leaves a dangling
    // stream reference in output; freeing the tensor then aborts the process.
    // Finish the duplicate copies here so output needs no external-stream
    // allocator record or torch-side wait after the decoder is gone.
    cudaError_t done = cudaStreamSynchronize(bstream);
    if (done != cudaSuccess)
        throw CxException(std::string("CUDA batch completion wait failed: ") +
                          cudaGetErrorString(done));

    return output;
}

} // namespace nelux::backends::cuda

#endif // NELUX_ENABLE_CUDA
