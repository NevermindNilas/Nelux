#include <spdlog/spdlog.h>
// Decoder.cpp
#include "Decoder.hpp"
#include "BatchDecoder.hpp"
#include "conversion/cpu/AutoToRGB.hpp"
#include <cerrno>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <cstring>
extern "C"
{
#include <libavutil/avstring.h>
#include <libavutil/display.h>
}
#ifdef _WIN32
#include <malloc.h>
#endif

using namespace nelux::error;

namespace
{
// AVERROR_EOF is the only code that means "the file ended". Most other
// failures leave the stream unfinished, and none of the read sites can
// resume from one: each responds by flushing the decoder and draining, so a
// code exempted here is not retried, it is reported as a complete video.
//
// Two classes of codes are NOT latched as fatal:
//  * AVERROR(EAGAIN) and AVERROR_EXIT cannot arrive here at all (Nelux sets
//    neither AVFMT_FLAG_NONBLOCK nor an interrupt callback; av_read_frame
//    never returns EAGAIN), so treating them as stream corruption would turn
//    an impossible/transient condition into a poisoned reader.
//  * AVERROR(ETIMEDOUT) can arrive from a stalled network source. It means
//    the read timed out, not that the container is damaged; latching it would
//    permanently poison the reader for a transient stall. A successful seek
//    or reconfigure() still clears any latched error, so a caller who
//    believes the stall was transient can seek and carry on.
bool isFatalReadError(int err)
{
    if (err == AVERROR_EOF || err == AVERROR(EAGAIN) || err == AVERROR_EXIT ||
        err == AVERROR(ETIMEDOUT))
        return false;
    return true;
}
} // namespace


namespace nelux
{
// Convert workers idle on cv.wait when queue empty. Default leaves one
// decode thread's worth of headroom: clamp(hw - decodeThreads, 1, 8).
// Caps steady-state convert-pool RAM (4K RSS ~200MB, not ~800MB) with ~same
// fps as the old min(hw,16) default. 0 = polite (no workers, no fanout,
// torchcodec-like footprint). Explicit N (convert_workers=N) and
// NELUX_CONVERT_WORKERS=N override, including 0.
static int defaultConvertWorkers(int decodeThreads)
{
    if (const char* env = std::getenv("NELUX_CONVERT_WORKERS"))
    {
        const int v = std::atoi(env);
        if (v >= 0)
            return v;
    }
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0)
        return 4;
    const int decode = (decodeThreads > 0) ? decodeThreads : (hw / 2);
    int avail = hw - decode;
    if (avail < 1)
        avail = 1;
    if (avail > 8)
        avail = 8;
    return avail;
}

// Override syncMaxInFlight_ via env var for tuning sweeps.
static size_t defaultMaxInFlight(size_t fallback)
{
    if (const char* env = std::getenv("NELUX_MAX_INFLIGHT"))
    {
        const int v = std::atoi(env);
        if (v > 0)
            return static_cast<size_t>(v);
    }
    return fallback;
}

// In-flight cap from frame size: clamp(64MB / frameBytes, 4, 16).
// 4K RGB (~25MB) -> 4; 1080p (~6MB) -> 10; 720p (~2.7MB) -> 16 (capped).
// Env override wins (tuning sweeps). 0 frameBytes = geometry unknown yet.
static size_t computeMaxInFlightForBytes(size_t frameBytes)
{
    if (const char* env = std::getenv("NELUX_MAX_INFLIGHT"))
    {
        const int v = std::atoi(env);
        if (v > 0)
            return static_cast<size_t>(v);
    }
    if (frameBytes == 0)
        return 8;
    size_t v = (64u * 1024u * 1024u) / frameBytes;
    if (v < 4)
        v = 4;
    if (v > 16)
        v = 16;
    return v;
}

// 64B-aligned pool allocation with trailing slack for swscale SIMD over-read
// on odd widths. Dst stride headroom is FFALIGN(W*C*elem,32); dstLineSize
// passed to swscale stays tight (arbitrary) so tensors stay contiguous HWC.
// Slack covers the final row; inter-row over-read lands in the next row
// (still in-bounds since rows are contiguous) or in the trailing slack.
static inline size_t ffAlign32(size_t x) { return (x + 31) & ~size_t(31); }
static constexpr size_t kPoolSlack = 128;
static uint8_t* alignedAlloc64(size_t nbytes)
{
    const size_t allocBytes = nbytes + kPoolSlack;
#ifdef _WIN32
    void* p = _aligned_malloc(allocBytes, 64);
    return static_cast<uint8_t*>(p);
#else
    void* p = nullptr;
    if (::posix_memalign(&p, 64, allocBytes) != 0)
        return nullptr;
    return static_cast<uint8_t*>(p);
#endif
}
static void alignedFree64(uint8_t* p) noexcept
{
    if (!p)
        return;
#ifdef _WIN32
    _aligned_free(p);
#else
    ::free(p);
#endif
}

// Default behavior for the async (prefetch=True) path: route raw frames
// through the sync convert worker pool to parallelize libswscale color convert.
// Set NELUX_ASYNC_FANOUT=0 to fall back to the old single-thread consumer
// convert path.
static bool defaultAsyncFanout()
{
    if (const char* env = std::getenv("NELUX_ASYNC_FANOUT"))
    {
        return std::atoi(env) != 0;
    }
    return true;
}

// ── Demuxer probe opt-ins (flags only; full probe stays the default) ────────
// NELUX_AVIO_KB=N caps the probe buffer to N KiB (fast path, opt-in).
// NELUX_FULL_PROBE=1 forces the full find_stream_info pass even where the
// fast path would apply (escape hatch). The fast path applies ONLY to
// MP4/MOV with nb_frames > 0; TS / raw / VFR and anything without nb_frames
// keeps the full probe. probeFile() and openFile() share this helper so
// probe() and VideoReader.properties always agree.
static int avioProbeKB()
{
    if (const char* env = std::getenv("NELUX_AVIO_KB"))
    {
        const int v = std::atoi(env);
        if (v > 0)
            return v;
    }
    return 0;
}

static bool forceFullProbe()
{
    if (const char* env = std::getenv("NELUX_FULL_PROBE"))
        return std::atoi(env) != 0;
    return false;
}

static bool isMp4MovPath(const std::string& path)
{
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos)
        return false;
    std::string ext = path.substr(dot + 1);
    for (auto& c : ext)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext == "mp4" || ext == "mov" || ext == "m4v";
}

static void applyFastProbeBudget(AVFormatContext* fmt, int avioKB)
{
    // Cap both knobs libav sizes stream analysis with. 0.5 s analyzeduration
    // is enough for MP4/MOV headers that already carry nb_frames; the full
    // defaults stay for everything else.
    fmt->probesize = static_cast<int64_t>(avioKB) * 1024;
    fmt->max_analyze_duration = 500000;
}

Decoder::Decoder(int numThreads)
    : converter(nullptr), formatCtx(nullptr), codecCtx(nullptr), pkt(nullptr),
      videoStreamIndex(-1), numThreads(numThreads)
{
    syncConvertWorkerCount_ = defaultConvertWorkers(numThreads);
    // Capped from frame size once geometry is known (see initialize/
    // reconfigure); 8 is the pre-probe neutral value, not the old fixed 32.
    syncMaxInFlight_ = defaultMaxInFlight(8);
    asyncFanoutEnabled_ = defaultAsyncFanout() && syncConvertWorkerCount_ > 0;
    outputBufferPool_ = std::make_shared<OutputBufferPool>();
    NELUX_DEBUG("BASE DECODER: Decoder constructed (sync_workers={}, max_inflight={})",
                syncConvertWorkerCount_, syncMaxInFlight_);
}

Decoder::Decoder(int numThreads, int resizeWidth, int resizeHeight)
    : converter(nullptr), formatCtx(nullptr), codecCtx(nullptr), pkt(nullptr),
      videoStreamIndex(-1), numThreads(numThreads)
{
    resizeWidth_ = (resizeWidth > 0 && resizeHeight > 0) ? resizeWidth : 0;
    resizeHeight_ = (resizeWidth > 0 && resizeHeight > 0) ? resizeHeight : 0;
    syncConvertWorkerCount_ = defaultConvertWorkers(numThreads);
    // Capped from frame size once geometry is known (see initialize/
    // reconfigure); 8 is the pre-probe neutral value, not the old fixed 32.
    syncMaxInFlight_ = defaultMaxInFlight(8);
    asyncFanoutEnabled_ = defaultAsyncFanout() && syncConvertWorkerCount_ > 0;
    outputBufferPool_ = std::make_shared<OutputBufferPool>();
    NELUX_DEBUG("BASE DECODER: Decoder constructed with resize={}x{} (sync_workers={}, max_inflight={})",
                resizeWidth_, resizeHeight_, syncConvertWorkerCount_, syncMaxInFlight_);
}

Decoder::~Decoder()
{
    NELUX_DEBUG("BASE DECODER: Decoder destructor called");
    close();
}

Decoder::Decoder(Decoder&& other) noexcept
    : formatCtx(std::move(other.formatCtx)), codecCtx(std::move(other.codecCtx)),
      pkt(std::move(other.pkt)), videoStreamIndex(other.videoStreamIndex),
      properties(std::move(other.properties)), frame(std::move(other.frame)),
      converter(std::move(other.converter))
{
    NELUX_DEBUG("BASE DECODER: Decoder move constructor called");
    inputTimestampOrigin_.store(other.inputTimestampOrigin_.load());
    requestedVideoStreamIndex_ = other.requestedVideoStreamIndex_;
    resizeWidth_ = other.resizeWidth_;
    resizeHeight_ = other.resizeHeight_;
    other.videoStreamIndex = -1;
    other.resizeWidth_ = 0;
    other.resizeHeight_ = 0;
}

Decoder& Decoder::operator=(Decoder&& other) noexcept
{
    NELUX_DEBUG("BASE DECODER: Decoder move assignment operator called");
    if (this != &other)
    {
        close();

        formatCtx = std::move(other.formatCtx);
        codecCtx = std::move(other.codecCtx);
        pkt = std::move(other.pkt);
        videoStreamIndex = other.videoStreamIndex;
        requestedVideoStreamIndex_ = other.requestedVideoStreamIndex_;
        properties = std::move(other.properties);
        inputTimestampOrigin_.store(other.inputTimestampOrigin_.load());
        frame = std::move(other.frame);
        converter = std::move(other.converter);
        resizeWidth_ = other.resizeWidth_;
        resizeHeight_ = other.resizeHeight_;

        other.videoStreamIndex = -1;
        other.resizeWidth_ = 0;
        other.resizeHeight_ = 0;
    }
    return *this;
}

// Return a non-null C string for libav name lookups that may yield nullptr.
static const char* safeStr(const char* s)
{
    return s ? s : "unknown";
}

// Select the decoder nelux will actually use for a codec id. AV1 is forced to a
// software decoder (preferring libdav1d) to avoid the built-in decoder's
// hardware-first path failing on unsupported platforms; everything else uses the
// default decoder. Shared by initCodecContext() (which opens it) and
// extractVideoProperties() (which reports its name), so probe() and the live
// decoder always agree on the reported `codec`.
static const AVCodec* selectDecoderForId(AVCodecID codec_id)
{
    const AVCodec* codec = nullptr;
    if (codec_id == AV_CODEC_ID_AV1)
    {
        const char* av1_decoders[] = {"libdav1d", "libaom-av1", "av1", nullptr};
        for (int i = 0; av1_decoders[i] != nullptr && !codec; ++i)
        {
            codec = avcodec_find_decoder_by_name(av1_decoders[i]);
        }
    }
    if (!codec)
    {
        codec = avcodec_find_decoder(codec_id);
    }
    return codec;
}

const AVCodec* alphaDecoderFor(const AVStream* stream, int outputChannels)
{
    const AVCodecID id = stream->codecpar->codec_id;
    if (outputChannels != 4 || (id != AV_CODEC_ID_VP8 && id != AV_CODEC_ID_VP9))
        return nullptr;
    const AVDictionaryEntry* mode = av_dict_get(stream->metadata, "alpha_mode", nullptr, 0);
    if (!mode || std::strcmp(mode->value, "1") != 0)
        return nullptr;
    return avcodec_find_decoder_by_name(id == AV_CODEC_ID_VP8 ? "libvpx" : "libvpx-vp9");
}

// Pixel format negotiation for software decoding.
static AVPixelFormat preferSoftwareFormat(AVCodecContext* ctx, const enum AVPixelFormat* pix_fmts)
{
    const enum AVPixelFormat* p;

    // Log all available formats for debugging
    NELUX_DEBUG("Pixel format negotiation - available formats:");
    for (p = pix_fmts; *p != AV_PIX_FMT_NONE; p++)
    {
        const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(*p);
        bool is_hw = desc && (desc->flags & AV_PIX_FMT_FLAG_HWACCEL);
        NELUX_DEBUG("  - {} ({})", av_get_pix_fmt_name(*p),
                    is_hw ? "hardware" : "software");
    }

    // First pass: prefer common software-decoded YUV formats that our converter
    // handles well
    static const AVPixelFormat preferred_formats[] = {
        AV_PIX_FMT_YUV420P,     AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV420P10BE,
        AV_PIX_FMT_YUV422P,     AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P,
        AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_NV12,        AV_PIX_FMT_P010LE,
        AV_PIX_FMT_GBRP,        AV_PIX_FMT_RGB24,       AV_PIX_FMT_BGR24,
        AV_PIX_FMT_NONE};

    for (int i = 0; preferred_formats[i] != AV_PIX_FMT_NONE; i++)
    {
        for (p = pix_fmts; *p != AV_PIX_FMT_NONE; p++)
        {
            if (*p == preferred_formats[i])
            {
                NELUX_INFO("Selected preferred pixel format: {}",
                           av_get_pix_fmt_name(*p));
                return *p;
            }
        }
    }

    // Second pass: accept any software format
    for (p = pix_fmts; *p != AV_PIX_FMT_NONE; p++)
    {
        const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(*p);
        if (desc && !(desc->flags & AV_PIX_FMT_FLAG_HWACCEL))
        {
            NELUX_INFO("Selected software pixel format: {}",
                       av_get_pix_fmt_name(*p));
            return *p;
        }
    }

    // Last resort: if no software format is available, fail to avoid
    // returning a hardware-only format (which can crash CPU decode).
    if (*pix_fmts != AV_PIX_FMT_NONE)
    {
        NELUX_ERROR("No software pixel format available (first is {}).",
                    av_get_pix_fmt_name(*pix_fmts));
    }
    else
    {
        NELUX_ERROR("No suitable pixel format found!");
    }
    return AV_PIX_FMT_NONE;
}

// The same for RGBA output: a format with alpha where the decoder offers one
// (HEVC with an alpha layer).
static AVPixelFormat preferAlphaFormat(AVCodecContext* ctx, const enum AVPixelFormat* pix_fmts)
{
    for (const enum AVPixelFormat* p = pix_fmts; *p != AV_PIX_FMT_NONE; p++)
    {
        const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(*p);
        if (desc && (desc->flags & AV_PIX_FMT_FLAG_ALPHA) &&
            !(desc->flags & AV_PIX_FMT_FLAG_HWACCEL))
            return *p;
    }
    return preferSoftwareFormat(ctx, pix_fmts);
}

void configureSoftwareDecoder(AVCodecContext* ctx, int outputChannels)
{
    ctx->get_format = outputChannels == 4 ? preferAlphaFormat : preferSoftwareFormat;
    // Without this libavcodec skips a left crop that would leave the planes
    // unaligned, and the frame comes out wider than the stream says.
    ctx->flags |= AV_CODEC_FLAG_UNALIGNED;
}

AVColorRange grayRangeOf(const AVStream* stream)
{
    const AVCodecParameters* par = stream->codecpar;
    if (par->codec_id != AV_CODEC_ID_MAGICYUV)
        return AVCOL_RANGE_UNSPECIFIED;
    return par->color_range == AVCOL_RANGE_UNSPECIFIED ? AVCOL_RANGE_JPEG : par->color_range;
}

// Fill VideoProperties entirely from the demuxer + codec parameters, without
// opening (or needing) a decoder. This is the shared core used both by the live
// decoder (Decoder::setProperties) and the decode-free probe path
// (nelux::probeFile): every field is derived from AVFormatContext / AVStream /
// AVCodecParameters, never from an AVCodecContext, so no avcodec_open2 (and its
// resolution-sized reference-frame allocation) is required.
void Decoder::extractVideoProperties(AVFormatContext* formatCtx, int vIdx,
                                     VideoProperties& properties)
{
    AVStream* stream = formatCtx->streams[vIdx];
    const AVCodecParameters* vpar = stream->codecpar;

    properties.width = vpar->width;
    properties.height = vpar->height;
    properties.rotationDegrees = 0.0;
    properties.displayHFlip = false;
    if (const auto* side = av_packet_side_data_get(vpar->coded_side_data,
            vpar->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
        side && side->size >= 9 * sizeof(int32_t)) {
        int32_t matrix[9];
        std::memcpy(matrix, side->data, sizeof(matrix));
        const double determinant = static_cast<double>(matrix[0]) * matrix[4] -
                                   static_cast<double>(matrix[1]) * matrix[3];
        if (determinant < 0) {
            properties.displayHFlip = true;
            av_display_matrix_flip(matrix, 1, 0);
        }
        properties.rotationDegrees = av_display_rotation_get(matrix);
    }

    // Canonical codec name (from codec_id), matching ffprobe's codec_name.
    {
        const AVCodecDescriptor* vdesc = avcodec_descriptor_get(vpar->codec_id);
        properties.codecName = vdesc ? vdesc->name : "";
    }

    // Codec identity. `codec` is the decoder-implementation name; use the SAME
    // decoder selection the live decoder opens (see selectDecoderForId) so
    // probe() and VideoReader.properties always agree. Fall back to the
    // canonical codecName when no decoder is installed, so a metadata-only probe
    // still reports a non-empty codec.
    const AVCodec* dec = selectDecoderForId(vpar->codec_id);
    properties.codec = dec && dec->name ? dec->name : properties.codecName;
    properties.codecLongName = dec && dec->long_name ? dec->long_name : "";

    // Codec profile/level. Prefer the human name; when the codec has no named
    // profile (e.g. VP8) but a numeric profile is set, fall back to the integer
    // so the value still matches ffprobe.
    {
        const char* prof =
            avcodec_profile_name(vpar->codec_id, vpar->profile);
        if (prof)
        {
            properties.profile = prof;
        }
        else if (vpar->profile != AV_PROFILE_UNKNOWN)
        {
            properties.profile = std::to_string(vpar->profile);
        }
        else
        {
            properties.profile = "";
        }
        properties.level = vpar->level;
    }

    // Frame rate calculation
    properties.fps = av_q2d(stream->avg_frame_rate);
    properties.min_fps = properties.fps; // Initialize min fps
    properties.max_fps = properties.fps; // Initialize max fps

    // Exact frame rates as REDUCED rationals (avoid float rounding of
    // 24000/1001 etc.). FFmpeg does not guarantee the stored rate is already in
    // lowest terms (e.g. 48/2), so reduce before exposing num/den + string.
    {
        auto reduceRate = [](AVRational r, int& num, int& den) {
            if (r.den == 0)  // unset/degenerate rate: pass through, don't reduce
            {
                num = r.num;
                den = r.den;
                return;
            }
            int n = 0, d = 1;
            av_reduce(&n, &d, r.num, r.den, INT_MAX);
            num = n;
            den = d;
        };
        reduceRate(stream->avg_frame_rate, properties.avgFrameRateNum,
                   properties.avgFrameRateDen);
        reduceRate(stream->r_frame_rate, properties.rFrameRateNum,
                   properties.rFrameRateDen);
    }
    // VFR heuristic: base (r_frame_rate) differs from averaged rate. Compare as
    // reduced rationals so 24/1 vs 48/2 don't read as VFR.
    {
        AVRational a = stream->avg_frame_rate;
        AVRational r = stream->r_frame_rate;
        properties.isVfr = (a.num > 0 && r.num > 0) &&
                           (av_cmp_q(a, r) != 0);
    }

    // Ensure duration is calculated properly
    if (stream->duration != AV_NOPTS_VALUE)
    {
        properties.duration = static_cast<double>(stream->duration) *
                              av_q2d(stream->time_base);
    }
    else if (formatCtx->duration != AV_NOPTS_VALUE)
    {
        properties.duration = static_cast<double>(formatCtx->duration) / AV_TIME_BASE;
    }
    else
    {
        properties.duration = 0.0; // Unknown duration
    }

    // Set pixel format and bit depth (from codec parameters; no decoder needed).
    properties.pixelFormat = AVPixelFormat(vpar->format);
    properties.bitDepth =
        nelux::conversion::cpu::pixelFormatBitDepth(AVPixelFormat(vpar->format));

    // Detect audio stream presence, capture the first audio track's details,
    // and expose every subtitle codec for callers deciding whether to copy or
    // transcode subtitle streams. Clear values before scanning: reconfigure()
    // reuses VideoProperties across files.
    properties.hasAudio = false;
    properties.audioCodec.clear();
    properties.audioSampleRate = 0;
    properties.audioChannels = 0;
    properties.audioChannelLayout.clear();
    properties.audioBitRate = 0;
    properties.subtitleCodecs.clear();
    for (unsigned int i = 0; i < formatCtx->nb_streams; ++i)
    {
        const AVCodecParameters* apar = formatCtx->streams[i]->codecpar;
        if (apar->codec_type == AVMEDIA_TYPE_SUBTITLE)
        {
            properties.subtitleCodecs.emplace_back(avcodec_get_name(apar->codec_id));
        }
        else if (apar->codec_type == AVMEDIA_TYPE_AUDIO && !properties.hasAudio)
        {
            properties.hasAudio = true;
            const AVCodecDescriptor* adesc =
                avcodec_descriptor_get(apar->codec_id);
            properties.audioCodec = adesc ? adesc->name : "";
            properties.audioSampleRate = apar->sample_rate;
            properties.audioChannels = apar->ch_layout.nb_channels;
            properties.audioBitRate = apar->bit_rate;
            char layout[128] = {0};
            if (av_channel_layout_describe(&apar->ch_layout, layout,
                                           sizeof(layout)) > 0)
            {
                properties.audioChannelLayout = layout;
            }
        }
    }

    // Raw container frame count (0 when the container omits it).
    properties.nbFrames = stream->nb_frames > 0 ? stream->nb_frames : 0;

    // Calculate total frames
    if (stream->nb_frames > 0)
    {
        properties.totalFrames = static_cast<int>(stream->nb_frames);
    }
    else if (properties.fps > 0 && properties.duration > 0)
    {
        properties.totalFrames = static_cast<int>(properties.fps * properties.duration);
    }
    else
    {
        properties.totalFrames = 0; // Unknown total frames
    }

    // Calculate aspect ratio (storage/pixel ratio via width/height)
    if (properties.width > 0 && properties.height > 0)
    {
        properties.aspectRatio =
            static_cast<double>(properties.width) / properties.height;
    }
    else
    {
        properties.aspectRatio = 0.0; // Unknown aspect ratio
    }

    // Color metadata (names as ffprobe reports them: "bt709", "smpte170m",
    // "tv"/"pc", ...). Read from codecpar so it reflects the container/stream.
    properties.colorPrimaries = safeStr(av_color_primaries_name(vpar->color_primaries));
    properties.colorTransfer = safeStr(av_color_transfer_name(vpar->color_trc));
    properties.colorSpace = safeStr(av_color_space_name(vpar->color_space));
    properties.colorRange = safeStr(av_color_range_name(vpar->color_range));

    // Sample-aspect-ratio and derived display-aspect-ratio.
    {
        AVRational sar = av_guess_sample_aspect_ratio(formatCtx, stream, nullptr);
        if (sar.num == 0 || sar.den == 0)
        {
            sar = AVRational{1, 1};
        }
        properties.sarNum = sar.num;
        properties.sarDen = sar.den;
        int darNum = 0, darDen = 1;
        av_reduce(&darNum, &darDen,
                  static_cast<int64_t>(vpar->width) * sar.num,
                  static_cast<int64_t>(vpar->height) * sar.den,
                  1024 * 1024);
        properties.darNum = darNum;
        properties.darDen = darDen;
    }

    // Bitrates / timing / field order.
    properties.bitRate = vpar->bit_rate;
    properties.formatBitRate = formatCtx->bit_rate;
    if (stream->start_time != AV_NOPTS_VALUE)
    {
        properties.startTime =
            static_cast<double>(stream->start_time) * av_q2d(stream->time_base);
    }
    switch (vpar->field_order)
    {
    case AV_FIELD_PROGRESSIVE: properties.fieldOrder = "progressive"; break;
    case AV_FIELD_TT: properties.fieldOrder = "tt"; break;
    case AV_FIELD_BB: properties.fieldOrder = "bb"; break;
    case AV_FIELD_TB: properties.fieldOrder = "tb"; break;
    case AV_FIELD_BT: properties.fieldOrder = "bt"; break;
    default: properties.fieldOrder = "unknown"; break;
    }

    // Container-level metadata.
    if (formatCtx->iformat)
    {
        properties.formatName = formatCtx->iformat->name ? formatCtx->iformat->name : "";
        properties.formatLongName =
            formatCtx->iformat->long_name ? formatCtx->iformat->long_name : "";
    }
    properties.nbStreams = static_cast<int>(formatCtx->nb_streams);
}

void Decoder::setProperties()
{
    extractVideoProperties(formatCtx.get(), videoStreamIndex, properties);
    AVStream* stream = formatCtx->streams[videoStreamIndex];
    palette_.reset(stream);
    if (const AVCodec* alphaDecoder = alphaDecoderFor(stream, outChannels_))
    {
        properties.codec = alphaDecoder->name;
        properties.codecLongName = alphaDecoder->long_name ? alphaDecoder->long_name : "";
    }

    // If decoder-side resize is active, report the resized output dims as the
    // canonical width/height. Downstream buffer sizing, converter setup, and
    // tensor allocation all key off properties.width/height, so override after
    // the shared extractor (which reports the true source dims) and recompute
    // the derived display/pixel aspect ratio.
    if (resizeWidth_ > 0 && resizeHeight_ > 0)
    {
        properties.width = resizeWidth_;
        properties.height = resizeHeight_;
        properties.aspectRatio =
            properties.height > 0
                ? static_cast<double>(properties.width) / properties.height
                : 0.0;
    }

    NELUX_INFO(
        "Video properties: width={}, height={}, fps={}, duration={}, totalFrames={}, "
        "aspectRatio={}",
        properties.width, properties.height, properties.fps, properties.duration,
        properties.totalFrames, properties.aspectRatio);

    // Cache seconds-per-tick once: getFrameTimestamp() previously called
    // av_q2d(stream->time_base) + reloaded the stream pointer per frame.
    // Identical arithmetic, one division at open instead of one per frame.
    secPerTick_ = 0.0;
    if (formatCtx && videoStreamIndex >= 0 &&
        static_cast<size_t>(videoStreamIndex) < formatCtx->nb_streams &&
        formatCtx->streams[videoStreamIndex])
    {
        secPerTick_ = av_q2d(formatCtx->streams[videoStreamIndex]->time_base);
    }
}

// Decode-free metadata probe: open the container, read stream info, and extract
// the full VideoProperties without opening a decoder, allocating any
// resolution-sized buffer, or spawning threads. Skips all of the per-open decode
// setup a VideoReader pays for a metadata-only open. The remaining cost is
// libav's avformat_find_stream_info stream analysis (shared with ffprobe), which
// scales with content, so this is cheaper but not constant-time.
Decoder::VideoProperties probeFile(const std::string& filePath)
{
    // Shared with the live decoder via extractVideoProperties: probe() and
    // VideoReader.properties always agree field-for-field.
    const int avioKB = avioProbeKB();
    const bool wantFast = avioKB > 0 && !forceFullProbe() && isMp4MovPath(filePath);
    for (int attempt = 0; attempt < 2; ++attempt)
    {
        const bool fast = (wantFast && attempt == 0);
        AVFormatContext* raw = nullptr;
        int ret = avformat_open_input(&raw, filePath.c_str(), nullptr, nullptr);
        if (ret < 0)
        {
            throw CxException("Failed to open input file for probe: " + filePath +
                              ": " + errorToString(ret));
        }
        std::unique_ptr<AVFormatContext, AVFormatContextDeleter> fmt(raw);
        if (fast)
            applyFastProbeBudget(fmt.get(), avioKB);

        ret = avformat_find_stream_info(fmt.get(), nullptr);
        if (ret < 0)
        {
            throw CxException("Failed to find stream info for probe: " + filePath +
                              ": " + errorToString(ret));
        }

        int vIdx = av_find_best_stream(fmt.get(), AVMEDIA_TYPE_VIDEO, -1, -1,
                                       nullptr, 0);
        if (vIdx < 0)
        {
            throw CxException("No video stream found for probe: " + filePath);
        }

        // Fast probe only counts when the container already carries nb_frames.
        // Anything else (TS/raw/VFR, or an MP4/MOV without nb_frames) falls
        // back to the full probe on the second attempt.
        if (fast && fmt->streams[vIdx]->nb_frames <= 0)
            continue;

        Decoder::VideoProperties properties{};
        Decoder::extractVideoProperties(fmt.get(), vIdx, properties);
        return properties;
    }
    // Unreachable: the loop either returns or throws. Kept to satisfy
    // -Wreturn-type on compilers that do not see the throw above.
    throw CxException("Failed to probe input file: " + filePath);
}

void Decoder::initialize(const std::string& filePath)
{
    NELUX_DEBUG("BASE DECODER: Initializing decoder with file: {}", filePath);
    // Cache the path up front so get_frame_count()'s exact packet-count
    // fallback can reopen the file when the container omits nb_frames.
    cachedFilePath_ = filePath;
    openFile(filePath);
    findVideoStream();
    initCodecContext();
    setProperties();

    converter = std::make_unique<nelux::conversion::cpu::AutoToRGBConverter>();
    configureConverter(*converter);

    // Push raw AVFrames from the producer and convert on the consumer thread.
    // Convert is single-threaded (libswscale), so doing it on the producer was
    // serializing decode + convert and capping throughput. With consumer-side
    // convert, ffmpeg's frame threads can run flat-out.
    preconvertEnabled = false;
    int bitDepth = getBitDepth();
    int elemSize = (force_8bit || bitDepth <= 8) ? 1 : 2;
    convertedFrameBytes = static_cast<size_t>(properties.width) *
                          static_cast<size_t>(properties.height) * static_cast<size_t>(outChannels_) *
                          static_cast<size_t>(elemSize);
    // Size the in-flight cap from the real frame footprint now that geometry
    // is known (4K -> 4, 1080p -> ~10, 720p -> 16). Env override still wins.
    syncMaxInFlight_ = computeMaxInFlightForBytes(convertedFrameBytes);

    const AVCodecParameters* params = formatCtx->streams[videoStreamIndex]->codecpar;
    AVColorSpace color_space = params->color_space;        // matrix_coefficients
    AVColorPrimaries colorprim = params->color_primaries;  // color primaries
    AVColorTransferCharacteristic trc = params->color_trc; // transfer curve
    AVColorRange colorrange = params->color_range;         // AVCOL_RANGE_MPEG/JPEG

    NELUX_DEBUG("BASE DECODER: Decoder initialization completed");

    frame.get()->color_range = colorrange;
    frame.get()->color_primaries = colorprim;
    frame.get()->colorspace = color_space;
    frame.get()->color_trc = trc;
    frame.get()->format = params->format;

    NELUX_INFO("BASE DECODER: Decoder using codec: {}, and pixel format: {}",
               codecCtx->codec->name, av_get_pix_fmt_name(codecCtx->pix_fmt));

    if (!syncMode_)
        startDecodingThread();
}

void Decoder::openFile(const std::string& filePath)
{
    NELUX_DEBUG("BASE DECODER: Opening file: {}", filePath);
    // Open input file
    frame = Frame(); // Fallback to CPU Frame

    // Fast-probe opt-in (NELUX_AVIO_KB, MP4/MOV only, nb_frames > 0):
    // try the capped budget first, verify nb_frames, else reopen full.
    // NELUX_FULL_PROBE=1 skips the fast attempt entirely. TS/raw/VFR never
    // take the fast path: full probe stays the default there.
    const int avioKB = avioProbeKB();
    const bool wantFast = avioKB > 0 && !forceFullProbe() && isMp4MovPath(filePath);
    for (int attempt = 0; attempt < 2; ++attempt)
    {
        const bool fast = (wantFast && attempt == 0);
        AVFormatContext* fmt_ctx = nullptr;
        FF_CHECK_MSG(avformat_open_input(&fmt_ctx, filePath.c_str(), nullptr, nullptr),
                     std::string("Failure Opening Input:"));

        formatCtx.reset(fmt_ctx); // Wrap in unique_ptr
        if (fast)
            applyFastProbeBudget(formatCtx.get(), avioKB);
        NELUX_DEBUG("BASE DECODER: Input file opened successfully");

        // Retrieve stream information
        FF_CHECK_MSG(avformat_find_stream_info(formatCtx.get(), nullptr),
                     std::string("Failure Finding Stream Info:"));

        if (fast)
        {
            const int vIdx = av_find_best_stream(formatCtx.get(), AVMEDIA_TYPE_VIDEO,
                                                 -1, -1, nullptr, 0);
            if (vIdx < 0 || formatCtx->streams[vIdx]->nb_frames <= 0)
            {
                // Not a fast-probe candidate after all: drop this context
                // and redo the loop as a full probe.
                formatCtx.reset();
                continue;
            }
        }
        break;
    }

    pkt.reset(av_packet_alloc()); // Allocate packet
    NELUX_DEBUG("BASE DECODER: Stream information retrieved successfully");
}

bool Decoder::canRewindViaSeek() const
{
    // Matroska can report a zero start_time while exposing negative-PTS
    // frames before its zero keyframe. A successful seek would skip them.
    return formatCtx && formatCtx->iformat &&
           av_match_name("mov", formatCtx->iformat->name) &&
           hasZeroBasedTimeline();
}

bool Decoder::rewindToStart()
{
    // Same-file rewind via seek + flush — no reopen, no reconfigure. The
    // cached frame count and the batch codec context stay valid because the
    // file did not change. Reopen inputs whose timestamp-zero keyframe is
    // not guaranteed to be their physical start, even if seeking succeeds.
    if (!canRewindViaSeek() || videoStreamIndex < 0 || !codecCtx)
        return false;
    sharedStreamDirty_.store(true, std::memory_order_relaxed);
    stopDecodingThread();
    stopSyncConvertWorkers();
    clearQueue();
    resetTimestampState();
    syncEofReached_ = false;
    syncFlushSent_ = false;
    syncDrained_ = false;
    syncProduceSeq_ = 0;
    syncConsumeSeq_ = 0;

    palette_.beforeSeek(formatCtx.get(), videoStreamIndex);
    int ret = av_seek_frame(formatCtx.get(), videoStreamIndex, 0,
                            AVSEEK_FLAG_BACKWARD);
    if (ret < 0)
        ret = av_seek_frame(formatCtx.get(), -1, 0, AVSEEK_FLAG_BACKWARD);
    if (ret < 0)
    {
        if (!syncMode_)
            startDecodingThread();
        return false;
    }
    avcodec_flush_buffers(codecCtx.get());
    isFinished = false;
    seekRequested = false;
    decodeError_.store(0, std::memory_order_relaxed);
    if (!syncMode_)
        startDecodingThread();
    return true;
}

void Decoder::findVideoStream()
{
    NELUX_DEBUG("BASE DECODER: Finding best video stream");

    int ret = requestedVideoStreamIndex_;
    if (ret >= 0) {
        if (ret >= static_cast<int>(formatCtx->nb_streams) ||
            formatCtx->streams[ret]->codecpar->codec_type != AVMEDIA_TYPE_VIDEO)
            throw std::invalid_argument("stream_index must identify a video stream");
    } else {
        ret = av_find_best_stream(formatCtx.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    }
    if (ret < 0)
    {
        NELUX_DEBUG("No video stream found");
        throw CxException("No video stream found");
    }

    videoStreamIndex = ret;
    NELUX_DEBUG("BASE DECODER: Video stream found at index {}", videoStreamIndex);
}

void Decoder::initCodecContext()
{
    AVCodecID codec_id = formatCtx->streams[videoStreamIndex]->codecpar->codec_id;

    // For AV1 this prefers a software decoder (libdav1d) over the built-in "av1"
    // decoder's hardware-first path. Shared with extractVideoProperties so the
    // reported `codec` matches the decoder actually opened here.
    const AVCodec* codec = alphaDecoderFor(formatCtx->streams[videoStreamIndex], outChannels_);
    if (!codec)
        codec = selectDecoderForId(codec_id);
    if (codec && codec_id == AV_CODEC_ID_AV1)
    {
        NELUX_INFO("Using {} for AV1 decoding", codec->name);
    }

    NELUX_DEBUG("BASE DECODER: Initializing codec context");
    if (!codec)
    {
        NELUX_DEBUG("Unsupported codec!");
        throw CxException("Unsupported codec!");
    }

    // Allocate codec context
    AVCodecContext* codec_ctx = avcodec_alloc_context3(codec);
    if (!codec_ctx)
    {
        NELUX_DEBUG("Could not allocate codec context");
        throw CxException("Could not allocate codec context");
    }
    codecCtx.reset(codec_ctx);
    NELUX_DEBUG("BASE DECODER: Codec context allocated");

    // Copy codec parameters from input stream to codec context
    FF_CHECK_MSG(avcodec_parameters_to_context(
                     codecCtx.get(), formatCtx->streams[videoStreamIndex]->codecpar),
                 std::string("Failed to copy codec parameters:"));

    NELUX_DEBUG("BASE DECODER: Codec parameters copied to codec context");

    codecCtx->thread_count = numThreads;
    // Force single thread for AV1 as it can be unstable with multithreading in some
    // builds
    if (codecCtx->codec_id == AV_CODEC_ID_AV1)
    {
        NELUX_INFO("Forcing thread_count=1 for AV1");
        codecCtx->thread_count = 1;
    }

    // Enable FRAME threading (the big win for h264/hevc -- 4-8x). Falls back
    // to SLICE if frame threads aren't supported by this codec. Mixing both
    // sometimes makes ffmpeg pick the slower one; prefer frame-only when
    // available. seek() flushes this frame-threaded context (avcodec_flush_buffers)
    // once the producer thread is stopped; that is safe. The documented crash
    // was flushing while the async producer still had frame-thread workers in
    // flight (the async_lock assert) -- a concurrency issue, not flush itself.
    // decode_batch() likewise stops the producer and uses frame threading too.
    int supported_types = 0;
    if (codec->capabilities & AV_CODEC_CAP_FRAME_THREADS)
        supported_types = FF_THREAD_FRAME;
    else if (codec->capabilities & AV_CODEC_CAP_SLICE_THREADS)
        supported_types = FF_THREAD_SLICE;

    // ProRes can be slice-threaded instead, but that is NOT the default: it
    // trades throughput for memory, and which way the trade goes depends on
    // clip length. RDD 36 cuts every picture into many independent slices, so
    // slice threading saturates the machine on a SINGLE frame, while frame
    // threading needs thread_count pictures in flight before it reaches full
    // speed. On short clips slice therefore looks like a large win; on real
    // ones it is a small loss. Paired, order-alternating A/B on this reader
    // (tests/prores/ab_thread_type.py, frame -> slice, 24 cores):
    //     4K     24 frames   1.23x faster   <- the misleading regime
    //     4K    312 frames   0.93x  (0/5)   peak RSS 3.36 -> 2.32 GB
    //     4K    192 frames   0.93x  (0/5)   peak RSS 3.20 -> 2.00 GB
    //     4K    300 frames   0.97x  (0/3)   peak RSS 3.57 -> 2.86 GB
    //     1080p 192 frames   0.94x  (0/3)   peak RSS 1.12 -> 0.80 GB
    // The frame arm climbs from 137 to 285 fps as the clip lengthens; the slice
    // arm's ceiling is simply lower. Zero wins in 16 long-clip rounds across
    // three clips and two resolutions, so frame-first stays the default and
    // NELUX_PRORES_SLICE_THREADS=1 opts in to roughly 20-35% lower peak RSS for
    // 3-7% less throughput -- worth it when many readers share one machine.
    // Do not flip the default without re-running that A/B on >= 300 frames.
    // The "intra-only codecs prefer slice threads" generalisation is false
    // regardless: the same sweep has huffyuv at 0.30x, utvideo 0.39x, magicyuv
    // 0.45x and mjpeg 0.98x, because those formats carry few slices per frame.
    // Either way the thread type changes scheduling only, never the pixels
    // (verified byte-exact vs the ffmpeg CLI on all 30 corpus clips).
    {
        const char* sliceEnv = std::getenv("NELUX_PRORES_SLICE_THREADS");
        const bool wantSlice = sliceEnv && std::atoi(sliceEnv) != 0;
        if (wantSlice && codecCtx->codec_id == AV_CODEC_ID_PRORES &&
            (codec->capabilities & AV_CODEC_CAP_SLICE_THREADS))
        {
            supported_types = FF_THREAD_SLICE;
        }
    }
    codecCtx->thread_type = supported_types;
    NELUX_DEBUG("BASE DECODER: Codec context threading configured: thread_count={}, "
                "thread_type={}",
                codecCtx->thread_count, codecCtx->thread_type);
    codecCtx->time_base = formatCtx->streams[videoStreamIndex]->time_base;
    codecCtx->pkt_timebase = formatCtx->streams[videoStreamIndex]->time_base;
    // Motion-vector export is opt-in. Enabling AV_CODEC_FLAG2_EXPORT_MVS makes
    // libavcodec compute + retain per-block motion vectors every frame — a real
    // per-frame cost that grows with resolution (~+25% decode throughput at 4K
    // when left off). Only request it when the caller opted in via
    // VideoReader(motion_vectors=True); the MV read APIs raise otherwise. This
    // flag affects only side-data population, never the reconstructed pixels.
    if (motionVectorsEnabled_)
    {
        codecCtx->flags2 |= AV_CODEC_FLAG2_EXPORT_MVS;
        codecCtx->export_side_data |= AV_CODEC_EXPORT_DATA_MVS;
    }

    // Allow experimental compliance (needed for some AV1 implementations)
    codecCtx->strict_std_compliance = FF_COMPLIANCE_EXPERIMENTAL;

    // The pixel format negotiation is critical for codecs like AV1 that may try
    // hardware acceleration first
    configureSoftwareDecoder(codecCtx.get(), outChannels_);

    // Create codec options dictionary
    AVDictionary* opts = nullptr;

    // For AV1 specifically, set options to prefer software decoding
    if (codec_id == AV_CODEC_ID_AV1)
    {
        // Disable any hardware device selection
        av_dict_set(&opts, "hwaccel", "none", 0);
        // Request software-only decoding
        av_dict_set(&opts, "threads", "1", 0);
        NELUX_DEBUG("AV1 decoder options set to prefer software decoding");
    }

    // Open codec with options
    int ret = avcodec_open2(codecCtx.get(), codec, &opts);
    av_dict_free(&opts);

    if (ret < 0)
    {
        char errbuf[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(ret, errbuf, AV_ERROR_MAX_STRING_SIZE);
        NELUX_ERROR("Failed to open codec: {}", errbuf);
        throw CxException(std::string("Failed to open codec: ") + errbuf);
    }

    NELUX_DEBUG("BASE DECODER: Codec opened successfully");
}

// Decoder.cpp

bool Decoder::decodeNextFrame(void* buffer, double* frame_timestamp)
{
    if (!decodingThread.joinable())
    {
        startDecodingThread();
    }

    std::unique_lock<std::mutex> lock(queueMutex);
    queueCond.wait(lock,
                   [this]
                   {
                       return (preconvertEnabled ? !convertedQueue.empty()
                                                 : !frameQueue.empty()) ||
                              isFinished || stopDecoding;
                   });

    if (preconvertEnabled)
    {
        if (convertedQueue.empty())
        {
            throwIfDecodeFailed();
            return false;
        }

        ConvertedFrame cf = std::move(convertedQueue.front());
        convertedQueue.pop();
        producerCond.notify_one();
        lock.unlock();

        if (frame_timestamp)
        {
            *frame_timestamp = cf.timestamp;
        }
        if (motionVectorsEnabled_)
            setLastMotionVectors(std::move(cf.motionVectors));
        lastFrameType_ = cf.frameType;

        if (!buffer)
        {
            throw std::runtime_error("Decoder::decodeNextFrame: null output buffer");
        }

        std::memcpy(buffer, cf.buffer.data(), cf.buffer.size());

        // Return the buffer to the pool for the producer to reuse on the
        // next frame. Avoids an alloc+zero-init of the whole frame each call.
        {
            std::lock_guard<std::mutex> plock(convertedBufferPoolMutex);
            if (convertedBufferPool.size() < maxQueueSize + 2)
            {
                convertedBufferPool.push_back(std::move(cf.buffer));
            }
        }
        return true;
    }
    else
    {
        if (frameQueue.empty())
        {
            // This, not the preconvert branch above, is the branch that runs:
            // preconvertEnabled is never set true anywhere in the tree. Every
            // CPU frame_at()/reader[int] returns through here, so a latched
            // decode failure has to be reported here or it is reported
            // nowhere.
            throwIfDecodeFailed();
            return false;
        }

        Frame frame = std::move(frameQueue.front());
        frameQueue.pop();
        producerCond.notify_one();
        lock.unlock();

        if (frame_timestamp)
        {
            *frame_timestamp = getFrameTimestamp(frame.get());
        }

        if (motionVectorsEnabled_)
            setLastMotionVectors(extractMotionVectors(frame.get()));
        setLastFrameType(frame.get());
        converter->convert(frame, buffer);
        return true;
    }
}

nelux::Tensor Decoder::decodeNextFrameTensor(double* frame_timestamp)
{
    if (!decodingThread.joinable())
    {
        // Switch the producer to tensor-handoff mode before starting it.
        tensorHandoff_.store(true, std::memory_order_relaxed);
        startDecodingThread();
    }
    else if (!tensorHandoff_.load(std::memory_order_relaxed))
    {
        // First call to the tensor path on an already-running producer:
        // flip the flag so subsequent frames take the zero-copy route.
        // In-flight frames (already in convertedQueue with .buffer set)
        // are still consumed correctly by decodeNextFrameTensor below.
        tensorHandoff_.store(true, std::memory_order_relaxed);
    }

    // Fan-out path: pull next-in-order tensor from convert worker output.
    if (asyncFanoutEnabled_ && !syncMode_ && syncConvertWorkerCount_ > 0)
    {
        while (true)
        {
            std::unique_lock<std::mutex> olk(syncConvertOutMu_);
            auto it = syncConvertOutMap_.find(syncConsumeSeq_);
            if (it != syncConvertOutMap_.end())
            {
                SyncConvertOutEntry e = std::move(it->second);
                if (frame_timestamp)
                    *frame_timestamp = e.timestamp;
                if (motionVectorsEnabled_)
                    setLastMotionVectors(std::move(e.motionVectors));
                lastFrameType_ = e.frameType;
                syncConvertOutMap_.erase(it);
                syncConsumeSeq_++;
                // Wake throttled parties. Must be notify_all: this CV has TWO
                // waiter classes with different predicates — convert workers
                // (queue non-empty) and the fanout producer (in-flight below
                // cap). notify_one can land on an idle worker that re-sleeps
                // on an empty queue, stranding the producer.
                olk.unlock();
                syncConvertWorkCv_.notify_all();
                // Zero-copy wrap on this (consumer/main) thread, not the worker.
                return tensorFromEntry(std::move(e));
            }
            const bool producer_done =
                fanoutProducerDone_.load(std::memory_order_acquire);
            const bool stop = stopDecoding.load(std::memory_order_relaxed);
            const int64_t in_flight = syncProduceSeq_ - syncConsumeSeq_;
            if ((producer_done || stop) && in_flight == 0)
            {
                // Everything the producer managed to convert has been handed
                // over; only now is it honest to report why it stopped.
                throwIfDecodeFailed();
                return nelux::Tensor();
            }
            syncConvertOutCv_.wait_for(olk, std::chrono::milliseconds(50));
        }
    }

    std::unique_lock<std::mutex> lock(queueMutex);
    queueCond.wait(lock,
                   [this]
                   {
                       return (preconvertEnabled ? !convertedQueue.empty()
                                                 : !frameQueue.empty()) ||
                              isFinished || stopDecoding;
                   });

    if (preconvertEnabled)
    {
        if (convertedQueue.empty())
        {
            throwIfDecodeFailed();
            return nelux::Tensor();
        }

        ConvertedFrame cf = std::move(convertedQueue.front());
        convertedQueue.pop();
        producerCond.notify_one();
        lock.unlock();

        if (frame_timestamp)
            *frame_timestamp = cf.timestamp;
        if (motionVectorsEnabled_)
            setLastMotionVectors(std::move(cf.motionVectors));
        lastFrameType_ = cf.frameType;

        if (cf.tensor.defined())
        {
            // Zero-copy fast path: producer already filled the tensor.
            return std::move(cf.tensor);
        }

        // Fallback: legacy buffer queued before tensorHandoff_ flipped on.
        // Route through the pooled buffer (uninitialized, recycled) instead of
        // nelux::empty + memcpy: acquire + memcpy + from_blob wrap. Pixels
        // identical, no zero-init, buffer recycles via deleter.
        const size_t legacyBytes = cf.buffer.size();
        auto pooledLegacy = acquireOutputBuffer(legacyBytes);
        std::memcpy(pooledLegacy.get(), cf.buffer.data(), legacyBytes);
        {
            std::lock_guard<std::mutex> plock(convertedBufferPoolMutex);
            if (convertedBufferPool.size() < maxQueueSize + 2)
                convertedBufferPool.push_back(std::move(cf.buffer));
        }
        return tensorFromPooledBuffer(std::move(pooledLegacy));
    }

    // No-preconvert path: decoder hands raw AVFrame; convert here.
    if (frameQueue.empty())
    {
        throwIfDecodeFailed();
        return nelux::Tensor();
    }

    Frame frame = std::move(frameQueue.front());
    frameQueue.pop();
    producerCond.notify_one();
    lock.unlock();

    if (frame_timestamp)
        *frame_timestamp = getFrameTimestamp(frame.get());

    if (motionVectorsEnabled_)
        setLastMotionVectors(extractMotionVectors(frame.get()));
    setLastFrameType(frame.get());
    const int elemSize =
        (force_8bit || properties.bitDepth <= 8) ? 1 : 2;
    const size_t nbytes = static_cast<size_t>(properties.width) *
                          static_cast<size_t>(properties.height) *
                          static_cast<size_t>(outChannels_) *
                          static_cast<size_t>(elemSize);
    auto pooledBuf = acquireOutputBuffer(nbytes);
    if (converter)
    {
        try
        {
            converter->convert(frame, pooledBuf.get());
        }
        catch (...)
        {
            std::memset(pooledBuf.get(), 0, nbytes);
            throw;
        }
    }
    return tensorFromPooledBuffer(std::move(pooledBuf));
}

void Decoder::setSyncMode(bool enabled)
{
    syncMode_ = enabled;
    if (enabled)
    {
        // Tear down any running producer thread; the sync path owns the
        // codec context exclusively from this point on.
        stopDecodingThread();
        clearQueue();
        syncDrained_ = false;
        syncEofReached_ = false;
        syncFlushSent_ = false;
        syncProduceSeq_ = 0;
        syncConsumeSeq_ = 0;
    }
    else
    {
        stopSyncConvertWorkers();
    }
}

void Decoder::setSyncConvertWorkers(int n)
{
    syncConvertWorkerCount_ = (n < 0) ? 0 : n;
}

void Decoder::AlignedDeleter::operator()(uint8_t* p) const noexcept
{
    alignedFree64(p);
}

size_t Decoder::currentFrameBytes() const
{
    if (properties.width <= 0 || properties.height <= 0)
        return 0;
    const int elemSize = (force_8bit || properties.bitDepth <= 8) ? 1 : 2;
    return static_cast<size_t>(properties.width) *
           static_cast<size_t>(properties.height) *
           static_cast<size_t>(outChannels_) * static_cast<size_t>(elemSize);
}

void Decoder::syncConvertWorkerLoop()
{
    auto local_converter = std::make_unique<nelux::conversion::cpu::AutoToRGBConverter>();
    configureConverter(*local_converter);

    while (true)
    {
        SyncConvertWorkItem w;
        {
            std::unique_lock<std::mutex> lk(syncConvertWorkMu_);
            syncConvertWorkCv_.wait(
                lk, [&] { return !syncConvertWorkQueue_.empty() || syncConvertStop_; });
            if (syncConvertStop_ && syncConvertWorkQueue_.empty())
                return;
            w = std::move(syncConvertWorkQueue_.front());
            syncConvertWorkQueue_.pop();
        }

        // Convert into a pooled 64B-aligned buffer on this worker thread. The
        // output nelux::Tensor wraps this buffer on the consumer thread via
        // from_blob -- never allocated here -- so torch's CPU allocator never
        // sees an alloc-on-worker / free-on-main split, which leaks ~one frame
        // of host RAM per frame. Plain heap/pool ops are cross-thread safe.
        // Recycling through outputBufferPool_ avoids the per-frame 6+MB
        // alloc + zero-init that made the pooled path slower than cw=0.
        // Uninitialized (no memset on the fast path). A failed conversion drops
        // the buffer and hands its exception to the consumer instead.
        const int elemSize =
            (force_8bit || properties.bitDepth <= 8) ? 1 : 2;
        const size_t nbytes = static_cast<size_t>(properties.width) *
                              static_cast<size_t>(properties.height) * static_cast<size_t>(outChannels_) *
                              static_cast<size_t>(elemSize);
        SyncConvertOutEntry entry;
        entry.timestamp = getFrameTimestamp(w.frame.get());
        // MV side-data is only populated when the codec was opened with
        // EXPORT_MVS (motionVectorsEnabled_). Skipping the lookup + vector
        // alloc when disabled saves a side-data scan per frame; pixels,
        // order and timing are unaffected.
        if (motionVectorsEnabled_)
            entry.motionVectors = extractMotionVectors(w.frame.get());
        entry.frameType = av_get_picture_type_char(w.frame.get()->pict_type);
        try
        {
            entry.buffer = acquireOutputBuffer(nbytes);
            local_converter->convert(w.frame, entry.buffer.get());
        }
        catch (...)
        {
            entry.buffer.reset();
            entry.error = std::current_exception();
        }

        {
            std::lock_guard<std::mutex> lk(syncConvertOutMu_);
            syncConvertOutMap_.emplace(w.seq, std::move(entry));
        }
        // Exactly one consumer waits on this condition; notify_one avoids
        // waking every convert worker on every frame.
        syncConvertOutCv_.notify_one();
    }
}

void Decoder::startSyncConvertWorkers()
{
    if (!syncConvertWorkers_.empty() || syncConvertWorkerCount_ <= 0)
        return;
    if (!outputBufferPool_)
        outputBufferPool_ = std::make_shared<OutputBufferPool>();
    {
        // Refresh the in-flight cap from live geometry (covers a resize that
        // happened while workers were stopped), then retain enough buffers to
        // cover everything in flight at once (work queue + out map +
        // consumer-held) so steady state never hits the heap. Caps stay
        // bounded: 64MB/frameBytes keeps 4K at ~16 retained (~400MB worst,
        // ~200MB steady) instead of the old fixed-32 blowup.
        const size_t liveBytes = currentFrameBytes();
        if (liveBytes != 0)
            syncMaxInFlight_ = computeMaxInFlightForBytes(liveBytes);
        std::lock_guard<std::mutex> lk(outputBufferPool_->mu);
        outputBufferPool_->maxRetained =
            syncMaxInFlight_ + static_cast<size_t>(syncConvertWorkerCount_) + 4;
    }
    syncConvertStop_ = false;
    syncConvertWorkers_.reserve(syncConvertWorkerCount_);
    for (int i = 0; i < syncConvertWorkerCount_; ++i)
        syncConvertWorkers_.emplace_back(&Decoder::syncConvertWorkerLoop, this);
}

void Decoder::stopSyncConvertWorkers()
{
    if (syncConvertWorkers_.empty())
        return;
    {
        std::lock_guard<std::mutex> lk(syncConvertWorkMu_);
        syncConvertStop_ = true;
    }
    syncConvertWorkCv_.notify_all();
    for (auto& th : syncConvertWorkers_)
    {
        if (th.joinable())
            th.join();
    }
    syncConvertWorkers_.clear();
    syncConvertStop_ = false;
    {
        std::lock_guard<std::mutex> lk(syncConvertWorkMu_);
        std::queue<SyncConvertWorkItem> empty;
        std::swap(syncConvertWorkQueue_, empty);
    }
    {
        std::lock_guard<std::mutex> lk(syncConvertOutMu_);
        syncConvertOutMap_.clear();
    }
}

Decoder::PooledBufferPtr Decoder::acquireOutputBuffer(size_t nbytes)
{
    if (outputBufferPool_)
    {
        std::lock_guard<std::mutex> lk(outputBufferPool_->mu);
        if (outputBufferPool_->bufferBytes != nbytes)
        {
            // Frame geometry changed (reconfigure / resize): stale buffers
            // are the wrong size, drop them and bump the generation so
            // in-flight deleters holding the old gen free instead of recycle.
            outputBufferPool_->free_.clear();
            outputBufferPool_->bufferBytes = nbytes;
            ++outputBufferPool_->generation;
        }
        if (!outputBufferPool_->free_.empty())
        {
            PooledBufferPtr buf = std::move(outputBufferPool_->free_.back());
            outputBufferPool_->free_.pop_back();
            return buf;
        }
    }
    // 64B-aligned, uninitialized (skips the full-frame memset
    // std::vector::resize paid per frame). +128B slack for swscale SIMD
    // over-read on odd widths; base stays 64B-aligned.
    uint8_t* raw = alignedAlloc64(nbytes);
    if (!raw)
        throw std::bad_alloc();
    return PooledBufferPtr(raw);
}

nelux::Tensor Decoder::tensorFromEntry(SyncConvertOutEntry entry)
{
    if (entry.error)
        std::rethrow_exception(entry.error);
    return tensorFromPooledBuffer(std::move(entry.buffer));
}

nelux::Tensor Decoder::tensorFromPooledBuffer(PooledBufferPtr buf)
{
    const int elemSize = (force_8bit || properties.bitDepth <= 8) ? 1 : 2;
    const auto dtype = (elemSize == 1) ? nelux::kUInt8 : nelux::kUInt16;
    const size_t nbytes = static_cast<size_t>(properties.width) *
                          static_cast<size_t>(properties.height) * static_cast<size_t>(outChannels_) *
                          static_cast<size_t>(elemSize);
    const int64_t numel = static_cast<int64_t>(properties.height) *
                          static_cast<int64_t>(properties.width) *
                          static_cast<int64_t>(outChannels_);
    // (seq,nbytes,gen) stamp: validates the pooled buffer against live
    // geometry. bufferBytes == nbytes == numel*elem must hold; a mismatch
    // (resize raced a wrap, stale pool) frees instead of recycling, fixing
    // the council OOB concern. Numel check catches channel/dtype drift.
    const int64_t seq = pooledBufferSeq_.fetch_add(1, std::memory_order_relaxed);
    (void)seq;
    if (!buf || nbytes == 0 ||
        nbytes != static_cast<size_t>(numel) * static_cast<size_t>(elemSize))
    {
        // Corrupt stamp: do not wrap; let the buffer free via its deleter.
        // Caller treats empty tensor as fatal (latched via decodeError_).
        return nelux::Tensor();
    }
    // The deleter captures the pool by shared_ptr so recycling works even if
    // the Decoder is destroyed while Python still holds frames. It runs on
    // whatever thread drops the last tensor reference; everything it touches
    // (mutex, vector, aligned free) is cross-thread safe, torch-allocator-free
    // and GIL-free (never takes the GIL under pool->mu).
    std::shared_ptr<OutputBufferPool> pool = outputBufferPool_;
    const uint64_t gen = pool ? pool->generation : 0;
    uint8_t* raw = buf.release();
    auto deleter = [pool, nbytes, gen](void* p)
    {
        uint8_t* bytes = static_cast<uint8_t*>(p);
        if (pool)
        {
            std::lock_guard<std::mutex> lk(pool->mu);
            if (pool->generation == gen && pool->bufferBytes == nbytes &&
                pool->free_.size() < pool->maxRetained)
            {
                pool->free_.emplace_back(PooledBufferPtr(bytes));
                return;
            }
        }
        alignedFree64(bytes);
    };
    return nelux::from_blob(
        raw, {properties.height, properties.width, outChannels_}, std::move(deleter),
        nelux::TensorOptions().dtype(dtype).device(nelux::kCPU));
}

nelux::Tensor Decoder::decodeNextFrameTensorSync(double* frame_timestamp)
{
    // Reading packets moves the shared demuxer position, so a later
    // decode_batch can no longer resume from where it left off.
    sharedStreamDirty_.store(true, std::memory_order_relaxed);
    if (syncDrained_)
    {
        // Before the short-circuit, not after: every raise site below sets
        // syncDrained_ first, so checking here is what makes the failure
        // sticky. Without it the second call after a failure reports a clean
        // end of stream -- and prefetch=False is the default path.
        throwIfDecodeFailed();
        return nelux::Tensor();
    }

    // Single-threaded fallback (worker count == 0): keep the original
    // tight-loop behavior. Useful for diagnostics.
    if (syncConvertWorkerCount_ <= 0)
    {
        AVFrame* f = syncFrame_.get();
        while (true)
        {
            // Drain every frame from the previous packet before reading more.
            // VP9 superframes can produce multiple display frames per packet.
            // Sending first used to hit EAGAIN, unref the unaccepted packet,
            // and silently lose frames (including in negative-range counting).
            int ret = avcodec_receive_frame(codecCtx.get(), f);
            if (ret == 0)
            {
                if (frame_timestamp)
                    *frame_timestamp = getFrameTimestamp(f);
                if (motionVectorsEnabled_)
                    setLastMotionVectors(extractMotionVectors(f));
                setLastFrameType(f);
                // Pooled plain-heap buffer + from_blob wrap: avoids a
                // torch-CPU-allocator alloc per frame on this path, matching
                // the worker path. Pixels identical, only the allocation
                // source changes.
                const int elemSize =
                    (force_8bit || properties.bitDepth <= 8) ? 1 : 2;
                const size_t nbytes = static_cast<size_t>(properties.width) *
                                      static_cast<size_t>(properties.height) *
                                      static_cast<size_t>(outChannels_) *
                                      static_cast<size_t>(elemSize);
                auto buf = acquireOutputBuffer(nbytes);
                if (converter)
                    converter->convert(syncFrame_, buf.get());
                av_frame_unref(f);
                return tensorFromPooledBuffer(std::move(buf));
            }
            if (ret == AVERROR_EOF)
            {
                // A latched av_read_frame failure lands here: the decoder
                // drains cleanly, but the container did not end, it broke.
                syncDrained_ = true;
                throwIfDecodeFailed();
                return nelux::Tensor();
            }
            if (ret != AVERROR(EAGAIN))
            {
                // Not EOF: the stream broke. Reporting an undefined tensor
                // here would present a truncated decode as a complete video.
                syncDrained_ = true;
                decodeError_.store(ret, std::memory_order_release);
                throwIfDecodeFailed();
                // Unreachable (the store above guarantees the throw), but
                // falling out of a `while (true)` on a failing codec context
                // is the spin this whole change exists to remove.
                return nelux::Tensor();
            }
            // receive_frame asked for input. FFmpeg's send/receive contract
            // forbids both sides returning EAGAIN without progress.
            if (syncEofReached_)
            {
                if (!syncFlushSent_)
                {
                    const int sent = avcodec_send_packet(codecCtx.get(), nullptr);
                    if (sent < 0 && sent != AVERROR_EOF)
                    {
                        syncDrained_ = true;
                        decodeError_.store(sent, std::memory_order_release);
                        throwIfDecodeFailed();
                    }
                    syncFlushSent_ = true;
                }
                else
                {
                    syncDrained_ = true;
                    decodeError_.store(AVERROR_INVALIDDATA, std::memory_order_release);
                    throwIfDecodeFailed();
                }
                continue;
            }
            const int read = palette_.read(formatCtx.get(), pkt.get(), videoStreamIndex);
            if (read < 0)
            {
                if (isFatalReadError(read))
                    decodeError_.store(read, std::memory_order_release);
                syncEofReached_ = true;
                continue;
            }
            if (pkt->stream_index != videoStreamIndex)
            {
                av_packet_unref(pkt.get());
                continue;
            }
            if (nelux::isDamagedPacket(formatCtx.get(), pkt.get()))
                decodeError_.store(AVERROR_INVALIDDATA, std::memory_order_release);
            const int sent = avcodec_send_packet(codecCtx.get(), pkt.get());
            av_packet_unref(pkt.get());
            if (sent == AVERROR(EAGAIN))
            {
                // The packet was NOT accepted (decoder input full) — the
                // send/receive contract requires draining via receive_frame
                // before retrying, which the top of this loop does on the next
                // turn. This is flow control, not stream corruption: warn and
                // continue exactly like any other send error below instead of
                // latching AVERROR_INVALIDDATA and aborting the whole decode.
                NELUX_WARN("Decoder input full (EAGAIN on send_packet); "
                           "draining before retry");
                continue;
            }
            if (sent < 0)
                NELUX_WARN("Error sending packet to decoder: {}", errorToString(sent));

        }
    }

    if (syncConvertWorkers_.empty())
        startSyncConvertWorkers();

    while (true)
    {
        // 1) Try to deliver next-in-order converted tensor.
        {
            std::unique_lock<std::mutex> lk(syncConvertOutMu_);
            auto it = syncConvertOutMap_.find(syncConsumeSeq_);
            if (it != syncConvertOutMap_.end())
            {
                SyncConvertOutEntry e = std::move(it->second);
                if (frame_timestamp)
                    *frame_timestamp = e.timestamp;
                if (motionVectorsEnabled_)
                    setLastMotionVectors(std::move(e.motionVectors));
                lastFrameType_ = e.frameType;
                syncConvertOutMap_.erase(it);
                syncConsumeSeq_++;
                lk.unlock();
                // Zero-copy wrap on this (consumer/main) thread, not the worker.
                return tensorFromEntry(std::move(e));
            }
        }

        const int64_t in_flight = syncProduceSeq_ - syncConsumeSeq_;
        const bool decoder_drained = syncEofReached_ && syncFlushSent_;

        // No more frames coming and nothing in flight -> done.
        if (decoder_drained && in_flight == 0)
        {
            // But verify receive_frame returns AVERROR_EOF before declaring done.
            int ret = avcodec_receive_frame(codecCtx.get(), syncFrame_.get());
            if (ret == 0)
            {
                Frame queued;
                av_frame_move_ref(queued.get(), syncFrame_.get());
                av_frame_unref(syncFrame_.get());
                {
                    std::lock_guard<std::mutex> lk(syncConvertWorkMu_);
                    syncConvertWorkQueue_.push({syncProduceSeq_++, std::move(queued)});
                }
                syncConvertWorkCv_.notify_one();
                continue;
            }
            syncDrained_ = true;
            throwIfDecodeFailed();
            return nelux::Tensor();
        }

        // After EOF/flush, finish queued conversions before the empty-in-flight
        // branch above drains remaining codec frames and reports the error.
        // Packet/read failures before flush must continue receiving/refilling;
        // stopping them here would wait for work that was never submitted.
        if (decoder_drained && decodeError_.load(std::memory_order_acquire) != 0)
        {
            std::unique_lock<std::mutex> lk(syncConvertOutMu_);
            syncConvertOutCv_.wait(lk,
                                   [&]
                                   {
                                       return syncConvertOutMap_.find(
                                                  syncConsumeSeq_) !=
                                              syncConvertOutMap_.end();
                                   });
            continue;
        }

        // 2) Refill in-flight buffer up to cap.
        if (static_cast<size_t>(in_flight) < syncMaxInFlight_)
        {
            int ret = avcodec_receive_frame(codecCtx.get(), syncFrame_.get());
            if (ret == 0)
            {
                Frame queued;
                av_frame_move_ref(queued.get(), syncFrame_.get());
                av_frame_unref(syncFrame_.get());
                {
                    std::lock_guard<std::mutex> lk(syncConvertWorkMu_);
                    syncConvertWorkQueue_.push({syncProduceSeq_++, std::move(queued)});
                }
                syncConvertWorkCv_.notify_one();
                continue;
            }
            if (ret == AVERROR_EOF)
            {
                // Decoder fully drained; rely on already-queued items.
                if (in_flight == 0)
                {
                    syncDrained_ = true;
                    throwIfDecodeFailed();
                    return nelux::Tensor();
                }
                std::unique_lock<std::mutex> lk(syncConvertOutMu_);
                syncConvertOutCv_.wait(lk,
                                       [&]
                                       {
                                           return syncConvertOutMap_.find(
                                                      syncConsumeSeq_) !=
                                                  syncConvertOutMap_.end();
                                       });
                continue;
            }
            if (ret != AVERROR(EAGAIN))
            {
                // Not EOF: the stream broke. Latch the error and pretend the
                // input ended so the frames already handed to the convert
                // workers still come out in order; the drain branches above
                // raise once the last of them has been delivered. Returning
                // an undefined tensor here would report a truncated decode as
                // a complete video.
                decodeError_.store(ret, std::memory_order_release);
                syncEofReached_ = true;
                syncFlushSent_ = true;
                continue;
            }

            // Need more packets.
            if (!syncEofReached_)
            {
                int rret = palette_.read(formatCtx.get(), pkt.get(), videoStreamIndex);
                if (rret < 0)
                {
                    if (isFatalReadError(rret))
                        decodeError_.store(rret, std::memory_order_release);
                    syncEofReached_ = true;
                }
                else if (pkt->stream_index != videoStreamIndex)
                {
                    av_packet_unref(pkt.get());
                }
                else
                {
                    if (nelux::isDamagedPacket(formatCtx.get(), pkt.get()))
                        decodeError_.store(AVERROR_INVALIDDATA, std::memory_order_release);
                    int sret = avcodec_send_packet(codecCtx.get(), pkt.get());
                    av_packet_unref(pkt.get());
                    if (sret < 0 && sret != AVERROR(EAGAIN))
                    {
                        // Skip the packet; see the note on the single-worker
                        // path above.
                        NELUX_WARN("Error sending packet to decoder: {}",
                                   errorToString(sret));
                    }
                }
            }
            else if (!syncFlushSent_)
            {
                avcodec_send_packet(codecCtx.get(), nullptr);
                syncFlushSent_ = true;
            }
            else
            {
                // Decoder drained but workers haven't produced next-in-order
                // yet; wait.
                if (in_flight == 0)
                {
                    syncDrained_ = true;
                    throwIfDecodeFailed();
                    return nelux::Tensor();
                }
                std::unique_lock<std::mutex> lk(syncConvertOutMu_);
                syncConvertOutCv_.wait(lk,
                                       [&]
                                       {
                                           return syncConvertOutMap_.find(
                                                      syncConsumeSeq_) !=
                                                  syncConvertOutMap_.end();
                                       });
            }
            continue;
        }

        // 3) Buffer full -> wait for output.
        std::unique_lock<std::mutex> lk(syncConvertOutMu_);
        syncConvertOutCv_.wait(lk,
                               [&]
                               {
                                   return syncConvertOutMap_.find(syncConsumeSeq_) !=
                                          syncConvertOutMap_.end();
                               });
    }
}

bool Decoder::seekFrame(int frameIndex)
{
    NELUX_TRACE("Seeking to frame index: {}", frameIndex);

    // Valid indices are [0, totalFrames). totalFrames may be 0 (unknown) in
    // which case we only reject negatives.
    if (frameIndex < 0 ||
        (properties.totalFrames > 0 && frameIndex >= properties.totalFrames))
    {
        NELUX_WARN("Frame index out of bounds: {}", frameIndex);
        return false;
    }

    // Use the exact frame-rate rational rather than a truncated integer fps.
    // static_cast<int>(29.97) == 29 would land the seek on the wrong frame.
    AVStream* stream = formatCtx->streams[videoStreamIndex];
    AVRational frameRate = stream->avg_frame_rate;
    if (frameRate.num <= 0 || frameRate.den <= 0)
        frameRate = stream->r_frame_rate;
    if (frameRate.num <= 0 || frameRate.den <= 0)
        frameRate = av_d2q(properties.fps > 0 ? properties.fps : 30.0, 1000000);

    // target_pts = frameIndex * (1 / frameRate), expressed in stream time_base.
    int64_t target_pts =
        av_rescale_q(frameIndex, av_inv_q(frameRate), stream->time_base);
    return seek(target_pts * av_q2d(stream->time_base));
}

bool Decoder::seek(double timestamp)
{
    // Seeking moves the shared demuxer position.
    sharedStreamDirty_.store(true, std::memory_order_relaxed);
    stopDecodingThread();
    stopSyncConvertWorkers();
    clearQueue();
    resetTimestampState();
    syncEofReached_ = false;
    syncFlushSent_ = false;
    syncDrained_ = false;
    syncProduceSeq_ = 0;
    syncConsumeSeq_ = 0;

    NELUX_TRACE("Seeking to timestamp: {}", timestamp);
    if (timestamp < 0 || timestamp > properties.duration)
    {
        NELUX_WARN("Timestamp out of bounds: {}", timestamp);
        // Sync mode owns formatCtx/codecCtx on the caller thread; spawning
        // the async producer here would put two threads on one context
        // (initialize() and reconfigure() already guard this the same way).
        if (!syncMode_)
            startDecodingThread();
        return false;
    }

    int64_t ts = convertTimestamp(timestamp);
    NELUX_DEBUG("Converted timestamp for seeking: {}", ts);
    palette_.beforeSeek(formatCtx.get(), videoStreamIndex);
    int ret =
        av_seek_frame(formatCtx.get(), videoStreamIndex, ts, AVSEEK_FLAG_BACKWARD);

    if (ret < 0)
    {
        NELUX_DEBUG("Seek failed to timestamp: {}", timestamp);
        // Sync mode owns formatCtx/codecCtx on the caller thread; spawning
        // the async producer here would put two threads on one context
        // (initialize() and reconfigure() already guard this the same way).
        if (!syncMode_)
            startDecodingThread();
        return false;
    }

    // Flush codec buffers
    avcodec_flush_buffers(codecCtx.get());
    NELUX_TRACE("Seek successful, codec buffers flushed");

    // A successful seek rebuilds the decoder's state from a keyframe, so a
    // failure latched against the old position no longer applies. This is the
    // only recovery point: clearQueue() must NOT clear it, or decode_batch
    // would launder a poisoned reader back into a silent short read.
    decodeError_.store(0, std::memory_order_relaxed);


    // Sync mode owns formatCtx/codecCtx on the caller thread; spawning
    // the async producer here would put two threads on one context
    // (initialize() and reconfigure() already guard this the same way).
    if (!syncMode_)
        startDecodingThread();
    return true;
}

Decoder::VideoProperties Decoder::getVideoProperties() const
{
    NELUX_TRACE("Retrieving video properties");
    return properties;
}

bool Decoder::isOpen() const
{
    bool open = formatCtx != nullptr && codecCtx != nullptr;
    NELUX_DEBUG("BASE DECODER: Decoder isOpen check: {}", open);
    return open;
}

void Decoder::close()
{
    NELUX_DEBUG("BASE DECODER: Closing decoder");
    stopDecodingThread();
    stopSyncConvertWorkers();
    if (codecCtx)
    {
        codecCtx.reset();
        NELUX_DEBUG("BASE DECODER: Codec context reset");
    }
    if (formatCtx)
    {
        formatCtx.reset();
        NELUX_DEBUG("BASE DECODER: Format context reset");
    }
    if (converter)
    {
        converter.reset();
    }
    preconvertEnabled = false;
    convertedFrameBytes = 0;
    videoStreamIndex = -1;
    properties = VideoProperties{};
    NELUX_DEBUG("BASE DECODER: Decoder closed");
}

std::vector<std::string> Decoder::listSupportedDecoders() const
{
    NELUX_DEBUG("BASE DECODER: Listing supported decoders");
    std::vector<std::string> decoders;
    void* iter = nullptr;
    const AVCodec* codec = nullptr;

    while ((codec = av_codec_iterate(&iter)) != nullptr)
    {
        if (av_codec_is_decoder(codec))
        {
            std::string codecInfo = std::string(codec->name);

            // Append the long name if available
            if (codec->long_name)
            {
                codecInfo += " - " + std::string(codec->long_name);
            }

            decoders.push_back(codecInfo);
            NELUX_TRACE("Supported decoder found: {}", codecInfo);
        }
    }

    return decoders;
}

AVCodecContext* Decoder::getCtx()
{
    NELUX_TRACE("Getting codec context");
    return codecCtx.get();
}

int64_t Decoder::convertTimestamp(double timestamp) const
{
    AVRational time_base = formatCtx->streams[videoStreamIndex]->time_base;
    int64_t ts = static_cast<int64_t>(timestamp * time_base.den / time_base.num);
    return ts;
}

bool Decoder::hasZeroBasedTimeline() const
{
    if (!formatCtx || videoStreamIndex < 0)
        return false;
    const AVStream* stream = formatCtx->streams[videoStreamIndex];
    return stream->start_time == AV_NOPTS_VALUE || stream->start_time == 0;
}
int Decoder::getBitDepth() const
{
    NELUX_TRACE("Getting bit depth");
    const int bitDepth = nelux::conversion::cpu::pixelFormatBitDepth(
        AVPixelFormat(formatCtx->streams[videoStreamIndex]->codecpar->format));
    NELUX_TRACE("Bit depth: {}", bitDepth);
    return bitDepth;
}

bool Decoder::seekToNearestKeyframe(double timestamp, double timelineOrigin)
{
    // Seeking moves the shared demuxer position.
    sharedStreamDirty_.store(true, std::memory_order_relaxed);
    stopDecodingThread();
    stopSyncConvertWorkers();
    clearQueue();
    resetTimestampState();
    syncEofReached_ = false;
    syncFlushSent_ = false;
    syncDrained_ = false;
    syncProduceSeq_ = 0;
    syncConsumeSeq_ = 0;

    NELUX_TRACE("Seeking to the nearest keyframe for timestamp: {}", timestamp);
    if (timestamp < timelineOrigin || timestamp > timelineOrigin + properties.duration)
    {
        NELUX_WARN("Timestamp out of bounds: {}", timestamp);
        // Sync mode owns formatCtx/codecCtx on the caller thread; spawning
        // the async producer here would put two threads on one context
        // (initialize() and reconfigure() already guard this the same way).
        if (!syncMode_)
            startDecodingThread();
        return false;
    }

    int64_t ts = convertTimestamp(timestamp);
    NELUX_DEBUG("Converted timestamp for keyframe seeking: {}", ts);

    // Perform seek operation to the nearest keyframe before the timestamp
    palette_.beforeSeek(formatCtx.get(), videoStreamIndex);
    int ret =
        av_seek_frame(formatCtx.get(), videoStreamIndex, ts, AVSEEK_FLAG_BACKWARD);
    if (ret < 0)
    {
        NELUX_DEBUG("Keyframe seek failed for timestamp: {}", timestamp);
        // Sync mode owns formatCtx/codecCtx on the caller thread; spawning
        // the async producer here would put two threads on one context
        // (initialize() and reconfigure() already guard this the same way).
        if (!syncMode_)
            startDecodingThread();
        return false;
    }

    // Flush codec buffers to reset decoding from the keyframe
    avcodec_flush_buffers(codecCtx.get());
    NELUX_TRACE("Keyframe seek successful, codec buffers flushed");

    // A successful seek rebuilds the decoder's state from a keyframe, so a
    // failure latched against the old position no longer applies. This is the
    // only recovery point: clearQueue() must NOT clear it, or decode_batch
    // would launder a poisoned reader back into a silent short read.
    decodeError_.store(0, std::memory_order_relaxed);


    // Sync mode owns formatCtx/codecCtx on the caller thread; spawning
    // the async producer here would put two threads on one context
    // (initialize() and reconfigure() already guard this the same way).
    if (!syncMode_)
        startDecodingThread();
    return true;
}

double Decoder::getFrameTimestamp(AVFrame* frame)
{
    if (!frame)
    {
        NELUX_WARN("Received a null frame pointer.");
        return std::numeric_limits<double>::quiet_NaN();
    }

    // CUVID synthesizes a clock for elementary streams without packet timing.
    // Such a value is not an observed presentation timestamp and cannot define
    // an exact time range. Frame-index ranges do not require timestamps.
    if (frame->format == AV_PIX_FMT_CUDA && inputTimestampOrigin_.load() < 0)
        return std::numeric_limits<double>::quiet_NaN();

    // Fast path: cached seconds-per-tick (populated in setProperties()).
    // Identical to the per-frame av_q2d() computation below; falls back to
    // the stream lookup only when the cache was never populated (e.g. a
    // decoder constructed without setProperties, or after a timeline reset).
    if (secPerTick_ != 0.0)
    {
        int64_t ts = frame->best_effort_timestamp;
        if (ts == AV_NOPTS_VALUE)
            ts = frame->pts;
        if (ts == AV_NOPTS_VALUE)
            ts = frame->pkt_dts;
        if (ts == AV_NOPTS_VALUE)
            return std::numeric_limits<double>::quiet_NaN();
        return static_cast<double>(ts) * secPerTick_;
    }

    // Define a lambda to convert AV_TIME_BASE to seconds
    auto convert_to_seconds = [&](int64_t timestamp, AVRational time_base) -> double
    { return static_cast<double>(timestamp) * av_q2d(time_base); };

    // Attempt to retrieve the best_effort_timestamp first
    if (frame->best_effort_timestamp != AV_NOPTS_VALUE)
    {
        AVRational time_base = formatCtx->streams[videoStreamIndex]->time_base;
        double timestamp = convert_to_seconds(frame->best_effort_timestamp, time_base);
        NELUX_DEBUG("Using best_effort_timestamp: {}", timestamp);
        return timestamp;
    }

    // Fallback to frame->pts
    if (frame->pts != AV_NOPTS_VALUE)
    {
        AVRational time_base = formatCtx->streams[videoStreamIndex]->time_base;
        double timestamp = convert_to_seconds(frame->pts, time_base);
        NELUX_DEBUG("Using frame->pts: {}", timestamp);
        return timestamp;
    }

    // Fallback to frame->pkt_dts if available
    if (frame->pkt_dts != AV_NOPTS_VALUE)
    {
        AVRational time_base = formatCtx->streams[videoStreamIndex]->time_base;
        double timestamp = convert_to_seconds(frame->pkt_dts, time_base);
        NELUX_DEBUG("Using frame->pkt_dts: {}", timestamp);
        return timestamp;
    }

    // If all timestamp fields are invalid, log a warning and handle accordingly
    NELUX_WARN("Frame has no valid timestamp. Returning NaN");
    return std::numeric_limits<double>::quiet_NaN();
}

std::vector<Decoder::MotionVector>
Decoder::extractMotionVectors(const AVFrame* frame) const
{
    std::vector<MotionVector> out;
    const AVFrameSideData* sd =
        av_frame_get_side_data(frame, AV_FRAME_DATA_MOTION_VECTORS);
    if (!sd || sd->size <= 0)
        return out;

    const int count = sd->size / static_cast<int>(sizeof(AVMotionVector));
    const auto* vectors = reinterpret_cast<const AVMotionVector*>(sd->data);
    out.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i)
    {
        const AVMotionVector& mv = vectors[i];
        out.push_back(MotionVector{mv.source, mv.w, mv.h, mv.src_x, mv.src_y,
                                   mv.dst_x, mv.dst_y, mv.flags, mv.motion_x,
                                   mv.motion_y, mv.motion_scale});
    }
    return out;
}

void Decoder::setLastMotionVectors(std::vector<MotionVector> vectors)
{
    std::lock_guard<std::mutex> lock(motionVectorsMutex_);
    lastMotionVectors_ = std::move(vectors);
}

std::vector<Decoder::MotionVector> Decoder::getLastMotionVectors() const
{
    std::lock_guard<std::mutex> lock(motionVectorsMutex_);
    return lastMotionVectors_;
}

void Decoder::setLastFrameType(const AVFrame* frame)
{
    lastFrameType_ = av_get_picture_type_char(frame->pict_type);
}

char Decoder::getLastFrameType() const
{
    return lastFrameType_;
}
void Decoder::configureConverter(nelux::conversion::cpu::AutoToRGBConverter& target) const
{
    target.setOutputChannels(outChannels_);
    target.setResizeFilter(resizeFlags_);
    target.setGrayRange(grayRangeOf(formatCtx->streams[videoStreamIndex]));
    target.setFixedOutput(properties.width, properties.height,
                          force_8bit || properties.bitDepth <= 8);
}

void Decoder::setForce8Bit(bool enabled)
{
    force_8bit = enabled;
    if (converter)
    {
        configureConverter(*converter);
    }
}

void Decoder::setOutputChannels(int channels)
{
    if (channels != 1 && channels != 3 && channels != 4)
        throw CxException("setOutputChannels: expected 1 (gray), 3 (RGB) or 4 (RGBA)");
    outChannels_ = channels;
    if (converter)
    {
        configureConverter(*converter);
    }
    // Resize the pooled convert buffers for the new channel count. Any
    // previously sized pool buffers are dropped by acquireOutputBuffer when the
    // byte count no longer matches, so this stays correct across a switch.
    const int bitDepth = getBitDepth();
    const int elemSize = (force_8bit || bitDepth <= 8) ? 1 : 2;
    convertedFrameBytes = static_cast<size_t>(properties.width) *
                          static_cast<size_t>(properties.height) *
                          static_cast<size_t>(outChannels_) *
                          static_cast<size_t>(elemSize);
    syncMaxInFlight_ = computeMaxInFlightForBytes(convertedFrameBytes);
    if (outputBufferPool_)
    {
        std::lock_guard<std::mutex> lk(outputBufferPool_->mu);
        ++outputBufferPool_->generation;
    }
}

void Decoder::setPrefetchSize(size_t size)
{
    NELUX_DEBUG("Setting prefetch buffer size to {}", size);
    // Resizing must retain already decoded frames. Restarting and clearing the
    // queue loses them, particularly when a short clip has already reached EOF.
    if (size == 0)
        stopDecodingThread();
    {
        std::lock_guard<std::mutex> lock(queueMutex);
        maxQueueSize = size > 0 ? size : 1;
    }
    producerCond.notify_all();
}

size_t Decoder::getPrefetchBufferedCount() const
{
    std::lock_guard<std::mutex> lock(const_cast<std::mutex&>(queueMutex));
    return preconvertEnabled ? convertedQueue.size() : frameQueue.size();
}

void Decoder::startPrefetch()
{
    // Sync mode drives the codec context on the caller thread; starting the
    // async producer as well puts two threads on one AVFormatContext and trips
    // `Assertion fctx->async_lock failed at pthread_frame.c`. Same guard as
    // initialize(), reconfigure() and the seek paths. Reachable from Python:
    // VideoReader(path).start_prefetch(...) on a default (prefetch=False)
    // reader aborted the process.
    if (syncMode_)
    {
        NELUX_DEBUG("start_prefetch() ignored: reader is in synchronous mode "
                    "(construct with prefetch=True to use a background decoder)");
        return;
    }
    NELUX_DEBUG("Explicitly starting prefetch with buffer size {}", maxQueueSize);
    startDecodingThread();
}

void Decoder::stopPrefetch()
{
    NELUX_DEBUG("Stopping prefetch and clearing {} buffered frames", frameQueue.size());
    stopDecodingThread();
    clearQueue();
}

void Decoder::reconfigure(const std::string& filePath)
{
    // A new container invalidates any remembered batch position.
    sharedStreamDirty_.store(true, std::memory_order_relaxed);
    NELUX_INFO("Reconfiguring decoder with new file: {}", filePath);

    // Stop any running prefetch thread first
    stopDecodingThread();
    stopSyncConvertWorkers();
    clearQueue();
    resetTimestampState();
    syncEofReached_ = false;
    syncFlushSent_ = false;
    syncDrained_ = false;
    syncProduceSeq_ = 0;
    syncConsumeSeq_ = 0;

    // Reset codec context (but don't destroy the converter - we may reuse it)
    if (codecCtx)
    {
        avcodec_flush_buffers(codecCtx.get());
        codecCtx.reset();
        NELUX_DEBUG("Codec context reset for reconfiguration");
    }

    // Reset format context
    if (formatCtx)
    {
        formatCtx.reset();
        NELUX_DEBUG("Format context reset for reconfiguration");
    }

    // Reset state
    videoStreamIndex = -1;
    isFinished = false;
    seekRequested = false;
    decodeError_.store(0, std::memory_order_relaxed);
    cachedFilePath_ = "";

    // Also reset batch decoder if it was initialized
    if (batch_decoder_)
    {
        batch_decoder_.reset();
    }
    // Unconditionally, not just when a batch decoder exists: get_frame_count()
    // populates this cache on its own (nb_frames / demux pass / duration*fps)
    // and is reachable without ever touching batch decode, so gating the reset
    // on batch_decoder_ left the old file's frame count live after a
    // reconfigure -- reporting the wrong length and letting out-of-range
    // indices through decode_batch's bounds check.
    cached_frame_count_ = -1;
    // The batch codec context is bound to the old file's stream parameters;
    // drop it so decode_batch() rebuilds it for the new file. Leaving it stale
    // made decode_batch() after a reconfigure to a different stream decode with
    // the previous file's parameters (wrong frames / decode errors).
    if (batchCodecCtx_)
    {
        batchCodecCtx_.reset();
    }

    // Re-initialize with new file (reusing existing converter settings if compatible)
    openFile(filePath);
    findVideoStream();
    initCodecContext();
    setProperties();

    if (!converter)
        converter = std::make_unique<nelux::conversion::cpu::AutoToRGBConverter>();
    configureConverter(*converter);

    // Cache the file path
    cachedFilePath_ = filePath;

    // Match initialize(): convert on consumer thread, not producer.
    preconvertEnabled = false;
    int bitDepth_r = getBitDepth();
    int elemSize_r = (force_8bit || bitDepth_r <= 8) ? 1 : 2;
    convertedFrameBytes = static_cast<size_t>(properties.width) *
                          static_cast<size_t>(properties.height) * static_cast<size_t>(outChannels_) *
                          static_cast<size_t>(elemSize_r);
    // New geometry: refresh the in-flight cap and bump the pool generation so
    // stale buffers (old nbytes/gen) are freed, never recycled (OOB fix).
    syncMaxInFlight_ = computeMaxInFlightForBytes(convertedFrameBytes);
    if (outputBufferPool_)
    {
        std::lock_guard<std::mutex> lk(outputBufferPool_->mu);
        ++outputBufferPool_->generation;
    }

    // Restart prefetch thread (skip in sync mode -- sync owns the ctx).
    if (!syncMode_)
        startDecodingThread();
    else
        syncDrained_ = false;

    NELUX_INFO("Decoder reconfigured successfully for: {}", filePath);
}

void Decoder::startDecodingThread()
{
    if (decodingThread.joinable())
        return;
    stopDecoding = false;
    isFinished = false;
    seekRequested = false;
    decodingThread = std::thread(&Decoder::decodingLoop, this);
}

void Decoder::stopDecodingThread()
{
    stopDecoding = true;
    producerCond.notify_all();
    queueCond.notify_all();
    // Fan-out path parks the producer on syncConvertWorkCv_; wake it too so
    // stop is honored regardless of which path the producer happens to be on.
    syncConvertWorkCv_.notify_all();
    syncConvertOutCv_.notify_all();
    if (decodingThread.joinable())
    {
        decodingThread.join();
    }
    stopDecoding = false;
}

void Decoder::clearQueue()
{
    {
        std::lock_guard<std::mutex> lock(queueMutex);
        std::queue<Frame> empty;
        std::swap(frameQueue, empty);
        std::queue<ConvertedFrame> emptyConverted;
        std::swap(convertedQueue, emptyConverted);
        producerBlocked_.store(false, std::memory_order_release);
        isFinished = false;
    }
    // Fanout state cleanup so a restart starts fresh.
    {
        std::lock_guard<std::mutex> wlk(syncConvertWorkMu_);
        std::queue<SyncConvertWorkItem> empty;
        std::swap(syncConvertWorkQueue_, empty);
    }
    {
        std::lock_guard<std::mutex> olk(syncConvertOutMu_);
        syncConvertOutMap_.clear();
    }
    syncProduceSeq_ = 0;
    syncConsumeSeq_ = 0;
    fanoutProducerDone_.store(false, std::memory_order_relaxed);
}

void Decoder::finishProducer(bool fanout, int err)
{
    if (err != 0)
        decodeError_.store(err, std::memory_order_release);
    if (fanout)
    {
        fanoutProducerDone_.store(true, std::memory_order_release);
        syncConvertOutCv_.notify_all();
    }
    std::unique_lock<std::mutex> lock(queueMutex);
    isFinished = true;
    queueCond.notify_all();
}

void Decoder::throwIfDecodeFailed() const
{
    const int err = decodeError_.load(std::memory_order_acquire);
    if (err == 0)
        return;
    throw error::CxException("Decoding failed part way through '" +
                             cachedFilePath_ + "': " + errorToString(err) +
                             ". The frames decoded before the failure were "
                             "returned; the input is corrupt, truncated, or "
                             "was cut short.");
}

void Decoder::resetTimestampState()
{
    inputTimestampOrigin_.store(0);
    lastFrameTimestamp_ = -1.0;
    lastTimestampValid_ = false;
    timestampOffset_ = 0.0;
    timestampOffsetInitialized_ = false;
}

void Decoder::decodingLoop()
{
    // Reading packets moves the shared demuxer position, so a later
    // decode_batch can no longer resume from where it left off.
    sharedStreamDirty_.store(true, std::memory_order_relaxed);
    Frame localFrame;
    bool packetPending = false;

    // Fan-out mode routes raw AVFrames to syncConvertWorkers_ for parallel
    // libswscale conversion. Resolved once at the start of the producer thread:
    // requires async (not sync) mode, the env flag enabled, and >0 workers.
    const bool fanout = asyncFanoutEnabled_ && !syncMode_ &&
                        syncConvertWorkerCount_ > 0;
    if (fanout)
    {
        fanoutProducerDone_.store(false, std::memory_order_relaxed);
        if (syncConvertWorkers_.empty())
            startSyncConvertWorkers();
    }

    // Diagnostic logging to help pinpoint crash context
    NELUX_INFO(
        "decodingLoop started: preconvert={}, fanout={}, convertedBytes={}, codec={}, pix_fmt={}",
        preconvertEnabled.load(std::memory_order_relaxed), fanout,
        convertedFrameBytes,
        codecCtx->codec ? codecCtx->codec->name : "unknown",
        codecCtx->pix_fmt != AV_PIX_FMT_NONE ? av_get_pix_fmt_name(codecCtx->pix_fmt)
                                             : "unknown");

    while (!stopDecoding)
    {
        if (fanout)
        {
            // Throttle producer based on convert pool in-flight + pending output.
            std::unique_lock<std::mutex> wlk(syncConvertWorkMu_);
            syncConvertWorkCv_.wait(wlk, [this] {
                if (stopDecoding.load(std::memory_order_relaxed))
                    return true;
                const int64_t in_flight = syncProduceSeq_ - syncConsumeSeq_;
                return static_cast<size_t>(in_flight) < syncMaxInFlight_;
            });
        }
        else
        {
            std::unique_lock<std::mutex> lock(queueMutex);
            producerCond.wait(lock,
                              [this]
                              {
                                  size_t qsize = preconvertEnabled
                                                     ? convertedQueue.size()
                                                     : frameQueue.size();
                                  return (qsize < maxQueueSize &&
                                          !producerBlocked_.load(
                                              std::memory_order_acquire)) ||
                                         stopDecoding;
                              });
        }

        if (stopDecoding)
            break;

        // Try to receive a decoded frame
        int ret = avcodec_receive_frame(codecCtx.get(), localFrame.get());

        if (ret == 0)
        {
            if (fanout)
            {
                // Hand the raw AVFrame to a convert worker (parallel libswscale).
                // Consumer (decodeNextFrameTensor) pulls next-in-order from
                // syncConvertOutMap_.
                Frame queuedFrame;
                av_frame_move_ref(queuedFrame.get(), localFrame.get());
                {
                    std::lock_guard<std::mutex> wlk(syncConvertWorkMu_);
                    syncConvertWorkQueue_.push(
                        SyncConvertWorkItem{syncProduceSeq_++,
                                            std::move(queuedFrame)});
                }
                syncConvertWorkCv_.notify_one();
                // Wake any consumer waiting on output (it polls map).
                // Only one consumer exists; notify_one avoids herd wakeups.
                syncConvertOutCv_.notify_one();
                av_frame_unref(localFrame.get());
                continue;
            }
            if (preconvertEnabled)
            {
                ConvertedFrame cf;
                cf.timestamp = getFrameTimestamp(localFrame.get());
                if (motionVectorsEnabled_)
                    cf.motionVectors = extractMotionVectors(localFrame.get());
                cf.frameType = av_get_picture_type_char(localFrame.get()->pict_type);
                const int elemSize =
                    (force_8bit || properties.bitDepth <= 8) ? 1 : 2;
                if (convertedFrameBytes == 0)
                {
                    convertedFrameBytes = static_cast<size_t>(properties.width) *
                                          static_cast<size_t>(properties.height) * static_cast<size_t>(outChannels_) *
                                          static_cast<size_t>(elemSize);
                }

                if (!converter)
                {
                    NELUX_WARN("Decoder: converter missing during preconversion; "
                               "falling back");
                    // Transfer buffer refs out of localFrame into a fresh Frame
                    // (O(1) pointer moves) instead of av_frame_clone via the
                    // copy constructor (which bumps refcounts on every plane).
                    Frame queuedFrame;
                    av_frame_move_ref(queuedFrame.get(), localFrame.get());
                    std::unique_lock<std::mutex> lock(queueMutex);
                    frameQueue.push(std::move(queuedFrame));
                    queueCond.notify_one();
                }
                else if (tensorHandoff_.load(std::memory_order_relaxed))
                {
                    // Zero-copy: convert directly into a fresh nelux::Tensor
                    // and hand it to the consumer. Saves one W*H*3 memcpy per
                    // frame (~2.7 MB for 720p RGB).
                    auto dtype = (elemSize == 1) ? nelux::kUInt8 : nelux::kUInt16;
                    cf.tensor = [&]() -> nelux::Tensor {
                        const size_t hb = static_cast<size_t>(properties.width) *
                                          static_cast<size_t>(properties.height) *
                                          static_cast<size_t>(outChannels_) *
                                          static_cast<size_t>(elemSize);
                        auto pb = acquireOutputBuffer(hb);
                        try
                        {
                            converter->convert(localFrame, pb.get());
                        }
                        catch (...)
                        {
                            std::memset(pb.get(), 0, hb);
                            throw;
                        }
                        return tensorFromPooledBuffer(std::move(pb));
                    }();
                    std::unique_lock<std::mutex> lock(queueMutex);
                    convertedQueue.push(std::move(cf));
                    queueCond.notify_one();
                }
                else
                {
                    // Take a pooled buffer if available (avoids alloc + zero-init
                    // per frame once the pool is warm).
                    {
                        std::lock_guard<std::mutex> plock(convertedBufferPoolMutex);
                        if (!convertedBufferPool.empty())
                        {
                            cf.buffer = std::move(convertedBufferPool.back());
                            convertedBufferPool.pop_back();
                        }
                    }
                    cf.buffer.resize(convertedFrameBytes);
                    converter->convert(localFrame, cf.buffer.data());
                    std::unique_lock<std::mutex> lock(queueMutex);
                    convertedQueue.push(std::move(cf));
                    queueCond.notify_one();
                }
            }
            else
            {
                // Zero-copy hand-off: av_frame_move_ref leaves localFrame
                // empty and the queued frame owning the buffer refs.
                Frame queuedFrame;
                av_frame_move_ref(queuedFrame.get(), localFrame.get());
                {
                    std::unique_lock<std::mutex> lock(queueMutex);
                    frameQueue.push(std::move(queuedFrame));
                    queueCond.notify_one();
                }
            }

            // av_frame_move_ref already resets localFrame; unref is a no-op
            // here but cheap and keeps the function tolerant of paths that
            // skip the move above.
            av_frame_unref(localFrame.get());
            continue; // Successfully got a frame, try to get another one before sending
                      // more input
        }

        if (ret == AVERROR_EOF)
        {
            finishProducer(fanout, 0);
            break;
        }

        if (ret != AVERROR(EAGAIN))
        {
            // Must signal exactly as EOF does. Leaving through a bare break
            // used to strand every consumer: decodeNextFrameTensor waits on
            // isFinished / fanoutProducerDone_, neither of which was set, and
            // the producer is never respawned because a returned std::thread
            // is still joinable. VideoReader holds lifecycleMu_ exclusively
            // with the GIL released across that wait, so the hang took the
            // whole interpreter with it -- close() blocked on the same lock
            // and Ctrl-C could not be delivered. Reproducible with a corrupt
            // VP9 stream ("Failed to read frame header") and prefetch=True.
            NELUX_WARN("Error receiving frame: {}", errorToString(ret));
            finishProducer(fanout, ret);
            break;
        }

        // --- Packet Sending Logic ---

        // If we have a pending packet from a previous EAGAIN, try to send it now
        if (packetPending)
        {
            int sendRet = avcodec_send_packet(codecCtx.get(), pkt.get());
            if (sendRet == AVERROR(EAGAIN))
            {
                // Still failed, loop back to receive_frame (maybe we need to drain
                // more) Do NOT unref packet, keep it pending
                continue;
            }
            else if (sendRet < 0)
            {
                NELUX_WARN("Error sending pending packet: {}", errorToString(sendRet));
                packetPending = false;
                av_packet_unref(pkt.get());
            }
            else
            {
                // Success
                packetPending = false;
                av_packet_unref(pkt.get());
            }
            continue;
        }

        // Read a new packet from file
        const int readRet = palette_.read(formatCtx.get(), pkt.get(), videoStreamIndex);
        if (readRet >= 0)
        {
            if (pkt->stream_index == videoStreamIndex)
            {
                if (inputTimestampOrigin_.load() == 0)
                    inputTimestampOrigin_.store(
                        pkt->pts != AV_NOPTS_VALUE || pkt->dts != AV_NOPTS_VALUE ? 1 : -1);
                // A decoder may report EOF immediately after a truncated
                // packet, before another demux read exposes the partial-file
                // error. Preserve corruption even when the codec conceals it.
                if (nelux::isDamagedPacket(formatCtx.get(), pkt.get()))
                    decodeError_.store(AVERROR_INVALIDDATA, std::memory_order_release);
                int sendRet = avcodec_send_packet(codecCtx.get(), pkt.get());
                if (sendRet == AVERROR(EAGAIN))
                {
                    // Input buffer full. Keep packet pending and loop back to
                    // receive_frame
                    packetPending = true;
                }
                else
                {
                    if (sendRet < 0)
                    {
                        NELUX_WARN("Error sending packet to decoder: {}", errorToString(sendRet));
                    }
                    // Success or fatal error: consume packet
                    av_packet_unref(pkt.get());
                }
            }
            else
            {
                // Ignore non-video packets
                av_packet_unref(pkt.get());
            }
        }
        else
        {
            // EOF handling: flush decoder. A read failure that is not
            // AVERROR_EOF is a damaged container, not the end of the file --
            // latch it so the consumer raises once the flush has drained
            // instead of reporting a short video as complete.
            if (isFatalReadError(readRet))
                decodeError_.store(readRet, std::memory_order_release);
            avcodec_send_packet(codecCtx.get(), nullptr);
        }
    }

    // Falling out of the loop means stopDecoding was set. stopDecodingThread()
    // notifies and then joins, so a consumer cannot be left waiting here --
    // but signalling anyway is what makes "every exit goes through
    // finishProducer" true rather than an invariant upheld by a caller in
    // another function. err=0, so a failure latched by the break paths above
    // survives.
    finishProducer(fanout, 0);
}

int64_t Decoder::get_frame_count()
{
    if (cached_frame_count_ >= 0)
    {
        return cached_frame_count_;
    }

    AVStream* stream = formatCtx->streams[videoStreamIndex];

    // Try nb_frames first (most reliable if available)
    if (stream->nb_frames > 0)
    {
        cached_frame_count_ = stream->nb_frames;
        NELUX_DEBUG("Frame count from nb_frames: {}", cached_frame_count_);
        return cached_frame_count_;
    }

    // Fallback: calculate from duration and frame rate
    double duration = 0.0;
    if (stream->duration != AV_NOPTS_VALUE)
    {
        duration = stream->duration * av_q2d(stream->time_base);
    }
    else if (formatCtx->duration != AV_NOPTS_VALUE)
    {
        duration = formatCtx->duration / static_cast<double>(AV_TIME_BASE);
    }

    // Exact fallback: the container did not carry nb_frames (common for MKV /
    // WebM / VFR). Count video packets in a single demux-only pass over a fresh
    // throwaway format context — no decoding (fast, ~demux speed) and no
    // disturbance to the live decode/producer state on this->formatCtx. For
    // virtually all video streams one packet == one frame (this is exactly what
    // `ffprobe -count_packets` reports), so this is authoritative where the
    // fps*duration path only estimates. Cached, so paid at most once.
    if (!cachedFilePath_.empty())
    {
        // countVideoPacketsExact returns -1 on failure and the true count
        // (which may legitimately be 0 for an empty video stream) otherwise.
        int64_t packetCount = countVideoPacketsExact();
        if (packetCount >= 0)
        {
            cached_frame_count_ = packetCount;
            NELUX_DEBUG("Frame count from packet demux pass: {}", cached_frame_count_);
            return cached_frame_count_;
        }
    }

    // Last resort: estimate from duration * frame rate.
    double fps = av_q2d(stream->avg_frame_rate.num > 0 ? stream->avg_frame_rate
                                                       : stream->r_frame_rate);

    if (duration > 0.0 && fps > 0.0)
    {
        cached_frame_count_ = static_cast<int64_t>(duration * fps + 0.5);
        NELUX_DEBUG("Frame count from duration*fps (estimate): {}", cached_frame_count_);
    }
    else
    {
        cached_frame_count_ = 0;
        NELUX_WARN("Unable to determine frame count");
    }

    return cached_frame_count_;
}

int64_t Decoder::countVideoPacketsExact()
{
    // Open the file independently so we never touch the live formatCtx (which
    // may be mid-decode on the producer thread). Demux only; never send packets
    // to a decoder.
    AVFormatContext* raw = nullptr;
    if (avformat_open_input(&raw, cachedFilePath_.c_str(), nullptr, nullptr) < 0)
    {
        return -1;
    }
    std::unique_ptr<AVFormatContext, AVFormatContextDeleter> fmt(raw);

    if (avformat_find_stream_info(fmt.get(), nullptr) < 0)
    {
        return -1;
    }

    int vIdx = videoStreamIndex;
    if (vIdx < 0)
    {
        return -1;
    }

    std::unique_ptr<AVPacket, AVPacketDeleter> localPkt(av_packet_alloc());
    if (!localPkt)
    {
        return -1;
    }

    int64_t count = 0;
    while (av_read_frame(fmt.get(), localPkt.get()) >= 0)
    {
        if (localPkt->stream_index == vIdx)
        {
            ++count;
        }
        av_packet_unref(localPkt.get());
    }
    return count;
}

nelux::Tensor Decoder::decode_batch(const std::vector<int64_t>& indices)
{
    NELUX_DEBUG("decode_batch called with {} indices", indices.size());

    // An empty batch has nothing to decode, so it must not disturb anything
    // either: return before the producer is stopped, the queue is cleared, the
    // batch contexts are built and sharedStreamDirty_ is consumed. Otherwise
    // decode_batch({}) silently drops the frames the producer had already
    // buffered and leaves the demuxer ahead of them, which is a real move of
    // the stream and forces the reader to rewind. The CUDA override has always
    // returned here; this makes the software path agree. Shape, dtype and
    // device match what BatchDecoder returns for a non-empty batch.
    if (indices.empty())
    {
        return nelux::empty(
            {0, properties.height, properties.width, outChannels_},
            nelux::TensorOptions()
                .dtype(force_8bit ? nelux::kUInt8
                                  : (properties.bitDepth <= 8 ? nelux::kUInt8
                                                              : nelux::kUInt16))
                .device(nelux::kCPU));
    }

    // The batch path shares formatCtx with the producer thread. Concurrent
    // av_read_frame on the same context is unsafe; stop the producer (and
    // its convert workers under fan-out) so the batch decoder owns the file
    // for the duration of this call. iter() will lazy-restart via
    // decodeNextFrameTensor's joinable() check.
    if (decodingThread.joinable())
    {
        stopDecodingThread();
        stopSyncConvertWorkers();
        clearQueue();
    }

    if (!batch_decoder_)
    {
        // Lazy initialize batch decoder with same config as main decoder
        // Use aggregate initialization (positional) for C++17 compatibility
        BatchDecoder::Config config{
            properties.height,           // height
            properties.width,            // width
            outChannels_,                // channels (grayscale batch is rejected upstream)
            force_8bit ? nelux::kUInt8 : // dtype
                (properties.bitDepth <= 8 ? nelux::kUInt8 : nelux::kUInt16),
            nelux::kCPU, // device - always decode to CPU first
            false        // normalize
        };

        batch_decoder_ = std::make_unique<BatchDecoder>(config, palette_);
        NELUX_DEBUG("Batch decoder initialized");
    }

    // Lazily build a codec context dedicated to batch work, kept separate from
    // the streaming codecCtx so BatchDecoder's seeks and flushes cannot disturb
    // an in-progress iteration. Threading for it is chosen below.
    if (!batchCodecCtx_)
    {
        AVStream* stream = formatCtx->streams[videoStreamIndex];
        const AVCodec* codec = alphaDecoderFor(stream, outChannels_);
        if (!codec)
            codec = avcodec_find_decoder(stream->codecpar->codec_id);
        if (!codec)
            throw CxException("Failed to find decoder for batch context");

        AVCodecContext* ctx = avcodec_alloc_context3(codec);
        if (!ctx)
            throw CxException("Failed to allocate batch codec context");
        batchCodecCtx_.reset(ctx);

        FF_CHECK_MSG(avcodec_parameters_to_context(ctx, stream->codecpar),
                     std::string("Failed to copy codec params for batch ctx:"));

        ctx->thread_count = numThreads;
        if (ctx->codec_id == AV_CODEC_ID_AV1)
            ctx->thread_count = 1;

        // Threading for the batch/seek path. Frame threading decodes the
        // keyframe->target run 2-5x faster than slice-only (which barely
        // parallelizes single-slice H.264). decode_batch runs synchronously on
        // the calling thread and stops the streaming producer above, so nothing
        // else drives this context while BatchDecoder seeks it: the per-seek
        // avcodec_flush_buffers lands on a quiescent decoder. (The documented
        // async_lock crash was the *async* producer flushing with frame-thread
        // workers still in flight.) This does NOT make concurrent decode_batch
        // calls on one reader safe -- those already race on formatCtx and
        // batchCodecCtx_, frame threads or not; one reader per thread.
        // Mirror the main context: frame-only when available (both
        // slice+frame can make ffmpeg pick the slower path), else slice.
        // Validated byte-exact vs slice-only across h264/hevc/prores/ffv1/
        // mpeg2/mpeg4/vp9 and 8/10/12-bit, incl. backward/out-of-order/dup
        // indices and repeated batches. NELUX_BATCH_SLICE_ONLY=1 forces the old
        // slice-only context (e.g. to bound threads under many concurrent readers).
        const char* sliceOnlyEnv = std::getenv("NELUX_BATCH_SLICE_ONLY");
        const bool sliceOnly = sliceOnlyEnv && std::atoi(sliceOnlyEnv) != 0;
        int batch_thread_types = 0;
        if (!sliceOnly && (codec->capabilities & AV_CODEC_CAP_FRAME_THREADS))
            batch_thread_types = FF_THREAD_FRAME;
        else if (codec->capabilities & AV_CODEC_CAP_SLICE_THREADS)
            batch_thread_types = FF_THREAD_SLICE;
        ctx->thread_type = batch_thread_types;
        ctx->time_base = stream->time_base;
        ctx->strict_std_compliance = FF_COMPLIANCE_EXPERIMENTAL;
        configureSoftwareDecoder(ctx, outChannels_);
        // Mirror the streaming context's motion-vector export opt-in. Without
        // this, a reader opened with motion_vectors=True silently gets a batch
        // context that never populates AV_FRAME_DATA_MOTION_VECTORS side-data.
        // Side-data only: never changes reconstructed pixels.
        if (motionVectorsEnabled_)
        {
            ctx->flags2 |= AV_CODEC_FLAG2_EXPORT_MVS;
            ctx->export_side_data |= AV_CODEC_EXPORT_DATA_MVS;
        }

        FF_CHECK_MSG(avcodec_open2(ctx, codec, nullptr),
                     std::string("Failed to open batch codec context:"));
        NELUX_DEBUG("Batch codec context allocated (thread_type={})",
                    batch_thread_types == FF_THREAD_FRAME ? "frame"
                    : batch_thread_types == FF_THREAD_SLICE ? "slice"
                                                            : "none");
    }

    // Hand the batch decoder the right to resume from its previous position
    // only if no streaming read or seek has moved formatCtx since the last
    // batch. It re-establishes the position for the next call, so clear the
    // flag before running (any throw leaves it clear, and BatchDecoder itself
    // forgets its position on failure, so the next call re-seeks either way).
    // (frame count resolved first: its MKV/VFR fallback demuxes a throwaway
    // context today, but hoisting it keeps the flag honest if that ever changes)
    const int64_t frameCount = get_frame_count();
    const bool positionValid =
        !sharedStreamDirty_.exchange(false, std::memory_order_relaxed);

    return batch_decoder_->decode_batch(
        indices, formatCtx.get(), batchCodecCtx_.get(), videoStreamIndex,
        frameCount, positionValid);
}

} // namespace nelux
