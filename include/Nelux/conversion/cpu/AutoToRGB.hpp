#pragma once

extern "C"
{
#include <libavutil/frame.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
#include <libavutil/pixfmt.h>
#include <libswscale/swscale.h>
}

#include "Frame.hpp"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace nelux
{
namespace conversion
{
namespace cpu
{

// Bits per sample of a pixel format, the one rule for the output depth: up to 8
// gives uint8, anything deeper uint16. The widest component counts (RGB565 is 6);
// a Bayer format describes one sample as the share of each colour in its 2x2
// block, so there the components add up.
inline int pixelFormatBitDepth(AVPixelFormat fmt)
{
    const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(fmt);
    if (!desc)
        return 8;
    int widest = 0, sum = 0;
    for (int i = 0; i < desc->nb_components; ++i)
    {
        widest = std::max(widest, desc->comp[i].depth);
        sum += desc->comp[i].depth;
    }
    return (desc->flags & AV_PIX_FMT_FLAG_BAYER) ? sum : widest;
}

// Luma only, with or without alpha: gray*, ya*, monow/monob, integer and float.
inline bool isGrayFormat(const AVPixFmtDescriptor* desc)
{
    return desc && desc->nb_components < 3 &&
           !(desc->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PAL));
}

// The range a source frame's samples are coded in.
//
// YUVJ is full range whatever the tag says, as in libswscale, and so is gray in
// floating point, which every writer stores as value / maximum. An untagged frame
// is limited range, except where nothing but full range is ever left untagged:
// gray and gray + alpha (TIFF, PGM, JPEG 2000, raw), which ffmpeg also reads as
// full range, and YCgCo, which only FFmpeg's DXV and Mobiclip decoders leave
// untagged (a DXV black is Y = 0, its white Y = 255).
inline AVColorRange swsSourceRange(AVPixelFormat srcFmt, AVColorRange tagged,
                                   AVColorSpace srcColorspace = AVCOL_SPC_UNSPECIFIED)
{
    switch (srcFmt)
    {
    case AV_PIX_FMT_YUVJ420P:
    case AV_PIX_FMT_YUVJ422P:
    case AV_PIX_FMT_YUVJ444P:
    case AV_PIX_FMT_YUVJ440P:
    case AV_PIX_FMT_YUVJ411P:
        return AVCOL_RANGE_JPEG;
    default:
        break;
    }
    const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(srcFmt);
    const bool gray = isGrayFormat(desc);
    if (gray && desc->flags & AV_PIX_FMT_FLAG_FLOAT)
        return AVCOL_RANGE_JPEG;
    if (tagged != AVCOL_RANGE_UNSPECIFIED)
        return tagged;
    return gray || srcColorspace == AVCOL_SPC_YCGCO ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
}

// chroma-derived-nc names no matrix of its own: it is the one that follows from
// the primaries. BT.709 and BT.2020 have theirs in swscale; the rest are close
// to BT.601. Every other id is returned as it is.
inline AVColorSpace resolveChromaDerived(AVColorSpace colorspace, AVColorPrimaries primaries)
{
    if (colorspace != AVCOL_SPC_CHROMA_DERIVED_NCL)
        return colorspace;
    return primaries == AVCOL_PRI_BT709    ? AVCOL_SPC_BT709
           : primaries == AVCOL_PRI_BT2020 ? AVCOL_SPC_BT2020_NCL
                                           : AVCOL_SPC_BT470BG;
}

// The inverse (YUV -> RGB) matrix to give sws_setColorspaceDetails for a source
// frame, next to @p dstColorspace as the forward one.
//
// An RGB, palette or XYZ source has no matrix of its own, but swscale still scales
// it through YUV: in with the forward (destination) table, out with the inverse
// (source) one. The two must be the same matrix or the colours shift: BT.601
// against BT.709 moved a resized RGB frame by up to 22 levels of 255.
// Any other untagged source gets BT.470BG (BT.601 PAL), libswscale's own default,
// which it also uses for the ids it has no table for.
inline const int* swsSourceMatrix(AVPixelFormat srcFmt, AVColorSpace srcColorspace,
                                  AVColorSpace dstColorspace)
{
    const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(srcFmt);
    if (desc && (desc->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_XYZ)))
        return sws_getCoefficients(dstColorspace);
    return sws_getCoefficients(srcColorspace == AVCOL_SPC_UNSPECIFIED ? AVCOL_SPC_BT470BG
                                                                    : srcColorspace);
}

// swscale's 16-bit RGB writer for a 1-tap luma and a 2-tap chroma filter
// (yuv2rgba64_full_1, used for an odd width) shifts the chroma as unsigned, so
// everything below neutral turns to garbage. The bilinear family has that 2-tap
// filter whenever the height is kept and the chroma is subsampled vertically;
// bicubic takes the general writer. Only deep sources read at an odd width change.
inline int avoidTwoTapChroma(int flags, AVPixelFormat srcFmt, int srcHeight, int dstWidth,
                             int dstHeight)
{
    constexpr int twoTap = SWS_FAST_BILINEAR | SWS_BILINEAR | SWS_AREA | SWS_BICUBLIN;
    if (!(dstWidth & 1) || dstHeight != srcHeight || !(flags & twoTap))
        return flags;
    const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(srcFmt);
    return desc && desc->log2_chroma_h ? (flags & ~twoTap) | SWS_BICUBIC : flags;
}

// sws_scale into tight rows: @p width pixels of @p pixelBytes bytes, rows back
// to back, as in a tensor. Nothing is written past the last row, because in a
// batch the next frame starts there and may be finished already.
//
// swscale's unscaled x86 YUV->packed-RGB converters (libswscale/x86/yuv2rgb.c,
// planar 4:2:0/4:2:2 to RGB24/BGR24/RGB32-class) work in 8-pixel groups, and
// when the destination stride has no room for the rounded-up group they
// convert 8 pixels fewer (YUV2RGB_LOOP), leaving the last (width % 8) pixels
// of every row unwritten. FFmpeg's own frame buffers are padded, so ffmpeg
// never sees it; a tight tensor row is not. For such a frame the rows are
// converted in place as before, and then the last 16 columns again, as a
// strip into padded rows, from which the tail is copied: those converters
// compute each pixel from its own luma and its column pair's chroma, so the
// strip (started on an even column) gives exactly the full frame's pixels.
//
// The same converters store whole SIMD registers past the last pixel when the
// width leaves 8 to 15 pixels over a multiple of 16 (1080 and 360 do). Within
// the frame the next row overwrites that; the last row pair is converted into
// padded rows and copied. Frames under 16 pixels wide, where nearly every
// converter stores past the row, and Bayer frames of odd width, whose 2x2
// blocks cross into the row above the one being written, go through padded rows
// as a whole.
// Returns sws_scale's result for the frame.
namespace sws_tail_detail
{
// swscale picks those converters only for an even output height
// (ff_get_unscaled_swscale); any other conversion writes whole rows.
inline bool isPlanarToPacked(AVPixelFormat src, AVPixelFormat dst, int height)
{
    if (height % 2 != 0)
        return false;
    switch (src)
    {
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUVJ420P:
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUVJ422P:
    case AV_PIX_FMT_YUVA420P:
        break;
    default:
        return false;
    }
    return dst == AV_PIX_FMT_RGB24 || dst == AV_PIX_FMT_BGR24 || dst == AV_PIX_FMT_RGBA ||
           dst == AV_PIX_FMT_BGRA || dst == AV_PIX_FMT_ARGB || dst == AV_PIX_FMT_ABGR;
}

// One cached strip context per thread (decode workers convert concurrently).
struct StripContext
{
    SwsContext* ctx = nullptr;
    std::vector<uint8_t> rows;
    ~StripContext() { sws_freeContext(ctx); }
};

// Source rows [firstRow, firstRow + rows) into padded scratch rows, then copied
// to the tight rows at @p dst. firstRow is even.
inline int scaleThroughPaddedRows(SwsContext* ctx, const uint8_t* const srcData[4],
                                  const int srcLineSize[4], AVPixelFormat srcFmt, int firstRow,
                                  int rows, uint8_t* dst, int rowBytes, int dstRows)
{
    // Room for a rounded-up pixel group plus a store past it, and a slack row.
    const int stride = FFALIGN(rowBytes + 128, 64);
    thread_local std::vector<uint8_t> scratch;
    scratch.resize(static_cast<size_t>(stride) * (dstRows + 1));
    const uint8_t* src[4] = {srcData[0], srcData[1], srcData[2], srcData[3]};
    if (firstRow > 0)
    {
        const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(srcFmt);
        for (int i = 0; i < 4; ++i)
            if (src[i])
                src[i] += static_cast<std::ptrdiff_t>(srcLineSize[i]) *
                          ((i == 1 || i == 2) ? firstRow >> desc->log2_chroma_h : firstRow);
    }
    // sws_scale offsets the destination by the slice position itself.
    uint8_t* out[4] = {scratch.data() - static_cast<std::ptrdiff_t>(firstRow) * stride, nullptr,
                       nullptr, nullptr};
    const int outStride[4] = {stride, 0, 0, 0};
    const int done = sws_scale(ctx, src, srcLineSize, firstRow, rows, out, outStride);
    for (int y = 0; y < std::min(done, dstRows); ++y)
        std::memcpy(dst + static_cast<size_t>(firstRow + y) * rowBytes,
                    scratch.data() + static_cast<size_t>(y) * stride, rowBytes);
    return done;
}
} // namespace sws_tail_detail

inline int swsScaleIntoRows(SwsContext* ctx, const uint8_t* const srcData[4],
                            const int srcLineSize[4], AVPixelFormat srcFmt, int srcHeight,
                            AVPixelFormat dstFmt, uint8_t* dst, int width, int pixelBytes,
                            int dstHeight, bool unscaled)
{
    const int rowBytes = width * pixelBytes;
    if (width < 16 ||
        (width % 2 && av_pix_fmt_desc_get(srcFmt)->flags & AV_PIX_FMT_FLAG_BAYER))
        return sws_tail_detail::scaleThroughPaddedRows(ctx, srcData, srcLineSize, srcFmt, 0,
                                                       srcHeight, dst, rowBytes, dstHeight);

    const bool packed = unscaled && sws_tail_detail::isPlanarToPacked(srcFmt, dstFmt, dstHeight);
    const int inPlace = packed && width % 16 >= 8 ? dstHeight - 2 : srcHeight;
    uint8_t* dstData[4] = {dst, nullptr, nullptr, nullptr};
    const int dstLineSize[4] = {rowBytes, 0, 0, 0};
    int result =
        inPlace > 0 ? sws_scale(ctx, srcData, srcLineSize, 0, inPlace, dstData, dstLineSize) : 0;
    if (inPlace != srcHeight && result == inPlace)
        result += sws_tail_detail::scaleThroughPaddedRows(ctx, srcData, srcLineSize, srcFmt,
                                                          inPlace, 2, dst, rowBytes, 2);
    if (result != dstHeight || !packed || width % 8 == 0)
        return result;

    // The strip: the last 16 columns (17 for an odd width), from an even
    // column so its chroma lines up with the frame's.
    const int x0 = std::max(0, (width - 16) & ~1);
    const int stripWidth = width - x0;
    // swscale stores a YUVJ source as its plain format (the range is the
    // separate flag copied below), so a context asked for YUVJ never matches
    // the cache and would be rebuilt, with a deprecation warning, every call.
    AVPixelFormat stripFmt = srcFmt;
    if (srcFmt == AV_PIX_FMT_YUVJ420P)
        stripFmt = AV_PIX_FMT_YUV420P;
    else if (srcFmt == AV_PIX_FMT_YUVJ422P)
        stripFmt = AV_PIX_FMT_YUV422P;
    thread_local sws_tail_detail::StripContext strip;
    strip.ctx = sws_getCachedContext(strip.ctx, stripWidth, srcHeight, stripFmt, stripWidth,
                                     dstHeight, dstFmt, SWS_BILINEAR, nullptr, nullptr, nullptr);
    if (!strip.ctx)
        throw std::runtime_error("Failed to initialize the row-tail swsContext");
    // The frame context's colour matrix and ranges, as configured by the caller.
    int* invTable = nullptr;
    int* table = nullptr;
    int srcRange = 0, dstRange = 0, brightness = 0, contrast = 0, saturation = 0;
    if (sws_getColorspaceDetails(ctx, &invTable, &srcRange, &table, &dstRange, &brightness,
                                 &contrast, &saturation) < 0 ||
        sws_setColorspaceDetails(strip.ctx, invTable, srcRange, table, dstRange, brightness,
                                 contrast, saturation) < 0)
        throw std::runtime_error("Failed to configure the row-tail swsContext");

    const uint8_t* stripSrc[4] = {srcData[0] + x0, srcData[1] + x0 / 2, srcData[2] + x0 / 2,
                                  srcData[3] ? srcData[3] + x0 : nullptr};
    // Rows padded past the 8-pixel group the converter rounds up to, plus
    // room for its 16-pixel SIMD stores and a slack row.
    const int stripBytes = FFALIGN((stripWidth + 32) * pixelBytes, 64);
    strip.rows.resize(static_cast<size_t>(stripBytes) * (dstHeight + 1));
    uint8_t* stripDst[4] = {strip.rows.data(), nullptr, nullptr, nullptr};
    const int stripLineSize[4] = {stripBytes, 0, 0, 0};
    if (sws_scale(strip.ctx, stripSrc, srcLineSize, 0, srcHeight, stripDst, stripLineSize) !=
        dstHeight)
        throw std::runtime_error("sws_scale failed on the row tail");

    // Only the pixels the frame pass left unwritten are copied.
    const int tail = width % 8;
    const size_t tailBytes = static_cast<size_t>(tail) * pixelBytes;
    const size_t from = static_cast<size_t>(stripWidth - tail) * pixelBytes;
    const size_t to = static_cast<size_t>(width - tail) * pixelBytes;
    for (int y = 0; y < dstHeight; ++y)
        std::memcpy(dst + static_cast<size_t>(y) * rowBytes + to,
                    strip.rows.data() + static_cast<size_t>(y) * stripBytes + from, tailBytes);
    return result;
}

/**
 * @brief Robust color-accurate converter dynamically handling pixel formats to RGB24.
 */
class AutoToRGBConverter
{
  public:
    AutoToRGBConverter()
        : sws_ctx(nullptr), last_src_fmt(AV_PIX_FMT_NONE),
          last_dst_fmt(AV_PIX_FMT_NONE), last_src_colorspace(AVCOL_SPC_UNSPECIFIED),
          last_src_color_range(AVCOL_RANGE_UNSPECIFIED), last_width(0), last_height(0),
          last_out_width(0), last_out_height(0),
                    force_8bit(false), out_width(0), out_height(0),
          last_resize_flags_(SWS_BILINEAR)
    {
    }

    ~AutoToRGBConverter()
    {
        sws_freeContext(sws_ctx);
        sws_freeContext(rgb10_ctx);
        sws_freeContext(ycgco_ctx);
    }

    AutoToRGBConverter(const AutoToRGBConverter&) = delete;
    AutoToRGBConverter& operator=(const AutoToRGBConverter&) = delete;

    void setForce8Bit(bool enabled) { force_8bit = enabled; }

    // Select grayscale output (single-channel GRAY8 / GRAY16LE) instead of the
    // default 3-channel RGB24 / RGB48LE. A YUV source gives its own luma, range
    // expanded; an RGB or palette source is weighted with BT.601, as in ffmpeg,
    // PIL, OpenCV and Nelux's encoder.
    void setGrayscale(bool enabled) { channels_ = enabled ? 1 : 3; }

    // Output channel count: 1 = GRAY8/GRAY16LE, 3 = RGB24/RGB48LE (default),
    // 4 = RGBA/RGBA64LE. The 4-channel form is what makes an alpha-bearing
    // source (ProRes 4444 yuva444p10le/yuva444p12le, VP9/PNG with alpha)
    // reachable at all; libswscale carries the alpha plane straight through
    // (ProRes alpha is straight, not premultiplied) and synthesises an opaque
    // plane when the source has none, exactly as `ffmpeg -pix_fmt rgba` does.
    // A frame flagged as premultiplied (EXR) is divided by its alpha, so the
    // colour is straight there too.
    void setOutputChannels(int channels)
    {
        if (channels != 1 && channels != 3 && channels != 4)
            throw std::runtime_error(
                "AutoToRGBConverter: expected 1 (gray), 3 (RGB) or 4 (RGBA) output "
                "channels, got " + std::to_string(channels));
        channels_ = channels;
    }

    // Set decoder-side output dimensions. Pass (0, 0) to disable (use source dims).
    // When both are > 0, sws_scale will resize the frame to these dimensions and
    // the RGB-passthrough fast path is bypassed.
    void setOutputSize(int width, int height)
    {
        out_width = (width > 0 && height > 0) ? width : 0;
        out_height = (width > 0 && height > 0) ? height : 0;
    }

    // Pin the output to what the caller's buffer was sized for: its dimensions
    // and 1 or 2 bytes per sample. Without this both follow each frame, and a
    // stream whose size or bit depth differs from the opened properties, or
    // changes on the way, would write past that buffer. A frame of another size
    // is scaled, one of another depth converted.
    void setFixedOutput(int width, int height, bool eightBit)
    {
        setOutputSize(width, height);
        fixed_output_ = true;
        fixed_eight_bit_ = eightBit;
    }

    // Select the libswscale scaling kernel (SWS_BILINEAR / SWS_BICUBIC /
    // SWS_LANCZOS / ...). This governs spatial rescaling only; it is honored
    // exclusively when an actual resize is active (see convert()). Changing it
    // (like changing the output size) invalidates the cached sws context, so
    // it may be set at any time and takes effect on the next convert().
    void setResizeFilter(int swsFlags)
    {
        if (swsFlags > 0)
            resize_flags_ = swsFlags;
    }

    // The range of gray frames, for a stream whose decoder flags them wrongly.
    // Unspecified (the default) goes by each frame's own flag.
    void setGrayRange(AVColorRange range)
    {
        gray_range_ = range;
        src_ = {};
    }

    void convert(nelux::Frame& frame, void* buffer) { convert(frame.get(), buffer); }

    void convert(const AVFrame* av_frame, void* buffer)
    {
        // Input validation
        if (!av_frame || !av_frame->data[0])
        {
            throw std::runtime_error("AutoToRGBConverter: Invalid input frame (null frame or data)");
        }
        if (!buffer)
        {
            throw std::runtime_error("AutoToRGBConverter: Null output buffer");
        }
        // Validate dimensions
        if (av_frame->width <= 0 || av_frame->height <= 0)
        {
            throw std::runtime_error("AutoToRGBConverter: Invalid frame dimensions");
        }
        if (fixed_output_ && out_width == 0)
            throw std::runtime_error("AutoToRGBConverter: the stream did not declare a frame "
                                     "size when it was opened");

        // Looked up only when the frame's format or tags change.
        const AVPixelFormat src_fmt = static_cast<AVPixelFormat>(av_frame->format);
        if (src_fmt != src_.format || av_frame->colorspace != src_.spaceTag ||
            av_frame->color_range != src_.rangeTag || av_frame->color_primaries != src_.primaries)
        {
            const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(src_fmt);
            if (!desc)
                throw std::runtime_error("AutoToRGBConverter: Unknown pixel format");
            // We intentionally do NOT force a default matrix when the frame is
            // tagged UNSPECIFIED: libswscale's UNSPECIFIED handling (BT.601
            // coefficients) matches ffmpeg / torchcodec, and any height-based
            // fallback here would silently disagree with them on untagged HD
            // clips (was a ~33 VMAF point gap; see
            // tests/output/pixfmt_matrix/REPORT.md "untagged" row).
            const AVColorSpace space =
                resolveChromaDerived(av_frame->colorspace, av_frame->color_primaries);
            const AVColorRange range = gray_range_ != AVCOL_RANGE_UNSPECIFIED && isGrayFormat(desc)
                                           ? gray_range_
                                           : av_frame->color_range;
            src_ = {src_fmt,
                    av_frame->colorspace,
                    av_frame->color_range,
                    av_frame->color_primaries,
                    desc,
                    pixelFormatBitDepth(src_fmt),
                    space,
                    swsSourceRange(src_fmt, range, space)};
        }

        // 1) Output depth: pinned by the caller, else from the frame itself.
        const bool eightBit =
            fixed_output_ ? fixed_eight_bit_ : (src_.bitDepth <= 8 || force_8bit);

        if (channels_ == 4 && av_frame->alpha_mode == AVALPHA_MODE_PREMULTIPLIED &&
            (src_.desc->flags & AV_PIX_FMT_FLAG_ALPHA))
            convertPremultiplied(av_frame, buffer, eightBit);
        else
            convertSamples(av_frame, buffer, eightBit);
    }

  private:
    // A frame's format and tags, and what follows from them.
    struct SourceFormat
    {
        AVPixelFormat format = AV_PIX_FMT_NONE;
        AVColorSpace spaceTag = AVCOL_SPC_UNSPECIFIED;
        AVColorRange rangeTag = AVCOL_RANGE_UNSPECIFIED;
        AVColorPrimaries primaries = AVCOL_PRI_UNSPECIFIED;
        const AVPixFmtDescriptor* desc = nullptr;
        int bitDepth = 0;
        AVColorSpace space = AVCOL_SPC_UNSPECIFIED;
        AVColorRange range = AVCOL_RANGE_MPEG;
    };

    // A context with its colours configured. Never sws_getCachedContext: that
    // copies the old context's options into the new one, and with a full source
    // range swscale then picks a plane copy for gray output, which the range set
    // afterwards cannot undo.
    static void rebuildContext(SwsContext*& ctx, int width, int height, AVPixelFormat srcFmt,
                               int dstWidth, int dstHeight, AVPixelFormat dstFmt, int flags,
                               const int* srcCoeffs, int srcRange, const int* dstCoeffs,
                               int dstRange)
    {
        sws_freeContext(ctx);
        ctx = sws_getContext(width, height, srcFmt, dstWidth, dstHeight, dstFmt, flags, nullptr,
                             nullptr, nullptr);
        if (!ctx)
        {
            const char* name = av_get_pix_fmt_name(srcFmt);
            throw std::runtime_error("Failed to initialize swsContext for pixel format " +
                                     std::string(name ? name : "unknown"));
        }
        const int ok = sws_setColorspaceDetails(ctx, srcCoeffs, srcRange, dstCoeffs, dstRange, 0,
                                                1 << 16, 1 << 16);
        if (ok < 0)
        {
            sws_freeContext(ctx);
            ctx = nullptr;
            throw std::runtime_error(
                "AutoToRGBConverter: Failed to configure color space details (error=" +
                std::to_string(ok) + ")");
        }
    }

    // Every row of @p src through @p toGray(source row, gray samples), then into
    // the colour channels, with an opaque alpha.
    template <typename Out, typename ToGray>
    void writeGray(const AVFrame* src, Out* dst, ToGray toGray)
    {
        const int width = src->width;
        gray_row_.resize(width);
        for (int y = 0; y < src->height; ++y, dst += static_cast<std::ptrdiff_t>(width) * channels_)
        {
            const uint8_t* row = src->data[0] + static_cast<std::ptrdiff_t>(y) * src->linesize[0];
            Out* gray = channels_ == 1 ? dst : reinterpret_cast<Out*>(gray_row_.data());
            toGray(row, gray);
            if (channels_ == 3)
                for (int x = 0; x < width; ++x)
                    dst[3 * x] = dst[3 * x + 1] = dst[3 * x + 2] = gray[x];
            else if (channels_ == 4)
                for (int x = 0; x < width; ++x)
                {
                    dst[4 * x] = dst[4 * x + 1] = dst[4 * x + 2] = gray[x];
                    dst[4 * x + 3] = std::numeric_limits<Out>::max();
                }
        }
    }

    // Gray tagged limited range, same size: black to 0, white to the maximum,
    // rounded. swscale treats gray as full range when it sets a context up, so
    // whether it expands depended on the depth, the output and the matrix tag.
    template <typename In, typename Out>
    void expandLimitedGray(const AVFrame* src, Out* dst)
    {
        // Constant for 8-bit samples, and 16-bit arithmetic for 8 bits to 8: the
        // compiler then vectorises the loop at its best.
        constexpr bool byteIn = sizeof(In) == 1;
        using Wide = std::conditional_t<byteIn && sizeof(Out) == 1, uint16_t, uint32_t>;
        const bool swap = !byteIn && src_.desc->flags & AV_PIX_FMT_FLAG_BE;
        const int deeper = byteIn ? 0 : src_.bitDepth - 8;
        const uint16_t mask = static_cast<uint16_t>((256u << deeper) - 1);
        const uint16_t black = static_cast<uint16_t>(16u << deeper);
        const uint16_t white = static_cast<uint16_t>(235u << deeper);
        // white - black (219 << deeper) and the maximum are both multiples of 3.
        // Without that factor nothing overflows, and the result is exact.
        constexpr uint16_t top = std::numeric_limits<Out>::max() / 3;
        const Wide half = static_cast<Wide>((73u << deeper) >> 1);
        writeGray(src, dst, [=, width = src->width](const uint8_t* row, Out* gray) {
            const In* in = reinterpret_cast<const In*>(row);
            for (int x = 0; x < width; ++x)
            {
                uint16_t v = in[x];
                if (swap)
                    v = static_cast<uint16_t>(v >> 8 | v << 8);
                v = std::min(std::max<uint16_t>(v & mask, black), white) - black;
                const Wide scaled = static_cast<Wide>(static_cast<Wide>(v) * top + half) >> deeper;
                gray[x] = static_cast<Out>(scaled / 73);
            }
        });
    }

    // grayf32, same size: value * maximum. swscale applies a range in some of its
    // paths for it and not in others.
    template <typename Out>
    void convertFloatGray(const AVFrame* src, Out* dst)
    {
        constexpr float top = static_cast<float>(std::numeric_limits<Out>::max());
        const bool be = src_.desc->flags & AV_PIX_FMT_FLAG_BE;
        writeGray(src, dst, [=, width = src->width](const uint8_t* p, Out* gray) {
            for (int x = 0; x < width; ++x, p += 4)
            {
                const uint32_t bits =
                    be ? static_cast<uint32_t>(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3]
                       : static_cast<uint32_t>(p[3]) << 24 | p[2] << 16 | p[1] << 8 | p[0];
                float value;
                std::memcpy(&value, &bits, 4);
                value *= top;
                // Written so that a NaN becomes 0.
                gray[x] = static_cast<Out>(value > 0.0f ? (value < top ? value + 0.5f : top) : 0.0f);
            }
        });
    }

    // YCgCo to RGB. Each of red and blue needs both chroma planes there, which
    // swscale's four-coefficient matrix cannot express, so swscale only brings
    // the frame to planar 4:4:4 at the output size, samples unchanged, and the
    // matrix is applied here:
    //   R = Y - Cg + Co,  G = Y + Cg,  B = Y - Cg - Co
    // Limited range scales luma by 219 and chroma by 224, as every tool that
    // writes such files does (FFmpeg's own scalers, zimg).
    template <typename In, typename Out>
    void ycgcoToRgb(const uint8_t* const planes[4], const int strides[4], int width, int height,
                    int depth, bool fullRange, bool withAlpha, Out* dst) const
    {
        constexpr float top = static_cast<float>(std::numeric_limits<Out>::max());
        const float unit = static_cast<float>(1 << (depth - 8));
        const float maxCode = static_cast<float>((1 << depth) - 1);
        const float yBlack = fullRange ? 0.0f : 16.0f * unit;
        const float yScale = top / (fullRange ? maxCode : 219.0f * unit);
        const float cZero = 128.0f * unit;
        const float cScale = top / (fullRange ? maxCode : 224.0f * unit);
        const float aScale = top / maxCode;
        const auto store = [=](float v) {
            return static_cast<Out>(std::min(std::max(v, 0.0f), top) + 0.5f);
        };
        for (int y = 0; y < height; ++y)
        {
            const In* luma = reinterpret_cast<const In*>(planes[0] + static_cast<size_t>(y) * strides[0]);
            const In* cg = reinterpret_cast<const In*>(planes[1] + static_cast<size_t>(y) * strides[1]);
            const In* co = reinterpret_cast<const In*>(planes[2] + static_cast<size_t>(y) * strides[2]);
            const In* alpha = withAlpha ? reinterpret_cast<const In*>(planes[3] + static_cast<size_t>(y) * strides[3])
                                        : nullptr;
            for (int x = 0; x < width; ++x, dst += channels_)
            {
                const float l = (luma[x] - yBlack) * yScale;
                const float g = (cg[x] - cZero) * cScale;
                const float o = (co[x] - cZero) * cScale;
                dst[0] = store(l - g + o);
                dst[1] = store(l + g);
                dst[2] = store(l - g - o);
                if (channels_ == 4)
                    dst[3] = alpha ? store(alpha[x] * aScale) : std::numeric_limits<Out>::max();
            }
        }
    }

    void convertYCgCo(const AVFrame* src, void* buffer, bool eightBit, int dstWidth, int dstHeight,
                      int flags, bool fullRange)
    {
        const bool withAlpha = channels_ == 4 && (src_.desc->flags & AV_PIX_FMT_FLAG_ALPHA);
        AVPixelFormat planar = AV_PIX_FMT_NONE;
        switch (src_.bitDepth)
        {
        case 8: planar = withAlpha ? AV_PIX_FMT_YUVA444P : AV_PIX_FMT_YUV444P; break;
        case 9: planar = withAlpha ? AV_PIX_FMT_YUVA444P9LE : AV_PIX_FMT_YUV444P9LE; break;
        case 10: planar = withAlpha ? AV_PIX_FMT_YUVA444P10LE : AV_PIX_FMT_YUV444P10LE; break;
        case 12: planar = withAlpha ? AV_PIX_FMT_YUVA444P12LE : AV_PIX_FMT_YUV444P12LE; break;
        case 14: planar = AV_PIX_FMT_YUV444P14LE; break;
        default: planar = withAlpha ? AV_PIX_FMT_YUVA444P16LE : AV_PIX_FMT_YUV444P16LE; break;
        }
        const int depth = pixelFormatBitDepth(planar);
        if (!ycgco_ctx || ycgco_src_fmt != src_.format || ycgco_planar != planar ||
            ycgco_range != fullRange || ycgco_w != src->width || ycgco_h != src->height ||
            ycgco_out_w != dstWidth || ycgco_out_h != dstHeight || ycgco_flags != flags)
        {
            // The same matrix and range on both sides: no colour conversion.
            const int* same = sws_getCoefficients(AVCOL_SPC_BT470BG);
            rebuildContext(ycgco_ctx, src->width, src->height, src_.format, dstWidth, dstHeight,
                           planar, flags, same, fullRange, same, fullRange);
            ycgco_src_fmt = src_.format;
            ycgco_planar = planar;
            ycgco_range = fullRange;
            ycgco_w = src->width;
            ycgco_h = src->height;
            ycgco_out_w = dstWidth;
            ycgco_out_h = dstHeight;
            ycgco_flags = flags;
        }
        const int stride = FFALIGN(dstWidth * (depth > 8 ? 2 : 1) + 64, 64);
        const size_t planeBytes = static_cast<size_t>(stride) * dstHeight;
        ycgco_planes_.resize(planeBytes * (withAlpha ? 4 : 3) + 64);
        uint8_t* planes[4] = {ycgco_planes_.data(), ycgco_planes_.data() + planeBytes,
                              ycgco_planes_.data() + 2 * planeBytes,
                              withAlpha ? ycgco_planes_.data() + 3 * planeBytes : nullptr};
        const int strides[4] = {stride, stride, stride, withAlpha ? stride : 0};
        if (sws_scale(ycgco_ctx, src->data, src->linesize, 0, src->height, planes, strides) !=
            dstHeight)
            throw std::runtime_error("sws_scale failed or incomplete");
        const auto run = [&](auto* out) {
            if (depth > 8)
                ycgcoToRgb<uint16_t>(planes, strides, dstWidth, dstHeight, depth, fullRange, withAlpha, out);
            else
                ycgcoToRgb<uint8_t>(planes, strides, dstWidth, dstHeight, depth, fullRange, withAlpha, out);
        };
        if (eightBit)
            run(static_cast<uint8_t*>(buffer));
        else
            run(static_cast<uint16_t*>(buffer));
    }

    // RGBA from a frame whose colour is already multiplied by its alpha. Converted
    // at 16 bits and divided there, since 8 bits leave little to divide.
    void convertPremultiplied(const AVFrame* src, void* buffer, bool eightBit)
    {
        const size_t pixels = static_cast<size_t>(out_width > 0 ? out_width : src->width) *
                              (out_height > 0 ? out_height : src->height);
        // 64 samples of slack for swscale's stores past the last pixel.
        premultiplied_.resize(pixels * 4 + 64);
        convertSamples(src, premultiplied_.data(), false);
        const uint16_t* in = premultiplied_.data();
        uint8_t* out8 = static_cast<uint8_t*>(buffer);
        uint16_t* out16 = static_cast<uint16_t*>(buffer);
        for (size_t i = 0; i < pixels; ++i, in += 4)
        {
            const uint32_t alpha = in[3];
            for (int c = 0; c < 4; ++c)
            {
                uint32_t value = in[c];
                if (c < 3 && alpha != 0 && alpha != 65535)
                    value = std::min<uint32_t>((value * 65535u + alpha / 2) / alpha, 65535u);
                if (eightBit)
                    *out8++ = static_cast<uint8_t>((value * 255u + 32767u) / 65535u);
                else
                    *out16++ = static_cast<uint16_t>(value);
            }
        }
    }

    void convertSamples(const AVFrame* av_frame, void* buffer, const bool eightBit)
    {
        const AVPixelFormat src_fmt = src_.format;
        const int bit_depth = src_.bitDepth;
        const int width = av_frame->width;
        const int height = av_frame->height;

        // Decoder-side resize target. 0 means: output matches source dims.
        const int dst_w = (out_width  > 0) ? out_width  : width;
        const int dst_h = (out_height > 0) ? out_height : height;
        const bool resize_active = (out_width > 0 && out_height > 0) &&
                                   (out_width != width || out_height != height);

        const AVColorSpace src_colorspace = src_.space;
        const AVColorRange src_color_range = src_.range;

        // 1.8) Fast-path for RGB24 input. Direct memcpy per row — no swscale
        // overhead, no libyuv dep. Skip when resizing or when grayscale output
        // is requested (RGB24 -> GRAY8 still needs a luma conversion).
        if (!resize_active && channels_ == 3 && eightBit &&
            src_fmt == AV_PIX_FMT_RGB24)
        {
            uint8_t* dst_ptr = static_cast<uint8_t*>(buffer);
            int dst_stride = width * 3;
            for (int i = 0; i < height; ++i) {
                std::memcpy(dst_ptr + i*dst_stride,
                            av_frame->data[0] + i*av_frame->linesize[0],
                            width * 3);
            }
            return;
        }

        // 1.9) Fast-path for grayscale output when the source is already the
        // matching single-plane gray format and is full-range. A direct plane
        // copy is exact (no swscale rounding, so gray/gray16 data such as depth
        // maps round-trips losslessly) and much cheaper than the swscale
        // gray->gray path. A limited-range source has to be expanded, below.
        if (channels_ == 1 && !resize_active && src_color_range == AVCOL_RANGE_JPEG)
        {
            const AVPixelFormat wantSrc = eightBit ? AV_PIX_FMT_GRAY8 : AV_PIX_FMT_GRAY16LE;
            if (src_fmt == wantSrc)
            {
                const int rowBytes = width * (eightBit ? 1 : 2);
                uint8_t* dst_ptr = static_cast<uint8_t*>(buffer);
                for (int i = 0; i < height; ++i)
                    std::memcpy(dst_ptr + static_cast<size_t>(i) * rowBytes,
                                av_frame->data[0] +
                                    static_cast<size_t>(i) * av_frame->linesize[0],
                                rowBytes);
                return;
            }
            if (!eightBit && src_fmt == AV_PIX_FMT_GRAY16BE)
            {
                // PNG stores 16-bit gray samples big-endian. swscale's
                // GRAY16BE -> GRAY16LE path changes some sample values even
                // with full-range metadata; a byte swap preserves depth data.
                uint8_t* dst_ptr = static_cast<uint8_t*>(buffer);
                for (int i = 0; i < height; ++i)
                {
                    const uint8_t* src_row = av_frame->data[0] +
                                             static_cast<std::ptrdiff_t>(i) * av_frame->linesize[0];
                    uint8_t* dst_row = dst_ptr + static_cast<size_t>(i) * width * 2;
                    for (int x = 0; x < width; ++x)
                    {
                        dst_row[2 * x] = src_row[2 * x + 1];
                        dst_row[2 * x + 1] = src_row[2 * x];
                    }
                }
                return;
            }
        }

        // 1.9b) Same-size gray that swscale does not convert consistently.
        if (!resize_active && src_.desc->nb_components == 1)
        {
            if (src_fmt == AV_PIX_FMT_GRAYF32LE || src_fmt == AV_PIX_FMT_GRAYF32BE)
            {
                if (eightBit)
                    convertFloatGray(av_frame, static_cast<uint8_t*>(buffer));
                else
                    convertFloatGray(av_frame, static_cast<uint16_t*>(buffer));
                return;
            }
            if (src_color_range == AVCOL_RANGE_MPEG && bit_depth >= 8 && bit_depth <= 16 &&
                src_.desc->comp[0].shift == 0 && isGrayFormat(src_.desc) &&
                !(src_.desc->flags & AV_PIX_FMT_FLAG_FLOAT))
            {
                const auto expand = [&](auto* out) {
                    if (bit_depth == 8)
                        expandLimitedGray<uint8_t>(av_frame, out);
                    else
                        expandLimitedGray<uint16_t>(av_frame, out);
                };
                if (eightBit)
                    expand(static_cast<uint8_t*>(buffer));
                else
                    expand(static_cast<uint16_t*>(buffer));
                return;
            }
        }

        // 1.10) Gray from 8-bit planar YUV, no resize: Y-plane only (skip U/V).
        // Full-range (JPEG, incl. YUVJ*): Y is already full-range, memcpy.
        // Limited-range (MPEG): Y 16..235 -> 0..255 via LUT, within 1 of the
        // swscale path below, which rounds differently. Resize and >8-bit fall
        // back to swscale.
        if (channels_ == 1 && !resize_active && eightBit && bit_depth <= 8 && std::getenv("NELUX_ENABLE_YUV_GRAY_FAST") && !std::getenv("NELUX_DISABLE_GRAY_FAST"))
        {
            const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(src_fmt);
            const bool isYUV8 = d && d->nb_components == 3 &&
                d->comp[0].depth == 8 && !(d->flags & AV_PIX_FMT_FLAG_RGB) &&
                (src_fmt == AV_PIX_FMT_YUV420P || src_fmt == AV_PIX_FMT_YUVJ420P ||
                 src_fmt == AV_PIX_FMT_YUV422P || src_fmt == AV_PIX_FMT_YUVJ422P ||
                 src_fmt == AV_PIX_FMT_YUV444P || src_fmt == AV_PIX_FMT_YUVJ444P ||
                 src_fmt == AV_PIX_FMT_NV12 || src_fmt == AV_PIX_FMT_NV21 ||
                 src_fmt == AV_PIX_FMT_YUV410P || src_fmt == AV_PIX_FMT_YUV411P ||
                 src_fmt == AV_PIX_FMT_YUV440P);
            if (isYUV8)
            {
                uint8_t* dst_ptr = static_cast<uint8_t*>(buffer);
                const uint8_t* y_src = av_frame->data[0];
                const int y_ls = av_frame->linesize[0];
                if (src_color_range == AVCOL_RANGE_JPEG)
                {
                    for (int y = 0; y < height; ++y)
                        std::memcpy(dst_ptr + static_cast<size_t>(y) * width,
                                    y_src + static_cast<size_t>(y) * y_ls, width);
                    return;
                }
                else
                {
                    // Limited-range LUT: (Y-16)*255/219 with round-half-up.
                    // Static per-process (same for BT.601/709 gray: luma-only).
                    static uint8_t lut[256];
                    static bool lutInit = false;
                    if (!lutInit)
                    {
                        for (int i = 0; i < 256; ++i)
                        {
                            int v;
                            if (i <= 16) v = 0;
                            else if (i >= 235) v = 255;
                            else v = ((i - 16) * 255 + 109) / 219;
                            lut[i] = static_cast<uint8_t>(v);
                        }
                        lutInit = true;
                    }
                    for (int y = 0; y < height; ++y)
                    {
                        const uint8_t* s = y_src + static_cast<size_t>(y) * y_ls;
                        uint8_t* dd = dst_ptr + static_cast<size_t>(y) * width;
                        for (int x = 0; x < width; ++x)
                            dd[x] = lut[s[x]];
                    }
                    return;
                }
            }
            // Packed RGB -> luma kernel (BT.601 full-range, the weights the
            // swscale path uses: Y=(77*R+150*G+29*B+128)>>8), within 1 of
            // swscale; other packed formats fall back to it.
            if (src_fmt == AV_PIX_FMT_RGB24 || src_fmt == AV_PIX_FMT_BGR24)
            {
                const bool isBGR = (src_fmt == AV_PIX_FMT_BGR24);
                uint8_t* dst_ptr = static_cast<uint8_t*>(buffer);
                const uint8_t* s0 = av_frame->data[0];
                const int sls = av_frame->linesize[0];
                for (int y = 0; y < height; ++y)
                {
                    const uint8_t* s = s0 + static_cast<size_t>(y) * sls;
                    uint8_t* dd = dst_ptr + static_cast<size_t>(y) * width;
                    for (int x = 0; x < width; ++x)
                    {
                        const uint8_t r = isBGR ? s[3*x+2] : s[3*x];
                        const uint8_t g = s[3*x+1];
                        const uint8_t b = isBGR ? s[3*x] : s[3*x+2];
                        dd[x] = static_cast<uint8_t>((77*r + 150*g + 29*b + 128) >> 8);
                    }
                }
                return;
            }
        }

        // 1.11) Opaque RGBA from packed RGB 8-bit, no resize, source has no
        // alpha: RGB24 + 0xFF fill. Alpha-bearing sources (ProRes 4444,
        // VP9/PNG with alpha) keep the swscale path that carries the plane
        // through. YUV->RGBA opaque stays on swscale (byte-exact, same opaque
        // synthesis as ffmpeg).
        if (channels_ == 4 && !resize_active && eightBit)
        {
            if (src_fmt == AV_PIX_FMT_RGB24 || src_fmt == AV_PIX_FMT_BGR24)
            {
                const bool isBGR = (src_fmt == AV_PIX_FMT_BGR24);
                uint8_t* dst_ptr = static_cast<uint8_t*>(buffer);
                const uint8_t* s0 = av_frame->data[0];
                const int sls = av_frame->linesize[0];
                for (int y = 0; y < height; ++y)
                {
                    const uint8_t* s = s0 + static_cast<size_t>(y) * sls;
                    uint8_t* dd = dst_ptr + static_cast<size_t>(y) * width * 4;
                    for (int x = 0; x < width; ++x)
                    {
                        const uint8_t r = isBGR ? s[3*x+2] : s[3*x];
                        const uint8_t g = s[3*x+1];
                        const uint8_t b = isBGR ? s[3*x] : s[3*x+2];
                        dd[4*x] = r; dd[4*x+1] = g; dd[4*x+2] = b; dd[4*x+3] = 0xFF;
                    }
                }
                return;
            }
        }

        // 1.12) 10-bit fast paths, gated on bit_depth==10 && eightBit && !resize.
        // BE sources reuse the byte-swap below (same as the gray16BE path).
        {
            const bool is10 = (bit_depth == 10);
            if (is10 && eightBit && !resize_active)
            {
                auto isBE = [&]() -> bool {
                    const char* n = av_get_pix_fmt_name(src_fmt);
                    if (!n) return false;
                    std::string s(n);
                    return s.size() >= 2 && s.compare(s.size()-2, 2, "be") == 0;
                };
                // Gray10 -> Gray8 over Y only: (y+32)>>6 would be for
                // left-aligned storage; yuv420p10le-class planar stores
                // 10-bit in the low bits (0..1023), so full-range is
                // (y+2)>>2 and limited-range is a 64..940 -> 0..255 LUT.
                // Both skip U/V entirely. BE swaps first.
                if (channels_ == 1)
                {
                    const AVPixFmtDescriptor* d10 = av_pix_fmt_desc_get(src_fmt);
                    const bool isPlanar10 = d10 && d10->comp[0].depth == 10 &&
                        (src_fmt == AV_PIX_FMT_YUV420P10LE || src_fmt == AV_PIX_FMT_YUV420P10BE ||
                         src_fmt == AV_PIX_FMT_YUV422P10LE || src_fmt == AV_PIX_FMT_YUV422P10BE ||
                         src_fmt == AV_PIX_FMT_YUV444P10LE || src_fmt == AV_PIX_FMT_YUV444P10BE ||
                         src_fmt == AV_PIX_FMT_NV12 || src_fmt == AV_PIX_FMT_YUV420P10LE);
                    // Note: NV12 is 8-bit; listed for shape symmetry but bit_depth
                    // gate above already excludes it. Kept explicit, not taken.
                    const bool wantY10 = (src_fmt == AV_PIX_FMT_YUV420P10LE ||
                        src_fmt == AV_PIX_FMT_YUV420P10BE ||
                        src_fmt == AV_PIX_FMT_YUV422P10LE || src_fmt == AV_PIX_FMT_YUV422P10BE ||
                        src_fmt == AV_PIX_FMT_YUV444P10LE || src_fmt == AV_PIX_FMT_YUV444P10BE);
                    if (wantY10)
                    {
                        const bool be = isBE();
                        uint8_t* dst_ptr = static_cast<uint8_t*>(buffer);
                        const uint8_t* yb = av_frame->data[0];
                        const int yls = av_frame->linesize[0];
                        (void)isPlanar10;
                        if (src_color_range == AVCOL_RANGE_JPEG)
                        {
                            for (int y = 0; y < height; ++y)
                            {
                                const uint8_t* row = yb + static_cast<size_t>(y) * yls;
                                uint8_t* dd = dst_ptr + static_cast<size_t>(y) * width;
                                for (int x = 0; x < width; ++x)
                                {
                                    uint16_t v;
                                    if (be) v = (static_cast<uint16_t>(row[2*x]) << 8) | row[2*x+1];
                                    else v = static_cast<uint16_t>(row[2*x]) | (static_cast<uint16_t>(row[2*x+1]) << 8);
                                    v &= 0x3FF;
                                    dd[x] = static_cast<uint8_t>(std::min(255, (v + 2) >> 2));
                                }
                            }
                            return;
                        }
                        else
                        {
                            for (int y = 0; y < height; ++y)
                            {
                                const uint8_t* row = yb + static_cast<size_t>(y) * yls;
                                uint8_t* dd = dst_ptr + static_cast<size_t>(y) * width;
                                for (int x = 0; x < width; ++x)
                                {
                                    uint16_t v;
                                    if (be) v = (static_cast<uint16_t>(row[2*x]) << 8) | row[2*x+1];
                                    else v = static_cast<uint16_t>(row[2*x]) | (static_cast<uint16_t>(row[2*x+1]) << 8);
                                    v &= 0x3FF;
                                    int o;
                                    if (v <= 64) o = 0;
                                    else if (v >= 940) o = 255;
                                    else o = ((static_cast<int>(v) - 64) * 255 + 438) / 876;
                                    dd[x] = static_cast<uint8_t>(o);
                                }
                            }
                            return;
                        }
                    }
                }
                // RGB10 -> RGB8 via RGB48LE then pack (AVX2-friendly).
                // swscale's direct YUV10->RGB24 truncates (47dB vs ffmpeg);
                // routing through RGB48LE preserves precision and the final
                // (v+128)>>8 rounding reaches >=60dB deterministically.
                // Gated on 3-channel 8-bit no-resize (gray handled above,
                // RGBA opaque stays on swscale for byte-exact alpha).
                if (channels_ == 3 && src_colorspace != AVCOL_SPC_YCGCO &&
                    std::getenv("NELUX_ENABLE_RGB10"))
                {
                    uint8_t* dst8 = static_cast<uint8_t*>(buffer);
                    const int64_t px = static_cast<int64_t>(width) * height;
                    // Temp RGB48LE (3x uint16 per pixel). Thread-local reused
                    // to avoid per-frame alloc; grows to the largest frame.
                    thread_local std::vector<uint16_t> tmp48;
                    // 64 samples of slack for swscale's stores past the last pixel.
                    const size_t need48 = static_cast<size_t>(px) * 3 + 64;
                    if (tmp48.size() < need48)
                        tmp48.resize(need48);
                    // (Re)build the RGB48 context on geometry/colorspace change.
                    if (!rgb10_ctx || rgb10_src_fmt != src_fmt ||
                        rgb10_src_cs != src_colorspace ||
                        rgb10_src_range != src_color_range ||
                        rgb10_w != width || rgb10_h != height)
                    {
                        rebuildContext(
                            rgb10_ctx, width, height, src_fmt, width, height, AV_PIX_FMT_RGB48LE,
                            avoidTwoTapChroma(SWS_BILINEAR, src_fmt, height, width, height),
                            swsSourceMatrix(src_fmt, src_colorspace, AVCOL_SPC_BT709),
                            src_color_range == AVCOL_RANGE_JPEG,
                            sws_getCoefficients(AVCOL_SPC_BT709), 1);
                        rgb10_src_fmt = src_fmt;
                        rgb10_src_cs = src_colorspace;
                        rgb10_src_range = src_color_range;
                        rgb10_w = width; rgb10_h = height;
                    }
                    const uint8_t* sD[4] = {av_frame->data[0], av_frame->data[1],
                                            av_frame->data[2], av_frame->data[3]};
                    const int sL[4] = {av_frame->linesize[0], av_frame->linesize[1],
                                       av_frame->linesize[2], av_frame->linesize[3]};
                    uint8_t* dD[4] = {reinterpret_cast<uint8_t*>(tmp48.data()),
                                      nullptr, nullptr, nullptr};
                    const int dL[4] = {width * 3 * 2, 0, 0, 0};
                    const int got = sws_scale(rgb10_ctx, sD, sL, 0, height, dD, dL);
                    if (got != height)
                        throw std::runtime_error("rgb10 sws_scale failed");
                    // Pack RGB48LE -> RGB24 with rounding. Scalar loop here;
                    // MSVC auto-vectorizes to AVX2 (verified in disasm for
                    // /O2: vpmul/vpadd/vpsrl pattern). Byte order LE assumed
                    // (x86_64); BE swap would be needed on big-endian, which
                    // Windows/x64 never is — swscale already emitted LE.
                    const uint16_t* s48 = tmp48.data();
                    for (int64_t i = 0, n = px * 3; i < n; ++i)
                    {
                        const int rounded = (static_cast<int>(s48[i]) + 128) >> 8;
                        dst8[i] = static_cast<uint8_t>(rounded > 255 ? 255 : rounded);
                    }
                    return;
                }
            }
        }

        if (src_colorspace == AVCOL_SPC_YCGCO && channels_ != 1 &&
            src_.desc->nb_components >= 3 &&
            !(src_.desc->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_XYZ)))
        {
            convertYCgCo(av_frame, buffer, eightBit, dst_w, dst_h,
                         resize_active ? resize_flags_ : SWS_BILINEAR,
                         src_color_range == AVCOL_RANGE_JPEG);
            return;
        }

        // 2) Choose destination format/stride accordingly
        // channels_ picks the GRAY / RGB / RGBA variant of each depth.
        const AVPixelFormat dst_fmt =
            (channels_ == 1) ? (eightBit ? AV_PIX_FMT_GRAY8 : AV_PIX_FMT_GRAY16LE)
          : (channels_ == 4) ? (eightBit ? AV_PIX_FMT_RGBA : AV_PIX_FMT_RGBA64LE)
                             : (eightBit ? AV_PIX_FMT_RGB24 : AV_PIX_FMT_RGB48LE);
        const int elem_size = eightBit ? 1 : 2; // bytes per channel
        const int channels = channels_;

        // 3) (Re)build sws context if anything changed (source/destination
        // geometry, formats, colorspace/range, or the selected scaling kernel —
        // so setResizeFilter()/setOutputSize() after the first convert()
        // invalidate the cache via resize_flags_/dst dims below).
        if (!sws_ctx || src_fmt != last_src_fmt || dst_fmt != last_dst_fmt ||
            src_colorspace != last_src_colorspace ||
            src_color_range != last_src_color_range || width != last_width ||
            height != last_height || dst_w != last_out_width || dst_h != last_out_height ||
            resize_flags_ != last_resize_flags_)
        {
            // Scaling kernel. When resizing, honor the caller-selected filter
            // (resize_flags_, default SWS_BILINEAR). When NOT resizing, force
            // SWS_BILINEAR: the flag then only affects chroma upsampling for
            // subsampled YUV, and plain BILINEAR matches ffmpeg's default chroma
            // path / torchcodec byte-output (SWS_ACCURATE_RND / FULL_CHR would
            // diverge and add latency — see tests/output/pixfmt_matrix/REPORT.md).
            int flags = resize_active ? resize_flags_ : SWS_BILINEAR;

            // Only use POINT (nearest neighbor) when we are just shuffling
            // channels (RGB/BGR/BGRA etc. at identical dims). Using POINT
            // for YUV420P would cause nearest-neighbor chroma upsampling
            // (blocky colors), which we want to avoid. This is a pure function
            // of the CURRENT frame — the old form also keyed on
            // width == last_width, which made the very first convert()
            // (last_width == 0) pick a different kernel than every later one
            // without rebuilding, so the kernel depended on call history.
            if (!resize_active &&
                (src_fmt == AV_PIX_FMT_RGB24 || src_fmt == AV_PIX_FMT_BGR24 ||
                 src_fmt == AV_PIX_FMT_ARGB || src_fmt == AV_PIX_FMT_RGBA ||
                 src_fmt == AV_PIX_FMT_ABGR || src_fmt == AV_PIX_FMT_BGRA))
            {
                flags = SWS_POINT;
            }

            if (!eightBit && channels_ != 1)
                flags = avoidTwoTapChroma(flags, src_fmt, height, dst_w, dst_h);
            // The unscaled converter from 8-bit YUV works in pixel pairs and leaves
            // an odd last column unwritten; this flag keeps swscale off it.
            if (!eightBit && dst_w % 2 && src_.desc->comp[0].depth == 8)
                flags |= SWS_ACCURATE_RND;

            // Gray output takes the same matrix on both sides: a YUV source then
            // keeps its own luma, where two tables would make swscale go through
            // RGB and weigh it again. An RGB source gets BT.601 weights.
            const int* srcCoeffs = swsSourceMatrix(
                src_fmt, src_colorspace, channels_ == 1 ? AVCOL_SPC_BT470BG : AVCOL_SPC_BT709);
            const int* dstCoeffs =
                channels_ == 1 ? srcCoeffs : sws_getCoefficients(AVCOL_SPC_BT709);
            rebuildContext(sws_ctx, width, height, src_fmt, dst_w, dst_h, dst_fmt, flags, srcCoeffs,
                           src_color_range == AVCOL_RANGE_JPEG, dstCoeffs, 1);

            last_src_fmt = src_fmt;
            last_dst_fmt = dst_fmt;
            last_src_colorspace = src_colorspace;
            last_src_color_range = src_color_range;
            last_width = width;
            last_height = height;
            last_out_width = dst_w;
            last_out_height = dst_h;
            last_resize_flags_ = resize_flags_;
        }

        // 4) Do the conversion
        const uint8_t* srcData[4] = {av_frame->data[0], av_frame->data[1],
                                     av_frame->data[2], av_frame->data[3]};
        const int srcLineSize[4] = {av_frame->linesize[0], av_frame->linesize[1],
                                    av_frame->linesize[2], av_frame->linesize[3]};

        const int result = swsScaleIntoRows(
            sws_ctx, srcData, srcLineSize, src_fmt, height, dst_fmt, static_cast<uint8_t*>(buffer),
            dst_w, channels * elem_size, dst_h, !resize_active);
        if (result != dst_h)
            throw std::runtime_error("sws_scale failed or incomplete");
    }

    SwsContext* sws_ctx;
    // Separate cached context for the 10-bit two-step (YUV10 -> RGB48LE).
    // Kept apart from sws_ctx so 8-bit and 10-bit files do not thrash one
    // cache entry (dst differs: RGB24 vs RGB48LE).
    SwsContext* rgb10_ctx = nullptr;
    AVPixelFormat rgb10_src_fmt = AV_PIX_FMT_NONE;
    AVColorSpace rgb10_src_cs = AVCOL_SPC_UNSPECIFIED;
    AVColorRange rgb10_src_range = AVCOL_RANGE_UNSPECIFIED;
    int rgb10_w = 0, rgb10_h = 0;
    AVPixelFormat last_src_fmt;
    AVPixelFormat last_dst_fmt;
    AVColorSpace last_src_colorspace;
    AVColorRange last_src_color_range;
    int last_width, last_height;
    int last_out_width, last_out_height;
    bool force_8bit;
    int out_width, out_height;
    // Output size and depth pinned by setFixedOutput().
    bool fixed_output_ = false;
    bool fixed_eight_bit_ = true;
    AVColorRange gray_range_ = AVCOL_RANGE_UNSPECIFIED;
    SourceFormat src_;
    // writeGray's row, 8 or 16 bits per sample.
    std::vector<uint16_t> gray_row_;
    // convertYCgCo's planar 4:4:4 step.
    SwsContext* ycgco_ctx = nullptr;
    AVPixelFormat ycgco_src_fmt = AV_PIX_FMT_NONE;
    AVPixelFormat ycgco_planar = AV_PIX_FMT_NONE;
    bool ycgco_range = false;
    int ycgco_w = 0, ycgco_h = 0, ycgco_out_w = 0, ycgco_out_h = 0, ycgco_flags = 0;
    std::vector<uint8_t> ycgco_planes_;
    std::vector<uint16_t> premultiplied_;
    // 1 = gray, 3 = RGB (default), 4 = RGBA.
    int channels_ = 3;
    // libswscale scaling kernel used when a resize is active. Default matches
    // the historical hardcoded behavior. Part of the sws cache key
    // (last_resize_flags_), so changing it rebuilds the context.
    int resize_flags_ = SWS_BILINEAR;
    int last_resize_flags_ = SWS_BILINEAR;
};

} // namespace cpu
} // namespace conversion
} // namespace nelux
