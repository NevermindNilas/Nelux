#pragma once

extern "C"
{
#include <libavutil/pixfmt.h>
}

#include <cstddef>
#include <cstdint>
#include <memory>

namespace nelux
{
namespace conversion
{
namespace cpu
{
namespace simd
{

/**
 * Byte-exact AVX2 stand-in for the libswscale pass RGBToAutoConverter runs
 * for an RGB DESTINATION at the source size (it sets no colorspace details
 * there): rgb24 into
 *
 *  - another 8-bit RGB layout (rgb24, bgr24, rgba/bgra/argb/abgr, rgb0/bgr0/
 *    0rgb/0bgr, gbrp, gbrap). swscale's unscaled wrappers copy or shuffle
 *    bytes there, so the kernel is a copy or a shuffle; padding and alpha
 *    bytes come out 255 as swscale writes them.
 *  - deeper RGB (gbrp9le .. gbrp16le, gbrpf32le, rgb48le: r210, r10k, avrp,
 *    dpx, dnxhr_444, exr, pfm, ...). Handed rgb24, swscale goes there through
 *    limited-range YUV and loses the full white, so RGBToAutoConverter hands
 *    it the frame widened to rgb48 (value * 257), which it only shifts down.
 *    The kernel does both steps in one; float is value / 255.
 *
 * Mirrors FFmpeg 9.0.2 (libswscale 10.1.102) on x86-64. The exhaustive suite
 * (all 2^24 colours, every geometry class) proves it and has to be re-run
 * whenever tools/ffmpeg.lock moves; RGBToAutoConverter also checks it against
 * sws_scale once per geometry, and tests/test_simd_rgb_to_rgb.py holds it to
 * the converter's sws_scale output.
 */

struct RgbToRgbPlan;

/// Converts rows [y0, y1) of the frame from @p src (rgb24) into @p dst.
/// Strides are in bytes and may be anything; nothing outside [0, width) x
/// [y0, y1) of the destination planes is written.
using RgbToRgbFn = void (*)(const RgbToRgbPlan& plan, const uint8_t* src,
                            ptrdiff_t srcStride, uint8_t* const dst[4],
                            const int dstStride[4], int y0, int y1);

/// The plan for rgb24 -> @p dstFmt at width x height, or nullptr when the
/// conversion must stay on swscale (other source, resize, unsupported
/// destination). On a CPU without AVX2 the plan's kernel is the scalar model.
std::unique_ptr<RgbToRgbPlan> makeRgbToRgbPlan(AVPixelFormat srcFmt, AVPixelFormat dstFmt,
                                               int width, int height, int swsFlags);

/// Scalar model of the same pass (the AVX2 kernel's reference and row tails).
void convertRgbReference(const RgbToRgbPlan& plan, const uint8_t* src, ptrdiff_t srcStride,
                         uint8_t* const dst[4], const int dstStride[4], int y0, int y1);

enum class RgbKind
{
    Copy,        // rgb24 -> rgb24
    Packed,      // rgb24 -> 3/4-byte packed order (filler 255)
    Planar8,     // rgb24 -> gbrp / gbrap
    PlanarDeep,  // rgb24 -> gbrp9..16
    PlanarFloat, // rgb24 -> gbrpf32le
    Wide,        // rgb24 -> rgb48le
};

struct RgbToRgbPlan
{
    AVPixelFormat srcFmt = AV_PIX_FMT_NONE;
    AVPixelFormat dstFmt = AV_PIX_FMT_NONE;
    int width = 0;
    int height = 0;
    RgbKind kind = RgbKind::Copy;

    // Packed: destination bytes per pixel and, per destination byte, the
    // source channel it takes (0 R, 1 G, 2 B) or -1 for a 255 filler.
    int dstBytes = 3;
    int8_t order[4] = {0, 1, 2, -1};
    bool alphaPlane = false;  // gbrap: a fourth plane of 255

    int depth = 8; // PlanarDeep: bits of a sample

    RgbToRgbFn fn = nullptr;
};

} // namespace simd
} // namespace cpu
} // namespace conversion
} // namespace nelux
