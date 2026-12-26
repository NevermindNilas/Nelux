#include "RgbToRgbAvx2.hpp"
#include "RgbToYuvAvx2.hpp" // cpuHasAvx2

extern "C"
{
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <cstring>

// x86-64 only, like RgbToYuvAvx2.cpp: elsewhere swscale runs other code with
// other rounding, so no plan is made and every conversion stays on swscale.
#if defined(__x86_64__) || defined(_M_X64)
#define NELUX_RGB2RGB_X86 1
#include <immintrin.h>
#else
#define NELUX_RGB2RGB_X86 0
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define NELUX_AVX2
#else
#define NELUX_AVX2 __attribute__((target("avx2")))
#endif

namespace nelux
{
namespace conversion
{
namespace cpu
{
namespace simd
{

namespace
{

#if NELUX_RGB2RGB_X86

// Destination byte order of the 8-bit packed layouts, as channel indices
// (0 R, 1 G, 2 B, -1 filler).
bool packedOrder(AVPixelFormat f, RgbToRgbPlan& p)
{
    struct Entry
    {
        AVPixelFormat fmt;
        int bytes;
        int8_t o[4];
    };
    static const Entry kTable[] = {
        {AV_PIX_FMT_BGR24, 3, {2, 1, 0, -1}}, {AV_PIX_FMT_RGBA, 4, {0, 1, 2, -1}},
        {AV_PIX_FMT_BGRA, 4, {2, 1, 0, -1}},  {AV_PIX_FMT_ARGB, 4, {-1, 0, 1, 2}},
        {AV_PIX_FMT_ABGR, 4, {-1, 2, 1, 0}},  {AV_PIX_FMT_RGB0, 4, {0, 1, 2, -1}},
        {AV_PIX_FMT_BGR0, 4, {2, 1, 0, -1}},  {AV_PIX_FMT_0RGB, 4, {-1, 0, 1, 2}},
        {AV_PIX_FMT_0BGR, 4, {-1, 2, 1, 0}},
    };
    for (const Entry& e : kTable)
        if (e.fmt == f)
        {
            p.dstBytes = e.bytes;
            std::memcpy(p.order, e.o, 4);
            return true;
        }
    return false;
}

// ---------------------------------------------------------------------------
// Scalar model.
// ---------------------------------------------------------------------------

// The channel of rgb24 each plane of gbrp takes.
constexpr int kPlaneChannel[3] = {1, 2, 0};

void rowScalar(const RgbToRgbPlan& p, const uint8_t* s, uint8_t* const d[4], int x0, int x1)
{
    switch (p.kind)
    {
    case RgbKind::Copy:
        std::memcpy(d[0] + 3 * x0, s + 3 * x0, size_t(x1 - x0) * 3);
        break;
    case RgbKind::Packed:
        for (int x = x0; x < x1; x++)
            for (int k = 0; k < p.dstBytes; k++)
                d[0][x * p.dstBytes + k] = p.order[k] < 0 ? 255 : s[3 * x + p.order[k]];
        break;
    case RgbKind::Planar8:
        for (int x = x0; x < x1; x++)
        {
            d[0][x] = s[3 * x + 1];
            d[1][x] = s[3 * x + 2];
            d[2][x] = s[3 * x];
            if (p.alphaPlane)
                d[3][x] = 255;
        }
        break;
    case RgbKind::PlanarDeep:
        for (int x = x0; x < x1; x++)
            for (int k = 0; k < 3; k++)
                reinterpret_cast<uint16_t*>(d[k])[x] =
                    uint16_t((s[3 * x + kPlaneChannel[k]] * 257) >> (16 - p.depth));
        break;
    case RgbKind::PlanarFloat:
        for (int x = x0; x < x1; x++)
            for (int k = 0; k < 3; k++)
                reinterpret_cast<float*>(d[k])[x] = float(s[3 * x + kPlaneChannel[k]]) / 255.0f;
        break;
    case RgbKind::Wide:
        for (int i = 3 * x0; i < 3 * x1; i++)
            reinterpret_cast<uint16_t*>(d[0])[i] = uint16_t(s[i] * 257);
        break;
    }
}

inline void rowPointers(const RgbToRgbPlan& p, uint8_t* const dst[4], const int dstStride[4],
                        int y, uint8_t* d[4])
{
    const bool packed = p.kind == RgbKind::Copy || p.kind == RgbKind::Packed ||
                        p.kind == RgbKind::Wide;
    const int planes = packed ? 1 : p.alphaPlane ? 4 : 3;
    for (int i = 0; i < 4; i++)
        d[i] = i < planes ? dst[i] + ptrdiff_t(dstStride[i]) * y : nullptr;
}

// ---------------------------------------------------------------------------
// AVX2 kernels. Every vector loop stops where its widest load or store would
// pass the row's last pixel; the scalar model finishes the row.
// ---------------------------------------------------------------------------

NELUX_AVX2 inline __m256i loadPair(const uint8_t* lo, const uint8_t* hi)
{
    return _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lo))),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi)), 1);
}

NELUX_AVX2 inline __m256i laneMask(const int8_t m[16])
{
    return _mm256_setr_epi8(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10],
                            m[11], m[12], m[13], m[14], m[15], m[0], m[1], m[2], m[3], m[4],
                            m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14],
                            m[15]);
}

// 3 -> 3 bytes: five pixels per lane (15 of 16 bytes), so 10 pixels a step;
// the 16th byte of each store is overwritten by the next one, or (last
// step) lies inside the row because the loop keeps one pixel of margin.
NELUX_AVX2 int packed3Avx2(const RgbToRgbPlan& p, const uint8_t* s, uint8_t* d, int w)
{
    int8_t m[16];
    for (int i = 0; i < 5; i++)
        for (int k = 0; k < 3; k++)
            m[3 * i + k] = int8_t(3 * i + p.order[k]);
    m[15] = 15;
    const __m256i mask = laneMask(m);
    int x = 0;
    for (; x + 11 <= w; x += 10)
    {
        const __m256i v = _mm256_shuffle_epi8(loadPair(s + 3 * x, s + 3 * x + 15), mask);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 3 * x), _mm256_castsi256_si128(v));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 3 * x + 15), _mm256_extracti128_si256(v, 1));
    }
    return x;
}

// 3 -> 4 bytes: four pixels per lane, eight a step (32 bytes out).
NELUX_AVX2 int packed4Avx2(const RgbToRgbPlan& p, const uint8_t* s, uint8_t* d, int w)
{
    int8_t m[16], f[16];
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++)
        {
            m[4 * i + k] = p.order[k] < 0 ? int8_t(-1) : int8_t(3 * i + p.order[k]);
            f[4 * i + k] = p.order[k] < 0 ? int8_t(-1) : 0;
        }
    const __m256i mask = laneMask(m);
    const __m256i fill = laneMask(f);
    int x = 0;
    // Each lane reads 16 bytes for 12 used: keep 2 pixels of margin.
    for (; x + 10 <= w; x += 8)
    {
        const __m256i v = _mm256_shuffle_epi8(loadPair(s + 3 * x, s + 3 * x + 12), mask);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 4 * x), _mm256_or_si256(v, fill));
    }
    return x;
}

// The shuffles planes16 needs, made once per row.
struct PlaneMasks
{
    __m256i gb0, gb1, r0, r1;
};

NELUX_AVX2 inline PlaneMasks planeMasks()
{
    // First read (bytes 0-15): G of pixels 0-4 into bytes 0-4, B into 8-12;
    // R of pixels 0-5 into 0-5 of the second mask.
    static const int8_t gb0[16] = {1, 4, 7, 10, 13, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1};
    static const int8_t gb1[16] = {-1, -1, -1, -1, -1, 8, 11, 14, -1, -1, -1, -1, -1, 9, 12, 15};
    static const int8_t r0[16] = {0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    static const int8_t r1[16] = {-1, -1, -1, -1, -1, -1, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1};
    return {laneMask(gb0), laneMask(gb1), laneMask(r0), laneMask(r1)};
}

// 16 pixels of rgb24 as their G, B and R samples, from two 16-byte reads per
// lane (q and q + 8 for pixels 0-7, q + 24 and q + 32 for 8-15). The last one
// ends at byte 48: 16 pixels.
NELUX_AVX2 inline void planes16(const PlaneMasks& m, const uint8_t* q, __m128i out[3])
{
    const __m256i a = loadPair(q, q + 24);
    const __m256i b = loadPair(q + 8, q + 32);
    // gb: per lane G0-7 in bytes 0-7, B0-7 in 8-15; r: R0-7 in 0-7.
    const __m256i gb = _mm256_or_si256(_mm256_shuffle_epi8(a, m.gb0), _mm256_shuffle_epi8(b, m.gb1));
    const __m256i r = _mm256_or_si256(_mm256_shuffle_epi8(a, m.r0), _mm256_shuffle_epi8(b, m.r1));
    // qwords: [G lo, B lo, G hi, B hi] -> [G lo, G hi, B lo, B hi].
    const __m256i gbq = _mm256_permute4x64_epi64(gb, 0xD8);
    out[0] = _mm256_castsi256_si128(gbq);
    out[1] = _mm256_extracti128_si256(gbq, 1);
    out[2] = _mm256_castsi256_si128(_mm256_permute4x64_epi64(r, 0x08));
}

NELUX_AVX2 int planar8Avx2(const RgbToRgbPlan& p, const uint8_t* s, uint8_t* const d[4], int w)
{
    const PlaneMasks m = planeMasks();
    const __m128i alpha = _mm_set1_epi8(-1);
    int x = 0;
    for (; x + 16 <= w; x += 16)
    {
        __m128i planes[3];
        planes16(m, s + 3 * x, planes);
        for (int k = 0; k < 3; k++)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d[k] + x), planes[k]);
        if (p.alphaPlane)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d[3] + x), alpha);
    }
    return x;
}

// rgb24 -> planar 9..16-bit: value * 257 (the byte twice) shifted down.
NELUX_AVX2 int planarDeepAvx2(const RgbToRgbPlan& p, const uint8_t* s, uint8_t* const d[4], int w)
{
    const PlaneMasks m = planeMasks();
    const __m128i shift = _mm_cvtsi32_si128(16 - p.depth);
    int x = 0;
    for (; x + 16 <= w; x += 16)
    {
        __m128i planes[3];
        planes16(m, s + 3 * x, planes);
        for (int k = 0; k < 3; k++)
        {
            const __m256i v = _mm256_cvtepu8_epi16(planes[k]);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(d[k] + 2 * x),
                _mm256_srl_epi16(_mm256_or_si256(v, _mm256_slli_epi16(v, 8)), shift));
        }
    }
    return x;
}

// rgb24 -> planar float: value / 255.
NELUX_AVX2 int planarFloatAvx2(const uint8_t* s, uint8_t* const d[4], int w)
{
    const PlaneMasks m = planeMasks();
    const __m256 max = _mm256_set1_ps(255.0f);
    int x = 0;
    for (; x + 16 <= w; x += 16)
    {
        __m128i planes[3];
        planes16(m, s + 3 * x, planes);
        for (int k = 0; k < 3; k++)
        {
            auto* out = reinterpret_cast<float*>(d[k]) + x;
            const __m256i lo = _mm256_cvtepu8_epi32(planes[k]);
            const __m256i hi = _mm256_cvtepu8_epi32(_mm_srli_si128(planes[k], 8));
            _mm256_storeu_ps(out, _mm256_div_ps(_mm256_cvtepi32_ps(lo), max));
            _mm256_storeu_ps(out + 8, _mm256_div_ps(_mm256_cvtepi32_ps(hi), max));
        }
    }
    return x;
}

// rgb24 -> rgb48le: value * 257, the byte twice.
NELUX_AVX2 int wideAvx2(const uint8_t* s, uint8_t* d, int w)
{
    int x = 0;
    for (; x + 16 <= w; x += 16)
        for (int k = 0; k < 3; k++)
        {
            const __m256i v = _mm256_cvtepu8_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 3 * x + 16 * k)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 6 * x + 32 * k),
                                _mm256_or_si256(v, _mm256_slli_epi16(v, 8)));
        }
    return x;
}

NELUX_AVX2 void convertAvx2(const RgbToRgbPlan& p, const uint8_t* src, ptrdiff_t srcStride,
                            uint8_t* const dst[4], const int dstStride[4], int y0, int y1)
{
    for (int y = y0; y < y1; y++)
    {
        const uint8_t* s = src + srcStride * y;
        uint8_t* d[4];
        rowPointers(p, dst, dstStride, y, d);
        int x = 0;
        switch (p.kind)
        {
        case RgbKind::Copy:
            x = 0; // the scalar model's memcpy is the kernel
            break;
        case RgbKind::Packed:
            x = p.dstBytes == 3 ? packed3Avx2(p, s, d[0], p.width) : packed4Avx2(p, s, d[0], p.width);
            break;
        case RgbKind::Planar8:
            x = planar8Avx2(p, s, d, p.width);
            break;
        case RgbKind::PlanarDeep:
            x = planarDeepAvx2(p, s, d, p.width);
            break;
        case RgbKind::PlanarFloat:
            x = planarFloatAvx2(s, d, p.width);
            break;
        case RgbKind::Wide:
            x = wideAvx2(s, d[0], p.width);
            break;
        }
        rowScalar(p, s, d, x, p.width);
    }
}

void convertScalar(const RgbToRgbPlan& p, const uint8_t* src, ptrdiff_t srcStride,
                   uint8_t* const dst[4], const int dstStride[4], int y0, int y1)
{
    for (int y = y0; y < y1; y++)
    {
        uint8_t* d[4];
        rowPointers(p, dst, dstStride, y, d);
        rowScalar(p, src + srcStride * y, d, 0, p.width);
    }
}

#endif // NELUX_RGB2RGB_X86

} // namespace

std::unique_ptr<RgbToRgbPlan> makeRgbToRgbPlan(AVPixelFormat srcFmt, AVPixelFormat dstFmt,
                                               int width, int height, int swsFlags)
{
#if !NELUX_RGB2RGB_X86
    (void)srcFmt, (void)dstFmt, (void)width, (void)height, (void)swsFlags;
    return nullptr;
#else
    // Unscaled RGB -> RGB never reads the flags' filter; only the plain
    // bilinear context nelux builds is modelled.
    if (srcFmt != AV_PIX_FMT_RGB24 || width <= 0 || height <= 0 || swsFlags != SWS_BILINEAR)
        return nullptr;
    auto p = std::make_unique<RgbToRgbPlan>();
    p->srcFmt = srcFmt;
    p->dstFmt = dstFmt;
    p->width = width;
    p->height = height;
    switch (dstFmt)
    {
    case AV_PIX_FMT_RGB24:
        p->kind = RgbKind::Copy;
        break;
    case AV_PIX_FMT_GBRP:
    case AV_PIX_FMT_GBRAP:
        p->kind = RgbKind::Planar8;
        p->alphaPlane = dstFmt == AV_PIX_FMT_GBRAP;
        break;
    case AV_PIX_FMT_GBRP9LE:
    case AV_PIX_FMT_GBRP10LE:
    case AV_PIX_FMT_GBRP12LE:
    case AV_PIX_FMT_GBRP14LE:
    case AV_PIX_FMT_GBRP16LE:
        p->kind = RgbKind::PlanarDeep;
        p->depth = av_pix_fmt_desc_get(dstFmt)->comp[0].depth;
        break;
    case AV_PIX_FMT_GBRPF32LE:
        p->kind = RgbKind::PlanarFloat;
        break;
    case AV_PIX_FMT_RGB48LE:
        p->kind = RgbKind::Wide;
        break;
    default:
        if (!packedOrder(dstFmt, *p))
            return nullptr;
        p->kind = RgbKind::Packed;
        break;
    }
    p->fn = cpuHasAvx2() ? convertAvx2 : convertScalar;
    return p;
#endif
}

void convertRgbReference(const RgbToRgbPlan& plan, const uint8_t* src, ptrdiff_t srcStride,
                         uint8_t* const dst[4], const int dstStride[4], int y0, int y1)
{
#if NELUX_RGB2RGB_X86
    convertScalar(plan, src, srcStride, dst, dstStride, y0, y1);
#else
    (void)plan, (void)src, (void)srcStride, (void)dst, (void)dstStride, (void)y0, (void)y1;
#endif
}

} // namespace simd
} // namespace cpu
} // namespace conversion
} // namespace nelux
