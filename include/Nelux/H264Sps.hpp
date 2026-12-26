#pragma once
#ifndef H264_SPS_HPP
#define H264_SPS_HPP

#include <algorithm>
#include <cstdint>
#include <vector>

extern "C"
{
#include <libavcodec/avcodec.h>
}

namespace nelux
{

// The fields of an H.264 sequence parameter set that codecpar does not give:
// libavcodec reports monochrome as yuv420p, and a container's colour tags hide
// whether the bitstream has its own.
struct H264Sps
{
    int chromaFormat = 1; // chroma_format_idc, 0 is monochrome
    bool hasRange = false;
    AVColorRange range = AVCOL_RANGE_UNSPECIFIED;
    bool hasMatrix = false;
    AVColorPrimaries primaries = AVCOL_PRI_UNSPECIFIED;
    AVColorSpace matrix = AVCOL_SPC_UNSPECIFIED;
};

// `nal` is the NAL unit from its header byte on; what follows it does no harm.
inline H264Sps parseH264Sps(const uint8_t* nal, int size)
{
    std::vector<uint8_t> data; // without the emulation prevention bytes
    data.reserve(size);
    for (int i = 0; i < size; ++i)
        if (i < 2 || nal[i] != 3 || nal[i - 1] != 0 || nal[i - 2] != 0)
            data.push_back(nal[i]);

    const int end = static_cast<int>(data.size()) * 8;
    int at = 4 * 8; // behind the header, the profile, the constraint flags and the level
    // Ones past the end, so that a cut-off set ends every loop.
    const auto bit = [&] {
        const int value = at < end ? data[at / 8] >> (7 - at % 8) & 1 : 1;
        ++at;
        return value;
    };
    const auto bits = [&](int count) {
        int value = 0;
        while (count-- > 0)
            value = value << 1 | bit();
        return value;
    };
    const auto ue = [&] {
        int zeros = 0;
        while (zeros < 30 && !bit())
            ++zeros;
        return (1 << zeros) - 1 + bits(zeros);
    };
    const auto se = [&] {
        const int code = ue();
        return code & 1 ? (code + 1) / 2 : -(code / 2);
    };

    H264Sps sps;
    if (size < 5)
        return sps;
    ue(); // seq_parameter_set_id
    switch (nal[1])
    {
    case 100: case 110: case 122: case 244: case 44: case 83: case 86:
    case 118: case 128: case 134: case 135: case 138: case 139:
        sps.chromaFormat = ue();
        if (sps.chromaFormat == 3)
            bit(); // separate_colour_plane_flag
        ue();      // bit depths
        ue();
        bit(); // qpprime_y_zero_transform_bypass_flag
        if (bit())
            for (int list = 0; list < (sps.chromaFormat == 3 ? 12 : 8); ++list)
            {
                if (!bit())
                    continue;
                for (int i = 0, last = 8, next = 8; i < (list < 6 ? 16 : 64) && next; ++i)
                {
                    next = (last + se()) & 255;
                    last = next;
                }
            }
        break;
    default: // the other profiles are 4:2:0 and have none of these
        break;
    }
    ue(); // log2_max_frame_num_minus4
    const int orderType = ue();
    if (orderType == 0)
        ue();
    else if (orderType == 1)
    {
        bit();
        se();
        se();
        for (int left = std::min(ue(), 255); left > 0; --left)
            se();
    }
    ue(); // max_num_ref_frames
    bit();
    ue(); // width and height
    ue();
    if (!bit()) // frame_mbs_only_flag
        bit();
    bit(); // direct_8x8_inference_flag
    if (bit())
        for (int side = 0; side < 4; ++side)
            ue(); // cropping
    if (!bit())   // vui_parameters_present_flag
        return sps;
    if (bit() && bits(8) == 255) // aspect ratio, 255 is Extended_SAR
    {
        bits(16);
        bits(16);
    }
    if (bit()) // overscan
        bit();
    if (!bit()) // video_signal_type_present_flag
        return sps;
    bits(3); // video_format
    const bool full = bit();
    const bool described = bit();
    const int primaries = described ? bits(8) : 0;
    const int matrix = described ? (bits(8), bits(8)) : 0; // behind the transfer
    if (at > end)
        return sps;
    sps.hasRange = true;
    sps.range = full ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
    sps.hasMatrix = described;
    if (described)
    {
        sps.primaries = static_cast<AVColorPrimaries>(primaries);
        sps.matrix = static_cast<AVColorSpace>(matrix);
    }
    return sps;
}

// The sequence parameter sets in the extradata, avcC or Annex B.
inline std::vector<H264Sps> h264ParameterSets(const AVCodecParameters* par)
{
    // Far more and longer than any stream has, so that damaged extradata full of
    // start codes costs no time.
    constexpr size_t kMaxSets = 32;
    constexpr int kMaxLength = 4096;
    std::vector<H264Sps> sets;
    const uint8_t* data = par->extradata;
    const int size = par->extradata_size;
    if (par->codec_id != AV_CODEC_ID_H264 || !data || size < 8)
        return sets;
    if (data[0] == 1) // avcC: a count, then sets behind 16-bit lengths
    {
        int at = 6;
        for (int left = data[5] & 0x1f; left > 0 && at + 2 <= size; --left)
        {
            const int length = std::min(data[at] << 8 | data[at + 1], size - at - 2);
            sets.push_back(parseH264Sps(data + at + 2, std::min(length, kMaxLength)));
            at += 2 + length;
        }
        return sets;
    }
    for (int i = 0; i + 4 < size && sets.size() < kMaxSets; ++i)
        if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 && (data[i + 3] & 0x1f) == 7)
            sets.push_back(parseH264Sps(data + i + 3, std::min(size - i - 3, kMaxLength)));
    return sets;
}

// Is this H.264 stream monochrome (4:0:0)? NVDEC cannot decode it and returns a
// flat grey picture or an error. A stream without parameter sets in the
// extradata counts as 4:2:0.
inline bool isMonochromeH264(const AVCodecParameters* par)
{
    const std::vector<H264Sps> sets = h264ParameterSets(par);
    return std::any_of(sets.begin(), sets.end(),
                       [](const H264Sps& sps) { return sps.chromaFormat == 0; });
}

} // namespace nelux

#endif // H264_SPS_HPP
