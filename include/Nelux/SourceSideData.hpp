#pragma once
#ifndef SOURCE_SIDE_DATA_HPP
#define SOURCE_SIDE_DATA_HPP

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <string>

extern "C"
{
#include <libavcodec/avcodec.h>
#include <libavutil/ambient_viewing_environment.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/opt.h>
}

namespace nelux
{

// The metadata an encoder writes once per stream (HDR10's mastering display
// and content light level, the ambient viewing environment) has to be in the
// codec context before it opens. nelux.transcode, which learns it from the
// source, passes it to the Encoder as text (EncodingProperties::sourceSideData).
struct SourceSideDataKind
{
    AVFrameSideDataType type;
    size_t size;
};
inline constexpr SourceSideDataKind kSourceSideData[] = {
    {AV_FRAME_DATA_MASTERING_DISPLAY_METADATA, sizeof(AVMasteringDisplayMetadata)},
    {AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, sizeof(AVContentLightMetadata)},
    {AV_FRAME_DATA_AMBIENT_VIEWING_ENVIRONMENT, sizeof(AVAmbientViewingEnvironment)}};

// "primaries,transfer" and ";type=hex" for each entry the frame has; empty
// when it has none. FFmpeg's structs byte for byte: the text never leaves the
// process.
inline std::string packSourceSideData(const AVFrame* frame)
{
    std::string packed;
    for (const SourceSideDataKind& kind : kSourceSideData)
    {
        const AVFrameSideData* sd = av_frame_get_side_data(frame, kind.type);
        if (!sd)
            continue;
        packed += ";" + std::to_string(kind.type) + "=";
        char hex[3];
        for (size_t i = 0; i < sd->size; ++i)
        {
            std::snprintf(hex, sizeof(hex), "%02x", sd->data[i]);
            packed += hex;
        }
    }
    if (!packed.empty())
        packed = std::to_string(frame->color_primaries) + "," + std::to_string(frame->color_trc) +
                 packed;
    return packed;
}

// Gives `ctx` (not open yet) what packSourceSideData packed, unless `opts`,
// the options it opens with, name other primaries or another transfer than
// the source's: the metadata describes those. AVERROR(EINVAL) for anything
// packSourceSideData does not write.
inline int applySourceSideData(const std::string& packed, AVCodecContext* ctx,
                               const AVDictionary* opts)
{
    int primaries = 0, transfer = 0, at = 0;
    if (std::sscanf(packed.c_str(), "%d,%d%n", &primaries, &transfer, &at) != 2)
        return AVERROR(EINVAL);
    const auto opensWith = [&](const char* key, int unset)
    {
        const AVDictionaryEntry* e = av_dict_get(opts, key, nullptr, 0);
        const AVOption* option = e ? av_opt_find(ctx, key, nullptr, 0, 0) : nullptr;
        int value = unset;
        if (option)
            av_opt_eval_int(ctx, option, e->value, &value);
        return value;
    };
    if (opensWith("color_primaries", ctx->color_primaries) != primaries ||
        opensWith("color_trc", ctx->color_trc) != transfer)
        return 0;
    while (static_cast<size_t>(at) < packed.size())
    {
        int type = 0, read = 0;
        if (std::sscanf(packed.c_str() + at, ";%d=%n", &type, &read) != 1 || read == 0)
            return AVERROR(EINVAL);
        const size_t begin = at + read;
        const size_t end = std::min(packed.find(';', begin), packed.size());
        const size_t size = (end - begin) / 2;
        // The encoders read whole structs.
        if (std::none_of(std::begin(kSourceSideData), std::end(kSourceSideData),
                         [&](const SourceSideDataKind& kind)
                         { return kind.type == type && kind.size <= size; }))
            return AVERROR(EINVAL);
        AVFrameSideData* sd = av_frame_side_data_new(
            &ctx->decoded_side_data, &ctx->nb_decoded_side_data,
            static_cast<AVFrameSideDataType>(type), size, AV_FRAME_SIDE_DATA_FLAG_UNIQUE);
        if (!sd)
            return AVERROR(ENOMEM);
        for (size_t i = 0; i < size; ++i)
        {
            const char* digits = packed.data() + begin + 2 * i;
            if (std::from_chars(digits, digits + 2, sd->data[i], 16).ptr != digits + 2)
                return AVERROR(EINVAL);
        }
        at = static_cast<int>(end);
    }
    return 0;
}

// av_opt_copy leaves it behind: another context for the same stream.
inline int copySourceSideData(AVCodecContext* to, const AVCodecContext* from)
{
    for (int i = 0; i < from->nb_decoded_side_data; ++i)
    {
        const int ret = av_frame_side_data_clone(&to->decoded_side_data,
                                                 &to->nb_decoded_side_data,
                                                 from->decoded_side_data[i],
                                                 AV_FRAME_SIDE_DATA_FLAG_UNIQUE);
        if (ret < 0)
            return ret;
    }
    return 0;
}

} // namespace nelux

#endif // SOURCE_SIDE_DATA_HPP
