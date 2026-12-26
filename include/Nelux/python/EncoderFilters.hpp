#pragma once
#ifndef ENCODER_FILTERS_HPP
#define ENCODER_FILTERS_HPP

#include <CxCore.hpp>
#include <string>

namespace nelux
{

// Does the filter work on hardware surfaces? The flag covers the filters that
// take a device (hwupload, the vulkan and opencl ones); the CUDA, VAAPI, QSV
// and NPP ones carry no flag and are told by name. describe_filter's
// "is_hardware" and VideoEncoder(filters=...) share this test.
bool filterIsHardware(const AVFilter* f);

// The frames VideoEncoder hands its filter graph: what its own RGB conversion
// writes, one per encode_frame, counted in 1/frame rate.
struct EncoderFilterSource
{
    int width = 0;
    int height = 0;
    AVPixelFormat format = AV_PIX_FMT_NONE;
    AVRational frameRate{30, 1};
    AVColorSpace colorspace = AVCOL_SPC_UNSPECIFIED;
    AVColorRange range = AVCOL_RANGE_UNSPECIFIED;
};

// A configured `ffmpeg -vf` graph between a buffer source and a sink, and
// what the sink settled on: the size, rate and time base the encoder opens
// with.
struct EncoderFilterGraph
{
    AVFilterGraphPtr graph;
    AVFilterContext* src = nullptr;
    AVFilterContext* sink = nullptr;
    int width = 0;
    int height = 0;
    AVPixelFormat format = AV_PIX_FMT_NONE;
    AVRational timeBase{0, 1};
    AVRational frameRate{0, 1};
    AVRational sampleAspectRatio{0, 1};
    // The format and colour description the source was built with (see
    // buildEncoderFilterGraph): every frame pushed carries these.
    AVPixelFormat srcFormat = AV_PIX_FMT_NONE;
    AVColorSpace srcColorspace = AVCOL_SPC_UNSPECIFIED;
    AVColorRange srcRange = AVCOL_RANGE_UNSPECIFIED;
};

/**
 * @brief Builds `filters` (an ffmpeg -vf string) for frames of @p source.
 *
 * The graph must be a simple one: exactly one video input and one video
 * output left open, software filters only. Behind its output goes a format
 * filter pinning @p outFormat (and, for a YUV format, the source's matrix and
 * range), so whatever the filters convert to in between, the sink delivers
 * the pixel format the encoder opened with, in the colour description it was
 * tagged with. Auto-inserted scalers use bicubic, as the ffmpeg CLI's do.
 * For float gray, filters that would have libswscale convert it get a graph
 * that takes and gives gray16le instead.
 *
 * Throws std::invalid_argument for a string that is not such a graph (does
 * not parse, names an unknown or a hardware filter, has other than one input
 * and one output) and std::runtime_error when libavfilter cannot configure
 * it, each with the graph and libav's error text.
 */
EncoderFilterGraph buildEncoderFilterGraph(const std::string& filters,
                                           const EncoderFilterSource& source,
                                           AVPixelFormat outFormat);

} // namespace nelux

#endif // ENCODER_FILTERS_HPP
