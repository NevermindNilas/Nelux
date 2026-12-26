// VideoEncoder(filters=...): an `ffmpeg -vf` graph between the encoder's own
// RGB conversion and the codec. This file builds and checks the graph; the
// VideoEncoder drives it on its submit thread.
#include "python/EncoderFilters.hpp"

#include <cstring>
#include <stdexcept>

extern "C"
{
#include <libavutil/mem.h>
#include <libavutil/pixdesc.h>
}

namespace nelux
{
namespace
{

bool endsWith(const std::string& s, const char* suffix)
{
    const std::string tail = suffix;
    return s.size() >= tail.size() &&
           s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

// A YUV format whose matrix and range libavfilter negotiates per link. For
// the others it fixes them itself (RGB is "gbr", gray is full range), and a
// format filter naming anything else there would leave no common choice.
bool negotiatesColor(AVPixelFormat fmt)
{
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(fmt);
    return d && d->nb_components >= 3 &&
           !(d->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_XYZ |
                         AV_PIX_FMT_FLAG_FLOAT | AV_PIX_FMT_FLAG_HWACCEL));
}

bool isRgb(AVPixelFormat fmt)
{
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(fmt);
    return d && (d->flags & AV_PIX_FMT_FLAG_RGB);
}

struct InOutList
{
    AVFilterInOut* head = nullptr;
    ~InOutList() { avfilter_inout_free(&head); }
    int count() const
    {
        int n = 0;
        for (const AVFilterInOut* p = head; p; p = p->next)
            ++n;
        return n;
    }
};

std::string quoted(const std::string& filters)
{
    return "filters '" + filters + "'";
}

// Names an unknown filter and refuses a hardware one before anything is
// created, with the filter named: libavfilter's own "Filter not found" does
// not say which.
void checkFilterNames(AVFilterGraph* graph, const std::string& filters)
{
    AVFilterGraphSegment* seg = nullptr;
    int ret = avfilter_graph_segment_parse(graph, filters.c_str(), 0, &seg);
    if (ret < 0)
        throw std::invalid_argument(quoted(filters) + " is not a filter graph: " +
                                    errorToString(ret));
    std::string problem;
    for (size_t c = 0; c < seg->nb_chains && problem.empty(); ++c)
    {
        const AVFilterChain* chain = seg->chains[c];
        for (size_t i = 0; i < chain->nb_filters && problem.empty(); ++i)
        {
            const char* name = chain->filters[i]->filter_name;
            if (!name)
                continue;
            const AVFilter* f = avfilter_get_by_name(name);
            if (!f)
                problem = std::string("no filter named '") + name +
                          "' in this FFmpeg build (nelux.get_available_filters() lists "
                          "the ones a filters string can use)";
            else if (filterIsHardware(f))
                problem = std::string("'") + name +
                          "' is a hardware filter; filters run on CPU frames, between "
                          "the RGB conversion and the encoder (an NVENC encoder uploads "
                          "the filtered frame itself)";
        }
    }
    avfilter_graph_segment_free(&seg);
    if (!problem.empty())
        throw std::invalid_argument(quoted(filters) + ": " + problem);
}

} // namespace

bool filterIsHardware(const AVFilter* f)
{
    if (f->flags & AVFILTER_FLAG_HWDEVICE)
        return true;
    const std::string name = f->name;
    for (const char* suffix : {"_cuda", "_vaapi", "_qsv", "_vulkan", "_opencl", "_npp"})
        if (endsWith(name, suffix))
            return true;
    return false;
}

// swscale fills the neutral chroma of a gray picture without the shift of
// the formats that keep their bits at the top (p010, p012, yuv444p10msb):
// green blacks and pink whites at full range. The same layout with the bits
// at the bottom converts right, and from it to the shifted one is exact.
// AV_PIX_FMT_NONE for a format that is not such a one.
static AVPixelFormat unshiftedTwin(AVPixelFormat fmt)
{
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(fmt);
    if (!negotiatesColor(fmt) || !d->comp[0].shift || (d->flags & AV_PIX_FMT_FLAG_BE))
        return AV_PIX_FMT_NONE;
    const AVPixFmtDescriptor* t = nullptr;
    while ((t = av_pix_fmt_desc_next(t)))
    {
        const AVPixelFormat id = av_pix_fmt_desc_get_id(t);
        if (negotiatesColor(id) && t->nb_components == d->nb_components &&
            t->comp[0].depth == d->comp[0].depth && !t->comp[0].shift &&
            t->log2_chroma_w == d->log2_chroma_w && t->log2_chroma_h == d->log2_chroma_h &&
            !(t->flags & AV_PIX_FMT_FLAG_BE) && av_pix_fmt_count_planes(id) == 3)
            return id;
    }
    return AV_PIX_FMT_NONE;
}

// Does the scaler libavfilter put in front of `format` read gray?
static bool convertsFromGray(const AVFilterContext* format)
{
    const AVFilterContext* scale = format->nb_inputs ? format->inputs[0]->src : nullptr;
    if (!scale || std::strcmp(scale->filter->name, "scale") || !scale->nb_inputs)
        return false;
    const AVPixFmtDescriptor* d =
        av_pix_fmt_desc_get(static_cast<AVPixelFormat>(scale->inputs[0]->format));
    return d && d->nb_components < 3 && !(d->flags & AV_PIX_FMT_FLAG_PAL);
}

static bool isFloatGray(int fmt)
{
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(fmt));
    return d && d->nb_components < 3 && (d->flags & AV_PIX_FMT_FLAG_FLOAT);
}

// Does a filter turn float gray into another format, or another into it?
static bool convertsFloatGray(const AVFilterGraph* graph)
{
    for (unsigned i = 0; i < graph->nb_filters; ++i)
    {
        const AVFilterContext* f = graph->filters[i];
        if (f->nb_inputs && f->nb_outputs &&
            isFloatGray(f->inputs[0]->format) != isFloatGray(f->outputs[0]->format))
            return true;
    }
    return false;
}

// `via`, unless NONE, is a format the output passes through before outFormat.
static EncoderFilterGraph buildGraph(const std::string& filters,
                                     const EncoderFilterSource& source, AVPixelFormat outFormat,
                                     AVPixelFormat via)
{
    EncoderFilterGraph g;
    g.graph.reset(avfilter_graph_alloc());
    if (!g.graph)
        throw std::bad_alloc();
    AVFilterGraph* graph = g.graph.get();
    // What the ffmpeg CLI gives the scalers libavfilter inserts for a format
    // change (its -sws_flags default), so `-vf` and filters= convert alike.
    graph->scale_sws_opts = av_strdup("flags=bicubic");

    checkFilterNames(graph, filters);

    InOutList inputs, outputs;
    int ret = avfilter_graph_parse2(graph, filters.c_str(), &inputs.head, &outputs.head);
    if (ret < 0)
        throw std::invalid_argument(quoted(filters) + " could not be parsed: " +
                                    errorToString(ret) +
                                    " (a filter's name, an option or its value is wrong)");
    const int nIn = inputs.count();
    const int nOut = outputs.count();
    const bool videoIn =
        nIn == 1 && avfilter_pad_get_type(inputs.head->filter_ctx->input_pads,
                                          inputs.head->pad_idx) == AVMEDIA_TYPE_VIDEO;
    const bool videoOut =
        nOut == 1 && avfilter_pad_get_type(outputs.head->filter_ctx->output_pads,
                                           outputs.head->pad_idx) == AVMEDIA_TYPE_VIDEO;
    if (!videoIn || !videoOut)
        throw std::invalid_argument(
            quoted(filters) + " must be a simple filter graph, one video input and one "
            "video output (as ffmpeg -vf takes): it leaves " + std::to_string(nIn) +
            " input(s) and " + std::to_string(nOut) + " output(s) open");
    // The names were checked above; this also covers a filter a graph-level
    // option brought in.
    for (unsigned i = 0; i < graph->nb_filters; ++i)
        if (filterIsHardware(graph->filters[i]->filter))
            throw std::invalid_argument(quoted(filters) + ": '" +
                                        graph->filters[i]->filter->name +
                                        "' is a hardware filter; filters run on CPU frames");

    const bool yuv = negotiatesColor(source.format);
    g.srcColorspace = yuv ? source.colorspace
                          : isRgb(source.format) ? AVCOL_SPC_RGB : AVCOL_SPC_UNSPECIFIED;
    g.srcRange = yuv ? source.range : AVCOL_RANGE_JPEG;

    g.src = avfilter_graph_alloc_filter(graph, avfilter_get_by_name("buffer"), "nelux_in");
    g.sink = avfilter_graph_alloc_filter(graph, avfilter_get_by_name("buffersink"), "nelux_out");
    AVBufferSrcParameters* par = av_buffersrc_parameters_alloc();
    if (!g.src || !g.sink || !par)
    {
        av_free(par);
        throw std::bad_alloc();
    }
    par->format = source.format;
    par->width = source.width;
    par->height = source.height;
    // Unknown, as the frames themselves say and as the CLI has it for
    // images and raw video: a scale then tags no pixel aspect, and setsar or
    // setdar in the graph is how the caller names one.
    par->sample_aspect_ratio = AVRational{0, 1};
    par->time_base = av_inv_q(source.frameRate);
    par->frame_rate = source.frameRate;
    par->color_space = g.srcColorspace;
    par->color_range = g.srcRange;
    ret = av_buffersrc_parameters_set(g.src, par);
    av_free(par);
    if (ret < 0 || (ret = avfilter_init_str(g.src, nullptr)) < 0 ||
        (ret = avfilter_init_str(g.sink, nullptr)) < 0)
        throw std::runtime_error(quoted(filters) + ": could not set up the graph's source for " +
                                 std::to_string(source.width) + "x" +
                                 std::to_string(source.height) + " " +
                                 (av_get_pix_fmt_name(source.format)
                                      ? av_get_pix_fmt_name(source.format)
                                      : "?") +
                                 " frames: " + errorToString(ret));

    ret = avfilter_link(g.src, 0, inputs.head->filter_ctx, inputs.head->pad_idx);
    AVFilterContext* last = outputs.head->filter_ctx;
    unsigned lastPad = outputs.head->pad_idx;
    AVFilterContext* format = nullptr;
    if (ret >= 0 && via != AV_PIX_FMT_NONE)
    {
        const std::string args = std::string("pix_fmts=") + av_get_pix_fmt_name(via);
        AVFilterContext* between = nullptr;
        ret = avfilter_graph_create_filter(&between, avfilter_get_by_name("format"), "nelux_via",
                                           args.c_str(), nullptr, graph);
        if (ret >= 0)
            ret = avfilter_link(last, lastPad, between, 0);
        last = between;
        lastPad = 0;
    }
    if (ret >= 0 && outFormat != AV_PIX_FMT_NONE)
    {
        std::string args = std::string("pix_fmts=") + av_get_pix_fmt_name(outFormat);
        if (negotiatesColor(outFormat))
        {
            if (source.colorspace != AVCOL_SPC_UNSPECIFIED)
                if (const char* name = av_color_space_name(source.colorspace))
                    args += std::string(":color_spaces=") + name;
            if (source.range != AVCOL_RANGE_UNSPECIFIED)
                if (const char* name = av_color_range_name(source.range))
                    args += std::string(":color_ranges=") + name;
        }
        ret = avfilter_graph_create_filter(&format, avfilter_get_by_name("format"),
                                           "nelux_format", args.c_str(), nullptr, graph);
        if (ret >= 0)
            ret = avfilter_link(last, lastPad, format, 0);
        last = format;
        lastPad = 0;
    }
    if (ret >= 0)
        ret = avfilter_link(last, lastPad, g.sink, 0);
    if (ret < 0)
        throw std::runtime_error(quoted(filters) + ": could not connect the graph: " +
                                 errorToString(ret));

    if ((ret = avfilter_graph_config(graph, nullptr)) < 0)
        throw std::runtime_error(
            quoted(filters) + " could not be configured for " + std::to_string(source.width) +
            "x" + std::to_string(source.height) + " " + av_get_pix_fmt_name(source.format) +
            " frames: " + errorToString(ret) +
            " (libavfilter's own message is on stderr unless FFmpeg logging is off)");

    if (via == AV_PIX_FMT_NONE && source.range == AVCOL_RANGE_JPEG)
        if (const AVPixelFormat twin = unshiftedTwin(outFormat);
            twin != AV_PIX_FMT_NONE && convertsFromGray(format))
            return buildGraph(filters, source, outFormat, twin);
    // libswscale takes float gray as 16..235, and would stretch or squeeze
    // the 0..1 it holds here.
    if (isFloatGray(source.format) && convertsFloatGray(graph))
    {
        EncoderFilterSource gray16 = source;
        gray16.format = AV_PIX_FMT_GRAY16LE;
        return buildGraph(filters, gray16, AV_PIX_FMT_GRAY16LE, AV_PIX_FMT_NONE);
    }

    g.srcFormat = source.format;
    g.width = av_buffersink_get_w(g.sink);
    g.height = av_buffersink_get_h(g.sink);
    g.format = static_cast<AVPixelFormat>(av_buffersink_get_format(g.sink));
    g.timeBase = av_buffersink_get_time_base(g.sink);
    g.frameRate = av_buffersink_get_frame_rate(g.sink);
    g.sampleAspectRatio = av_buffersink_get_sample_aspect_ratio(g.sink);
    return g;
}

EncoderFilterGraph buildEncoderFilterGraph(const std::string& filters,
                                           const EncoderFilterSource& source,
                                           AVPixelFormat outFormat)
{
    return buildGraph(filters, source, outFormat, AV_PIX_FMT_NONE);
}

} // namespace nelux
