// What this FFmpeg build offers an encode, read from the libraries' static
// tables: an encoder's pixel formats and AVOptions, a pixel format's layout, a
// filter's pads and options, a muxer's options. A caller that takes encoder
// settings from a person (an "ffmpeg-style" string) checks them against these
// before it opens anything; VideoEncoder(strict=True) is the other half.
#include "python/Introspection.hpp"
#include "python/EncoderFilters.hpp" // filterIsHardware

#include <CxCore.hpp>

#include <climits>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include <pybind11/stl.h>

namespace py = pybind11;

namespace nelux
{
namespace
{

// Same test as get_available_encoders, so the two agree on every codec.
bool encoderIsHardware(const AVCodec* codec)
{
    const std::string name = codec->name;
    return (codec->capabilities & AV_CODEC_CAP_HARDWARE) != 0 ||
           name.find("nvenc") != std::string::npos ||
           name.find("qsv") != std::string::npos || name.find("amf") != std::string::npos;
}

const char* optionTypeName(AVOptionType type)
{
    switch (type)
    {
    case AV_OPT_TYPE_FLAGS:      return "flags";
    case AV_OPT_TYPE_INT:        return "int";
    case AV_OPT_TYPE_INT64:      return "int64";
    case AV_OPT_TYPE_UINT:       return "uint";
    case AV_OPT_TYPE_UINT64:     return "uint64";
    case AV_OPT_TYPE_DOUBLE:     return "double";
    case AV_OPT_TYPE_FLOAT:      return "float";
    case AV_OPT_TYPE_STRING:     return "string";
    case AV_OPT_TYPE_RATIONAL:   return "rational";
    case AV_OPT_TYPE_BINARY:     return "binary";
    case AV_OPT_TYPE_DICT:       return "dict";
    case AV_OPT_TYPE_IMAGE_SIZE: return "image_size";
    case AV_OPT_TYPE_PIXEL_FMT:  return "pixel_fmt";
    case AV_OPT_TYPE_SAMPLE_FMT: return "sample_fmt";
    case AV_OPT_TYPE_VIDEO_RATE: return "video_rate";
    case AV_OPT_TYPE_DURATION:   return "duration";
    case AV_OPT_TYPE_COLOR:      return "color";
    case AV_OPT_TYPE_BOOL:       return "bool";
    case AV_OPT_TYPE_CHLAYOUT:   return "chlayout";
    default:                     return "other"; // arrays, and whatever comes later
    }
}

// The options of one AVClass, as av_opt_next walks them on a class pointer
// standing in for an object (the AV_OPT_SEARCH_FAKE_OBJ convention).
std::vector<const AVOption*> classOptions(const AVClass* cls)
{
    std::vector<const AVOption*> out;
    if (!cls)
        return out;
    for (const AVOption* o = nullptr; (o = av_opt_next(&cls, o));)
        out.push_back(o);
    return out;
}

bool isConst(const AVOption* o) { return o->type == AV_OPT_TYPE_CONST; }

// The default the way `ffmpeg -h encoder=` prints it: a named constant where
// the option's unit has one for the value (preset "p4", not 14), else the
// value. None where the option has no default to speak of.
py::object optionDefault(const AVOption* o, const std::vector<const AVOption*>& table)
{
    auto constantFor = [&](int64_t value) -> const char*
    {
        if (!o->unit)
            return nullptr;
        for (const AVOption* c : table)
            if (isConst(c) && c->unit && std::string(c->unit) == o->unit &&
                c->default_val.i64 == value)
                return c->name;
        return nullptr;
    };
    char buf[64];
    switch (o->type)
    {
    case AV_OPT_TYPE_INT:
    case AV_OPT_TYPE_INT64:
    case AV_OPT_TYPE_UINT:
    case AV_OPT_TYPE_UINT64:
    case AV_OPT_TYPE_DURATION:
        if (const char* name = constantFor(o->default_val.i64))
            return py::str(name);
        return py::str(std::to_string(o->default_val.i64));
    case AV_OPT_TYPE_BOOL:
        if (const char* name = constantFor(o->default_val.i64))
            return py::str(name);
        return py::str(o->default_val.i64 < 0 ? "auto"
                                              : o->default_val.i64 ? "true" : "false");
    case AV_OPT_TYPE_FLAGS:
    {
        std::string joined;
        if (o->unit)
            for (const AVOption* c : table)
                if (isConst(c) && c->unit && std::string(c->unit) == o->unit &&
                    c->default_val.i64 && (o->default_val.i64 & c->default_val.i64) ==
                                              c->default_val.i64)
                    joined += (joined.empty() ? "" : "+") + std::string(c->name);
        return py::str(joined.empty() ? std::to_string(o->default_val.i64) : joined);
    }
    case AV_OPT_TYPE_DOUBLE:
    case AV_OPT_TYPE_FLOAT:
        std::snprintf(buf, sizeof(buf), "%g", o->default_val.dbl);
        return py::str(buf);
    case AV_OPT_TYPE_RATIONAL:
    {
        const AVRational q = av_d2q(o->default_val.dbl, INT_MAX);
        return py::str(std::to_string(q.num) + "/" + std::to_string(q.den));
    }
    case AV_OPT_TYPE_PIXEL_FMT:
    {
        const char* name =
            av_get_pix_fmt_name(static_cast<AVPixelFormat>(o->default_val.i64));
        return py::str(name ? name : "none");
    }
    case AV_OPT_TYPE_STRING:
    case AV_OPT_TYPE_IMAGE_SIZE:
    case AV_OPT_TYPE_VIDEO_RATE:
    case AV_OPT_TYPE_COLOR:
    case AV_OPT_TYPE_DICT:
    case AV_OPT_TYPE_BINARY:
    case AV_OPT_TYPE_CHLAYOUT:
        if (o->default_val.str)
            return py::str(o->default_val.str);
        return py::none();
    default:
        return py::none();
    }
}

// Appends the video-encoding options of one class. `privateClass` says which
// of the two objects avcodec_open2 sets the option on.
void appendEncoderOptions(py::list& out, const AVClass* cls, bool privateClass)
{
    const std::vector<const AVOption*> table = classOptions(cls);
    std::set<std::string> seen;
    for (const AVOption* o : table)
    {
        if (isConst(o) || !(o->flags & AV_OPT_FLAG_ENCODING_PARAM))
            continue;
        const int media = o->flags & (AV_OPT_FLAG_AUDIO_PARAM | AV_OPT_FLAG_VIDEO_PARAM |
                                      AV_OPT_FLAG_SUBTITLE_PARAM);
        if (media && !(media & AV_OPT_FLAG_VIDEO_PARAM))
            continue;
        if (!seen.insert(o->name).second)
            continue; // an alias row repeating the name
        py::dict d;
        d["name"] = o->name;
        d["help"] = o->help ? o->help : "";
        d["type"] = optionTypeName(o->type);
        d["min"] = o->min;
        d["max"] = o->max;
        d["default"] = optionDefault(o, table);
        py::list constants;
        if (o->unit)
            for (const AVOption* c : table)
                if (isConst(c) && c->unit && std::string(c->unit) == o->unit &&
                    (!c->flags || (c->flags & AV_OPT_FLAG_ENCODING_PARAM)))
                    constants.append(c->name);
        d["constants"] = constants;
        d["private"] = privateClass;
        out.append(d);
    }
}

// Names of a class's settable options (constants are values, not options).
void appendOptionNames(py::list& out, std::set<std::string>& seen, const AVClass* cls,
                       int requiredFlags)
{
    for (const AVOption* o : classOptions(cls))
    {
        if (isConst(o) || (o->flags & requiredFlags) != requiredFlags)
            continue;
        if (seen.insert(o->name).second)
            out.append(o->name);
    }
}

py::object describeEncoder(const std::string& name)
{
    const AVCodec* codec = avcodec_find_encoder_by_name(name.c_str());
    if (!codec || codec->type != AVMEDIA_TYPE_VIDEO)
        return py::none();

    py::dict d;
    d["name"] = codec->name;
    d["long_name"] = codec->long_name ? codec->long_name : "";
    d["is_hardware"] = encoderIsHardware(codec);

    // The formats frames can be handed over in. A hardware encoder also lists
    // its surface formats (cuda, d3d11, vaapi, ...), which no caller produces.
    py::list formats;
    const AVPixelFormat* fmts = nullptr;
#if LIBAVCODEC_VERSION_MAJOR >= 63
    const void* configs = nullptr;
    if (avcodec_get_supported_config(nullptr, codec, AV_CODEC_CONFIG_PIX_FORMAT, 0,
                                     &configs, nullptr) >= 0)
        fmts = static_cast<const AVPixelFormat*>(configs);
#else
    fmts = codec->pix_fmts;
#endif
    for (; fmts && *fmts != AV_PIX_FMT_NONE; ++fmts)
    {
        const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(*fmts);
        if (desc && !(desc->flags & AV_PIX_FMT_FLAG_HWACCEL))
            formats.append(desc->name);
    }
    d["pixel_formats"] = formats;

    // The rate the codec's own defaults table leaves in a fresh context: what
    // VideoEncoder(bit_rate=0) and `ffmpeg` without -b:v encode with.
    int64_t bitRate = 0;
    if (AVCodecContext* ctx = avcodec_alloc_context3(codec))
    {
        bitRate = ctx->bit_rate;
        avcodec_free_context(&ctx);
    }
    d["default_bit_rate"] = bitRate;

    py::list options;
    appendEncoderOptions(options, codec->priv_class, true);
    appendEncoderOptions(options, avcodec_get_class(), false);
    d["options"] = options;
    return d;
}

py::object describePixelFormat(const std::string& name)
{
    const AVPixelFormat fmt = av_get_pix_fmt(name.c_str());
    const AVPixFmtDescriptor* desc =
        fmt == AV_PIX_FMT_NONE ? nullptr : av_pix_fmt_desc_get(fmt);
    if (!desc)
        return py::none();

    const bool hw = (desc->flags & AV_PIX_FMT_FLAG_HWACCEL) != 0;
    const bool rgb = (desc->flags & AV_PIX_FMT_FLAG_RGB) != 0;
    const bool palette = (desc->flags & AV_PIX_FMT_FLAG_PAL) != 0;
    // libswscale's isGray: one or two components (the second is alpha), and
    // not a palette, a surface or 1-bit mono.
    const bool gray = !hw && !palette && !rgb && desc->nb_components <= 2 &&
                      fmt != AV_PIX_FMT_MONOBLACK && fmt != AV_PIX_FMT_MONOWHITE;
    int bits = 0;
    for (int i = 0; i < desc->nb_components; ++i)
        bits = std::max(bits, desc->comp[i].depth);

    const char* chroma = "";
    if (!hw && !rgb && !palette && desc->nb_components >= 3)
    {
        const int w = desc->log2_chroma_w, h = desc->log2_chroma_h;
        if (w == 1 && h == 1)      chroma = "420";
        else if (w == 1 && h == 0) chroma = "422";
        else if (w == 0 && h == 0) chroma = "444";
        else if (w == 2 && h == 0) chroma = "411";
        else if (w == 2 && h == 2) chroma = "410";
        else if (w == 0 && h == 1) chroma = "440";
    }

    py::dict d;
    d["name"] = desc->name;
    d["bits"] = bits;
    d["components"] = static_cast<int>(desc->nb_components);
    d["is_rgb"] = rgb;
    d["is_gray"] = gray;
    d["has_alpha"] = (desc->flags & AV_PIX_FMT_FLAG_ALPHA) != 0;
    d["is_hwaccel"] = hw;
    d["chroma"] = chroma;
    // The deprecated JPEG-range spellings of the planar YUV formats.
    d["full_range_default"] =
        fmt == AV_PIX_FMT_YUVJ420P || fmt == AV_PIX_FMT_YUVJ422P ||
        fmt == AV_PIX_FMT_YUVJ444P || fmt == AV_PIX_FMT_YUVJ440P ||
        fmt == AV_PIX_FMT_YUVJ411P;
    return d;
}

int videoPads(const AVFilterPad* pads, unsigned count)
{
    int video = 0;
    for (unsigned i = 0; i < count; ++i)
        video += avfilter_pad_get_type(pads, static_cast<int>(i)) == AVMEDIA_TYPE_VIDEO;
    return video;
}

py::object describeFilter(const std::string& name)
{
    const AVFilter* f = avfilter_get_by_name(name.c_str());
    if (!f)
        return py::none();
    const unsigned in = avfilter_filter_pad_count(f, 0);
    const unsigned out = avfilter_filter_pad_count(f, 1);
    py::dict d;
    d["name"] = f->name;
    d["description"] = f->description ? f->description : "";
    // -1 for pads the filter creates from its arguments (concat, split). A
    // filter that also declares pads keeps their count: scale is flagged
    // dynamic for its optional reference input and is still a one-input
    // filter in every -vf chain.
    d["inputs"] =
        (f->flags & AVFILTER_FLAG_DYNAMIC_INPUTS) && !in ? -1 : static_cast<int>(in);
    d["outputs"] =
        (f->flags & AVFILTER_FLAG_DYNAMIC_OUTPUTS) && !out ? -1 : static_cast<int>(out);
    d["video_inputs"] = videoPads(f->inputs, in);
    d["video_outputs"] = videoPads(f->outputs, out);
    d["is_hardware"] = filterIsHardware(f);
    py::list options;
    std::set<std::string> seen;
    appendOptionNames(options, seen, f->priv_class, 0);
    d["options"] = options;
    return d;
}

py::list availableFilters()
{
    py::list names;
    void* it = nullptr;
    while (const AVFilter* f = av_filter_iterate(&it))
    {
        const unsigned in = avfilter_filter_pad_count(f, 0);
        const unsigned out = avfilter_filter_pad_count(f, 1);
        if (in == 1 && out == 1 && videoPads(f->inputs, in) == 1 &&
            videoPads(f->outputs, out) == 1)
            names.append(f->name);
    }
    return names;
}

py::object describeMuxer(const std::string& nameOrPath)
{
    // By short name ("mp4", "matroska"), else by file name ("out.mkv"): the
    // second is how VideoEncoder picks the muxer for its output path.
    const AVOutputFormat* ofmt = av_guess_format(nameOrPath.c_str(), nullptr, nullptr);
    if (!ofmt)
        ofmt = av_guess_format(nullptr, nameOrPath.c_str(), nullptr);
    if (!ofmt)
        return py::none();

    py::dict d;
    d["name"] = ofmt->name ? ofmt->name : "";
    d["long_name"] = ofmt->long_name ? ofmt->long_name : "";
    py::list extensions;
    const std::string all = ofmt->extensions ? ofmt->extensions : "";
    for (size_t start = 0; start < all.size();)
    {
        size_t comma = all.find(',', start);
        if (comma == std::string::npos)
            comma = all.size();
        if (comma > start)
            extensions.append(all.substr(start, comma - start));
        start = comma + 1;
    }
    d["extensions"] = extensions;
    // What avformat_write_header sets from a dictionary: the muxer's own
    // options, then the AVFormatContext ones that apply to muxing.
    py::list options;
    std::set<std::string> seen;
    appendOptionNames(options, seen, ofmt->priv_class, 0);
    appendOptionNames(options, seen, avformat_get_class(), AV_OPT_FLAG_ENCODING_PARAM);
    d["options"] = options;
    return d;
}

} // namespace

void bindIntrospection(py::module_& m)
{
    m.def("describe_encoder", &describeEncoder, py::arg("name"),
          R"doc(Describe a video encoder of this FFmpeg build without opening it.

Returns None for a name that is not a video encoder here. Otherwise a dict:

    name, long_name (str)
    is_hardware (bool): as in get_available_encoders().
    pixel_formats (list[str]): the formats it takes frames in, in the codec's
        own order. Hardware surface formats (cuda, vaapi, ...) are left out.
        Empty when the codec lists none, which means any.
    default_bit_rate (int): the bit rate its defaults leave in a new context,
        which VideoEncoder(bit_rate=0) encodes with (0 for libx264: CRF).
    options (list[dict]): every AVOption that applies to encoding video, the
        encoder's own first and then the generic AVCodecContext ones. Each is
        {"name", "help", "type", "min", "max", "default", "constants",
        "private"}: type is "int", "int64", "uint", "uint64", "float",
        "double", "string", "bool", "flags", "rational", "dict", "binary",
        "duration", "image_size", "video_rate", "pixel_fmt", "sample_fmt",
        "color", "chlayout" or "other"; default is a str (the constant's name
        where the value has one) or None; constants are the named values the
        option accepts (libx265's or NVENC's preset names, profile names, ...);
        private is True for the encoder's own options.

Nothing is opened, so h264_nvenc is described on a machine with no GPU: this
says what the build can do, not what the hardware will accept.)doc");
    m.def("describe_pixel_format", &describePixelFormat, py::arg("name"),
          R"doc(Describe an FFmpeg pixel format; None for a name FFmpeg does not know.

Returns {"name", "bits" (the deepest component), "components", "is_rgb",
"is_gray", "has_alpha", "is_hwaccel", "chroma" ("420", "422", "444", "411",
"410", "440", or "" for RGB, gray and everything else), "full_range_default"
(True for the yuvj* formats)}.)doc");
    m.def("describe_filter", &describeFilter, py::arg("name"),
          R"doc(Describe a libavfilter filter; None for a name this build does not have.

Returns {"name", "description", "inputs", "outputs" (the pads it declares; -1
when it declares none and creates them from its arguments, as concat's inputs
and split's outputs), "video_inputs", "video_outputs" (the declared pads that
carry video), "is_hardware" (it needs a hardware device
or works on hardware surfaces), "options" (list[str], its option names)}.)doc");
    m.def("get_available_filters", &availableFilters,
          "Names of the filters with exactly one video input and one video output: "
          "the ones a simple (-vf style) filter chain is built from.");
    m.def("describe_muxer", &describeMuxer, py::arg("name_or_path"),
          R"doc(Describe a muxer, named ("mp4", "matroska") or by output path ("out.mkv").

A short name is tried first, then the file name, which is how VideoEncoder
chooses the container for its output path. None when neither matches.

Returns {"name", "long_name", "extensions" (list[str]), "options" (list[str]:
the muxer's own options, then the generic format ones that apply to writing;
the keys VideoEncoder(muxer_options=...) accepts)}.)doc");
}

} // namespace nelux
