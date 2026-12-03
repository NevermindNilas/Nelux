#pragma once
#ifndef INTROSPECTION_HPP
#define INTROSPECTION_HPP

#include <pybind11/pybind11.h>

namespace nelux
{

/**
 * @brief Binds what this FFmpeg build offers an encode, as plain dicts:
 * describe_encoder, describe_pixel_format, describe_filter, describe_muxer
 * and get_available_filters.
 *
 * Everything is read from the libraries' static tables (codec, filter and
 * muxer descriptors and their AVOption lists). Nothing is opened: describing
 * h264_nvenc needs no GPU, and describing a muxer writes no file.
 */
void bindIntrospection(pybind11::module_& m);

} // namespace nelux

#endif // INTROSPECTION_HPP
