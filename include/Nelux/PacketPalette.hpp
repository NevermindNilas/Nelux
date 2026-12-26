#pragma once

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avstring.h>
}
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <utility>
#include <vector>

namespace nelux {

// Keeps the palette of a paletted stream across seeks.
//
// The demuxers attach a palette to the packet where it starts to apply and never
// again: MOV and Matroska to the first one they return, AVI also to later ones,
// where the palette changes. A decoder that is seeked or opened later has none
// and draws black, or one from another part of the file. Packets are read
// through read(); beforeSeek() makes the first packet after the seek carry the
// palette that is valid there. Streams of any other pixel format pay one test
// per packet.
class PacketPalette {
public:
    void reset(const AVStream* stream)
    {
        enabled_ = stream && stream->codecpar->format == AV_PIX_FMT_PAL8;
        read_ = pending_ = complete_ = false;
        palettes_.clear();
    }

    int read(AVFormatContext* format, AVPacket* packet, int streamIndex)
    {
        const int result = av_read_frame(format, packet);
        if (enabled_ && result >= 0 && packet->stream_index == streamIndex)
            onPacket(packet);
        return result;
    }

    void beforeSeek(AVFormatContext* format, int streamIndex)
    {
        if (!enabled_)
            return;
        if (!complete_)
            readAhead(format, streamIndex);
        pending_ = !palettes_.empty();
    }

private:
    // Read what the seek would skip: the first packet, and in AVI, if that one
    // has a palette, the rest of the file, where others may follow.
    void readAhead(AVFormatContext* format, int streamIndex)
    {
        const bool mayChange = av_match_name("avi", format->iformat->name);
        if (AVPacket* packet = av_packet_alloc()) {
            while ((!read_ || (mayChange && !palettes_.empty())) &&
                   read(format, packet, streamIndex) >= 0)
                av_packet_unref(packet);
            av_packet_free(&packet);
        }
        complete_ = true;
    }

    void onPacket(AVPacket* packet)
    {
        read_ = true;
        size_t size = 0;
        const uint8_t* attached = av_packet_get_side_data(packet, AV_PKT_DATA_PALETTE, &size);
        if (attached && !complete_) {
            std::vector<uint8_t> palette(attached, attached + size);
            if (palettes_.empty() || palettes_.rbegin()->second != palette)
                palettes_[packet->dts] = std::move(palette);
        }
        // After a seek AVI attaches the palette it read last, not the one here.
        else if (pending_ || (attached && !palettes_.empty())) {
            auto next = palettes_.upper_bound(packet->dts);
            const auto& palette = (next == palettes_.begin() ? next : std::prev(next))->second;
            if (uint8_t* copy = av_packet_new_side_data(packet, AV_PKT_DATA_PALETTE, palette.size()))
                std::memcpy(copy, palette.data(), palette.size());
        }
        pending_ = false;
    }

    bool enabled_ = false, read_ = false, pending_ = false;
    bool complete_ = false;  // palettes_ has every palette of the file
    std::map<int64_t, std::vector<uint8_t>> palettes_;  // by the dts each applies from
};

} // namespace nelux
