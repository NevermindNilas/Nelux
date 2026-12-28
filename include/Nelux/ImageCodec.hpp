#pragma once
#include <Tensor.hpp>
#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>
namespace nelux {
// One encoded image: bytes the caller keeps alive and unchanged for the call, or
// a file to read when `path` is set.
struct EncodedImage {
    std::string_view bytes;
    std::optional<std::filesystem::path> path;
};
// A source file that could not be read; `code` is the errno value.
struct FileReadError : std::runtime_error {
    std::filesystem::path path;
    int code;
    FileReadError(std::filesystem::path file, int error)
        : std::runtime_error("cannot read an image file"), path(std::move(file)), code(error) {}
};
// Python owns one cache per thread, so CUDA cleanup precedes OS thread teardown.
class ImageCodecCache {
public:
    ImageCodecCache();
    ~ImageCodecCache();
    void clear();
    // How many decoder states a device holds; for tests.
    int lanes(int device) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend std::vector<std::optional<nelux::Tensor>> decodeJpegsCUDA(const std::vector<EncodedImage>&,
        const std::vector<std::optional<std::array<int, 4>>>&, int, ImageCodecCache&);
    friend nelux::Tensor encodeJpegCUDA(nelux::Tensor, int, int, ImageCodecCache&);
};
// One optional (left, top, width, height) region per image: only that region is
// decoded and returned. Images and regions are validated before any decoding.
// An entry is nullopt for a JPEG that nvJPEG would decode to wrong colours (RGB or
// limited-range samples, unknown subsampling): the caller decodes it on the CPU.
// Files are read and images decoded on up to torch.get_num_threads() threads.
std::vector<std::optional<nelux::Tensor>> decodeJpegsCUDA(const std::vector<EncodedImage>& sources,
    const std::vector<std::optional<std::array<int, 4>>>& regions, int device, ImageCodecCache& cache);
// subsampling is 444, 422 or 420.
nelux::Tensor encodeJpegCUDA(nelux::Tensor image, int quality, int subsampling, ImageCodecCache& cache);
}
