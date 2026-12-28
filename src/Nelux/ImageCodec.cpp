#include <ImageCodec.hpp>
#ifdef NELUX_ENABLE_CUDA
#include <CudaStream.hpp>
#include <WorkerPool.hpp>
#include <nvjpeg.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <cstdint>
#include <cstring>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace nelux {
namespace {
void checkCuda(cudaError_t result)
{
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
void checkJpeg(nvjpegStatus_t result)
{
    if (result != NVJPEG_STATUS_SUCCESS)
        throw std::runtime_error("nvJPEG operation failed with status " + std::to_string(result));
}
struct DeviceScope {
    int previous;
    explicit DeviceScope(int device) {
        checkCuda(cudaGetDevice(&previous));
        checkCuda(cudaSetDevice(device));
    }
    ~DeviceScope() { cudaSetDevice(previous); }
};

// Resolve only on first CUDA JPEG use; CPU imports do not require nvJPEG.
struct Api {
#define JPEG_FUNCTIONS(X) \
    X(nvjpegCreateSimple) X(nvjpegDestroy) X(nvjpegJpegStateCreate) X(nvjpegJpegStateDestroy) \
    X(nvjpegGetImageInfo) X(nvjpegDecodeBatchedInitialize) X(nvjpegDecodeBatched) \
    X(nvjpegEncoderStateCreate) X(nvjpegEncoderStateDestroy) X(nvjpegEncoderParamsCreate) \
    X(nvjpegEncoderParamsDestroy) X(nvjpegEncoderParamsSetQuality) \
    X(nvjpegEncoderParamsSetSamplingFactors) X(nvjpegEncodeImage) X(nvjpegEncodeRetrieveBitstream)
// The decoupled decode API, which picks the Huffman backend per image and decodes
// a region. Optional: without it every image takes the batched decoder.
#define DECOUPLED_FUNCTIONS(X) \
    X(nvjpegDecoderCreate) X(nvjpegDecoderDestroy) X(nvjpegDecoderStateCreate) \
    X(nvjpegBufferPinnedCreate) X(nvjpegBufferPinnedDestroy) X(nvjpegBufferDeviceCreate) \
    X(nvjpegBufferDeviceDestroy) X(nvjpegStateAttachPinnedBuffer) X(nvjpegStateAttachDeviceBuffer) \
    X(nvjpegJpegStreamCreate) X(nvjpegJpegStreamDestroy) X(nvjpegJpegStreamParse) \
    X(nvjpegDecodeParamsCreate) X(nvjpegDecodeParamsDestroy) X(nvjpegDecodeParamsSetOutputFormat) \
    X(nvjpegDecodeParamsSetROI) X(nvjpegDecodeJpegHost) X(nvjpegDecodeJpegTransferToDevice) \
    X(nvjpegDecodeJpegDevice)
#define DECLARE(name) decltype(&::name) name = nullptr;
    JPEG_FUNCTIONS(DECLARE)
    DECOUPLED_FUNCTIONS(DECLARE)
#undef DECLARE
    bool decoupled = true;
    Api() {
        std::vector<std::filesystem::path> directories;
#ifdef _WIN32
        HMODULE self = nullptr;
        wchar_t modulePath[32768];
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCWSTR>(&decodeJpegsCUDA), &self) &&
            GetModuleFileNameW(self, modulePath, 32768))
            directories.push_back(std::filesystem::path(modulePath).parent_path());
        if (const char* root = std::getenv("CUDA_PATH")) {
            directories.push_back(std::filesystem::path(root) / "bin" / "x64");
            directories.push_back(std::filesystem::path(root) / "bin");
        }
        directories.emplace_back();
        HMODULE library = nullptr;
        for (const auto& directory : directories) {
            for (const auto* name : {"nvjpeg64_13.dll", "nvjpeg64_12.dll", "nvjpeg64_11.dll"}) {
                library = LoadLibraryExW((directory / name).wstring().c_str(), nullptr,
                    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | (directory.empty() ? 0 : LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR));
                if (library) break;
            }
            if (library) break;
        }
        auto symbol = [&](const char* name) { return GetProcAddress(library, name); };
#else
        Dl_info self{};
        if (dladdr(reinterpret_cast<void*>(&decodeJpegsCUDA), &self) && self.dli_fname)
            directories.push_back(std::filesystem::path(self.dli_fname).parent_path());
        directories.emplace_back();
        void* library = nullptr;
        for (const auto& directory : directories) {
            for (const auto* name : {"libnvjpeg.so", "libnvjpeg.so.13", "libnvjpeg.so.12", "libnvjpeg.so.11"}) {
                library = dlopen((directory / name).c_str(), RTLD_NOW | RTLD_LOCAL);
                if (library) break;
            }
            if (library) break;
        }
        auto symbol = [&](const char* name) { return dlsym(library, name); };
#endif
        if (!library) throw std::runtime_error("nvJPEG runtime is unavailable; install a CUDA wheel with nvJPEG or use device='cpu'");
#define RESOLVE(name) name = reinterpret_cast<decltype(name)>(symbol(#name)); \
        if (!name) throw std::runtime_error("nvJPEG runtime is missing " #name);
        JPEG_FUNCTIONS(RESOLVE)
#undef RESOLVE
#define RESOLVE_OPTIONAL(name) name = reinterpret_cast<decltype(name)>(symbol(#name)); \
        if (!name) decoupled = false;
        DECOUPLED_FUNCTIONS(RESOLVE_OPTIONAL)
#undef RESOLVE_OPTIONAL
    }
};
#undef JPEG_FUNCTIONS
#undef DECOUPLED_FUNCTIONS
Api& api() { static Api instance; return instance; }

// NVIDIA's decoupled decoder, as its nvJPEG-Decoder-Backend-ROI sample sets it up:
// a CPU-Huffman (HYBRID) and a GPU-Huffman (GPU_HYBRID) decoder share one device
// buffer, and two pinned buffers and parsed streams alternate between images, so
// one image's host phase can run while the previous image's GPU work still reads
// the other pair.
struct Decoupled {
    nvjpegHandle_t handle;
    nvjpegJpegDecoder_t cpu = nullptr, gpu = nullptr;
    nvjpegJpegState_t cpuState = nullptr, gpuState = nullptr;
    nvjpegBufferDevice_t deviceBuffer = nullptr;
    nvjpegBufferPinned_t pinned[2] = {};
    nvjpegJpegStream_t streams[2] = {};
    nvjpegDecodeParams_t params = nullptr;
    explicit Decoupled(nvjpegHandle_t value) : handle(value) {
        auto& a = api();
        try {
            checkJpeg(a.nvjpegDecoderCreate(handle, NVJPEG_BACKEND_HYBRID, &cpu));
            checkJpeg(a.nvjpegDecoderStateCreate(handle, cpu, &cpuState));
            // Without GPU Huffman decoding every image takes the CPU decoder.
            if (a.nvjpegDecoderCreate(handle, NVJPEG_BACKEND_GPU_HYBRID, &gpu) != NVJPEG_STATUS_SUCCESS)
                gpu = nullptr;
            else if (a.nvjpegDecoderStateCreate(handle, gpu, &gpuState) != NVJPEG_STATUS_SUCCESS) {
                a.nvjpegDecoderDestroy(gpu);
                gpu = nullptr;
                gpuState = nullptr;
            }
            checkJpeg(a.nvjpegBufferDeviceCreate(handle, nullptr, &deviceBuffer));
            for (int i = 0; i < 2; ++i) {
                checkJpeg(a.nvjpegBufferPinnedCreate(handle, nullptr, &pinned[i]));
                checkJpeg(a.nvjpegJpegStreamCreate(handle, &streams[i]));
            }
            checkJpeg(a.nvjpegStateAttachDeviceBuffer(cpuState, deviceBuffer));
            if (gpuState) checkJpeg(a.nvjpegStateAttachDeviceBuffer(gpuState, deviceBuffer));
            checkJpeg(a.nvjpegDecodeParamsCreate(handle, &params));
            checkJpeg(a.nvjpegDecodeParamsSetOutputFormat(params, NVJPEG_OUTPUT_RGBI));
        } catch (...) {
            release();
            throw;
        }
    }
    ~Decoupled() { release(); }
    Decoupled(const Decoupled&) = delete;
    Decoupled& operator=(const Decoupled&) = delete;
    void release() {
        auto& a = api();
        if (params) a.nvjpegDecodeParamsDestroy(params);
        for (auto& stream : streams) if (stream) a.nvjpegJpegStreamDestroy(stream);
        if (gpuState) a.nvjpegJpegStateDestroy(gpuState);
        if (cpuState) a.nvjpegJpegStateDestroy(cpuState);
        for (auto& buffer : pinned) if (buffer) a.nvjpegBufferPinnedDestroy(buffer);
        if (deviceBuffer) a.nvjpegBufferDeviceDestroy(deviceBuffer);
        if (gpu) a.nvjpegDecoderDestroy(gpu);
        if (cpu) a.nvjpegDecoderDestroy(cpu);
        params = nullptr;
        streams[0] = streams[1] = nullptr;
        gpuState = cpuState = nullptr;
        pinned[0] = pinned[1] = nullptr;
        deviceBuffer = nullptr;
        gpu = cpu = nullptr;
    }
};

// What one thread decodes with. nvJPEG's library handle may be shared between
// threads, its decoder states and buffers may not.
struct Lane {
    nvjpegHandle_t handle;
    nvjpegJpegState_t decoder = nullptr;
    std::unique_ptr<Decoupled> decoupled;  // Created on the first image that needs it.
    int batchSize = 0;
    int slot = 0;  // The Decoupled buffer pair the next image takes.
    explicit Lane(nvjpegHandle_t value) : handle(value) {
        checkJpeg(api().nvjpegJpegStateCreate(handle, &decoder));
    }
    ~Lane() {
        decoupled.reset();
        api().nvjpegJpegStateDestroy(decoder);
    }
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;
};

struct Context {
    nvjpegHandle_t handle = nullptr;
    nvjpegEncoderState_t encoder = nullptr;
    nvjpegEncoderParams_t params = nullptr;
    std::vector<std::unique_ptr<Lane>> lanes;  // As many as the widest decode so far used.
    int device;
    explicit Context(int value) : device(value) { checkJpeg(api().nvjpegCreateSimple(&handle)); }
    ~Context() {
        int previous = 0;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        auto& a = api();
        lanes.clear();
        if (params) a.nvjpegEncoderParamsDestroy(params);
        if (encoder) a.nvjpegEncoderStateDestroy(encoder);
        a.nvjpegDestroy(handle);
        cudaSetDevice(previous);
    }
};
Context& context(std::unordered_map<int, std::unique_ptr<Context>>& contexts, int device) {
    auto& value = contexts[device];
    if (!value) value = std::make_unique<Context>(device);
    return *value;
}

// NVIDIA's rule from the same sample: GPU Huffman decoding pays off once the
// decoded planes exceed 512x512x3 bytes. The CPU's entropy decode costs in
// proportion to the bitstream, though, and the GPU decoder waits on the GPU
// several times per image, so on a GPU busy with other work a small bitstream
// decodes faster on the CPU. On an RTX 3090 at ~55% load from another process
// the two meet near 90 KiB (near 20 KiB when idle); 128 KiB keeps such images,
// and everything below NVIDIA's size, on the batched CPU-Huffman decoder.
constexpr size_t gpuHuffmanMinBytes = 128 * 1024;
bool prefersGpuHuffman(int width, int height, nvjpegChromaSubsampling_t subsampling, size_t bytes)
{
    if (bytes < gpuHuffmanMinBytes) return false;
    double bytesPerPixel = 3.0;
    switch (subsampling) {
    case NVJPEG_CSS_420:
    case NVJPEG_CSS_411: bytesPerPixel = 1.5; break;
    case NVJPEG_CSS_422:
    case NVJPEG_CSS_440: bytesPerPixel = 2.0; break;
    case NVJPEG_CSS_410: bytesPerPixel = 1.25; break;
    case NVJPEG_CSS_GRAY: bytesPerPixel = 1.0; break;
    default: break;
    }
    return static_cast<double>(width) * height * bytesPerPixel > 512.0 * 512.0 * 3.0;
}

// Whether the bitstream runs from SOI through its scans to an EOI. nvJPEG fills
// a scan that ends early with gray rather than failing, so without this a
// truncated file decodes "successfully". Segments are skipped by their length,
// so the EOI of an EXIF thumbnail inside APP1 does not count, and stray bytes
// between segments are passed over as libjpeg does.
// cpuOnly is set when the headers give a colour coding nvJPEG gets wrong without
// an error: it takes every image for full-range YCbCr, but RGB samples (Adobe
// transform 0, or component ids 'R', 'G', 'B') and FFmpeg's limited-range files
// (a "CS=ITU601" comment) are not. The rules are those of FFmpeg's decoder.
bool completeJpeg(std::string_view bytes, bool& cpuOnly)
{
    const auto* data = reinterpret_cast<const unsigned char*>(bytes.data());
    const size_t size = bytes.size();
    if (size < 4 || data[0] != 0xff || data[1] != 0xd8) return false;
    size_t pos = 2;
    for (;;) {
        const void* next = pos < size ? std::memchr(data + pos, 0xff, size - pos) : nullptr;
        if (!next) return false;
        pos = static_cast<const unsigned char*>(next) - data;
        while (pos < size && data[pos] == 0xff) ++pos;  // Fill bytes may precede a marker.
        if (pos >= size) return false;
        const unsigned char marker = data[pos++];
        if (marker == 0xd9) return true;
        // TEM, RSTn and SOI carry no length; 0x00 is not a marker.
        if (marker == 0x00 || marker == 0x01 || marker == 0xd8 || (marker >= 0xd0 && marker <= 0xd7)) continue;
        if (size - pos < 2) return false;
        const size_t length = (static_cast<size_t>(data[pos]) << 8) | data[pos + 1];
        if (length < 2 || length > size - pos) return false;
        const unsigned char* payload = data + pos + 2;
        const size_t payloadSize = length - 2;
        if (marker == 0xee && payloadSize >= 12 && !std::memcmp(payload, "Adobe", 5))
            cpuOnly |= payload[11] == 0;
        else if (marker == 0xfe && payloadSize >= 9 && !std::memcmp(payload, "CS=ITU601", 9))
            cpuOnly = true;
        else if (marker >= 0xc0 && marker <= 0xc2 && payloadSize >= 15 && payload[5] == 3)
            cpuOnly |= payload[6] == 'R' && payload[9] == 'G' && payload[12] == 'B';
        pos += length;
        if (marker != 0xda) continue;
        // Entropy-coded data runs to the first 0xFF that is neither stuffed
        // (0xFF00) nor a restart marker.
        for (;;) {
            next = pos < size ? std::memchr(data + pos, 0xff, size - pos) : nullptr;
            if (!next) return false;
            pos = static_cast<const unsigned char*>(next) - data;
            if (size - pos < 2) return false;
            const unsigned char following = data[pos + 1];
            if (following == 0x00 || (following >= 0xd0 && following <= 0xd7)) pos += 2;
            else break;
        }
    }
}

// Statuses with which the GPU Huffman decoder turns down a bitstream that the
// CPU one may still decode.
bool gpuHuffmanUnsupported(nvjpegStatus_t status)
{
    return status == NVJPEG_STATUS_JPEG_NOT_SUPPORTED || status == NVJPEG_STATUS_ARCH_MISMATCH ||
           status == NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
}

// Every lane keeps its own device and pinned buffers, so their number is bounded
// whatever torch's thread count, and by size too: a lane holds about 11 bytes of
// device memory per pixel of the largest image it decoded on its own, 380 MB at
// 8K. (Batched images are split between lanes, which adds little.) The bound
// leaves eight lanes for 1080p, four for 4K and one for 8K.
constexpr int maxLanes = 8;
constexpr int64_t maxLanePixels = int64_t(32) << 20;

struct FileBytes {
    std::unique_ptr<char[]> data;
    size_t size = 0;
};
FileBytes readFile(const std::filesystem::path& path)
{
    struct Closer { void operator()(std::FILE* file) const { std::fclose(file); } };
    errno = 0;
#ifdef _WIN32
    std::unique_ptr<std::FILE, Closer> file(_wfopen(path.c_str(), L"rb"));
#else
    std::unique_ptr<std::FILE, Closer> file(std::fopen(path.c_str(), "rbe"));
#endif
    if (!file) throw FileReadError(path, errno);
    std::setvbuf(file.get(), nullptr, _IONBF, 0);  // One large read needs no stdio buffer.
    // The size is only a hint (0 for a pipe), and one byte more finds the end of
    // the file without growing the buffer.
    std::error_code ignored;
    const auto hint = std::filesystem::file_size(path, ignored);
    size_t capacity = ignored ? 1 << 16 : static_cast<size_t>(hint) + 1;
    FileBytes result{std::make_unique_for_overwrite<char[]>(capacity), 0};
    for (;;) {
        const size_t count = std::fread(result.data.get() + result.size, 1, capacity - result.size, file.get());
        result.size += count;
        if (result.size < capacity) {
            if (std::ferror(file.get())) throw FileReadError(path, errno);
            return result;
        }
        capacity *= 2;
        auto larger = std::make_unique_for_overwrite<char[]>(capacity);
        std::memcpy(larger.get(), result.data.get(), result.size);
        result.data = std::move(larger);
    }
}
}

struct ImageCodecCache::Impl {
    std::unordered_map<int, std::unique_ptr<Context>> contexts;
};
ImageCodecCache::ImageCodecCache() : impl_(std::make_unique<Impl>()) {}
ImageCodecCache::~ImageCodecCache() = default;
void ImageCodecCache::clear() { impl_->contexts.clear(); }
int ImageCodecCache::lanes(int device) const
{
    const auto found = impl_->contexts.find(device);
    return found == impl_->contexts.end() ? 0 : static_cast<int>(found->second->lanes.size());
}

std::vector<std::optional<nelux::Tensor>> decodeJpegsCUDA(const std::vector<EncodedImage>& sources,
    const std::vector<std::optional<std::array<int, 4>>>& regions, int device, ImageCodecCache& cache)
{
    if (sources.empty()) return {};
    if (sources.size() > INT_MAX) throw std::invalid_argument("JPEG batch is too large");
    if (regions.size() != sources.size()) throw std::invalid_argument("CUDA JPEG decode needs one region entry per image");
    DeviceScope scope(device);
    auto& a = api();
    auto& c = context(cache.impl_->contexts, device);
    auto stream = currentCudaStream(device);
    const int count = static_cast<int>(sources.size());
    const int threads = std::clamp(nelux::getNumThreads(), 1, maxLanes);
    // A lower thread count gives the memory of the lanes beyond it back.
    if (c.lanes.size() > static_cast<size_t>(threads)) c.lanes.resize(threads);

    struct Image {
        FileBytes file;
        std::string_view bytes;
        int width = 0, height = 0;        // Of the JPEG.
        int outWidth = 0, outHeight = 0;  // Of the region.
        bool cpuOnly = false, gpuHuffman = false;
        nelux::Tensor whole;  // Holds the image a region is copied out of.
        std::exception_ptr error;
    };
    std::vector<Image> images(sources.size());
    auto inspect = [&](int i) {
        auto& image = images[i];
        image.bytes = sources[i].bytes;
        if (sources[i].path) {
            image.file = readFile(*sources[i].path);
            image.bytes = {image.file.data.get(), image.file.size};
        }
        const auto bytes = image.bytes;
        if (!completeJpeg(bytes, image.cpuOnly))
            throw std::runtime_error("CUDA JPEG decoding requires a complete JPEG bitstream");
        int components, widths[NVJPEG_MAX_COMPONENT], heights[NVJPEG_MAX_COMPONENT];
        nvjpegChromaSubsampling_t subsampling;
        checkJpeg(a.nvjpegGetImageInfo(c.handle, reinterpret_cast<const unsigned char*>(bytes.data()),
            bytes.size(), &components, &subsampling, widths, heights));
        if (widths[0] <= 0 || heights[0] <= 0 || (components != 1 && components != 3))
            throw std::invalid_argument("CUDA JPEG decode requires a grayscale or RGB JPEG");
        image.width = image.outWidth = widths[0];
        image.height = image.outHeight = heights[0];
        if (const auto& region = regions[i]) {
            const auto [left, top, width, height] = *region;
            if (left < 0 || top < 0 || width <= 0 || height <= 0 ||
                static_cast<int64_t>(left) + width > widths[0] || static_cast<int64_t>(top) + height > heights[0])
                throw std::invalid_argument("region (" + std::to_string(left) + ", " + std::to_string(top) + ", " +
                    std::to_string(width) + ", " + std::to_string(height) + ") lies outside the " +
                    std::to_string(widths[0]) + "x" + std::to_string(heights[0]) + " JPEG");
            image.outWidth = width;
            image.outHeight = height;
        }
        // An unknown subsampling (4:4:1, for one) decodes "successfully" to green.
        image.cpuOnly |= subsampling == NVJPEG_CSS_UNKNOWN;
        image.gpuHuffman = prefersGpuHuffman(widths[0], heights[0], subsampling, bytes.size());
    };
    WorkerPool::run(count, threads, [&](int i) {
        try { inspect(i); }
        catch (...) { images[i].error = std::current_exception(); }
    });
    // The first bad image is reported, whichever thread met one first.
    for (const auto& image : images)
        if (image.error) std::rethrow_exception(image.error);

    // Tensors are allocated here only: torch's allocator ties memory to the
    // current stream, which is per thread and not the caller's on a pool thread.
    const auto options = nelux::TensorOptions().dtype(nelux::kUInt8).device(nelux::Device(nelux::kCUDA, device));
    std::vector<std::optional<nelux::Tensor>> result;
    // Indices of the images each decoder takes.
    std::vector<size_t> decoupled, batched;
    for (size_t i = 0; i < images.size(); ++i) {
        auto& image = images[i];
        if (image.cpuOnly) {
            result.push_back(std::nullopt);
            continue;
        }
        result.push_back(nelux::empty({image.outHeight, image.outWidth, 3}, options));
        // Small whole images keep the batched decoder, which costs them least.
        if (a.decoupled && (regions[i] || image.gpuHuffman)) {
            decoupled.push_back(i);
            continue;
        }
        batched.push_back(i);
        // Only an nvJPEG without the decoupled API sends a region here: the whole
        // image is decoded, and the region copied out of it.
        if (regions[i]) image.whole = nelux::empty({image.height, image.width, 3}, options);
    }

    auto decodeOne = [&](Lane& lane, size_t i) {
        if (!lane.decoupled) lane.decoupled = std::make_unique<Decoupled>(c.handle);
        auto& d = *lane.decoupled;
        const int slot = lane.slot;
        lane.slot ^= 1;
        const auto bytes = images[i].bytes;
        checkJpeg(a.nvjpegJpegStreamParse(c.handle, reinterpret_cast<const unsigned char*>(bytes.data()),
            bytes.size(), 0, 0, d.streams[slot]));
        if (const auto& region = regions[i])
            checkJpeg(a.nvjpegDecodeParamsSetROI(d.params, (*region)[0], (*region)[1], (*region)[2], (*region)[3]));
        else
            checkJpeg(a.nvjpegDecodeParamsSetROI(d.params, 0, 0, -1, -1));
        const bool gpu = d.gpu && images[i].gpuHuffman;
        auto decoder = gpu ? d.gpu : d.cpu;
        auto state = gpu ? d.gpuState : d.cpuState;
        auto decodeHost = [&] {
            checkJpeg(a.nvjpegStateAttachPinnedBuffer(state, d.pinned[slot]));
            return a.nvjpegDecodeJpegHost(c.handle, decoder, state, d.params, d.streams[slot]);
        };
        nvjpegStatus_t status = decodeHost();
        if (gpu && gpuHuffmanUnsupported(status)) {
            decoder = d.cpu;
            state = d.cpuState;
            status = decodeHost();
        }
        checkJpeg(status);
        // The previous image's GPU phase must finish with the lane's device
        // buffer before this transfer may grow it.
        checkCuda(cudaStreamSynchronize(stream));
        checkJpeg(a.nvjpegDecodeJpegTransferToDevice(c.handle, decoder, state, d.streams[slot], stream));
        nvjpegImage_t destination{};
        destination.channel[0] = result[i]->data_ptr<unsigned char>();
        destination.pitch[0] = static_cast<size_t>(images[i].outWidth) * 3;
        checkJpeg(a.nvjpegDecodeJpegDevice(c.handle, decoder, state, &destination, stream));
    };
    // Decodes every step-th batched image from the first on.
    auto decodeBatch = [&](Lane& lane, size_t first, size_t step) {
        std::vector<const unsigned char*> pointers;
        std::vector<size_t> lengths;
        std::vector<nvjpegImage_t> destinations;
        for (size_t k = first; k < batched.size(); k += step) {
            const size_t i = batched[k];
            nvjpegImage_t destination{};
            destination.channel[0] = (regions[i] ? images[i].whole : *result[i]).data_ptr<unsigned char>();
            destination.pitch[0] = static_cast<size_t>(images[i].width) * 3;
            destinations.push_back(destination);
            pointers.push_back(reinterpret_cast<const unsigned char*>(images[i].bytes.data()));
            lengths.push_back(images[i].bytes.size());
        }
        const int size = static_cast<int>(pointers.size());
        if (lane.batchSize != size) {
            // The 1 is a thread count that nvJPEG no longer uses.
            checkJpeg(a.nvjpegDecodeBatchedInitialize(c.handle, lane.decoder, size, 1, NVJPEG_OUTPUT_RGBI));
            lane.batchSize = size;
        }
        checkJpeg(a.nvjpegDecodeBatched(c.handle, lane.decoder, pointers.data(), lengths.data(),
                                     destinations.data(), stream));
        for (size_t k = first, n = 0; k < batched.size(); k += step, ++n) {
            const size_t i = batched[k];
            if (!regions[i]) continue;
            const auto [left, top, width, height] = *regions[i];
            const size_t pitch = static_cast<size_t>(images[i].width) * 3;
            checkCuda(cudaMemcpy2DAsync(result[i]->data_ptr<unsigned char>(), static_cast<size_t>(width) * 3,
                destinations[n].channel[0] + static_cast<size_t>(top) * pitch + static_cast<size_t>(left) * 3,
                pitch, static_cast<size_t>(width) * 3, height, cudaMemcpyDeviceToDevice, stream));
        }
    };

    int64_t largest = 1;
    for (size_t i : decoupled)
        largest = std::max(largest, static_cast<int64_t>(images[i].width) * images[i].height);
    const size_t width = std::min({static_cast<size_t>(threads), batched.size() + decoupled.size(),
                                   static_cast<size_t>(std::max<int64_t>(1, maxLanePixels / largest))});
    const size_t batches = std::min(width, batched.size());
    try {
        while (c.lanes.size() < width) c.lanes.push_back(std::make_unique<Lane>(c.handle));
        // Lanes claim work, so one whose thread starts late holds nothing up.
        std::atomic<size_t> nextBatch{0}, nextImage{0};
        WorkerPool::run(static_cast<int>(width), static_cast<int>(width), [&](int index) {
            // Not restored on a pool thread: setting its previous device, 0,
            // would open a context on a GPU the program may not use.
            checkCuda(cudaSetDevice(device));
            auto& lane = *c.lanes[index];
            bool used = false;
            for (size_t k; (k = nextBatch.fetch_add(1)) < batches; used = true) {
                // The state still belongs to the lane's previous batch until that is done.
                if (used) checkCuda(cudaStreamSynchronize(stream));
                decodeBatch(lane, k, batches);
            }
            for (size_t k; (k = nextImage.fetch_add(1)) < decoupled.size();)
                decodeOne(lane, decoupled[k]);
        });
        checkCuda(cudaStreamSynchronize(stream));
    } catch (...) {
        cudaStreamSynchronize(stream);
        for (auto& lane : c.lanes) lane->batchSize = 0;
        throw;
    }
    return result;
}

nelux::Tensor encodeJpegCUDA(nelux::Tensor image, int quality, int subsampling, ImageCodecCache& cache)
{
    nvjpegChromaSubsampling_t css;
    switch (subsampling) {
    case 444: css = NVJPEG_CSS_444; break;
    case 422: css = NVJPEG_CSS_422; break;
    case 420: css = NVJPEG_CSS_420; break;
    default: throw std::invalid_argument("subsampling must be 444, 422 or 420");
    }
    if (!image.is_cuda() || image.scalar_type() != nelux::kUInt8 || image.dim() != 3 ||
        image.size(2) != 3 || image.size(0) <= 0 || image.size(1) <= 0 ||
        image.size(0) > INT_MAX || image.size(1) > INT_MAX || quality < 1 || quality > 100)
        throw std::invalid_argument("CUDA JPEG encoding requires HWC RGB uint8 and quality in [1, 100]");
    const int device = image.device().index();
    DeviceScope scope(device);
    auto stream = currentCudaStream(device);
    auto& a = api();
    auto& c = context(cache.impl_->contexts, device);
    nelux::Tensor output;
    image = image.contiguous();
    try {
        if (!c.encoder) checkJpeg(a.nvjpegEncoderStateCreate(c.handle, &c.encoder, stream));
        if (!c.params) checkJpeg(a.nvjpegEncoderParamsCreate(c.handle, &c.params, stream));
        checkJpeg(a.nvjpegEncoderParamsSetQuality(c.params, quality, stream));
        checkJpeg(a.nvjpegEncoderParamsSetSamplingFactors(c.params, css, stream));
        nvjpegImage_t source{};
        source.channel[0] = image.data_ptr<unsigned char>();
        source.pitch[0] = image.size(1) * 3;
        checkJpeg(a.nvjpegEncodeImage(c.handle, c.encoder, c.params, &source,
            NVJPEG_INPUT_RGBI, image.size(1), image.size(0), stream));
        checkCuda(cudaStreamSynchronize(stream));
        size_t size = 0;
        checkJpeg(a.nvjpegEncodeRetrieveBitstream(c.handle, c.encoder, nullptr, &size, stream));
        output = nelux::empty({static_cast<int64_t>(size)}, nelux::kUInt8);
        checkJpeg(a.nvjpegEncodeRetrieveBitstream(c.handle, c.encoder, output.data_ptr<unsigned char>(), &size, stream));
        checkCuda(cudaStreamSynchronize(stream));
        return output.narrow(0, 0, size);
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
}
}
#else
namespace nelux {
struct ImageCodecCache::Impl {};
ImageCodecCache::ImageCodecCache() : impl_(std::make_unique<Impl>()) {}
ImageCodecCache::~ImageCodecCache() = default;
void ImageCodecCache::clear() {}
int ImageCodecCache::lanes(int) const { return 0; }
std::vector<std::optional<nelux::Tensor>> decodeJpegsCUDA(const std::vector<EncodedImage>&,
    const std::vector<std::optional<std::array<int, 4>>>&, int, ImageCodecCache&) {
    throw std::runtime_error("CUDA JPEG decoding requires a CUDA-enabled Nelux build");
}
nelux::Tensor encodeJpegCUDA(nelux::Tensor, int, int, ImageCodecCache&) {
    throw std::runtime_error("CUDA JPEG encoding requires a CUDA-enabled Nelux build");
}
}
#endif
