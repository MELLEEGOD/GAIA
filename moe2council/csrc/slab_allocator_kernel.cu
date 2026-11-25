#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <algorithm>

template<typename T> __device__ float as_float(T value) { return value; }
template<> __device__ float as_float(__half value) { return __half2float(value); }
template<typename T> __device__ T as_storage(float value) { return value; }
template<> __device__ __half as_storage(float value) { return __float2half_rn(value); }

// One block per token/head; only packed bytes and FP16 scales cross PCIe.
template<typename T, bool restore>
__global__ void host_kv_codec_kernel(T* bank, uint8_t* packed,
                                     int64_t length, int64_t capacity, int64_t dim) {
    const int64_t row = (blockIdx.x / length) * capacity + blockIdx.x % length;
    const int64_t offset = row * dim;
    auto codes = reinterpret_cast<int8_t*>(packed + int64_t(blockIdx.x) * (dim + 2));
    auto stored_scale = reinterpret_cast<__half*>(packed + int64_t(blockIdx.x) * (dim + 2) + dim);
    __shared__ float maxima[128];
    float scale;
    if (!restore) {
        float value = 0;
        for (int64_t d = threadIdx.x; d < dim; d += blockDim.x)
            value = fmaxf(value, fabsf(as_float(bank[offset + d])));
        maxima[threadIdx.x] = value;
        __syncthreads();
        for (int step = 64; step; step /= 2) {
            if (threadIdx.x < step)
                maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + step]);
            __syncthreads();
        }
        scale = __half2float(__float2half_rn(fmaxf(maxima[0] / 127.0f, 0x1p-24f)));
        if (threadIdx.x == 0) *stored_scale = __float2half_rn(scale);
    } else {
        scale = __half2float(*stored_scale);
    }
    for (int64_t d = threadIdx.x; d < dim; d += blockDim.x) {
        if (restore)
            bank[offset + d] = as_storage<T>(fminf(65504.0f, fmaxf(-65504.0f, float(codes[d]) * scale)));
        else
            codes[d] = static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f,
                                                 nearbyintf(as_float(bank[offset + d]) / scale))));
    }
}

void host_kv_codec(at::Tensor bank, at::Tensor packed, int64_t length, bool restore) {
    TORCH_CHECK(bank.is_cuda() && packed.device() == bank.device()
        && bank.dim() == 3 && packed.dim() == 3 && bank.is_contiguous() && packed.is_contiguous()
        && packed.size(0) == bank.size(0) && packed.size(1) == bank.size(1) && packed.size(2) == bank.size(2) + 2
        && bank.size(0) > 0 && bank.size(2) > 0 && bank.size(2) % 2 == 0
        && bank.size(0) * bank.size(1) < INT32_MAX && length >= 0 && length <= bank.size(1)
        && bank.scalar_type() == at::kHalf
        && packed.scalar_type() == at::kByte && !bank.requires_grad() && !packed.requires_grad(),
        "Invalid host KV codec buffers or length");
    auto overlaps = [](const at::Tensor& a, const at::Tensor& b) {
        auto start_a = reinterpret_cast<uintptr_t>(a.data_ptr()), start_b = reinterpret_cast<uintptr_t>(b.data_ptr());
        return start_a < start_b + b.numel() * b.element_size() && start_b < start_a + a.numel() * a.element_size();
    };
    TORCH_CHECK(!overlaps(bank, packed) && reinterpret_cast<uintptr_t>(packed.data_ptr()) % 2 == 0,
                "KV codec buffers must not overlap and packed scales must be aligned");
    if (!length) return;
    const c10::cuda::CUDAGuard guard(bank.device());
    auto stream = c10::cuda::getCurrentCUDAStream(bank.get_device()).stream();
    const int64_t blocks = bank.size(0) * length;
    auto data = reinterpret_cast<__half*>(bank.data_ptr<at::Half>());
    if (restore) host_kv_codec_kernel<__half, true><<<blocks, 128, 0, stream>>>(data, packed.data_ptr<uint8_t>(), length, bank.size(1), bank.size(2));
    else host_kv_codec_kernel<__half, false><<<blocks, 128, 0, stream>>>(data, packed.data_ptr<uint8_t>(), length, bank.size(1), bank.size(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void kv_host_quantize_cuda(at::Tensor bank, at::Tensor packed, int64_t length) {
    host_kv_codec(bank, packed, length, false);
}

void kv_host_restore_cuda(at::Tensor packed, at::Tensor bank, int64_t length) {
    host_kv_codec(bank, packed, length, true);
}

__global__ void write_slab_scalar_kernel(__half* target, float value) {
    *target = __float2half_rn(value);
}

void write_slab_scalar_cuda(void* target, float value, cudaStream_t stream) {
    write_slab_scalar_kernel<<<1, 1, 0, stream>>>(static_cast<__half*>(target), value);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Prototype GEMM: inputs and active weights are read directly from their pointers.
// shortcut: scalar dot products favor clarity; use tiled GEMM for production throughput.
// FP16 inputs/weights stay FP16; float accumulation lives only in registers.
template<typename T>
__global__ void ring_fast_path_cuda_kernel(const T* hidden, const T* weight,
                                          T* output, int64_t tokens,
                                          int64_t out, int64_t in) {
    for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < tokens * out; index += int64_t(blockDim.x) * gridDim.x) {
        const int64_t row = index / out, column = index % out;
        float value = 0;
        for (int64_t k = 0; k < in; ++k)
            value += as_float(hidden[row * in + k]) * as_float(weight[column * in + k]);
        output[index] = as_storage<T>(value);
    }
}

at::Tensor ring_forward_cuda(at::Tensor hidden, at::Tensor weight) {
    TORCH_CHECK(hidden.is_cuda() && hidden.device() == weight.device()
        && hidden.scalar_type() == weight.scalar_type()
        && (hidden.scalar_type() == at::kFloat || hidden.scalar_type() == at::kHalf) && hidden.is_contiguous()
        && hidden.dim() == 2 && hidden.size(0) > 0 && hidden.size(1) == weight.size(1)
        && !hidden.requires_grad(), "Invalid inference hidden states");
    auto output = at::empty({hidden.size(0), weight.size(0)}, hidden.options());
    auto blocks = std::min<int64_t>((output.numel() + 255) / 256, 65535);
    auto stream = c10::cuda::getCurrentCUDAStream(hidden.get_device()).stream();
    if (hidden.scalar_type() == at::kHalf) {
        ring_fast_path_cuda_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(hidden.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
            hidden.size(0), weight.size(0), weight.size(1));
    } else {
        ring_fast_path_cuda_kernel<<<blocks, 256, 0, stream>>>(
            hidden.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
            hidden.size(0), weight.size(0), weight.size(1));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

// One fused K/V append reads Qwen's original strided [1, heads, tokens, dim]
// tensors. No transpose/contiguous packing tensors or dtype conversions.
template<typename T>
__global__ void ring_kv_append_kernel(const T* key, const T* value, T* key_bank, T* value_bank,
    int64_t heads, int64_t tokens, int64_t dim, int64_t capacity, int64_t start,
    int64_t kh, int64_t kt, int64_t kd, int64_t vh, int64_t vt, int64_t vd) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < heads * tokens * dim; i += int64_t(blockDim.x) * gridDim.x) {
        const auto d = i % dim, t = (i / dim) % tokens, h = i / (tokens * dim);
        const auto dst = (h * capacity + start + t) * dim + d;
        key_bank[dst] = key[h * kh + t * kt + d * kd];
        value_bank[dst] = value[h * vh + t * vt + d * vd];
    }
}

void ring_kv_append_cuda(at::Tensor key, at::Tensor value,
                         at::Tensor key_bank, at::Tensor value_bank, int64_t start) {
    auto stream = c10::cuda::getCurrentCUDAStream(key.get_device()).stream();
    const int64_t blocks = std::min<int64_t>((key.numel() + 255) / 256, 65535);
    if (key.scalar_type() == at::kHalf) {
        ring_kv_append_kernel<<<blocks, 256, 0, stream>>>(key.data_ptr<at::Half>(), value.data_ptr<at::Half>(),
            key_bank.data_ptr<at::Half>(), value_bank.data_ptr<at::Half>(),
            key.size(1), key.size(2), key.size(3), key_bank.size(1), start,
            key.stride(1), key.stride(2), key.stride(3), value.stride(1), value.stride(2), value.stride(3));
    } else {
        ring_kv_append_kernel<<<blocks, 256, 0, stream>>>(key.data_ptr<float>(), value.data_ptr<float>(),
            key_bank.data_ptr<float>(), value_bank.data_ptr<float>(),
            key.size(1), key.size(2), key.size(3), key_bank.size(1), start,
            key.stride(1), key.stride(2), key.stride(3), value.stride(1), value.stride(2), value.stride(3));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
