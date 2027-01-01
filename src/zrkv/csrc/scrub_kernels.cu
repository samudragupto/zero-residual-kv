#include "scrub_kernels.cuh"

#include <algorithm>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cuda_runtime.h>

namespace zrkv {
namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kMaxWarpCount = kThreadsPerBlock / 32;
constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

__device__ __forceinline__ uint4 make_pattern_uint4(uint8_t byte_pat) {
  uint32_t w = static_cast<uint32_t>(byte_pat) * 0x01010101U;
  return make_uint4(w, w, w, w);
}

// Volatile / write-through global store so compiler cannot elide intermediate
// purge passes.
__device__ __forceinline__ void store_uint4_wt(uint4 *addr, uint4 val) {
#if __CUDA_ARCH__ >= 350
  __stwt(addr, val);
#else
  volatile uint32_t *p = reinterpret_cast<volatile uint32_t *>(addr);
  p[0] = val.x;
  p[1] = val.y;
  p[2] = val.z;
  p[3] = val.w;
#endif
}

__device__ __forceinline__ void store_byte_vol(uint8_t *addr, uint8_t val) {
  volatile uint8_t *p = addr;
  *p = val;
}

__device__ __forceinline__ void copy_row_bytes(uint8_t *__restrict__ dst,
                                               const uint8_t *__restrict__ src,
                                               int64_t row_bytes) {
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(dst) & 15U) == 0) &&
                         ((reinterpret_cast<uintptr_t>(src) & 15U) == 0) &&
                         ((row_bytes & 15) == 0);
  if (aligned16) {
    int64_t n_vec = row_bytes >> 4;
    uint4 *dst4 = reinterpret_cast<uint4 *>(dst);
    const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
    for (int64_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
      dst4[i] = src4[i];
    }
  } else {
    for (int64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) {
      dst[i] = src[i];
    }
  }
}

__device__ __forceinline__ void
scrub_bytes_single_pass(uint8_t *__restrict__ ptr, int64_t num_bytes,
                        uint8_t pattern) {
  if (num_bytes <= 0) {
    return;
  }
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(ptr) & 15U) == 0);
  if (aligned16) {
    int64_t n_vec = num_bytes >> 4;
    uint4 *p4 = reinterpret_cast<uint4 *>(ptr);
    uint4 v = make_pattern_uint4(pattern);
    for (int64_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
      store_uint4_wt(p4 + i, v);
    }
    int64_t tail_start = n_vec << 4;
    for (int64_t i = tail_start + threadIdx.x; i < num_bytes; i += blockDim.x) {
      store_byte_vol(ptr + i, pattern);
    }
  } else {
    for (int64_t i = threadIdx.x; i < num_bytes; i += blockDim.x) {
      store_byte_vol(ptr + i, pattern);
    }
  }
}

__device__ __forceinline__ void scrub_bytes_multipass(uint8_t *__restrict__ ptr,
                                                      int64_t num_bytes,
                                                      int64_t passes) {
  if (num_bytes <= 0) {
    return;
  }
  if (passes == 3) {
    scrub_bytes_single_pass(ptr, num_bytes, 0x00);
    __threadfence();
    __syncthreads();
    scrub_bytes_single_pass(ptr, num_bytes, 0xFF);
    __threadfence();
    __syncthreads();
    scrub_bytes_single_pass(ptr, num_bytes, 0x00);
    __threadfence();
    __syncthreads();
  } else {
    scrub_bytes_single_pass(ptr, num_bytes, 0x00);
    __threadfence();
    __syncthreads();
  }
}

// Warp-level inclusive scan helper for block-wide exclusive prefix sum.
__device__ __forceinline__ int block_exclusive_scan(int val, int *warp_sums) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int x = val;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    int n = __shfl_up_sync(0xFFFFFFFFU, x, offset);
    if (lane >= offset) {
      x += n;
    }
  }
  if (lane == 31) {
    warp_sums[warp] = x;
  }
  __syncthreads();
  if (warp == 0) {
    int ws = (lane < kMaxWarpCount) ? warp_sums[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < kMaxWarpCount; offset <<= 1) {
      int n = __shfl_up_sync(0xFFFFFFFFU, ws, offset);
      if (lane >= offset) {
        ws += n;
      }
    }
    if (lane < kMaxWarpCount) {
      warp_sums[lane] = ws;
    }
  }
  __syncthreads();
  int warp_prefix = (warp > 0) ? warp_sums[warp - 1] : 0;
  return warp_prefix + x - val;
}

// 1. gather_survivors_kernel
// One block per (layer, kv) pair. Streams through [0, old_len) in tiles of
// blockDim.x, computing an exact exclusive prefix sum over keep_mask in shared
// memory with zero global scratch allocations.
__global__ void gather_survivors_kernel(const uint8_t *__restrict__ arena,
                                        uint8_t *__restrict__ scratch,
                                        const uint8_t *__restrict__ keep_mask,
                                        int64_t s_max, int64_t old_len,
                                        int64_t row_bytes) {
  __shared__ int warp_sums[kMaxWarpCount];
  __shared__ int tile_total;
  __shared__ uint8_t tile_keep[kThreadsPerBlock];
  __shared__ int tile_dst[kThreadsPerBlock];

  const int64_t plane_idx = static_cast<int64_t>(blockIdx.x);
  const int64_t plane_stride = s_max * row_bytes;
  const uint8_t *arena_plane = arena + plane_idx * plane_stride;
  uint8_t *scratch_plane = scratch + plane_idx * plane_stride;

  int running_offset = 0;
  for (int64_t tile_start = 0; tile_start < old_len; tile_start += blockDim.x) {
    int64_t slot = tile_start + threadIdx.x;
    int keep = (slot < old_len && keep_mask[slot] != 0) ? 1 : 0;
    int excl = block_exclusive_scan(keep, warp_sums);

    tile_keep[threadIdx.x] = static_cast<uint8_t>(keep);
    tile_dst[threadIdx.x] = running_offset + excl;
    if (threadIdx.x == blockDim.x - 1) {
      tile_total = running_offset + excl + keep;
    }
    __syncthreads();

    int valid = static_cast<int>(
        min(static_cast<int64_t>(blockDim.x), old_len - tile_start));
    for (int j = 0; j < valid; ++j) {
      if (tile_keep[j] != 0) {
        int64_t src_slot = tile_start + j;
        int64_t dst_slot = tile_dst[j];
        copy_row_bytes(scratch_plane + dst_slot * row_bytes,
                       arena_plane + src_slot * row_bytes, row_bytes);
      }
    }
    __syncthreads();
    running_offset = tile_total;
    __syncthreads();
  }
}

// 2. writeback_and_scrub_kernel
// One block per (layer, kv) pair.
// Step A: copy compacted rows scratch[0..new_len) -> arena[0..new_len).
// Step B: barrier so all reads from scratch complete BEFORE scrubbing.
// Step C: scrub arena[new_len..old_len) AND scratch[0..old_len) (1 or 3
// passes).
__global__ void writeback_and_scrub_kernel(uint8_t *__restrict__ arena,
                                           uint8_t *__restrict__ scratch,
                                           int64_t s_max, int64_t old_len,
                                           int64_t new_len, int64_t row_bytes,
                                           int64_t passes) {
  const int64_t plane_idx = static_cast<int64_t>(blockIdx.x);
  const int64_t plane_stride = s_max * row_bytes;
  uint8_t *arena_plane = arena + plane_idx * plane_stride;
  uint8_t *scratch_plane = scratch + plane_idx * plane_stride;

  // Copy compacted prefix back to arena using vectorized grid-stride copy.
  int64_t copy_bytes = new_len * row_bytes;
  copy_row_bytes(arena_plane, scratch_plane, copy_bytes);
  __syncthreads();

  // Scrub vacated tail in arena: [new_len, old_len).
  int64_t tail_bytes = (old_len - new_len) * row_bytes;
  if (tail_bytes > 0) {
    scrub_bytes_multipass(arena_plane + new_len * row_bytes, tail_bytes,
                          passes);
  }

  // Scrub entire used region of scratch: [0, old_len).
  int64_t scratch_used_bytes = old_len * row_bytes;
  if (scratch_used_bytes > 0) {
    scrub_bytes_multipass(scratch_plane, scratch_used_bytes, passes);
  }
}

// 3. verify_zero_kernel
// Counts non-zero bytes in arena[:, :, new_len:old_len] and scratch[:, :,
// 0:old_len].
__global__ void verify_zero_kernel(const uint8_t *__restrict__ arena,
                                   const uint8_t *__restrict__ scratch,
                                   int64_t num_planes, int64_t s_max,
                                   int64_t new_len, int64_t old_len,
                                   int64_t row_bytes,
                                   unsigned long long *__restrict__ out_count) {
  unsigned long long local_nz = 0ULL;
  const int64_t plane_stride = s_max * row_bytes;
  const int64_t tail_bytes = (old_len - new_len) * row_bytes;
  const int64_t scratch_bytes = old_len * row_bytes;

  for (int64_t p = blockIdx.x; p < num_planes; p += gridDim.x) {
    const uint8_t *a_tail = arena + p * plane_stride + new_len * row_bytes;
    for (int64_t i = threadIdx.x; i < tail_bytes; i += blockDim.x) {
      if (a_tail[i] != 0) {
        local_nz += 1ULL;
      }
    }
    const uint8_t *s_used = scratch + p * plane_stride;
    for (int64_t i = threadIdx.x; i < scratch_bytes; i += blockDim.x) {
      if (s_used[i] != 0) {
        local_nz += 1ULL;
      }
    }
  }

  // Block reduction before single atomicAdd.
  __shared__ unsigned long long smem[kThreadsPerBlock];
  smem[threadIdx.x] = local_nz;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      smem[threadIdx.x] += smem[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && smem[0] > 0ULL) {
    atomicAdd(out_count, smem[0]);
  }
}

// 4. hash_rows_kernel
// One thread per (plane, slot) computing 64-bit FNV-1a over raw row bytes.
__global__ void hash_rows_kernel(const uint8_t *__restrict__ data,
                                 int64_t num_planes, int64_t s_max,
                                 int64_t start_slot, int64_t num_slots,
                                 int64_t row_bytes,
                                 int64_t *__restrict__ out_hashes) {
  const int64_t total = num_planes * num_slots;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (int64_t i = idx; i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int64_t plane = i / num_slots;
    int64_t rel_slot = i % num_slots;
    int64_t slot = start_slot + rel_slot;
    const uint8_t *row = data + (plane * s_max + slot) * row_bytes;
    uint64_t h = kFnvOffsetBasis;
    for (int64_t b = 0; b < row_bytes; ++b) {
      h ^= static_cast<uint64_t>(row[b]);
      h *= kFnvPrime;
    }
    out_hashes[i] = static_cast<int64_t>(h);
  }
}

// 5. forensic_dump_kernel
// Copies raw bytes from a recorded device pointer into `out_bytes`.
__global__ void forensic_dump_kernel(const uint8_t *__restrict__ src,
                                     uint8_t *__restrict__ dst,
                                     int64_t num_bytes) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx; i < num_bytes; i += stride) {
    dst[i] = src[i];
  }
}

} // namespace

void scrub_and_compact_cuda(at::Tensor &arena, at::Tensor &scratch,
                            const at::Tensor &keep_mask, int64_t new_len,
                            int64_t passes) {
  TORCH_CHECK(arena.is_cuda() && scratch.is_cuda() && keep_mask.is_cuda(),
              "scrub_and_compact requires CUDA tensors");
  TORCH_CHECK(arena.is_contiguous() && scratch.is_contiguous() &&
                  keep_mask.is_contiguous(),
              "scrub_and_compact requires contiguous tensors");
  TORCH_CHECK(arena.dim() == 5, "arena must be 5D [L, 2, S_max, H_kv, D]");
  TORCH_CHECK(arena.sizes() == scratch.sizes(),
              "arena and scratch shapes must match");
  TORCH_CHECK(arena.scalar_type() == scratch.scalar_type(),
              "arena and scratch dtypes must match");
  TORCH_CHECK(keep_mask.dim() == 1, "keep_mask must be 1D [old_len]");
  TORCH_CHECK(keep_mask.scalar_type() == at::kByte ||
                  keep_mask.scalar_type() == at::kBool,
              "keep_mask must be uint8 or bool");
  TORCH_CHECK(passes == 1 || passes == 3, "passes must be 1 or 3");

  const int64_t L = arena.size(0);
  const int64_t K_V = arena.size(1);
  const int64_t s_max = arena.size(2);
  const int64_t h_kv = arena.size(3);
  const int64_t head_dim = arena.size(4);
  const int64_t old_len = keep_mask.size(0);
  TORCH_CHECK(old_len >= 0 && old_len <= s_max, "old_len out of bounds");
  TORCH_CHECK(new_len >= 0 && new_len <= old_len, "new_len out of bounds");

  if (old_len == 0) {
    return;
  }

  const int64_t num_planes = L * K_V;
  const int64_t row_bytes =
      h_kv * head_dim * static_cast<int64_t>(arena.element_size());

  const uint8_t *mask_ptr =
      reinterpret_cast<const uint8_t *>(keep_mask.data_ptr());
  uint8_t *arena_ptr = reinterpret_cast<uint8_t *>(arena.data_ptr());
  uint8_t *scratch_ptr = reinterpret_cast<uint8_t *>(scratch.data_ptr());

  c10::cuda::CUDAGuard guard(arena.device());
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(arena.get_device()).stream();

  // Zero allocations, zero host sync — both kernels enqueued on current stream.
  if (new_len > 0) {
    gather_survivors_kernel<<<num_planes, kThreadsPerBlock, 0, stream>>>(
        arena_ptr, scratch_ptr, mask_ptr, s_max, old_len, row_bytes);
  }
  writeback_and_scrub_kernel<<<num_planes, kThreadsPerBlock, 0, stream>>>(
      arena_ptr, scratch_ptr, s_max, old_len, new_len, row_bytes, passes);
}

void verify_zero_cuda(const at::Tensor &arena, const at::Tensor &scratch,
                      int64_t new_len, int64_t old_len, at::Tensor &out_count) {
  TORCH_CHECK(arena.is_cuda() && scratch.is_cuda() && out_count.is_cuda(),
              "verify_zero requires CUDA tensors");
  TORCH_CHECK(arena.is_contiguous() && scratch.is_contiguous(),
              "verify_zero requires contiguous tensors");
  TORCH_CHECK(out_count.scalar_type() == at::kLong && out_count.numel() == 1,
              "out_count must be a 1-element int64 CUDA tensor");
  TORCH_CHECK(new_len >= 0 && new_len <= old_len && old_len <= arena.size(2),
              "invalid [new_len, old_len] bounds");

  c10::cuda::CUDAGuard guard(arena.device());
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(arena.get_device()).stream();

  out_count.zero_();
  if (old_len == 0) {
    return;
  }

  const int64_t num_planes = arena.size(0) * arena.size(1);
  const int64_t s_max = arena.size(2);
  const int64_t row_bytes = arena.size(3) * arena.size(4) *
                            static_cast<int64_t>(arena.element_size());

  verify_zero_kernel<<<num_planes, kThreadsPerBlock, 0, stream>>>(
      reinterpret_cast<const uint8_t *>(arena.data_ptr()),
      reinterpret_cast<const uint8_t *>(scratch.data_ptr()), num_planes, s_max,
      new_len, old_len, row_bytes,
      reinterpret_cast<unsigned long long *>(out_count.data_ptr<int64_t>()));
}

void hash_rows_cuda(const at::Tensor &tensor, int64_t start_slot,
                    int64_t end_slot, at::Tensor &out_hashes) {
  TORCH_CHECK(tensor.is_cuda() && out_hashes.is_cuda(),
              "hash_rows requires CUDA tensors");
  TORCH_CHECK(tensor.is_contiguous() && out_hashes.is_contiguous(),
              "hash_rows requires contiguous tensors");
  TORCH_CHECK(tensor.dim() == 5, "tensor must be 5D [L, 2, S, H_kv, D]");
  TORCH_CHECK(out_hashes.scalar_type() == at::kLong,
              "out_hashes must be int64");

  const int64_t num_planes = tensor.size(0) * tensor.size(1);
  const int64_t s_max = tensor.size(2);
  const int64_t num_slots = end_slot - start_slot;
  TORCH_CHECK(start_slot >= 0 && end_slot <= s_max && num_slots >= 0,
              "invalid slot range");
  TORCH_CHECK(out_hashes.numel() == num_planes * num_slots,
              "out_hashes size mismatch");

  if (num_slots == 0) {
    return;
  }

  const int64_t row_bytes = tensor.size(3) * tensor.size(4) *
                            static_cast<int64_t>(tensor.element_size());
  const int64_t total = num_planes * num_slots;
  const int blocks = static_cast<int>(std::min<int64_t>(
      4096, (total + kThreadsPerBlock - 1) / kThreadsPerBlock));

  c10::cuda::CUDAGuard guard(tensor.device());
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(tensor.get_device()).stream();

  hash_rows_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      reinterpret_cast<const uint8_t *>(tensor.data_ptr()), num_planes, s_max,
      start_slot, num_slots, row_bytes, out_hashes.data_ptr<int64_t>());
}

void forensic_dump_cuda(int64_t dev_ptr, at::Tensor &out_bytes) {
  TORCH_CHECK(out_bytes.is_cuda() && out_bytes.is_contiguous(),
              "out_bytes must be contiguous CUDA tensor");
  TORCH_CHECK(out_bytes.scalar_type() == at::kByte, "out_bytes must be uint8");
  const int64_t num_bytes = out_bytes.numel();
  if (num_bytes <= 0 || dev_ptr == 0) {
    return;
  }

  const int blocks = static_cast<int>(std::min<int64_t>(
      4096, (num_bytes + kThreadsPerBlock - 1) / kThreadsPerBlock));
  c10::cuda::CUDAGuard guard(out_bytes.device());
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(out_bytes.get_device()).stream();

  forensic_dump_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(dev_ptr)),
      out_bytes.data_ptr<uint8_t>(), num_bytes);
}

std::map<std::string, double> query_occupancy_cuda() {
  cudaDeviceProp prop;
  int dev = 0;
  cudaGetDevice(&dev);
  cudaGetDeviceProperties(&prop, dev);

  int max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
  int blocks_gather = 0, blocks_writeback = 0, blocks_verify = 0,
      blocks_hash = 0;

  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_gather, gather_survivors_kernel, kThreadsPerBlock, 0);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_writeback, writeback_and_scrub_kernel, kThreadsPerBlock, 0);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_verify, verify_zero_kernel, kThreadsPerBlock, 0);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_hash, hash_rows_kernel,
                                                kThreadsPerBlock, 0);

  auto occ = [&](int blocks) {
    return (100.0 * blocks * kThreadsPerBlock) /
           static_cast<double>(max_threads_per_sm);
  };

  return {
      {"sm_count", static_cast<double>(prop.multiProcessorCount)},
      {"threads_per_block", static_cast<double>(kThreadsPerBlock)},
      {"max_threads_per_sm", static_cast<double>(max_threads_per_sm)},
      {"gather_blocks_per_sm", static_cast<double>(blocks_gather)},
      {"gather_occupancy_pct", occ(blocks_gather)},
      {"writeback_blocks_per_sm", static_cast<double>(blocks_writeback)},
      {"writeback_occupancy_pct", occ(blocks_writeback)},
      {"verify_blocks_per_sm", static_cast<double>(blocks_verify)},
      {"verify_occupancy_pct", occ(blocks_verify)},
      {"hash_blocks_per_sm", static_cast<double>(blocks_hash)},
      {"hash_occupancy_pct", occ(blocks_hash)},
  };
}

} // namespace zrkv
