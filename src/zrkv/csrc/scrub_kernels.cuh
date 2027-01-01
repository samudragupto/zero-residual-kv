#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <map>
#include <string>

namespace zrkv {

// Fused scrub-and-compact entry point:
//   arena:     contiguous [L, 2, S_max, H_kv, D] tensor on CUDA
//   scratch:   contiguous [L, 2, S_max, H_kv, D] tensor on CUDA (same dtype &
//   shape) keep_mask: contiguous [old_len] uint8 (or bool) tensor on CUDA
//   (1=keep, 0=evict) new_len:   number of kept rows (must equal
//   sum(keep_mask)) passes:    1 (0x00) or 3 (0x00, 0xFF, 0x00)
// Launches on the current CUDA stream with zero allocations and zero host sync.
void scrub_and_compact_cuda(at::Tensor &arena, at::Tensor &scratch,
                            const at::Tensor &keep_mask, int64_t new_len,
                            int64_t passes);

// Counts non-zero bytes in arena[:, :, new_len:old_len] and scratch[:, :,
// 0:old_len]. Writes total int64 count into pre-allocated device scalar tensor
// `out_count`.
void verify_zero_cuda(const at::Tensor &arena, const at::Tensor &scratch,
                      int64_t new_len, int64_t old_len, at::Tensor &out_count);

// Computes 64-bit FNV-1a hash per row over tensor[:, :, start_slot:end_slot].
// Writes int64 (bit-cast uint64) hashes into `out_hashes` of shape [L, 2,
// end_slot - start_slot].
void hash_rows_cuda(const at::Tensor &tensor, int64_t start_slot,
                    int64_t end_slot, at::Tensor &out_hashes);

// Copies raw bytes from a device pointer range into `out_bytes` (uint8 CUDA
// tensor). Caller keeps `out_bytes` on device during probing and copies to host
// outside hot path.
void forensic_dump_cuda(int64_t dev_ptr, at::Tensor &out_bytes);

// Returns theoretical occupancy metrics via
// cudaOccupancyMaxActiveBlocksPerMultiprocessor.
std::map<std::string, double> query_occupancy_cuda();

} // namespace zrkv
