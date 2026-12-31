#include <torch/extension.h>

#include "scrub_kernels.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "zrkv CUDA scrub-and-compact kernels (sm_89)";

    m.def(
        "scrub_and_compact",
        &zrkv::scrub_and_compact_cuda,
        "Fused gather, writeback, and physical scrub of arena tail + scratch buffer.",
        py::arg("arena"),
        py::arg("scratch"),
        py::arg("keep_mask"),
        py::arg("new_len"),
        py::arg("passes") = 1);

    m.def(
        "verify_zero",
        &zrkv::verify_zero_cuda,
        "Count non-zero bytes in scrubbed arena tail and scratch buffer.",
        py::arg("arena"),
        py::arg("scratch"),
        py::arg("new_len"),
        py::arg("old_len"),
        py::arg("out_count"));

    m.def(
        "hash_rows",
        &zrkv::hash_rows_cuda,
        "Compute 64-bit FNV-1a hash per row across [L, 2, start:end].",
        py::arg("tensor"),
        py::arg("start_slot"),
        py::arg("end_slot"),
        py::arg("out_hashes"));

    m.def(
        "forensic_dump",
        &zrkv::forensic_dump_cuda,
        "Copy raw bytes from a device pointer into a uint8 CUDA tensor.",
        py::arg("dev_ptr"),
        py::arg("out_bytes"));

    m.def(
        "query_occupancy",
        &zrkv::query_occupancy_cuda,
        "Return theoretical CUDA occupancy metrics for zrkv kernels.");
}
