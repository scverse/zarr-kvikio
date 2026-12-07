"""nvCOMP's batched Zstd C API for reads planned as device pointer vectors."""

from __future__ import annotations

import ctypes as ct
import importlib
from functools import cache
from typing import Any

import numpy as np


class _Options(ct.Structure):
    # nvcompBatchedZstdDecompressOpts_t in nvcomp/zstd.h, using the default backend.
    _fields_ = (("backend", ct.c_int), ("reserved", ct.c_char * 60))


@cache
def batch_api() -> tuple[Any, int] | None:
    """Return ``(lib, version)`` for a compatible nvCOMP library, or None."""
    try:
        lib = importlib.import_module("nvidia.libnvcomp").load_library()
    except (AttributeError, ImportError, OSError):
        lib = None
    if lib is None:  # conda/system installs provide the shared library without the wheel loader
        for soname in ("libnvcomp.so.6", "libnvcomp.so.5"):
            try:
                lib = ct.CDLL(soname)
                break
            except OSError:
                continue
        else:
            return None
    try:
        ptr, size = ct.c_void_p, ct.c_size_t
        lib.nvcompGetProperties.argtypes = (ptr,)
        properties = (ct.c_uint32 * 2)()  # nvcompProperties_t (nvCOMP version, CUDA version)
        if lib.nvcompGetProperties(properties) or not 5200 <= properties[0] < 7000:
            return None
        version = int(properties[0])
        lib.nvcompBatchedZstdDecompressGetRequiredAlignments.argtypes = (_Options, ptr)
        alignment = (size * 3)()  # input, output, scratch
        if lib.nvcompBatchedZstdDecompressGetRequiredAlignments(_Options(), alignment):
            return None
        # Shard frames and destinations within a partially selected array can start at any byte.
        if list(alignment[:2]) != [1, 1] or not 0 < alignment[2] <= 256:
            return None
        if version >= 6000:
            lib.nvcompBatchedZstdDecompressGetTempSize.argtypes = (
                size,
                size,
                _Options,
                ct.POINTER(size),
                size,
                ptr,
            )
        else:
            lib.nvcompBatchedZstdDecompressGetTempSizeAsync.argtypes = (
                size,
                size,
                _Options,
                ct.POINTER(size),
                size,
            )
        decompress = (ptr, ptr, ptr, ptr, size, ptr, size, ptr, _Options, ptr, ptr)
        lib.nvcompBatchedZstdDecompressAsync.argtypes = decompress
    except (AttributeError, ImportError, OSError):
        return None
    return lib, version


def decode(
    api: tuple[Any, int],
    sources: np.ndarray,
    sizes: np.ndarray,
    targets: np.ndarray,
    frame_bytes: int,
    limit: int,
    stream: Any,
) -> None:
    """Decode into caller-owned addresses on the current stream, reusing scratch across batches."""
    import cupy as cp

    lib, version = api
    batch = min(len(sizes), max(1, limit // frame_bytes))
    required = ct.c_size_t()
    while True:
        if version >= 6000:
            status = lib.nvcompBatchedZstdDecompressGetTempSize(
                batch,
                frame_bytes,
                _Options(),
                ct.byref(required),
                batch * frame_bytes,
                stream.ptr,
            )
        else:
            status = lib.nvcompBatchedZstdDecompressGetTempSizeAsync(
                batch,
                frame_bytes,
                _Options(),
                ct.byref(required),
                batch * frame_bytes,
            )
        if status:
            raise RuntimeError(f"nvCOMP Zstd workspace query returned {status}")
        # nvCOMP 5.3 and 6.1 underestimate scratch for the level-19 frames in
        # tests/test_robustness.py::test_batched_zstd_decodes_every_frame_after_workspace_retry.
        # https://docs.nvidia.com/cuda/nvcomp/release_notes.html#nvcomp-5-3-0
        workspace_bytes = (3 * required.value + 1) // 2
        try:
            workspace = cp.empty(workspace_bytes + 255, cp.uint8)
            break
        except MemoryError:
            if batch == 1:
                raise
            batch //= 2
    scratch = (workspace.data.ptr + 255) & ~255
    try:
        for start in range(0, len(sizes), batch):
            part = slice(start, start + batch)
            n = len(sizes[part])
            rows = (sources[part], sizes[part], targets[part], np.full(n, frame_bytes))
            vectors = cp.asarray(np.stack(rows, dtype=np.uintp, casting="unsafe"))
            src, compressed, dst, capacities = (row.data.ptr for row in vectors)
            actual = cp.empty(n, cp.uintp)
            statuses = cp.empty(n, cp.int32)
            status = lib.nvcompBatchedZstdDecompressAsync(
                src,
                compressed,
                capacities,
                actual.data.ptr,
                n,
                scratch,
                workspace_bytes,
                dst,
                _Options(),
                statuses.data.ptr,
                stream.ptr,
            )
            if status:
                raise RuntimeError(f"nvCOMP Zstd launch returned {status}")
            if bool(cp.any((statuses != 0) | (actual != frame_bytes))):
                codes = statuses.get()
                failed = np.flatnonzero(codes)
                if failed.size:
                    i = failed[0]
                    raise ValueError(f"Zstd frame {start + i} failed with nvCOMP status {codes[i]}")
                lengths = actual.get()
                i = np.flatnonzero(lengths != frame_bytes)[0]
                raise ValueError(
                    f"Zstd frame {start + i} decoded to {lengths[i]} bytes, expected {frame_bytes}"
                )
    finally:
        # All buffers above must outlive enqueued work, including when a later call fails.
        stream.synchronize()
