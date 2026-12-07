"""Reads under faults, misconfiguration and concurrency, and the resources they hold."""

from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numcodecs
import numpy as np
import pytest
import zarr
from zarr.codecs import BloscCodec, ZstdCodec
from zarr.core.buffer import cpu, gpu

import zarr_kvikio
from zarr_kvikio import _pipeline
from zarr_kvikio._config import GPU_BUFFERS, INSTALL_HINT, PIPELINE_PATH

try:
    import cupy as cp
except ImportError:
    cp = None

needs_gpu = pytest.mark.skipif(
    not (cp is not None and zarr_kvikio.available() and cp.is_available()),
    reason="needs KvikIO, nvCOMP and a GPU",
)

ZSTD = (ZstdCodec(level=3),)
rng = np.random.default_rng(0)

# keeps the GPU busy for `ns` nanoseconds
_SPIN = r"""
extern "C" __global__ void spin(unsigned long long ns) {
    unsigned long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - start < ns);
}
"""
# writes far outside its buffer: an error that every later CUDA call reports too
_FAULT = r"""
extern "C" __global__ void fault(int* p) { *(volatile int*)(p + (1ull << 40)) = 1; }
"""


def write(path: Path, data: np.ndarray, chunks, *, shards=None, compressors=ZSTD, fill_value=0):
    arr = zarr.create_array(
        path,
        shape=data.shape,
        dtype=data.dtype,
        chunks=chunks,
        shards=shards,
        compressors=compressors,
        fill_value=fill_value,
    )
    arr[...] = data
    return arr


def read_gpu(path: Path, selection=slice(None)) -> np.ndarray:
    with zarr_kvikio.enable():
        return cp.asnumpy(zarr.open_array(path, mode="r")[selection])


# ---------------------------------------------------------------------------------------------
# Host reads (no GPU needed)
# ---------------------------------------------------------------------------------------------


def test_host_reads_continue_partial_reads(tmp_path, monkeypatch):
    """A single read call returns at most ~2 GiB on Linux (here: at most 7 bytes)."""
    data = rng.integers(0, 256, 1000, dtype=np.uint8)
    path = tmp_path / "f"
    path.write_bytes(data.tobytes())
    pread, preadv = os.pread, os.preadv
    monkeypatch.setattr(os, "pread", lambda fd, n, offset: pread(fd, min(n, 7), offset))
    monkeypatch.setattr(os, "preadv", lambda fd, bufs, offset: preadv(fd, [bufs[0][:7]], offset))
    eof = re.escape(f"{path}: unexpected end of file")  # (e.g. of a truncated shard)

    host = np.zeros(900, np.uint8)
    fd = os.open(path, os.O_RDONLY)
    try:
        _pipeline._fetch_host_reads([(fd, 50, 500, 0), (fd, 600, 400, 500)], host)()
        np.testing.assert_array_equal(host, np.concatenate([data[50:550], data[600:]]))
        with pytest.raises(OSError, match=eof):
            _pipeline._fetch_host_reads([(fd, 900, 200, 0)], host)()
    finally:
        os.close(fd)

    piece = _pipeline._Piece(path, 100, 800, target=None)
    _pipeline._fetch_host([piece])
    np.testing.assert_array_equal(piece.data, data[100:900])
    with pytest.raises(OSError, match=eof):
        _pipeline._fetch_host([_pipeline._Piece(path, 900, 200, target=None)])


def test_host_reads_finish_before_an_error_is_raised(tmp_path, monkeypatch):
    """The staging buffer and the files are reused by the next read: no read may still run."""
    monkeypatch.setattr(_pipeline, "_PARALLEL_READ_BYTES", 0)
    path = tmp_path / "f"
    path.write_bytes(bytes(1000))
    preadv = os.preadv
    done = []

    def slow(fd, bufs, offset):
        if offset < 1000:  # (the read past the end of the file fails at once)
            time.sleep(0.3)
        n = preadv(fd, bufs, offset)
        done.append(offset)
        return n

    monkeypatch.setattr(os, "preadv", slow)
    host = np.zeros(400, np.uint8)
    fd = os.open(path, os.O_RDONLY)
    try:
        with pytest.raises(OSError, match="end of file"):
            _pipeline._fetch_host_reads(
                [(fd, 2000, 100, 0), (fd, 0, 100, 100), (fd, 100, 100, 200), (fd, 200, 100, 300)],
                host,
            )()
        assert sorted(done) == [0, 100, 200, 2000]
    finally:
        os.close(fd)


def test_truncated_shard_index_names_the_file(tmp_path):
    layout = _pipeline._Layout(compressed=True, inner_chunk_shape=(4,))
    path = tmp_path / "shard"
    path.write_bytes(bytes(10))  # shorter than the index at its end
    with pytest.raises(ValueError, match=re.escape(f"{path}: shard index is truncated")):
        _pipeline._read_shard_index(layout, path, 10, (4,))


@pytest.fixture
def nvcomp(monkeypatch):
    """A stand-in for `nvidia.nvcomp` (also without the cuda extra)."""
    nvcomp = ModuleType("nvidia.nvcomp")
    if (nvidia := sys.modules.get("nvidia")) is None:
        monkeypatch.setitem(sys.modules, "nvidia", nvidia := ModuleType("nvidia"))
    monkeypatch.setattr(nvidia, "nvcomp", nvcomp, raising=False)
    monkeypatch.setitem(sys.modules, "nvidia.nvcomp", nvcomp)
    return nvcomp


class FakeStream:
    """Records what happens on a CUDA stream, in `log`."""

    def __init__(self, name, log, *, fail_record=False):
        self.name, self.log, self.fail_record = name, log, fail_record

    def record(self):
        if self.fail_record:
            msg = "sticky CUDA error"
            raise RuntimeError(msg)
        self.log.append(f"{self.name}.record")
        return SimpleNamespace(synchronize=lambda: self.log.append(f"{self.name}.synchronize"))

    def wait_event(self, event):
        self.log.append(f"{self.name}.wait")


@pytest.mark.parametrize("fault", ["decode", "record"])
def test_decode_errors_return_the_codec(monkeypatch, nvcomp, fault):
    """Else every later decode on the device (and `release_memory`) waits for it forever."""
    nvcomp.as_arrays = list
    zarr.config.set({"kvikio.max_decode_bytes": 1})  # one decode call per frame
    log = []

    def decode(src, out):
        log.append("decode")
        if fault == "decode" and log.count("decode") == 2:
            msg = "decode failed"
            raise RuntimeError(msg)
        return [SimpleNamespace(buffer_size=len(o)) for o in out]  # (the decoded sizes)

    codec = SimpleNamespace(decode=decode)
    pool = queue.Queue()
    pool.put(item := (codec, FakeStream("codec", log, fail_record=fault == "record")))
    monkeypatch.setattr(_pipeline, "_pool", lambda device_id: pool)
    with pytest.raises(RuntimeError, match="failed" if fault == "decode" else "sticky"):
        _pipeline._decode_into(
            [b"a", b"b"], [b"c", b"d"], [1, 1], FakeStream("ours", log), SimpleNamespace(id=0)
        )
    assert pool.get_nowait() == item
    if fault == "decode":
        # the frames already queued are decoded before their buffers can be freed
        assert log[-3:] == ["codec.record", "ours.wait", "codec.synchronize"]


@pytest.mark.parametrize("fails", ["staging", "codec"])
def test_release_memory_resets_the_allocator_on_errors(monkeypatch, nvcomp, fails):
    """A Python allocator left set crashes the process at exit, also after a CUDA error."""

    def fail():
        msg = "sticky CUDA error"
        raise RuntimeError(msg)

    ok, broken = SimpleNamespace(synchronize=lambda: None), SimpleNamespace(synchronize=fail)
    allocators, freed = [], []
    nvcomp.set_pinned_allocator = allocators.append
    pool = queue.Queue(maxsize=1)
    pool.put((object(), broken if fails == "codec" else ok))
    monkeypatch.setattr(_pipeline, "_pools", {0: pool})
    staged = np.empty(8), broken if fails == "staging" else ok
    monkeypatch.setattr(_pipeline, "_staging", [staged])
    monkeypatch.setattr(_pipeline, "_staging_bytes", 64)
    pinned = SimpleNamespace(free_all_blocks=lambda: freed.append(True))
    monkeypatch.setattr(_pipeline, "_pinned_pool", [pinned])
    with pytest.raises(RuntimeError, match="sticky"):
        _pipeline.release_memory()
    assert (allocators, freed, _pipeline._pinned_pool) == ([None], [True], [])


def test_kept_staging_buffers_make_room(monkeypatch):
    """Once fetches running at once filled the limit, a later fetch alone still gets a buffer
    that fits.

    Kept buffers are freed for it (smallest first, once their copies are done), but not while
    other fetches run, nor if the largest one holds at least half of it (which only grows to fit).
    """
    mib = 1 << 20
    monkeypatch.setattr(_pipeline, "_STAGING_STEP_BYTES", mib)
    monkeypatch.setattr(_pipeline, "_STAGING_LIMIT_BYTES", 10 * mib)
    monkeypatch.setattr(_pipeline, "_empty_pinned", lambda n: np.empty(n, np.uint8))
    synced = []

    def kept(n):
        return np.empty(n * mib, np.uint8), SimpleNamespace(synchronize=lambda: synced.append(n))

    monkeypatch.setattr(_pipeline, "_staging", [kept(3), kept(1), kept(3), kept(3)])
    monkeypatch.setattr(_pipeline, "_staging_bytes", 10 * mib)
    buf = _pipeline._take_staging(7 * mib - 100)
    assert (buf.nbytes, synced) == (7 * mib, [1, 3, 3])  # (1 and 3 MiB freed, a 3 MiB one grown)
    assert [kept.nbytes for kept, _ in _pipeline._staging] == [3 * mib]
    _pipeline._give_staging(buf, None)
    buf = _pipeline._take_staging(14 * mib)  # (it holds half: none freed, it streams through)
    assert (buf.nbytes, synced) == (7 * mib, [1, 3, 3])
    _pipeline._give_staging(buf, None)
    buf = _pipeline._take_staging(15 * mib)  # (more than the limit)
    assert (buf.nbytes, synced) == (10 * mib, [1, 3, 3, 3])
    assert (_pipeline._staging, _pipeline._staging_bytes) == ([], 10 * mib)
    # none is freed while other fetches run (here with 6 MiB)
    monkeypatch.setattr(_pipeline, "_staging", [kept(2), kept(1), kept(1)])
    assert _pipeline._take_staging(5 * mib).nbytes == 2 * mib
    assert [kept.nbytes for kept, _ in _pipeline._staging] == [mib, mib]
    # one that holds half only grows to fit (here with 4 MiB of room)
    monkeypatch.setattr(_pipeline, "_staging", [kept(6)])
    monkeypatch.setattr(_pipeline, "_staging_bytes", 6 * mib)
    buf = _pipeline._take_staging(11 * mib)
    assert buf.nbytes == 6 * mib
    _pipeline._give_staging(buf, None)
    assert _pipeline._take_staging(10 * mib).nbytes == 10 * mib


def test_serial_host_reads_overlap_the_copies(tmp_path, monkeypatch):
    """With one read thread, a slab is read while the copy out of the one before runs.

    After an error, the reads of slabs not started yet are dropped.
    """
    slab = 64
    zarr.config.set({"kvikio.read_threads": 1})
    monkeypatch.setattr(_pipeline, "_STAGING_STEP_BYTES", 2 * slab)
    monkeypatch.setattr(_pipeline, "_STAGING_LIMIT_BYTES", 2 * slab)  # (a half for each slab)
    monkeypatch.setattr(_pipeline, "_READ_PART_BYTES", slab // 2)
    monkeypatch.setattr(_pipeline, "_staging", [])
    monkeypatch.setattr(_pipeline, "_staging_bytes", 0)
    monkeypatch.setattr(_pipeline, "_empty_pinned", lambda n: np.empty(n, np.uint8))
    log = []

    class Device(np.ndarray):  # (stands in for a CuPy array)
        def set(self, host, stream):
            self[...] = host
            log.append("copy")

    class Stream:
        def record(self):
            n = log.count("copy")
            return SimpleNamespace(synchronize=lambda: log.append(f"copied {n}"))

    preadv = os.preadv

    def logged(fd, bufs, offset):
        log.append(f"read {offset // slab}")
        return preadv(fd, bufs, offset)

    monkeypatch.setattr(os, "preadv", logged)
    data = rng.integers(0, 256, 4 * slab, dtype=np.uint8)
    path = tmp_path / "f"
    for size in (4 * slab, slab + 40):  # (then a file ending in slab 1)
        path.write_bytes(data[:size].tobytes())
        out = np.zeros(4 * slab, np.uint8).view(Device)
        log.clear()
        fd = os.open(path, os.O_RDONLY)
        try:
            if size < len(out):
                with pytest.raises(OSError, match="end of file"):
                    _pipeline._fetch_staged([(fd, 0, len(out), 0)], out, Stream())
                assert "read 2" not in log
            else:
                _pipeline._fetch_staged([(fd, 0, len(out), 0)], out, Stream())
                np.testing.assert_array_equal(out, data)
                parts = [[f"read {k}"] * 2 for k in range(4)]
                assert log == [
                    *parts[0], "copy", *parts[1], "copy",
                    "copied 1", *parts[2], "copy", "copied 2", *parts[3], "copy",
                ]  # fmt: skip
        finally:
            os.close(fd)
    assert len(_pipeline._staging) == 1  # (given back also after the error)


def test_file_budget_serves_in_order():
    """A large reservation waiting is not passed over by smaller ones that would fit."""
    budget, order = _pipeline._FileBudget(4), []

    def reserve(fds):
        with budget.reserve(fds):
            order.append(fds)

    with ThreadPoolExecutor(2) as pool, budget.reserve(3):
        pool.submit(reserve, 4)
        while len(budget._queue) < 1 and not order:  # (waiting now)
            time.sleep(0.01)
        pool.submit(reserve, 1)
        while len(budget._queue) < 2 and not order:  # (or it got through)
            time.sleep(0.01)
        assert order == []
    assert order == [4, 1]


def test_read_threads_setting_replaces_the_executor(tmp_path, monkeypatch):
    """The replaced executor is shut down, so its threads end."""
    monkeypatch.setattr(_pipeline, "_PARALLEL_READ_BYTES", 0)
    monkeypatch.setattr(_pipeline, "_executor", None)
    monkeypatch.setattr(_pipeline, "_executor_threads", 0)
    path = tmp_path / "f"
    path.write_bytes(bytes(100))
    executors = []
    fd = os.open(path, os.O_RDONLY)
    try:
        for threads in (2, 3):
            zarr.config.set({"kvikio.read_threads": threads})
            reads = [(fd, 0, 50, 0), (fd, 50, 50, 50)]
            _pipeline._fetch_host_reads(reads, np.zeros(100, np.uint8))()
            executors.append(_pipeline._executor)
    finally:
        os.close(fd)
    old, new = executors
    new.shutdown()
    assert old is not new
    with pytest.raises(RuntimeError, match="shutdown"):
        old.submit(int)


@pytest.mark.parametrize(("value", "shown"), [("1MiB", "'1MiB'"), (1e6, "1000000.0"), (0, "0")])
def test_bad_integer_settings_name_the_variable(value, shown):
    zarr.config.set({"kvikio.setting": value})
    match = f"'kvikio.setting' (ZARR_KVIKIO__SETTING) must be an integer of at least 1, got {shown}"
    with pytest.raises(ValueError, match=re.escape(match)):
        _pipeline._int_setting("kvikio.setting", 1, 1)


@pytest.mark.parametrize(
    ("env", "setting", "expected"),
    [
        (None, {}, 8),
        ("4", {}, 4),
        ("4", {"kvikio.num_threads": 2}, 2),
        (None, {"kvikio.num_threads": None}, 3),
    ],
)
def test_kvikio_thread_count(monkeypatch, env, setting, expected):
    """KvikIO's thread count follows zarr's config before reads with KvikIO (default: 8)."""
    threads = {"num_threads": 3}  # (set some other way)
    defaults = SimpleNamespace(get=threads.__getitem__, set=threads.update)
    monkeypatch.setitem(sys.modules, "kvikio", SimpleNamespace(defaults=defaults))
    monkeypatch.setitem(sys.modules, "kvikio.defaults", defaults)
    if env is None:
        monkeypatch.delenv("KVIKIO_NTHREADS", raising=False)
    else:
        monkeypatch.setenv("KVIKIO_NTHREADS", env)
    zarr.config.set(setting)
    _pipeline._kvikio()
    assert threads["num_threads"] == expected


# ---------------------------------------------------------------------------------------------
# GPU reads
# ---------------------------------------------------------------------------------------------


@needs_gpu
def test_gpu_reads_need_kvikio_and_nvcomp(tmp_path, monkeypatch):
    """With the pipeline selected in zarr's config alone: also the reads decoded on the CPU."""
    write(tmp_path / "a.zarr", rng.random(1000).astype("float32"), (100,), shards=(500,))
    monkeypatch.setattr(zarr_kvikio._config, "available", lambda: False)
    _pipeline._require_once.cache_clear()
    try:
        with zarr.config.set({"codec_pipeline.path": PIPELINE_PATH, **GPU_BUFFERS}):
            arr = zarr.open_array(tmp_path / "a.zarr", mode="r")
            with pytest.raises(ImportError, match=re.escape(INSTALL_HINT)):
                arr[:]
            # (reads into host memory don't need them)
            assert arr.get_basic_selection(prototype=cpu.buffer_prototype).shape == (1000,)
    finally:
        _pipeline._require_once.cache_clear()


@needs_gpu
@pytest.mark.parametrize(
    ("name", "value"),
    [("kvikio.decoders", 0), ("kvikio.min_bytes", 1e6), ("kvikio.fetch", "gds")],
)
def test_bad_settings_raise(tmp_path, name, value):
    """Instead of e.g. waiting forever for one of no codecs."""
    zarr_kvikio.release_memory()  # (the codecs are made with the settings)
    write(tmp_path / "a.zarr", rng.random(1000).astype("float32"), (100,), shards=(500,))
    zarr.config.set({"kvikio.min_bytes": 0})
    zarr.config.set({name: value})
    with pytest.raises(ValueError, match=f"'{name}' .* must be"):
        read_gpu(tmp_path / "a.zarr")


@needs_gpu
@pytest.mark.parametrize(
    ("shards", "unwritten"),
    [(None, False), ((1 << 15,), False), ((1 << 15,), True)],
    ids=["unsharded", "sharded", "sharded-unwritten-chunk"],
)
def test_reads_wait_for_the_default_stream(tmp_path, shards, unwritten):
    """zarr allocates the output on the default stream, where queued work may still use it."""
    zarr.config.set({"kvikio.min_bytes": 0})
    data = rng.random(1 << 16).astype("float32")
    if unwritten:  # (`_read_gpu` fills it in `out` before reading anything)
        data[: 1 << 13] = 0
    write(tmp_path / "a.zarr", data, (1 << 13,), shards=shards)
    spin = cp.RawKernel(_SPIN, "spin")
    with zarr_kvikio.enable():
        arr = zarr.open_array(tmp_path / "a.zarr", mode="r")
        out = cp.empty(data.shape, data.dtype)
        arr.get_basic_selection(out=gpu.NDBuffer(out))  # (makes the codecs, fills memory pools)
        out.fill(-1)  # (loads the kernel now: loading it while the spin runs waits for that)
        spin((1,), (1,), (np.uint64(300_000_000),))  # 0.3 s
        out.fill(-1)  # still queued on the default stream when the read starts
        arr.get_basic_selection(out=gpu.NDBuffer(out))
    np.testing.assert_array_equal(cp.asnumpy(out), data)


@needs_gpu
@pytest.mark.parametrize("fetch", ["host", "kvikio"])
@pytest.mark.parametrize("shards", [None, (100,)], ids=["unsharded", "sharded"])
def test_open_files_are_bounded(tmp_path, monkeypatch, fetch, shards):
    """Reads running at once keep at most the process's budget of file descriptors open."""
    import kvikio

    budget = 6
    monkeypatch.setattr(_pipeline, "_open_files", _pipeline._FileBudget(budget))
    zarr.config.set({"kvikio.min_bytes": 0, "kvikio.fetch": fetch})
    lock, fds, opened = threading.Lock(), set(), [0, 0]  # (open now, at most)

    def count(n):
        with lock:
            opened[0] += n
            opened[1] = max(opened)

    class CuFile(kvikio.CuFile):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            count(_pipeline._CUFILE_FDS)

        def close(self):
            super().close()
            count(-_pipeline._CUFILE_FDS)

    os_open, os_close = os.open, os.close

    def open_(path, *args, **kwargs):
        fd = os_open(path, *args, **kwargs)
        if str(path).startswith(str(tmp_path)):
            fds.add(fd)
            count(1)
        return fd

    def close(fd):
        with lock:
            ours = fd in fds
            fds.discard(fd)
        os_close(fd)
        if ours:
            count(-1)

    monkeypatch.setattr(kvikio, "CuFile", CuFile)
    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "close", close)
    data = rng.random(4000).astype("float32")
    data[500:600] = 7  # a shard (or chunks) not written: read by `_read_gpu`
    write(tmp_path / "a.zarr", data, (25 if shards else 50,), shards=shards, fill_value=7)
    sels = [slice(i * 100 + 10, i * 100 + 3000) for i in range(8)]
    with zarr_kvikio.enable(), ThreadPoolExecutor(len(sels)) as pool:
        arr = zarr.open_array(tmp_path / "a.zarr", mode="r")
        results = list(pool.map(lambda sel: cp.asnumpy(arr[sel]), sels))
    for sel, result in zip(sels, results, strict=True):
        np.testing.assert_array_equal(result, data[sel])
    assert 0 < opened[1] <= budget
    assert opened[0] == 0


@needs_gpu
@pytest.mark.parametrize("fetch", ["host", "kvikio"])
def test_contiguous_reads_close_files_before_decoding(tmp_path, monkeypatch, fetch):
    """The shard files (and their file descriptor budget) are needed only until they are read."""
    zarr.config.set({"kvikio.min_bytes": 0, "kvikio.fetch": fetch})
    monkeypatch.setattr(_pipeline, "_open_files", budget := _pipeline._FileBudget(64))
    decode, held = _pipeline._decode_contiguous, []

    def spy(*args, **kwargs):
        files = 0
        for fd in Path("/proc/self/fd").iterdir():
            with suppress(OSError):  # (e.g. the one listing them, closed by now)
                files += str(fd.readlink()).startswith(str(tmp_path))
        held.append((budget._used, files))
        return decode(*args, **kwargs)

    monkeypatch.setattr(_pipeline, "_decode_contiguous", spy)
    data = rng.random(4000).astype("float32")
    write(tmp_path / "a.zarr", data, (25,), shards=(1000,))
    np.testing.assert_array_equal(read_gpu(tmp_path / "a.zarr", slice(10, 3990)), data[10:3990])
    assert held
    assert set(held) == {(0, 0)}


@needs_gpu
@pytest.mark.parametrize("fault", ["short", "error"])
@pytest.mark.parametrize("shards", [None, (250,)], ids=["unsharded", "sharded"])
def test_kvikio_read_faults(tmp_path, monkeypatch, fault, shards):
    """A read failing or returning fewer bytes raises, once every other read is done."""
    import kvikio

    zarr.config.set({"kvikio.min_bytes": 0, "kvikio.fetch": "kvikio"})
    events, reads = [], []

    class Future:
        def __init__(self, fut, first):
            self.fut, self.first = fut, first

        def get(self):
            n = self.fut.get()
            events.append("get")
            if self.first and fault == "error":
                msg = "injected"
                raise RuntimeError(msg)
            return n - 1 if self.first else n

    class CuFile(kvikio.CuFile):
        def pread(self, *args, **kwargs):
            reads.append(args)
            return Future(super().pread(*args, **kwargs), first=len(reads) == 1)

        def close(self):
            events.append("close")
            super().close()

    monkeypatch.setattr(kvikio, "CuFile", CuFile)
    data = rng.random(1000).astype("float32")
    write(tmp_path / "a.zarr", data, (50,), shards=shards)
    error, match = (RuntimeError, "injected") if fault == "error" else (OSError, r"read \d+ of")
    with pytest.raises(error, match=match):
        read_gpu(tmp_path / "a.zarr")
    assert events.count("get") == len(reads) == (4 if shards else 20)
    assert "get" not in events[events.index("close") :]


@needs_gpu
def test_release_memory_while_waiting_for_a_codec(monkeypatch):
    """A decode that got the pool `release_memory` drops, but no codec from it, uses the new one."""
    zarr_kvikio.release_memory()
    device = cp.cuda.Device(0)
    values = np.arange(256, dtype=np.uint8)
    src = cp.asarray(np.frombuffer(numcodecs.Zstd().encode(values), np.uint8))
    dst = cp.zeros(256, cp.uint8)
    old = _pipeline._pool(device.id)
    codec = old.get()  # (in use)
    release = threading.Thread(target=zarr_kvikio.release_memory)
    release.start()
    while device.id in _pipeline._pools:
        time.sleep(0.01)
    time.sleep(0.1)  # release_memory waits for the codec in use

    pool = _pipeline._pool
    pools = [old]
    monkeypatch.setattr(_pipeline, "_pool", lambda i: pools.pop() if pools else pool(i))
    with device:
        stream = _pipeline._stream(device.id)
    decode = threading.Thread(
        target=_pipeline._decode_into, args=([src], [dst], [256], stream, device), daemon=True
    )
    decode.start()
    time.sleep(0.1)  # waits for a codec too
    old.put(codec)  # which release_memory takes
    release.join(10)
    decode.join(10)
    assert not decode.is_alive()
    np.testing.assert_array_equal(cp.asnumpy(dst), values)
    zarr_kvikio.release_memory()


@needs_gpu
@pytest.mark.parametrize("compressors", [ZSTD, (BloscCodec(),)], ids=["zstd", "blosc"])
@pytest.mark.parametrize("device", [0, 1])
def test_small_reads_into_strided_out(tmp_path, monkeypatch, compressors, device):
    """Reads decoded on the host (here a column) into an output on any GPU."""
    if device >= cp.cuda.runtime.getDeviceCount():
        pytest.skip("needs two GPUs")
    data = rng.random((1000, 8)).astype("float32")
    write(tmp_path / "a.zarr", data, (100, 8), compressors=compressors)
    with cp.cuda.Device(device):
        buf = cp.zeros((1000, 8), "float32")
        out = gpu.NDBuffer(buf[:, 0])  # (copied if made on another device)
    # the host data goes to the output's device (also where GPUs could reach each other's memory)
    asarray, devices = cp.asarray, []
    monkeypatch.setattr(
        cp, "asarray", lambda *a, **k: devices.append(cp.cuda.Device().id) or asarray(*a, **k)
    )
    with zarr_kvikio.enable():
        arr = zarr.open_array(tmp_path / "a.zarr", mode="r")
        arr.get_basic_selection((slice(None), 3), out=out)
    np.testing.assert_array_equal(cp.asnumpy(buf[:, 0]), data[:, 3])
    assert set(devices) == {device}


@needs_gpu
@pytest.mark.parametrize("limit", [0, 10 << 20], ids=["streamed", "at-once"])
def test_host_fetch_staging(tmp_path, monkeypatch, limit):
    """The pinned staging buffers take at most the limit together.

    A fetch larger than its buffer streams through it, reusing each half of it once its copy to the
    GPU is done.
    """
    monkeypatch.setattr(_pipeline, "_STAGING_STEP_BYTES", 2 << 20)
    monkeypatch.setattr(_pipeline, "_STAGING_LIMIT_BYTES", limit)
    monkeypatch.setattr(_pipeline, "_READ_PART_BYTES", 256 << 10)
    monkeypatch.setattr(_pipeline, "_staging", [])
    monkeypatch.setattr(_pipeline, "_staging_bytes", 0)
    data = rng.integers(0, 256, 5 << 20, dtype=np.uint8)
    path = tmp_path / "f"
    path.write_bytes(data.tobytes())
    streams = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
    device_bufs = cp.zeros((2, (5 << 20) - 200), cp.uint8)
    with streams[0]:
        cp.RawKernel(_SPIN, "spin")((1,), (1,), (np.uint64(200_000_000),))  # delays the copies
    fd = os.open(path, os.O_RDONLY)
    try:
        # two runs (e.g. in two shards), then the other way round: the second fetch reuses the
        # buffer once the first one's copies are done
        a, b = (fd, 1 << 20, 3 << 20), (fd, 100, (2 << 20) - 200)
        _pipeline._fetch_staged([(*a, 0), (*b, 3 << 20)], device_bufs[0], streams[0])
        _pipeline._fetch_staged([(*b, 0), (*a, (2 << 20) - 200)], device_bufs[1], streams[1])
        for stream in streams:
            stream.synchronize()
    finally:
        os.close(fd)
    a_data, b_data = data[1 << 20 : 4 << 20], data[100 : (2 << 20) - 100]
    np.testing.assert_array_equal(cp.asnumpy(device_bufs[0]), np.concatenate([a_data, b_data]))
    np.testing.assert_array_equal(cp.asnumpy(device_bufs[1]), np.concatenate([b_data, a_data]))
    held = (6 << 20) if limit else (2 << 20)  # (grown for the fetch, or the smallest)
    [(staged, _)] = _pipeline._staging  # (kept for later fetches)
    assert staged.nbytes == _pipeline._staging_bytes == held
    assert cp.cuda.runtime.pointerGetAttributes(staged.ctypes.data).type == 1  # pinned
    # a fetch while that buffer is in use gets another one, as large as the limit allows
    taken, other = _pipeline._take_staging(5 << 20), _pipeline._take_staging(5 << 20)
    assert (taken.nbytes, other.nbytes) == (held, max(limit - held, 2 << 20))


@needs_gpu
@pytest.mark.parametrize("fault", [False, True], ids=["clean", "after-a-cuda-error"])
def test_exit_after_gpu_reads(tmp_path, fault):
    """nvCOMP's pinned allocator is reset at exit: one left set to a Python function crashed it.

    Also when releasing the read buffers at exit fails.
    """
    data = rng.random(1 << 16).astype("float32")
    write(tmp_path / "a.zarr", data, (1 << 13,), shards=(1 << 15,))
    script = f"""
import cupy as cp, zarr, zarr_kvikio
with zarr_kvikio.enable():
    assert float(zarr.open_array({str(tmp_path / "a.zarr")!r}, mode="r")[:].sum()) > 0
if {fault}:
    cp.RawKernel({_FAULT!r}, "fault")((1,), (1,), (cp.zeros(1, cp.int32),))
    try:
        cp.cuda.runtime.deviceSynchronize()
    except cp.cuda.runtime.CUDARuntimeError:
        pass
"""
    env = {**os.environ, "ZARR_KVIKIO__MIN_BYTES": "0"}
    proc = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr
    # (Python 3.12 puts a colon after "callback")
    assert bool(re.search("in atexit callback:? <function release_memory", proc.stderr)) == fault


@pytest.mark.parametrize("length,available", [(31, True), (32, False)])
def test_small_or_unsupported_zstd_batches_use_codec(monkeypatch, length, available):
    called = []
    monkeypatch.setattr(_pipeline, "_check_frame_sizes", lambda *args: None)
    monkeypatch.setattr(
        _pipeline._zstd, "batch_api", lambda: (object(), 5300) if available else None
    )
    monkeypatch.setattr(_pipeline, "_decode_into", lambda *args, **kwargs: called.append(args))
    starts = np.arange(length, dtype=np.int64)
    _pipeline._decode_contiguous(
        SimpleNamespace(data=SimpleNamespace(ptr=1000)),
        starts,
        np.ones(length),
        starts + 2000,
        8,
        object(),
        SimpleNamespace(id=0),
    )
    src, dst, sizes, *_ = called.pop()
    assert len(src) == len(dst) == length and sizes == [8] * length
    assert src[-1].__cuda_array_interface__["data"][0] == 1000 + length - 1


@needs_gpu
def test_batched_zstd_reports_frame_errors_and_returns_slot(monkeypatch):
    from zarr_kvikio import _zstd

    device = cp.cuda.Device()
    api = _zstd.batch_api()
    if api is None:
        pytest.skip("needs the nvCOMP 5.2+ or 6.x batched Zstd C API")
    lib, _ = api
    zarr_kvikio.release_memory()
    zarr.config.set({"kvikio.max_decode_bytes": 7 * 256, "kvikio.decoders": 1})
    # Bypass the header check to exercise nvCOMP's reported size for a valid shorter frame.
    # Successful decoding afterwards requires returning the sole slot.
    monkeypatch.setattr(_pipeline, "_check_frame_sizes", lambda *args: None)
    native_decode = lib.nvcompBatchedZstdDecompressAsync

    def launch_with_failure(*args):
        status = native_decode(*args)
        if status == 0:
            statuses_ptr, stream_ptr = args[-2:]
            cp.cuda.runtime.memsetAsync(statuses_ptr, 1, 1, stream_ptr)
        return status

    stream = cp.cuda.Stream(non_blocking=True)
    values = np.arange(256, dtype=np.uint8)
    codec = numcodecs.Zstd()
    compressed = codec.encode(values)
    with stream:
        for short, inject_status, error in (
            (True, False, "Zstd frame 31 decoded to 255 bytes, expected 256"),
            (False, True, "Zstd frame 0 failed with nvCOMP status 1"),
            (False, False, None),
        ):
            monkeypatch.setattr(
                lib,
                "nvcompBatchedZstdDecompressAsync",
                launch_with_failure if inject_status else native_decode,
            )
            frames = [compressed] * 32
            if short:
                frames[-1] = codec.encode(values[:-1])
            sizes = np.array(list(map(len, frames)), np.int64)
            starts = np.cumsum(sizes) - sizes
            stored = cp.asarray(np.frombuffer(b"".join(frames), np.uint8))
            out = cp.empty((len(frames), len(values)), cp.uint8)
            targets = out.data.ptr + np.arange(len(frames)) * len(values)
            args = stored, starts, sizes, targets, len(values), stream, device
            if error is not None:
                with pytest.raises(ValueError, match=error):
                    _pipeline._decode_contiguous(*args)
            else:
                _pipeline._decode_contiguous(*args)
                np.testing.assert_equal(out.get(), np.tile(values, (len(frames), 1)))
    zarr_kvikio.release_memory()


@pytest.mark.parametrize("version", [5300, 6100])
@pytest.mark.parametrize(
    "error,batches,allocations",
    [(MemoryError, [7, 3, 1], [266, 260, 257]), (ValueError, [7], [266])],
)
def test_batched_zstd_workspace_allocation_failure(
    monkeypatch, version, error, batches, allocations
):
    from zarr_kvikio import _zstd

    queries, streams, attempts = [], [], []

    def query_v5(batch, _frame_bytes, _opts, result, _total_bytes):
        queries.append(batch)
        result._obj.value = batch
        return 0

    def query_v6(batch, _frame_bytes, _opts, result, _total_bytes, stream_ptr):
        queries.append(batch)
        streams.append(stream_ptr)
        result._obj.value = batch
        return 0

    def fail(size, _dtype):
        attempts.append(size)
        raise error("workspace unavailable")

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(empty=fail, uint8=np.uint8))
    lib = (
        SimpleNamespace(nvcompBatchedZstdDecompressGetTempSize=query_v6)
        if version >= 6000
        else SimpleNamespace(nvcompBatchedZstdDecompressGetTempSizeAsync=query_v5)
    )
    frames = np.ones(7, np.uintp)
    stream = SimpleNamespace(ptr=0xCAFE)
    with pytest.raises(error, match="workspace unavailable"):
        _zstd.decode((lib, version), frames, frames, frames, 1, len(frames), stream)
    assert queries == batches
    assert attempts == allocations
    if version >= 6000:
        assert streams == [0xCAFE] * len(batches)


@needs_gpu
def test_batched_zstd_decodes_every_frame_after_workspace_retry(monkeypatch):
    from zarr_kvikio import _zstd

    api = _zstd.batch_api()
    if api is None:
        pytest.skip("needs the nvCOMP 5.2+ or 6.x batched Zstd C API")
    lib, _ = api
    elements = 1 << 16
    values = np.arange(7 * elements, dtype=np.uint32).reshape(7, elements).view(np.uint8)
    codec = numcodecs.Zstd(level=19)
    frames = [codec.encode(row) for row in values]
    sizes = np.array(list(map(len, frames)), dtype=np.uintp)
    stored = cp.asarray(np.frombuffer(b"".join(frames), np.uint8))
    sources = stored.data.ptr + sizes.cumsum() - sizes
    out = cp.empty(values.shape, cp.uint8)
    targets = out.data.ptr + np.arange(len(frames), dtype=np.uintp) * values.shape[1]
    allocate = cp.empty
    native_decode = lib.nvcompBatchedZstdDecompressAsync
    attempts, launches = [], []

    def launch(src, sizes, capacities, actual, batch, scratch, workspace_bytes, *args):
        launches.append((batch, workspace_bytes))
        return native_decode(src, sizes, capacities, actual, batch, scratch, workspace_bytes, *args)

    def constrained(shape, dtype=float, *args, **kwargs):
        if dtype == cp.uint8 and isinstance(shape, int):
            attempts.append(shape)
            if len(attempts) == 1:
                raise MemoryError("simulated constrained pool")
        return allocate(shape, dtype, *args, **kwargs)

    monkeypatch.setattr(cp, "empty", constrained)
    monkeypatch.setattr(lib, "nvcompBatchedZstdDecompressAsync", launch)
    _zstd.decode(
        api, sources, sizes, targets, values.shape[1], values.nbytes, cp.cuda.get_current_stream()
    )
    assert len(attempts) == 2
    workspace_bytes = attempts[-1] - 255
    assert launches == [(3, workspace_bytes), (3, workspace_bytes), (1, workspace_bytes)]
    np.testing.assert_array_equal(out.get(), values)


@pytest.mark.parametrize("loader", ["wheel", "libnvcomp.so.6", "libnvcomp.so.5", "missing"])
@pytest.mark.parametrize(
    "version,input_alignment,available",
    [
        (5100, 1, False),
        (5200, 8, False),
        (5200, 1, True),
        (5300, 1, True),
        (6000, 1, True),
        (6100, 1, True),
        (7000, 1, False),
    ],
)
def test_batched_zstd_requires_known_abi_and_unaligned_reads(
    monkeypatch, loader, version, input_alignment, available
):
    from zarr_kvikio import _zstd

    def properties(result):
        result[0] = version
        return 0

    def alignments(opts, result):
        result[:] = [input_alignment, 1, 256]
        return 0

    def temp_size_v5(*args):
        return 0

    def temp_size_v6(*args):
        return 0

    def decompress(*args):
        return 0

    lib = SimpleNamespace(
        nvcompGetProperties=properties,
        nvcompBatchedZstdDecompressGetRequiredAlignments=alignments,
        nvcompBatchedZstdDecompressGetTempSizeAsync=temp_size_v5,
        nvcompBatchedZstdDecompressGetTempSize=temp_size_v6,
        nvcompBatchedZstdDecompressAsync=decompress,
    )
    tried = []
    if loader == "wheel":
        monkeypatch.setitem(
            sys.modules, "nvidia.libnvcomp", SimpleNamespace(load_library=lambda: lib)
        )
    else:

        def fail_import(_name):
            raise ImportError("no wheel loader")

        def cdll(soname):
            tried.append(soname)
            if soname == loader:
                return lib
            raise OSError(f"{soname}: not found")

        monkeypatch.setattr(_zstd.importlib, "import_module", fail_import)
        monkeypatch.setattr(_zstd.ct, "CDLL", cdll)
    # Query the resolver directly without changing cached results for real GPUs.
    result = _zstd.batch_api.__wrapped__()
    if loader == "missing":
        assert result is None
        assert tried == ["libnvcomp.so.6", "libnvcomp.so.5"]
    elif not available:
        assert result is None
    else:
        assert result == (lib, version)
        if version >= 6000:
            assert len(temp_size_v6.argtypes) == 6
            assert not hasattr(temp_size_v5, "argtypes")
        else:
            assert len(temp_size_v5.argtypes) == 5
            assert not hasattr(temp_size_v6, "argtypes")
        assert len(decompress.argtypes) == 11
        if loader == "libnvcomp.so.6":
            assert tried == ["libnvcomp.so.6"]
        elif loader == "libnvcomp.so.5":
            assert tried == ["libnvcomp.so.6", "libnvcomp.so.5"]
