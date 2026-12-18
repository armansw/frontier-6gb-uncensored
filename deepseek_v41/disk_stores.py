"""Row-addressed companion files and a single byte-bounded expert cache."""

from __future__ import annotations

import os
from bisect import bisect_left
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import isqrt
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np


def isprime(n):
    return n >= 2 and all(n % j for j in range(2, isqrt(n) + 1))


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    """The smallest prime above `start` that has not been handed out yet."""
    candidate = start + 1
    while not isprime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Map every token id onto a smaller id space where tokens that normalize alike collapse together.

    N-grams are hashed over these compressed ids, so " The", "the" and "THE" all hash the same way.
    Returns the lookup plus the size of the compressed vocab -- and that size matters beyond bounds
    checking, because every hash multiplier is derived from it.
    """
    from tokenizers import Regex, normalizers

    # a private-use char, so a token that is exactly one space survives Strip() instead of
    # collapsing to the empty string and merging with unrelated tokens
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    # the raw Rust tokenizer, matching what training decodes with (no clean_up_tokenization_spaces)
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # a partial UTF-8 byte token: nothing to normalize, so key it by its raw form
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, tokenizer_vocab_size: int
) -> np.ndarray:
    """One multiplier per (layer, lookback), from a per-layer RNG so layers hash differently.

    Kept odd, and bounded so that `token_id * multiplier` cannot overflow int64.
    """
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0,
            high=multiplier_bound,
            size=(max_ngram_size,),
            dtype=np.int64,
        )
        rows.append(values * 2 + 1)
    return np.stack(rows)


@dataclass(frozen=True)
class EngramLayout:
    """Bucket layout of the n-gram hash tables.

    A position is hashed as `max_ngram_size - 1` n-grams (2-gram .. max_ngram_size-gram), each split
    over `n_heads` heads. Every (n-gram size, head) pair owns its own prime-sized bucket range in the
    layer's table; the primes are drawn in order and never reused, which keeps the ranges disjoint.
    """

    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]  # table rows, per engram layer
    primes: tuple[
        tuple[tuple[int, ...], ...], ...
    ]  # [layer][n-gram size][head] bucket modulus
    n_heads: int
    head_dim: int

    @classmethod
    def from_args(cls, args) -> EngramLayout | None:
        layer_ids = tuple(args.engram_layer_ids)
        if not layer_ids:
            return None
        max_ngram_size, n_heads = args.engram_max_ngram_size, args.engram_n_heads
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(max_ngram_size - 1):
                sizes, current = [], args.engram_vocab_size - 1
                for _ in range(n_heads):
                    current = find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(args.engram_num_embeddings),
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=args.engram_head_dim,
        )


def compressed_token_map(tokenizer=None, cache=None):
    """Read an int array, or build it once from the checkpoint's Rust tokenizer."""
    if isinstance(cache, (str, os.PathLike)):
        path = Path(cache)
        if path.exists():
            cache = np.load(path, allow_pickle=False)
        else:
            cache, _ = build_compressed_token_map(tokenizer)
            with path.open("wb") as f:
                np.save(f, np.asarray(cache, dtype=np.int32))
    elif cache is None:
        if tokenizer is None:
            raise ValueError("Engram needs the tokenizer or a compressed token map")
        cache, _ = build_compressed_token_map(tokenizer)
    return np.asarray(cache, dtype=np.int64)


def _read(fd, size, offset):
    raw = os.pread(fd, size, offset)
    if len(raw) != size:
        raise EOFError(f"short read at {offset}, wanted {size} bytes, got {len(raw)}")
    return raw


def _read_bytearray(fd, size, offset):
    """Read directly into a writable bytearray (zero extra CPU copy for torch.frombuffer)."""
    if hasattr(os, "preadv"):
        buf = bytearray(size)
        mv = memoryview(buf)
        got = 0
        while got < size:
            n = os.preadv(fd, [mv[got:]], offset + got)
            if not n:
                raise EOFError(f"short read at {offset}, wanted {size} bytes, got {got}")
            got += n
        return buf
    return bytearray(_read(fd, size, offset))


def _fadvise(fd, offset, length, advice):
    if hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, offset, length, advice)
        except OSError:
            pass


def _rows(fd, width, indices):
    return b"".join(_read(fd, width, int(i) * width) for i in indices)


def _read_shard(file, view, *, chunk_bytes=64 << 20):
    """Read independent spans of a large shard directly into its final host buffer."""

    def fill(offset):
        stop = min(offset + chunk_bytes, len(view))
        start = offset
        while offset < stop:
            if hasattr(os, "preadv"):
                count = os.preadv(file.fileno(), [view[offset:stop]], offset)
            else:
                count = file.readinto(view[offset:stop])
            if not count:
                raise EOFError(file.name)
            offset += count
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(
                    file.fileno(), start, stop - start, os.POSIX_FADV_DONTNEED
                )
            except OSError:
                pass

    offsets = range(0, len(view), chunk_bytes)
    if len(offsets) <= 1 or not hasattr(os, "preadv"):
        for at in offsets:
            fill(at)
        return
    with ThreadPoolExecutor(max_workers=4) as readers:
        list(readers.map(fill, offsets))


class _Rows:
    def __init__(self, workers):
        self._pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="ds-rows"
        )
        self._lock = Lock()
        self.bytes_read = 0
        self.io_ms = 0.0
        self._fds = []

    def _open(self, path):
        fd = os.open(path, os.O_RDONLY)
        if hasattr(os, "POSIX_FADV_RANDOM"):
            _fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        self._fds.append(fd)
        return fd

    def _account(self, start, size):
        with self._lock:
            self.io_ms += (perf_counter() - start) * 1000
            self.bytes_read += size

    def prefetch(self, ids):
        return self._pool.submit(self.lookup, ids)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._pool.shutdown(wait=True)
        while self._fds:
            os.close(self._fds.pop())

    def __del__(self):
        if hasattr(self, "_fds"):
            self.close()


class DiskEmbedStore(_Rows):
    def __init__(self, path, hidden_size=5120, *, workers=1):
        super().__init__(workers)
        self.path, self.dim = Path(path), hidden_size
        self.fd = self._open(self.path)
        self.vocab, tail = divmod(os.fstat(self.fd).st_size, 2 * self.dim)
        if tail:
            raise ValueError("incomplete BF16 embedding row")


class DiskEngramStore(_Rows):
    """Read a single scale table and one or more row-aligned weight files."""

    def __init__(
        self, directory, layer_id, fmt="fp8", head_dim=256, *, workers=2, read_width=1
    ):
        super().__init__(workers)
        if fmt not in ("fp4", "fp8") or head_dim <= 0 or head_dim % 32:
            raise ValueError("expected fp4 or fp8 rows in groups of 32")
        self.read_width = read_width
        self._readers = (
            ThreadPoolExecutor(max_workers=read_width, thread_name_prefix="ds-engram")
            if read_width > 1
            else None
        )
        self.layer_id, self.fmt, self.dim = layer_id, fmt, head_dim
        self.directory = Path(directory)
        self.w_bytes = head_dim // (2 if fmt == "fp4" else 1)
        self.s_bytes = head_dim // 32
        stem = f"layer_{layer_id}_weight"
        whole = self.directory / f"{stem}.bin"
        parts = set(self.directory.glob(f"{stem}.part*.bin"))
        paths = [self.directory / f"{stem}.part{i}.bin" for i in range(len(parts))]
        if parts and (whole.exists() or set(paths) != parts):
            raise ValueError(
                f"ambiguous or noncontiguous Engram parts for layer {layer_id}"
            )
        self.count = 0
        self._weights = []
        try:
            for path in paths or [whole]:
                fd = self._open(path)
                rows, tail = divmod(os.fstat(fd).st_size, self.w_bytes)
                if tail or not rows:
                    raise ValueError(f"empty or incomplete Engram rows in {path.name}")
                self.count += rows
                self._weights.append((fd, self.count))
            self.w = self._weights[0][0]
            self.s = self._open(self.directory / f"layer_{layer_id}_scale.bin")
            if os.fstat(self.s).st_size != self.count * self.s_bytes:
                raise ValueError(
                    f"inconsistent {fmt} Engram files for layer {layer_id}"
                )
        except Exception:
            self.close()
            raise

    def _weight_rows(self, keys):
        if len(self._weights) == 1:
            return _rows(self.w, self.w_bytes, keys)
        # The lookup sorted the keys. Split once at each file boundary.
        chunks = []
        first = start = 0
        for fd, stop in self._weights:
            last = bisect_left(keys, stop, first)
            if first < last:
                chunks.append(
                    _rows(fd, self.w_bytes, (i - start for i in keys[first:last]))
                )
            first, start = last, stop
        return b"".join(chunks)

    def close(self):
        super().close()
        if getattr(self, "_readers", None) is not None:
            self._readers.shutdown(wait=True)

    def _read_pair(self, keys):
        return self._weight_rows(keys), _rows(self.s, self.s_bytes, keys)

    def _read_batch(self, keys, width):
        start = perf_counter()
        # Deduplicate the complete batch first. Disjoint slices of the sorted
        # key list can be read concurrently, even across weight shards.
        readers = min(self.read_width, width)
        if readers > 1:
            step = (len(keys) + readers - 1) // readers
            chunks = (keys[i : i + step] for i in range(0, len(keys), step))
            parts = list(self._readers.map(self._read_pair, chunks))
            raw, scales = (b"".join(items) for items in zip(*parts))
        else:
            raw, scales = self._read_pair(keys)
        self._account(start, len(raw) + len(scales))
        return raw, scales


class HostExpertLRU:
    """Byte-bounded Tier-2 host RAM expert cache shared across streamed banks."""

    def __init__(self, capacity_bytes: int):
        if capacity_bytes < 0:
            raise ValueError("negative host cache capacity")
        self.capacity_bytes = int(capacity_bytes)
        self.used_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._entries: OrderedDict[tuple, object] = OrderedDict()
        self._sizes: dict[tuple, int] = {}
        self._lock = Lock()

    def get(self, key):
        if self.capacity_bytes <= 0:
            return None
        with self._lock:
            val = self._entries.get(key)
            if val is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return val

    def put(self, key, buf, size: int):
        if self.capacity_bytes <= 0 or size > self.capacity_bytes:
            return
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return
            while self.used_bytes + size > self.capacity_bytes and self._entries:
                old_key, _ = self._entries.popitem(last=False)
                self.used_bytes -= self._sizes.pop(old_key)
                self.evictions += 1
            self._entries[key] = buf
            self._sizes[key] = size
            self.used_bytes += size

    def reset_stats(self):
        with self._lock:
            self.hits = self.misses = self.evictions = 0

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._sizes.clear()
            self.used_bytes = 0
            self.hits = self.misses = self.evictions = 0


class UnifiedExpertLRU:
    """One LRU across layers. Values stay packed and are charged their actual record bytes.

    upload(layer, uint8_tensor) places a record on its consuming device. With host
    backing (full file or bounded HostExpertLRU) the cold traffic counts host transfers
    separately from SSD reads.
    """

    def __init__(
        self,
        cache_bytes,
        *,
        host_ram_cache=False,
        host_cache: HostExpertLRU | None = None,
        tag: str = "single",
        io_workers: int = 16,
        upload=None,
    ):
        if cache_bytes < 0:
            raise ValueError("negative cache capacity")
        self.cache_bytes = int(cache_bytes)
        self.host_cache = host_cache
        self.host_ram_cache = bool(host_ram_cache) and host_cache is None
        self.tag = tag
        self.upload = upload or (lambda layer, x: x)
        self._io_pool = (
            ThreadPoolExecutor(
                max_workers=io_workers, thread_name_prefix=f"ds-expert-{tag}"
            )
            if io_workers > 1
            else None
        )
        self.sources = {}
        # A dense host index makes a hot routed batch one vector gather and
        # one timestamp update. Keep device pointers alive via the object array.
        self.starts = {}
        self.clock = 0
        self.recency = np.empty(0, dtype=np.int64)
        self.entries = np.empty(0, dtype=object)
        self.addresses = np.empty(0, dtype=np.int64)
        self.sizes = np.empty(0, dtype=np.int64)
        self.used_bytes = 0
        self.reset_stats()

    def reset_stats(self):
        self.hits = self.misses = self.evictions = self.cold_bytes = self.ssd_bytes = (
            self.host_hits
        ) = self.tokens = 0

    def clear(self):
        """Evict every cached expert while preserving the registered backing stores."""
        self.entries.fill(None)
        self.recency.fill(np.iinfo(np.int64).max)
        self.addresses.fill(0)
        self.clock = self.used_bytes = 0
        self.reset_stats()

    def register(self, layer_id, source, expert_bytes, count=None):
        if layer_id in self.sources or expert_bytes <= 0:
            raise ValueError("invalid or duplicate expert bank")
        data, size = self._backing(source)
        n, tail = divmod(size, expert_bytes)
        if tail or (count is not None and count != n):
            raise ValueError("expert file length does not match its layout")
        if data is None:
            fd = os.open(source, os.O_RDONLY)
            if hasattr(os, "POSIX_FADV_RANDOM"):
                _fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            backing = fd
        else:
            backing = data
        self.sources[layer_id] = (
            backing,
            expert_bytes,
            n,
        )

        self.starts[layer_id] = len(self.entries)
        self.entries = np.concatenate((self.entries, np.empty(n, dtype=object)))
        self.recency = np.concatenate(
            (self.recency, np.full(n, np.iinfo(np.int64).max))
        )
        self.addresses = np.concatenate((self.addresses, np.zeros(n, dtype=np.int64)))
        self.sizes = np.concatenate((self.sizes, np.full(n, expert_bytes)))

    def _backing(self, source):
        size = os.stat(source).st_size
        if not self.host_ram_cache:
            return None, size
        # Unified memory is shared with Metal. Let the OS reclaim cold pages
        # instead of allocating a second anonymous copy of the entire file.
        return np.memmap(source, mode="r", dtype=np.uint8), size

    def _buffer(self, raw):
        return np.frombuffer(raw, dtype=np.uint8)

    def _read_cold_host(self, layer_id: int, expert_id: int):
        """Fetch raw packed bytes from full host slab, bounded HostExpertLRU, or NVMe SSD."""
        src, size, _ = self.sources[layer_id]
        offset = expert_id * size
        if not isinstance(src, int):
            return src[offset : offset + size], False, True
        key = (self.tag, layer_id, expert_id)
        if self.host_cache is not None:
            cached = self.host_cache.get(key)
            if cached is not None:
                return cached, False, True
        raw = _read_bytearray(src, size, offset)
        if self.host_cache is not None and hasattr(os, "POSIX_FADV_DONTNEED"):
            # Evict duplicate kernel page-cache copy since HostExpertLRU caches it in RAM.
            _fadvise(src, offset, size, os.POSIX_FADV_DONTNEED)
        buf = self._buffer(raw)
        if self.host_cache is not None:
            self.host_cache.put(key, buf, size)
        return buf, True, False

    def _insert_uploaded(self, ix: int, size: int, value, protected=None):
        if size <= self.cache_bytes and self.cache_bytes > 0:
            while self.used_bytes + size > self.cache_bytes:
                if protected is not None and len(protected):
                    saved = self.recency[protected].copy()
                    self.recency[protected] = np.iinfo(np.int64).max
                    oldest = int(self.recency.argmin())
                    self.recency[protected] = saved
                    if self.entries[oldest] is None:
                        oldest = int(self.recency.argmin())
                else:
                    oldest = int(self.recency.argmin())
                if self.entries[oldest] is None:
                    break
                self.used_bytes -= int(self.sizes[oldest])
                self.recency[oldest] = np.iinfo(np.int64).max
                self.entries[oldest] = None
                self.addresses[oldest] = 0
                self.evictions += 1
            if self.used_bytes + size <= self.cache_bytes:
                self.entries[ix] = value
                self.clock += 1
                self.recency[ix] = self.clock - 1
                if hasattr(value, "data_ptr"):
                    self.addresses[ix] = value.data_ptr()
                self.used_bytes += size

    def get(self, layer_id, expert_id):
        _, size, count = self.sources[layer_id]
        if not 0 <= expert_id < count:
            raise IndexError((layer_id, expert_id))
        ix = self.starts[layer_id] + expert_id
        if self.entries[ix] is not None:
            self.clock += 1
            self.hits += 1
            self.recency[ix] = self.clock - 1
            return self.entries[ix]
        buf, from_ssd, from_host = self._read_cold_host(layer_id, expert_id)
        if from_ssd:
            self.ssd_bytes += size
        if from_host:
            self.host_hits += 1
        self.cold_bytes += size
        self.misses += 1
        value = self.upload(layer_id, buf)
        self._insert_uploaded(ix, size, value)
        return value

    @property
    def hit_rate(self):
        return self.hits / max(1, self.hits + self.misses)

    @property
    def cold_bytes_per_token(self):
        return self.cold_bytes / max(1, self.tokens)

    def close(self):
        if getattr(self, "_io_pool", None) is not None:
            self._io_pool.shutdown(wait=True)
            self._io_pool = None
        for src, _, _ in self.sources.values():
            if isinstance(src, int):
                os.close(src)
        self.sources.clear()
        self.starts.clear()
        self.entries.fill(None)
        self.recency.fill(np.iinfo(np.int64).max)
        self.addresses.fill(0)
        self.used_bytes = 0

    def __del__(self):
        if hasattr(self, "sources"):
            self.close()
