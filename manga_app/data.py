"""Streaming Hugging Face dataset with an in-RAM cache."""

from __future__ import annotations

import io
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

from .config import HF_DATASET, HF_ROWS_API, HF_ROWS_PAGE_SIZE, IMAGE_SIZE
from .imaging import BICUBIC, pil_to_tensor

ImageFile.LOAD_TRUNCATED_IMAGES = True

DATASET_SOURCES = ("streaming", "rows_api")


class DependencyError(RuntimeError):
    """Raised when an optional package needed for training/evaluation is missing."""


def load_streaming_dataset(dataset_name: str = HF_DATASET):
    """Load the Hugging Face dataset in streaming mode.

    The ``datasets`` package is imported lazily so the inference-only parts of
    the app can run without it.
    """
    try:
        from datasets import load_dataset
    except Exception as exc:  # pragma: no cover - depends on environment
        raise DependencyError(
            "The 'datasets' package is required for training/evaluation. "
            "Install app requirements first: pip install -r requirements-app.txt"
        ) from exc
    return load_dataset(dataset_name, split="train", streaming=True)


def _download_image(url: str, timeout: float = 30.0) -> Image.Image:
    """Download one image URL and return a decoded RGB PIL image (with retries)."""
    try:
        import requests
    except Exception as exc:  # pragma: no cover - depends on environment
        raise DependencyError(
            "The 'requests' package is required for the rows API data source."
        ) from exc

    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            response = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "manga-colorization-studio/1.0"},
            )
            response.raise_for_status()
            image = Image.open(io.BytesIO(response.content))
            image.load()
            return image.convert("RGB")
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.5)
    raise RuntimeError(f"Image download failed: {type(last_exc).__name__}: {last_exc}")


class HFRowsAPIStream:
    """Iterable dataset backed by the Hugging Face datasets-server *rows* API.

    The standard streaming loader has to download a ~500 MB parquet shard
    before yielding its first sample, which is very slow on small connections.
    The rows API returns small JSON pages with signed image URLs instead, so a
    small Quick-test cache (or local evaluation sample) is ready in seconds.

    Rows come in random contiguous windows (seeded) and are never repeated
    until the whole dataset has been consumed, so calling ``fill_cache()``
    again pulls fresh images. Each window costs one API request plus image
    downloads (run concurrently).
    """

    def __init__(
        self,
        dataset_name: str = HF_DATASET,
        split: str = "train",
        config: str = "default",
        seed: int = 0,
        timeout: float = 30.0,
        page_size: int = HF_ROWS_PAGE_SIZE,
        api_url: str = HF_ROWS_API,
        max_workers: int = 8,
    ):
        if not 1 <= int(page_size) <= 100:
            raise ValueError("page_size must be between 1 and 100")
        self.dataset_name = dataset_name
        self.split = split
        self.config = config
        self.rng = random.Random(int(seed))
        self.timeout = float(timeout)
        self.page_size = int(page_size)
        self.api_url = api_url
        self.max_workers = max(1, int(max_workers))
        self.total_rows: int | None = None
        self.seen_offsets: set[int] = set()
        self.pages_fetched = 0
        self._buffer: deque[dict] = deque()

    def __iter__(self):
        return self

    def __next__(self):
        if not self._buffer:
            self._buffer.extend(self._fetch_page_examples())
        return self._buffer.popleft()

    def _fetch_rows_page(self, offset: int, length: int) -> list[dict]:
        try:
            import requests
        except Exception as exc:  # pragma: no cover - depends on environment
            raise DependencyError(
                "The 'requests' package is required for the rows API data source."
            ) from exc

        params = {
            "dataset": self.dataset_name,
            "config": self.config,
            "split": self.split,
            "offset": int(offset),
            "length": int(length),
        }
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                response = requests.get(
                    self.api_url,
                    params=params,
                    timeout=self.timeout,
                    headers={"User-Agent": "manga-colorization-studio/1.0"},
                )
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict) or "rows" not in data:
                    raise ValueError("Unexpected response from the rows API")
                total = data.get("num_rows_total")
                if total:
                    self.total_rows = int(total)
                return list(data.get("rows") or [])
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(
            f"Rows API request failed: {type(last_exc).__name__}: {last_exc}"
        )

    def _pick_window(self) -> tuple[int, int, set[int]]:
        if self.total_rows is None:
            self._fetch_rows_page(0, 1)
            if not self.total_rows:
                raise RuntimeError("Rows API did not report num_rows_total")
        total = self.total_rows
        length = min(self.page_size, total)

        for _ in range(60):
            if len(self.seen_offsets) >= total:
                self.seen_offsets.clear()
            start = self.rng.randrange(0, total - length + 1)
            offsets = {i for i in range(start, start + length) if i not in self.seen_offsets}
            if offsets:
                self.seen_offsets.update(offsets)
                return start, length, offsets

        # Extremely unlikely fallback: only a few unseen rows remain.
        unseen = [i for i in range(total) if i not in self.seen_offsets]
        if not unseen:
            self.seen_offsets.clear()
            unseen = list(range(min(length, total)))
        start = unseen[0]
        length = min(self.page_size, total - start)
        offsets = set(range(start, start + length))
        self.seen_offsets.update(offsets)
        return start, length, offsets

    @staticmethod
    def _row_to_example(row: dict, timeout: float) -> dict:
        bw_url = row["bw_image"]["src"]
        color_url = row["color_image"]["src"]
        bw = _download_image(bw_url, timeout=timeout)
        color = _download_image(color_url, timeout=timeout)
        return {
            "bw_image": bw,
            "color_image": color,
            "title": row.get("title"),
            "tags": row.get("tags"),
        }

    def _fetch_page_examples(self) -> list[dict]:
        start, length, wanted = self._pick_window()
        raw_rows = self._fetch_rows_page(start, length)
        if not raw_rows:
            raise RuntimeError("Rows API returned an empty page")

        by_idx: dict[int, dict] = {}
        for item in raw_rows:
            row = item.get("row") or {}
            idx = item.get("row_idx")
            if idx is None or not row:
                continue
            idx = int(idx)
            if idx in wanted:
                by_idx[idx] = row

        rows = [by_idx[idx] for idx in sorted(by_idx)]
        if not rows:
            raise RuntimeError("Rows API returned no usable rows for the requested window")

        examples: list[dict] = []
        errors: list[Exception] = []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(rows))) as pool:
            futures = [pool.submit(self._row_to_example, row, self.timeout) for row in rows]
            for future in futures:
                try:
                    examples.append(future.result())
                except Exception as exc:  # skip one bad pair, keep the rest
                    errors.append(exc)

        if not examples:
            first = errors[0] if errors else "unknown error"
            raise RuntimeError(f"Could not download images from the rows API: {first}")
        self.pages_fetched += 1
        return examples


def _as_pil(value):
    """Convert the various Hugging Face image representations to a PIL image."""
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value))
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"]))
        if value.get("path") is not None:
            return Image.open(value["path"])
    if hasattr(value, "convert"):
        return value
    raise TypeError(f"Unsupported image type: {type(value)}")


class MangaColorizationDataset(Dataset):
    """Wrap a streaming HF dataset with a cache of resized (B&W, color) pairs."""

    def __init__(
        self,
        hf_streaming_dataset,
        image_size: int = IMAGE_SIZE,
        transform=None,
        cache_size: int = 1000,
        seed: int = 0,
        progress_callback=None,
    ):
        if cache_size <= 0:
            raise ValueError("cache_size must be greater than zero")
        self.ds = hf_streaming_dataset
        self.it = iter(self.ds)
        self.image_size = int(image_size)
        self.transform = transform
        self.cache_size = int(cache_size)
        self.rng = random.Random(seed)
        self.progress_callback = progress_callback
        self.cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.skipped = 0

    def _next_example(self):
        try:
            return next(self.it)
        except StopIteration:
            self.it = iter(self.ds)
            return next(self.it)

    def _notify(self, force: bool = False) -> None:
        if self.progress_callback is None:
            return
        filled = len(self.cache)
        if force or filled <= 3 or filled % 5 == 0:
            try:
                self.progress_callback(filled, self.cache_size, self.skipped)
            except Exception:
                # Never let a UI callback break data loading.
                pass

    def fill_cache(self, verbose: bool = False) -> None:
        """Fill the RAM cache with fresh examples from the stream."""
        self.cache = []
        skipped = 0
        consecutive_skips = 0
        self._notify(force=True)
        while len(self.cache) < self.cache_size:
            example = self._next_example()
            try:
                bw_img = _as_pil(example["bw_image"]).convert("RGB")
                color_img = _as_pil(example["color_image"]).convert("RGB")
                size = (self.image_size, self.image_size)
                bw_img = bw_img.resize(size, resample=BICUBIC)
                color_img = color_img.resize(size, resample=BICUBIC)

                if self.transform is not None:
                    bw = self.transform(bw_img)
                    color = self.transform(color_img)
                else:
                    bw = pil_to_tensor(bw_img)
                    color = pil_to_tensor(color_img)

                self.cache.append((bw, color))
                consecutive_skips = 0
                self._notify()
            except Exception as exc:  # corrupt or truncated files are skipped
                skipped += 1
                consecutive_skips += 1
                if verbose and skipped % 25 == 0:
                    print(f"Skipped {skipped} samples. Latest error: {type(exc).__name__}: {exc}")
                if consecutive_skips >= 25:
                    raise RuntimeError(
                        "Too many consecutive unreadable samples "
                        f"({consecutive_skips}). Last error: {type(exc).__name__}: {exc}"
                    ) from exc

        self.skipped = skipped
        self.rng.shuffle(self.cache)
        self._notify(force=True)
        if verbose:
            print(f"Cache filled: {len(self.cache)} pairs (skipped {skipped}).")

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, idx: int):
        if not self.cache:
            raise RuntimeError("Cache is empty - call fill_cache() before using the dataset.")
        return self.cache[idx]


def make_loader(
    dataset,
    batch_size: int = 16,
    shuffle: bool = True,
    device: torch.device | None = None,
    drop_last: bool | None = None,
):
    """Create a DataLoader; uses num_workers=0 because the cache is already in RAM."""
    if drop_last is None:
        # BatchNorm cannot train on a trailing batch of size 1.
        drop_last = shuffle and len(dataset) > batch_size and (len(dataset) % batch_size == 1)
    pin_memory = bool(device is not None and device.type == "cuda")
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def build_dataset(
    dataset_name: str = HF_DATASET,
    image_size: int = IMAGE_SIZE,
    cache_size: int = 1000,
    seed: int = 0,
    progress_callback=None,
    stream=None,
    source: str = "streaming",
) -> MangaColorizationDataset:
    """Load a fresh stream, build the dataset wrapper and fill its RAM cache.

    ``source='rows_api'`` uses the lightweight Hugging Face rows API (good for
    Quick tests / local CPU evaluation). ``source='streaming'`` uses the
    classic ``datasets`` streaming loader, exactly like the notebooks.
    """
    if stream is None:
        key = str(source).lower().replace("-", "_")
        if key in ("rows_api", "rows", "api"):
            stream = HFRowsAPIStream(dataset_name=dataset_name, seed=seed)
        elif key in ("streaming", "hf_streaming"):
            stream = load_streaming_dataset(dataset_name)
        else:
            raise ValueError(f"Unknown dataset source: {source!r}")
    dataset = MangaColorizationDataset(
        stream,
        image_size=image_size,
        cache_size=cache_size,
        seed=seed,
        progress_callback=progress_callback,
    )
    dataset.fill_cache(verbose=False)
    return dataset
