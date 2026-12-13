"""FEMNIST by writer for the randomized-inclusion runner (CIA roadmap v6, item 10): natural feature skew.

Clients are writers. ``partition_seed`` fixes which writers are in the federation: among the writers with at least
``MIN_RECORDS`` images, a seeded permutation puts the first ``clients`` writers in the 48 slots (slot order = permutation order)
and the next ``HELDOUT_WRITERS`` writers aside as the server's data (validation and final test, never seen by a client).
Each client's train/test split is stratified by character as for the other datasets.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset

from experiments.reproduce.dataset.common import grayscale_image_transform, load_hf_dataset_cached
from metricdp_pytorch.utils.data import (
    RecordImageDataset, cap_indices, labels_from_records, make_indexed_loader,
)
from metricdp_pytorch.utils.split_data import split_stratified

DATASET_ID = "flwrlabs/femnist"
MIN_RECORDS = 60
HELDOUT_WRITERS = 150
IMAGE_SIZE = (28, 28)
LAYOUT_DIR = Path(__file__).resolve().parent
_TRANSFORM = grayscale_image_transform(IMAGE_SIZE)


@lru_cache(maxsize=4)
def writer_layout(writers: tuple, clients: int, seed: int, min_records: int = MIN_RECORDS, heldout: int = HELDOUT_WRITERS):
    """``(client index tuples, held-out index tuple)`` into the dataset; deterministic in ``seed``."""
    names, inverse, counts = np.unique(np.asarray(writers), return_inverse=True, return_counts=True)
    eligible = np.flatnonzero(counts >= min_records)
    order = np.random.default_rng(seed).permutation(eligible)
    if len(order) < clients + heldout:
        raise ValueError(f"only {len(order)} eligible writers for {clients} clients and {heldout} held out")
    by_writer = {int(k): np.flatnonzero(inverse == k) for k in order[:clients + heldout]}
    parts = tuple(tuple(by_writer[int(k)].tolist()) for k in order[:clients])
    held = tuple(np.concatenate([by_writer[int(k)] for k in order[clients:clients + heldout]]).tolist())
    return parts, held


_PROCESS_CACHE: dict = {}  # per process: the dataset and its character labels are loaded once, not on every client call


def _cached(key, build):
    """Process-level cache (CIA v6 item 10 speed-up; the loaded values are identical, only reloading is avoided)."""
    if key not in _PROCESS_CACHE:
        _PROCESS_CACHE[key] = build()
    return _PROCESS_CACHE[key]


class FemnistByWriter:
    """Writer-partitioned FEMNIST; the canonical module of ``partition_profile`` ``dataset = "femnist"``."""

    def __init__(self, partition_seed=None, cache_dir=None, train_fraction=0.8):
        self.partition_seed = 42 if partition_seed is None else partition_seed
        self.cache_dir = cache_dir
        self.train_fraction = train_fraction
        self._dataset = None

    @property
    def dataset(self):
        if self._dataset is None:
            self._dataset = _cached(("dataset", str(self.cache_dir)),
                                    lambda: load_hf_dataset_cached(DATASET_ID, self.cache_dir, loader=load_dataset))
        return self._dataset

    def _labels(self, split):
        return _cached(("labels", str(self.cache_dir)), lambda: labels_from_records(split, "character"))

    def _layout(self, clients):
        """The committed layout file when present (reading the 814k-row writer column in every client process is slow)."""
        path = LAYOUT_DIR / f"layout_seed{self.partition_seed}_clients{clients}.json"
        if path.exists():
            def read():
                data = json.loads(path.read_text())
                return tuple(tuple(p) for p in data["parts"]), tuple(data["held"])
            return _cached(("layout", str(path)), read)
        return writer_layout(tuple(self.dataset["train"]["writer_id"]), clients, self.partition_seed)

    def client_loaders(self, partition_id, *, num_partitions, partition_mode, batch_size, seed, partition_profile="auto",
                       client_weights=None, dirichlet_alpha=None, max_samples=0):
        del dirichlet_alpha
        if partition_mode != "non-iid" or client_weights is not None:
            raise ValueError("This experiment requires the writer partition (non-iid) without weights")
        split = self.dataset["train"]
        labels = self._labels(split)
        selected = cap_indices(self._layout(num_partitions)[0][partition_id], max_samples)
        train, test = split_stratified(labels, selected, self.train_fraction, seed=self.partition_seed + partition_id)
        data = RecordImageDataset(split, transform=_TRANSFORM, label_column="character")
        return tuple(make_indexed_loader(data, indices, batch_size=batch_size, shuffle=augment, seed=seed + partition_id)
                     for indices, augment in ((train, True), (test, False)))

    def server_loaders(self, *, batch_size, seed, max_samples=0):
        split = self.dataset["train"]
        held = list(self._layout(48)[1])
        labels = self._labels(split)
        data = RecordImageDataset(split, transform=_TRANSFORM, label_column="character")
        validation, test = split_stratified(labels, held, 0.5, seed=self.partition_seed)
        if max_samples:
            validation, test = validation[:max_samples], test[:max_samples]
        return tuple(make_indexed_loader(data, idx, batch_size=batch_size, shuffle=flag, seed=self.partition_seed)
                     for idx, flag in ((validation, True), (test, False)))


def base_module(partition_seed=None, cache_dir=None):
    return FemnistByWriter(partition_seed=partition_seed, cache_dir=cache_dir)


def partition_summary(clients=48, seed=42):
    split = load_hf_dataset_cached(DATASET_ID, None, loader=load_dataset)["train"]
    parts, held = writer_layout(tuple(split["writer_id"]), clients, seed)
    return {"clients": [{"target": t, "records": len(p)} for t, p in enumerate(parts)], "heldout_records": len(held)}


def write_layout(clients=48, seed=42):
    """Compute and commit the layout (run once): ``python -m results.cia_v6.femnist.data``."""
    split = load_hf_dataset_cached(DATASET_ID, None, loader=load_dataset)["train"]
    parts, held = writer_layout(tuple(split["writer_id"]), clients, seed)
    path = LAYOUT_DIR / f"layout_seed{seed}_clients{clients}.json"
    path.write_text(json.dumps({"parts": [list(p) for p in parts], "held": list(held), "min_records": MIN_RECORDS,
                                "heldout_writers": HELDOUT_WRITERS}) + "\n")
    return path


if __name__ == "__main__":
    print(write_layout())
