import json
import math
import os
from datetime import datetime
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np


DEFAULT_TARGET_CHUNK_MB = 1024
DEFAULT_MIN_CHUNK_DAYS = 1
METADATA_FILENAME = "metadata.json"
CHUNK_FILENAME_TEMPLATE = "chunk_{start:06d}_{end:06d}.npy"


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def chunk_dir_from_base_npy(base_npy_path: str) -> str:
    root, ext = os.path.splitext(base_npy_path)
    if ext.lower() != ".npy":
        raise ValueError(
            f"Expected a .npy path for comp_mtx artifact; got '{base_npy_path}'"
        )
    return root + "__chunks"


def metadata_path_from_chunk_dir(chunk_dir: str) -> str:
    return os.path.join(chunk_dir, METADATA_FILENAME)


def compute_chunk_days(
    full_shape: Sequence[int],
    stride: int,
    target_chunk_mb: int = DEFAULT_TARGET_CHUNK_MB,
    min_chunk_days: int = DEFAULT_MIN_CHUNK_DAYS,
    dtype: Union[str, np.dtype] = np.float32,
) -> int:
    """
    Compute chunk length in trading days using a stride-first rule with
    memory-budget safety capping.
    """
    if len(full_shape) != 3:
        raise ValueError(
            f"full_shape must have length 3 for comp_mtx; got {full_shape}"
        )

    _, n_rows, n_cols = [int(x) for x in full_shape]
    stride = max(int(stride), 1)
    min_chunk_days = max(int(min_chunk_days), 1)
    dtype = np.dtype(dtype)

    chunk_days = max(stride, min_chunk_days)
    if target_chunk_mb is None or int(target_chunk_mb) <= 0:
        return chunk_days

    bytes_per_day = n_rows * n_cols * dtype.itemsize
    if bytes_per_day <= 0:
        return chunk_days

    max_days_by_budget = max(
        min_chunk_days,
        int((int(target_chunk_mb) * 1024 * 1024) // bytes_per_day),
    )
    return max(min_chunk_days, min(chunk_days, max_days_by_budget))


def detect_comp_mtx_artifact(path: str) -> Dict[str, str]:
    """
    Detect whether a comp_mtx artifact is stored as a single .npy file or as
    a chunk directory with metadata.

    Detection rule:
    - If the provided path is a chunk directory containing metadata.json, use it.
    - Else if the provided path is a .npy path and a sibling chunk directory
      exists, prefer the chunked artifact.
    - Else if the provided path is an existing .npy file, use the single-file
      artifact.
    """
    normalized_path = os.path.normpath(path)

    if os.path.isdir(normalized_path):
        metadata_path = metadata_path_from_chunk_dir(normalized_path)
        if os.path.exists(metadata_path):
            return {
                "kind": "chunked",
                "path": normalized_path,
                "metadata_path": metadata_path,
            }
        raise FileNotFoundError(
            f"Directory '{normalized_path}' exists, but no '{METADATA_FILENAME}' "
            "was found inside it."
        )

    if normalized_path.lower().endswith(".npy"):
        chunk_dir = chunk_dir_from_base_npy(normalized_path)
        metadata_path = metadata_path_from_chunk_dir(chunk_dir)
        if os.path.exists(metadata_path):
            return {
                "kind": "chunked",
                "path": chunk_dir,
                "metadata_path": metadata_path,
            }
        if os.path.exists(normalized_path):
            return {"kind": "single", "path": normalized_path}

    raise FileNotFoundError(
        f"Could not find comp_mtx artifact for path '{path}' as either a single "
        ".npy file or a chunk directory with metadata."
    )


class ChunkedCompMtxWriter:
    def __init__(
        self,
        base_npy_path: str,
        full_shape: Sequence[int],
        chunk_days: int,
        dtype: Union[str, np.dtype] = np.float32,
        metadata_extra: Optional[Dict[str, Any]] = None,
    ):
        self.base_npy_path = os.path.normpath(base_npy_path)
        self.chunk_dir = chunk_dir_from_base_npy(self.base_npy_path)
        self.metadata_path = metadata_path_from_chunk_dir(self.chunk_dir)
        self.full_shape = tuple(int(x) for x in full_shape)
        self.dtype = np.dtype(dtype)
        self.chunk_days = max(int(chunk_days), 1)
        self.metadata_extra = dict(metadata_extra or {})
        self._written_chunk_indices = set()

        if len(self.full_shape) != 3:
            raise ValueError(
                f"full_shape must be length 3 for comp_mtx; got {self.full_shape}"
            )

        os.makedirs(self.chunk_dir, exist_ok=True)
        self.chunks = self._build_chunks()
        self._write_metadata(status="writing")

    def _build_chunks(self):
        total_days = self.full_shape[0]
        num_chunks = int(math.ceil(total_days / self.chunk_days))
        chunks = []
        for chunk_idx in range(num_chunks):
            start = chunk_idx * self.chunk_days
            end = min(start + self.chunk_days, total_days)
            chunks.append(
                {
                    "index": chunk_idx,
                    "start": start,
                    "end": end,
                    "filename": CHUNK_FILENAME_TEMPLATE.format(start=start, end=end),
                }
            )
        return chunks

    def _chunk_filepath(self, chunk_idx: int) -> str:
        return os.path.join(self.chunk_dir, self.chunks[chunk_idx]["filename"])

    def _write_metadata(self, status: str) -> None:
        metadata = {
            "version": 1,
            "artifact": "comp_mtx",
            "base_npy_path": self.base_npy_path,
            "chunk_dir": self.chunk_dir,
            "shape_full": list(self.full_shape),
            "dtype": self.dtype.name,
            "chunk_days": self.chunk_days,
            "num_chunks": len(self.chunks),
            "expected_num_chunks": len(self.chunks),
            "written_num_chunks": len(self._written_chunk_indices),
            "status": status,
            "created_at": self.metadata_extra.get("created_at", _now_str()),
            "completed_at": _now_str() if status == "complete" else None,
            "chunks": self.chunks,
            "extra": self.metadata_extra,
        }
        with open(self.metadata_path, "w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, indent=2)

    def _open_chunk_memmap(self, chunk_idx: int):
        chunk = self.chunks[chunk_idx]
        filepath = self._chunk_filepath(chunk_idx)
        chunk_shape = (
            chunk["end"] - chunk["start"],
            self.full_shape[1],
            self.full_shape[2],
        )
        if os.path.exists(filepath):
            return np.lib.format.open_memmap(
                filepath, mode="r+", dtype=self.dtype, shape=chunk_shape
            )

        memmap = np.lib.format.open_memmap(
            filepath, mode="w+", dtype=self.dtype, shape=chunk_shape
        )
        memmap[:] = 0
        memmap.flush()
        self._written_chunk_indices.add(chunk_idx)
        self._write_metadata(status="writing")
        return memmap

    def write_time_slice(self, start_idx: int, values: np.ndarray) -> None:
        start_idx = int(start_idx)
        values = np.asarray(values, dtype=self.dtype)
        if values.ndim != 3:
            raise ValueError(
                f"Expected a 3D comp_mtx slice to write; got shape {values.shape}"
            )
        if values.shape[1:] != self.full_shape[1:]:
            raise ValueError(
                "Comp_mtx slice has incompatible non-time dimensions: "
                f"{values.shape[1:]} vs {self.full_shape[1:]}"
            )

        end_idx = start_idx + values.shape[0]
        if start_idx < 0 or end_idx > self.full_shape[0]:
            raise ValueError(
                f"Comp_mtx write slice [{start_idx}, {end_idx}) is outside "
                f"full shape {self.full_shape}"
            )

        source_offset = 0
        current_idx = start_idx
        while current_idx < end_idx:
            chunk_idx = current_idx // self.chunk_days
            chunk = self.chunks[chunk_idx]
            local_start = current_idx - chunk["start"]
            local_end = min(end_idx, chunk["end"]) - chunk["start"]
            take = local_end - local_start
            memmap = self._open_chunk_memmap(chunk_idx)
            memmap[local_start:local_end] = values[source_offset : source_offset + take]
            memmap.flush()
            current_idx += take
            source_offset += take

    def write_block_time_slice(
        self,
        start_idx: int,
        row_indices: np.ndarray,
        col_indices: np.ndarray,
        values: np.ndarray,
    ) -> None:
        start_idx = int(start_idx)
        row_indices = np.asarray(row_indices, dtype=np.int64)
        col_indices = np.asarray(col_indices, dtype=np.int64)
        values = np.asarray(values, dtype=self.dtype)

        if values.ndim != 3:
            raise ValueError(
                f"Expected a 3D comp_mtx block to write; got shape {values.shape}"
            )
        if values.shape[1] != len(row_indices) or values.shape[2] != len(col_indices):
            raise ValueError(
                "Comp_mtx block shape does not match row/col index lengths: "
                f"{values.shape} vs ({len(row_indices)}, {len(col_indices)})"
            )
        if np.any(row_indices < 0) or np.any(row_indices >= self.full_shape[1]):
            raise ValueError("Row indices for comp_mtx block are out of bounds")
        if np.any(col_indices < 0) or np.any(col_indices >= self.full_shape[2]):
            raise ValueError("Column indices for comp_mtx block are out of bounds")

        end_idx = start_idx + values.shape[0]
        if start_idx < 0 or end_idx > self.full_shape[0]:
            raise ValueError(
                f"Comp_mtx block write slice [{start_idx}, {end_idx}) is outside "
                f"full shape {self.full_shape}"
            )

        source_offset = 0
        current_idx = start_idx
        while current_idx < end_idx:
            chunk_idx = current_idx // self.chunk_days
            chunk = self.chunks[chunk_idx]
            local_start = current_idx - chunk["start"]
            local_end = min(end_idx, chunk["end"]) - chunk["start"]
            take = local_end - local_start
            memmap = self._open_chunk_memmap(chunk_idx)
            time_indices = np.arange(local_start, local_end, dtype=np.int64)
            memmap[np.ix_(time_indices, row_indices, col_indices)] = values[
                source_offset : source_offset + take
            ]
            memmap.flush()
            current_idx += take
            source_offset += take

    def finalize(self) -> None:
        missing_files = [
            self._chunk_filepath(chunk["index"])
            for chunk in self.chunks
            if not os.path.exists(self._chunk_filepath(chunk["index"]))
        ]
        if missing_files:
            raise FileNotFoundError(
                "Cannot finalize chunked comp_mtx because some chunk files are "
                f"missing: {missing_files[:3]}"
                + (" ..." if len(missing_files) > 3 else "")
            )
        self._write_metadata(status="complete")


class ChunkedCompMtxReader:
    def __init__(
        self,
        artifact_path: str,
        row_indices: Optional[np.ndarray] = None,
        col_indices: Optional[np.ndarray] = None,
        time_start: Optional[int] = None,
        time_end: Optional[int] = None,
    ):
        artifact = detect_comp_mtx_artifact(artifact_path)
        if artifact["kind"] != "chunked":
            raise ValueError(
                f"ChunkedCompMtxReader expected a chunked artifact; got {artifact}"
            )

        self.chunk_dir = artifact["path"]
        self.metadata_path = artifact["metadata_path"]
        with open(self.metadata_path, "r", encoding="utf-8") as metadata_file:
            self.metadata = json.load(metadata_file)

        if self.metadata.get("status") != "complete":
            raise ValueError(
                f"Chunked comp_mtx metadata at '{self.metadata_path}' is not "
                f"complete (status={self.metadata.get('status')})."
            )

        self.shape_full = tuple(int(x) for x in self.metadata["shape_full"])
        self.dtype = np.dtype(self.metadata["dtype"])
        self.chunk_days = int(self.metadata["chunk_days"])
        self.chunks = list(self.metadata["chunks"])
        self._time_start = 0 if time_start is None else int(time_start)
        self._time_end = self.shape_full[0] if time_end is None else int(time_end)
        if (
            self._time_start < 0
            or self._time_end < self._time_start
            or self._time_end > self.shape_full[0]
        ):
            raise ValueError(
                f"Requested comp_mtx time window [{self._time_start}, {self._time_end}) "
                f"is outside full shape {self.shape_full}"
            )
        self._row_indices = (
            np.arange(self.shape_full[1], dtype=np.int64)
            if row_indices is None
            else np.asarray(row_indices, dtype=np.int64)
        )
        self._col_indices = (
            np.arange(self.shape_full[2], dtype=np.int64)
            if col_indices is None
            else np.asarray(col_indices, dtype=np.int64)
        )

    @property
    def shape(self):
        return (
            self._time_end - self._time_start,
            len(self._row_indices),
            len(self._col_indices),
        )

    def _clone(
        self,
        row_indices: Optional[np.ndarray] = None,
        col_indices: Optional[np.ndarray] = None,
        time_start: Optional[int] = None,
        time_end: Optional[int] = None,
    ) -> "ChunkedCompMtxReader":
        return ChunkedCompMtxReader(
            artifact_path=self.chunk_dir,
            row_indices=self._row_indices if row_indices is None else row_indices,
            col_indices=self._col_indices if col_indices is None else col_indices,
            time_start=self._time_start if time_start is None else time_start,
            time_end=self._time_end if time_end is None else time_end,
        )

    @staticmethod
    def _normalize_indexer(
        indexer: Union[slice, Sequence[int], np.ndarray],
        current_size: int,
    ) -> np.ndarray:
        if isinstance(indexer, slice):
            return np.arange(current_size, dtype=np.int64)[indexer]

        index_array = np.asarray(indexer)
        if index_array.dtype == bool:
            if index_array.size != current_size:
                raise ValueError(
                    f"Boolean indexer length {index_array.size} does not match "
                    f"current axis length {current_size}"
                )
            return np.flatnonzero(index_array).astype(np.int64)

        return index_array.astype(np.int64)

    def filter_rows(
        self, indexer: Union[slice, Sequence[int], np.ndarray]
    ) -> "ChunkedCompMtxReader":
        local_indices = self._normalize_indexer(indexer, len(self._row_indices))
        return self._clone(row_indices=self._row_indices[local_indices])

    def filter_cols(
        self, indexer: Union[slice, Sequence[int], np.ndarray]
    ) -> "ChunkedCompMtxReader":
        local_indices = self._normalize_indexer(indexer, len(self._col_indices))
        return self._clone(col_indices=self._col_indices[local_indices])

    def window(self, start_idx: int, end_idx: int) -> "ChunkedCompMtxReader":
        start_idx = int(start_idx)
        end_idx = int(end_idx)
        current_len = self.shape[0]
        if start_idx < 0 or end_idx < start_idx or end_idx > current_len:
            raise ValueError(
                f"Requested window [{start_idx}, {end_idx}) is outside "
                f"current comp_mtx view length {current_len}"
            )
        return self._clone(
            time_start=self._time_start + start_idx,
            time_end=self._time_start + end_idx,
        )

    def get_slice(self, start_idx: int, end_idx: int) -> np.ndarray:
        start_idx = int(start_idx)
        end_idx = int(end_idx)
        current_len = self.shape[0]
        if start_idx < 0 or end_idx < start_idx or end_idx > current_len:
            raise ValueError(
                f"Requested slice [{start_idx}, {end_idx}) is outside "
                f"comp_mtx view shape {self.shape}"
            )

        if start_idx == end_idx:
            return np.empty(self.shape, dtype=self.dtype)[:0]

        abs_start_idx = self._time_start + start_idx
        abs_end_idx = self._time_start + end_idx
        pieces = []
        for chunk in self.chunks:
            chunk_start = int(chunk["start"])
            chunk_end = int(chunk["end"])
            if chunk_end <= abs_start_idx or chunk_start >= abs_end_idx:
                continue

            local_start = max(abs_start_idx, chunk_start) - chunk_start
            local_end = min(abs_end_idx, chunk_end) - chunk_start
            chunk_path = os.path.join(self.chunk_dir, chunk["filename"])
            chunk_data = np.load(chunk_path, mmap_mode="r")[local_start:local_end]

            if len(self._row_indices) != self.shape_full[1]:
                chunk_data = chunk_data[:, self._row_indices, :]
            if len(self._col_indices) != self.shape_full[2]:
                chunk_data = chunk_data[:, :, self._col_indices]

            pieces.append(np.asarray(chunk_data))

        if not pieces:
            return np.empty((0, len(self._row_indices), len(self._col_indices)), dtype=self.dtype)
        if len(pieces) == 1:
            return pieces[0]
        return np.concatenate(pieces, axis=0)
