"""Author-owned BGE encoder extract: frozen local snapshot, lossless segmentation, float32 vectors.

No network or model download path is provided. Heavy dependencies are optional.
"""

from __future__ import annotations

from bisect import bisect_left
import hashlib
import importlib.metadata
from itertools import groupby
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_ID = "BAAI/bge-base-en-v1.5"
MODEL_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
EMBEDDING_DIMENSION = 768
# Limit distinct Metal graph shapes. Long self-attention batches have lower
# row limits because attention memory grows quadratically with sequence length.
MPS_LENGTHS = (32, 64, 96, 128, 192, 256, 384, 512)
MPS_ROW_LIMITS = (32, 32, 32, 32, 16, 8, 4, 2)
EXPECTED_VERSIONS = {
    "torch": "2.8.0",
    "sentence-transformers": "5.1.2",
    "transformers": "4.57.3",
    "tokenizers": "0.22.1",
    "huggingface-hub": "0.36.0",
    "safetensors": "0.6.2",
    "numpy": "2.2.6",
    "scipy": "1.16.2",
    "scikit-learn": "1.7.2",
}
WEIGHTS_SHA256 = "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7"
MODEL_FILES = {
    "1_Pooling/config.json": "da5bfd57e34ca45582e4bdbaa3e6deb9efffa08d",
    "config.json": "09a8200d8a549a3b9dba53b67156ca26810cc720",
    "config_sentence_transformers.json": "dcb0c0d97d09b930d13600b1a773ddb27e441aab",
    "modules.json": "952a9b81c0bfd99800fabf352f69c7ccd46c5e43",
    "sentence_bert_config.json": "ea85692bff64b0d1917833c31ddbca8ab10f5455",
    "special_tokens_map.json": "a8b3208c2884c4efb86e49300fdd3dc877220cdf",
    "tokenizer.json": "688882a79f44442ddc1f60d70334a7ff5df0fb47",
    "tokenizer_config.json": "37fca74771bc76a8e01178ce3a6055a0995f8093",
    "vocab.txt": "fb140275c155a9c7c5a3b3e0e77a9e839594a938",
}


@dataclass(frozen=True)
class Encoding:
    vector: np.ndarray
    token_count: int
    chunk_count: int


def verify_model_snapshot(model_path: Path) -> None:
    """Verify every loaded file against the fixed upstream commit."""
    for name, expected in MODEL_FILES.items():
        data = (model_path / name).read_bytes()
        git_blob_header = f"blob {len(data)}\0".encode()
        if hashlib.sha1(git_blob_header + data).hexdigest() != expected:
            raise ValueError(f"BGE snapshot file {name} does not match {MODEL_REVISION}")
    with (model_path / "model.safetensors").open("rb") as weights:
        digest = hashlib.sha256()
        for block in iter(lambda: weights.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != WEIGHTS_SHA256:
            raise ValueError("BGE model.safetensors does not match the official SHA-256")


def _unit_vectors(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    lengths = np.linalg.norm(rows, axis=-1, keepdims=True)
    if not np.isfinite(rows).all() or not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("Cannot normalize a zero or nonfinite embedding")
    return rows / lengths


class BGEEncoder:
    def __init__(
        self,
        device: str = "cpu",
        model_path: str | Path | None = None,
        *,
        precision: str = "float32",
    ) -> None:
        if model_path is None:
            raise ValueError("Supply a local verified BGE snapshot; this package does not download models")
        versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
        mismatch = {
            name: (versions[name], expected)
            for name, expected in EXPECTED_VERSIONS.items()
            if versions[name].split("+")[0] != expected
        }
        if mismatch:
            raise RuntimeError(f"BGE dependency mismatch (installed, required): {mismatch}")

        import torch

        from sentence_transformers import SentenceTransformer

        self.torch = torch
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available() else "cpu"
            )
        self.device = torch.device(device)
        if precision not in ("float32", "float16"):
            raise ValueError("BGE precision must be float32 or float16")
        if self.device.type == "cpu" and precision == "float16":
            raise ValueError("Use float32 for BGE CPU inference")
        if self.device.type == "cuda":
            # Keep FP32 matrix operations in FP32 when that precision is requested.
            torch.backends.cuda.matmul.allow_tf32 = False
        snapshot = Path(model_path)
        verify_model_snapshot(snapshot)
        self.model = SentenceTransformer(
            str(snapshot.resolve()),
            device=str(self.device),
            trust_remote_code=False,
            local_files_only=True,
            model_kwargs={"use_safetensors": True, "attn_implementation": "sdpa"},
        )
        self.model.requires_grad_(False)
        if precision == "float16":
            self.model.half()
        self.model.eval()
        self.tokenizer = self.model.tokenizer
        self.max_tokens = min(self.model.max_seq_length, self.tokenizer.model_max_length)
        self.content_tokens = self.max_tokens - self.tokenizer.num_special_tokens_to_add()
        if self.max_tokens != 512 or self.content_tokens != 510:
            raise ValueError("Unexpected BGE tokenizer context limit")
        if self.model.get_sentence_embedding_dimension() != EMBEDDING_DIMENSION:
            raise ValueError("Unexpected BGE embedding dimension")
        if self.model[1].get_pooling_mode_str() != "cls":
            raise ValueError("Unexpected BGE pooling configuration")
        self.spec = {
            "embedding_model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "tokenizer_revision": MODEL_REVISION,
            "model_safetensors_sha256": WEIGHTS_SHA256,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "device": str(self.device),
            "device_type": self.device.type,
            "python_version": platform.python_version(),
            "library_versions": versions,
            "pooling": "official_sentence_transformers_cls",
            "attention": "sdpa",
            "inference_precision": precision,
            "vector_dtype": "float32",
            "normalization": "l2_chunks_then_l2_article",
            "chunking": "contiguous_510_wordpiece_tokens_no_overlap_no_truncation_v1",
            "chunk_aggregation": "content_token_weighted_mean",
            "max_model_tokens": self.max_tokens,
            "query_instruction": None,
        }

    def clear_device_cache(self) -> None:
        """Release cached allocator blocks after a failed accelerator batch."""
        if self.device.type == "mps":
            self.torch.mps.empty_cache()
        elif self.device.type == "cuda":
            self.torch.cuda.empty_cache()

    def _chunk_batches(self, chunks: list[tuple[int, list[int]]], batch_size: int):
        if self.device.type != "mps":
            for start in range(0, len(chunks), batch_size):
                yield chunks[start : start + batch_size], None, None
            return
        special_tokens = self.max_tokens - self.content_tokens

        def bucket(pair: tuple[int, list[int]]) -> int:
            return bisect_left(MPS_LENGTHS, len(pair[1]) + special_tokens)

        for index, group in groupby(chunks, bucket):
            rows = list(group)
            limit = min(batch_size, MPS_ROW_LIMITS[index])
            for start in range(0, len(rows), limit):
                yield rows[start : start + limit], MPS_LENGTHS[index], limit

    def _chunk_vectors(
        self,
        chunks: list[list[int]],
        padded_length: int | None = None,
        padded_rows: int | None = None,
    ) -> np.ndarray:
        """Wrap already segmented token IDs with model specials and pad the batch."""
        with_specials = [
            self.tokenizer.build_inputs_with_special_tokens(ids) for ids in chunks
        ]
        longest = max(map(len, with_specials))
        if longest > self.max_tokens:
            raise ValueError("BGE chunk exceeds context limit")
        if padded_length is None:
            padded_length = (longest + 7) // 8 * 8
        if padded_rows is None:
            padded_rows = len(chunks)
        input_ids = np.full(
            (padded_rows, padded_length), self.tokenizer.pad_token_id, dtype=np.int64
        )
        attention_mask = np.zeros_like(input_ids)
        for i, ids in enumerate(with_specials):
            input_ids[i, : len(ids)] = ids
            attention_mask[i, : len(ids)] = 1
        # Graph row padding uses a valid special-token-only sequence. These
        # rows are discarded and attention is independent across batch rows.
        if padded_rows > len(chunks):
            dummy = self.tokenizer.build_inputs_with_special_tokens([])
            input_ids[len(chunks) :, : len(dummy)] = dummy
            attention_mask[len(chunks) :, : len(dummy)] = 1
        features = {
            "input_ids": self.torch.from_numpy(input_ids).to(self.device),
            "attention_mask": self.torch.from_numpy(attention_mask).to(self.device),
        }
        with self.torch.inference_mode():
            values = self.model(features)["sentence_embedding"][: len(chunks)].float().cpu().numpy()
        if values.shape != (len(chunks), EMBEDDING_DIMENSION):
            raise ValueError("Unexpected shape from BGE inference")
        return _unit_vectors(values)

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> list[Encoding]:
        """Encode prepared nonempty texts, preserving article order and every token."""
        if batch_size < 1:
            raise ValueError("BGE batch_size must be positive")
        if not texts:
            return []
        tokenized = self.tokenizer(
            list(texts), add_special_tokens=False, truncation=False, verbose=False
        )["input_ids"]
        chunks: list[tuple[int, list[int]]] = []
        counts = np.zeros(len(texts), dtype=np.int64)
        for i, token_ids in enumerate(tokenized):
            if not token_ids:
                raise ValueError(f"Prepared text at position {i} has no model tokens")
            for start in range(0, len(token_ids), self.content_tokens):
                chunks.append((i, token_ids[start : start + self.content_tokens]))
                counts[i] += 1

        chunks.sort(key=lambda pair: len(pair[1]))
        totals = np.zeros((len(texts), EMBEDDING_DIMENSION), dtype=np.float32)
        for batch, padded_length, padded_rows in self._chunk_batches(chunks, batch_size):
            vectors = self._chunk_vectors([ids for _, ids in batch], padded_length, padded_rows)
            for (article_index, ids), vector in zip(batch, vectors, strict=True):
                totals[article_index] += vector * len(ids)
        token_counts = np.asarray([len(ids) for ids in tokenized], dtype=np.int64)
        totals /= token_counts[:, np.newaxis]
        vectors = _unit_vectors(totals)
        return [
            Encoding(vector, int(token_count), int(chunk_count))
            for vector, token_count, chunk_count in zip(
                vectors, token_counts, counts, strict=True
            )
        ]
