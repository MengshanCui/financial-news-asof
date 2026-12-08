"""Transparent lexical-count fixture; never a learned semantic model.

Eight literal terms plus an 'other word' bucket occupy a sparse 768-vector to
exercise the original storage contract. Scores only reflect shared words.
"""
import re
import numpy as np
from .encoder import Encoding, EMBEDDING_DIMENSION, _unit_vectors


class FakeEncoder:
    TERMS = ("solar", "battery", "energy", "rail", "service", "schedule", "software", "research")

    def __init__(self):
        self.encoded_texts = 0
        self.spec = {
            "embedding_model": "synthetic-lexical-count-fixture",
            "model_revision": "software-contract-v1",
            "tokenizer_revision": "ascii-word-regex-v1",
            "embedding_dimension": EMBEDDING_DIMENSION,
            "pooling": "literal_term_counts_plus_other_bucket",
            "normalization": "l2",
            "chunking": "whole_text_lexical_counts",
            "chunk_aggregation": "none",
            "query_instruction": None,
            "learned_model": False,
        }

    def encode(self, texts, batch_size=32):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        results = []
        vocabulary = {term: index for index, term in enumerate(self.TERMS)}
        for text in texts:
            words = re.findall(r"[a-z0-9]+", text.lower())
            if not words:
                raise ValueError("Synthetic fixture requires at least one ASCII word")
            vector = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
            for word in words:
                vector[vocabulary.get(word, len(vocabulary))] += 1
            results.append(Encoding(_unit_vectors(vector), len(words), 1))
            self.encoded_texts += 1
        return results
