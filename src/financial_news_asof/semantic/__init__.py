"""Versioned semantic-index implementation extracted from the original platform.

The offline FakeEncoder proves software contracts only, not BGE quality.
"""
from .encoder import BGEEncoder, Encoding
from .fake import FakeEncoder
from .index import NewsEmbeddingIndex
from .pipeline import run_records
from .source import ArticleVersion, prepare_article, DEFAULT_TEXT_POLICY, BODY_TEXT_POLICY

__all__ = ["BGEEncoder", "Encoding", "FakeEncoder", "NewsEmbeddingIndex", "run_records",
           "ArticleVersion", "prepare_article", "DEFAULT_TEXT_POLICY", "BODY_TEXT_POLICY"]
