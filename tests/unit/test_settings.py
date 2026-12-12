"""Unit tests for settings loading — no network calls, no heavy imports."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from src.core.settings import Settings, load_settings


def test_defaults_without_yaml(tmp_path: Path) -> None:
    """Settings must load with sane defaults when no config.yaml exists."""
    settings = load_settings(config_path=tmp_path / "missing.yaml")

    assert settings.app.name == "Advanced RAG"
    assert settings.app.environment == "development"
    assert settings.embedding.model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.chunking.strategy == "recursive"
    assert settings.retrieval.strategy == "hybrid"
    assert settings.llm.provider == "deepseek"


def test_yaml_values_applied(tmp_path: Path) -> None:
    """Values in config.yaml must override hardcoded defaults."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        textwrap.dedent("""\
        app:
          name: Test RAG
          environment: testing
        embedding:
          batch_size: 64
        chunking:
          strategy: fixed
          chunk_size_tokens: 512
        logging:
          level: DEBUG
        """)
    )

    settings = load_settings(config_path=cfg)

    assert settings.app.name == "Test RAG"
    assert settings.app.environment == "testing"
    assert settings.embedding.batch_size == 64
    assert settings.chunking.strategy == "fixed"
    assert settings.chunking.chunk_size_tokens == 512
    assert settings.log_config.level == "DEBUG"


def test_logging_key_renamed(tmp_path: Path) -> None:
    """The 'logging' YAML key must be mapped to log_config without error."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text("logging:\n  level: WARNING\n")
    settings = load_settings(config_path=cfg)
    assert settings.log_config.level == "WARNING"


def test_empty_yaml_uses_defaults(tmp_path: Path) -> None:
    """An empty config.yaml must not cause a validation error."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text("")
    settings = load_settings(config_path=cfg)
    assert settings.app.name == "Advanced RAG"


def test_distance_metric_literal(tmp_path: Path) -> None:
    """Only valid distance metrics must be accepted."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text("vector_database:\n  distance_metric: cosine\n")
    settings = load_settings(config_path=cfg)
    assert settings.vector_database.distance_metric == "cosine"
