"""Tests for response cache hit/miss behavior."""

import tempfile
from pathlib import Path

from ablate.cache import ResponseCache


def test_cache_miss_then_hit():
    with tempfile.TemporaryDirectory() as tmp:
        cache = ResponseCache(db_path=Path(tmp) / "test.db")
        messages = [{"role": "user", "content": "hello"}]
        params = {"model": "test", "temperature": 0.0, "max_tokens": 100}

        # Miss
        assert cache.get(messages, params) is None
        assert cache.misses == 1
        assert cache.hits == 0

        # Store
        cache.put(messages, params, "world", 0.01)

        # Hit
        result = cache.get(messages, params)
        assert result is not None
        assert result[0] == "world"
        assert result[1] == 0.01
        assert cache.hits == 1

        cache.close()


def test_cache_different_params_miss():
    with tempfile.TemporaryDirectory() as tmp:
        cache = ResponseCache(db_path=Path(tmp) / "test.db")
        messages = [{"role": "user", "content": "hello"}]

        cache.put(messages, {"model": "a", "temperature": 0.0, "max_tokens": 100}, "resp_a", 0.01)

        # Different params = miss
        result = cache.get(messages, {"model": "b", "temperature": 0.0, "max_tokens": 100})
        assert result is None

        cache.close()


def test_cache_overwrite():
    with tempfile.TemporaryDirectory() as tmp:
        cache = ResponseCache(db_path=Path(tmp) / "test.db")
        messages = [{"role": "user", "content": "hello"}]
        params = {"model": "test", "temperature": 0.0, "max_tokens": 100}

        cache.put(messages, params, "first", 0.01)
        cache.put(messages, params, "second", 0.02)

        result = cache.get(messages, params)
        assert result is not None
        assert result[0] == "second"
        assert result[1] == 0.02

        cache.close()
