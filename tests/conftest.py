"""В тестах по умолчанию проверяется переносимый Python fallback.
Ускоренные Numba-реализации дополнительно проверяются отдельным smoke-test.
"""
import pytest


@pytest.fixture(autouse=True)
def use_portable_python_algorithms(monkeypatch):
    from topology import characteristics
    monkeypatch.setattr(characteristics, "_all_pairs_numba", None)
    monkeypatch.setattr(characteristics, "_brandes_numba", None)
