"""M4. Хранилище экспериментальных выборок."""
from collections import defaultdict
from decimal import Decimal


class ResultsStore:
    def __init__(self):
        self._data = defaultdict(list)

    def add(self, n: int, m: int, characteristic: str, value, k: int = 1) -> None:
        if value is None:
            raise ValueError("Невозможно добавить отсутствующее значение в выборку.")
        if isinstance(value, Decimal):
            if not value.is_finite():
                raise ValueError("В выборку нельзя добавить бесконечное или некорректное значение.")
            normalized = value
        else:
            normalized = float(value)
            if normalized != normalized or normalized in (float("inf"), float("-inf")):
                raise ValueError("В выборку нельзя добавить бесконечное или некорректное значение.")
        self._data[(n, m, k, characteristic)].append(normalized)

    def get(self, n: int, m: int, characteristic: str, k: int = 1) -> list:
        return list(self._data.get((n, m, k, characteristic), []))
