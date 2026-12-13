"""M2. Формирование матрицы смежности полного неориентированного графа."""
from __future__ import annotations
import numpy as np


def generate_complete_graph(n: int) -> np.ndarray:
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError("Размер графа N должен быть целым числом не меньше 2.")
    # Диагональные единицы сохранены в формате, заданном лабораторной работой.
    # При этом функции topology используют матрицу без диагонали.
    return np.ones((n, n), dtype=np.int8)
