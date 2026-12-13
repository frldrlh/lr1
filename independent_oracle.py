"""Независимые эталонные вычисления для контрольной проверки.

В этом модуле НЕТ импортов из topology/characteristics.py,
stats/descriptors.py или stats/histogram.py. Для контрольных графов
используются алгоритмы, отличные от прикладных: Флойд—Уоршелл для расстояний,
перебор кратчайших путей для посредничества и целочисленное умножение
прямого умножения матриц для k-звенных маршрутов с повторениями между всеми парами вершин.

Модуль предназначен для небольших эталонных графов (обычно 3–6 вершин),
а не для рабочих экспериментов N=10..200.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from itertools import combinations
import math
from typing import Any, Iterable


def _validate_graph_shape_and_values(rows):
    n = len(rows)
    if n < 2 or any(len(row) != n for row in rows):
        raise ValueError("Эталонная матрица должна быть квадратной и иметь размер не менее 2.")
    if any(value not in (0, 1) for row in rows for value in row):
        raise ValueError("Эталонная матрица должна содержать только 0 и 1 без дробных значений.")



def _validate_graph_symmetry_and_diagonal(rows):
    n = len(rows)
    if any(rows[i][j] != rows[j][i] for i in range(n) for j in range(n)):
        raise ValueError("Эталонная матрица должна быть симметричной.")
    if any(row[index] != 1 for index, row in enumerate(rows)):
        raise ValueError("На диагонали эталонной матрицы должны находиться единицы.")


def _graph(matrix: Iterable[Iterable[int]]) -> list[list[int]]:
    raw_rows = [list(row) for row in matrix]
    _validate_graph_shape_and_values(raw_rows)
    rows = [[int(value) for value in row] for row in raw_rows]
    _validate_graph_symmetry_and_diagonal(rows)
    adjacency = [row[:] for row in rows]
    for index in range(len(adjacency)):
        adjacency[index][index] = 0
    return adjacency


def _initial_distance_table(adjacency):
    n = len(adjacency)
    inf = float("inf")
    return [[0 if i == j else (1 if adjacency[i][j] else inf)
             for j in range(n)] for i in range(n)]


def _relax_floyd_pivot(distance, pivot):
    n = len(distance)
    for source in range(n):
        for target in range(n):
            candidate = distance[source][pivot] + distance[pivot][target]
            if candidate < distance[source][target]:
                distance[source][target] = candidate


def _require_finite_distances(distance):
    for row in distance:
        if any(not math.isfinite(value) for value in row):
            raise ValueError("Эталонный граф должен быть связным.")

def _floyd_warshall(adjacency: list[list[int]]) -> list[list[float]]:
    """Расстояния через алгоритм Флойда—Уоршелла (не BFS приложения)."""
    distance = _initial_distance_table(adjacency)
    for pivot in range(len(adjacency)):
        _relax_floyd_pivot(distance, pivot)
    _require_finite_distances(distance)
    return distance


def _shortest_paths_for_pair(
    adjacency: list[list[int]], distance: list[list[float]], source: int, target: int
) -> list[list[int]]:
    """Перечисляет все кратчайшие пути по матрице расстояний Флойда—Уоршелла."""
    length = int(distance[source][target])
    paths: list[list[int]] = []

    def visit(current: int, path: list[int]) -> None:
        if current == target:
            if len(path) - 1 == length:
                paths.append(path[:])
            return
        used = set(path)
        for neighbor, connected in enumerate(adjacency[current]):
            if not connected or neighbor in used:
                continue
            remaining = length - (len(path) - 1) - 1
            if distance[neighbor][target] == remaining:
                visit(neighbor, path + [neighbor])

    visit(source, [source])
    if not paths:
        raise AssertionError(f"Не удалось восстановить кратчайший путь {source}-{target}.")
    return paths


ORACLE_MAX_SIMPLE_PATHS_PER_PAIR = 1_000_000


def _all_simple_paths_count(
    adjacency: list[list[int]], source: int, target: int,
    limit: int = ORACLE_MAX_SIMPLE_PATHS_PER_PAIR,
) -> int | None:
    """Независимый DFS-перебор с тем же верхним пределом точного счёта."""
    if source == target:
        return 1
    n = len(adjacency)
    degrees = [sum(row) for row in adjacency]
    edge_count = sum(degrees) // 2
    # Точные закрытые случаи не требуют перечисления каждого пути.
    if edge_count == n - 1:
        return 1
    if edge_count == n and max(degrees, default=0) <= 2:
        return 2
    if edge_count == n * (n - 1) // 2:
        return sum(math.perm(n - 2, length - 1) for length in range(1, n))
    visited = {source}
    count = 0

    def walk(vertex: int) -> bool:
        nonlocal count
        if vertex == target:
            count += 1
            return count > limit
        for neighbor, connected in enumerate(adjacency[vertex]):
            if connected and neighbor not in visited:
                visited.add(neighbor)
                exceeded = walk(neighbor)
                visited.remove(neighbor)
                if exceeded:
                    return True
        return False

    return None if walk(source) else count


def _matrix_multiply(left: list[list[int]], right: list[list[int]]) -> list[list[int]]:
    n = len(left)
    return [
        [sum(left[i][k] * right[k][j] for k in range(n)) for j in range(n)]
        for i in range(n)
    ]


def _independent_pair_loads(adjacency, distance, pairs):
    pair_distances = []
    vertex_load = [0.0] * len(adjacency)
    edge_load = {(i, j): 0.0 for i, j in pairs if adjacency[i][j]}
    for source, target in pairs:
        pair_distances.append(int(distance[source][target]))
        paths = _shortest_paths_for_pair(adjacency, distance, source, target)
        share = 1.0 / len(paths)
        for path in paths:
            for vertex in path[1:-1]:
                vertex_load[vertex] += share
            for left, right in zip(path, path[1:]):
                key = (min(left, right), max(left, right))
                edge_load[key] += share
    return pair_distances, vertex_load, edge_load


def _independent_k_paths(adjacency, pairs):
    power = [row[:] for row in adjacency]
    total = 0
    for _length in range(1, len(adjacency)):
        total += sum(power[i][j] for i, j in pairs)
        power = _matrix_multiply(power, adjacency)
    return Decimal(total) / Decimal(len(pairs) * (len(adjacency) - 1))


def _independent_z_max(distance, n):
    if n <= 2:
        return None
    total = sum(int(distance[i][j]) for i in range(n) for j in range(n))
    row_sums = [sum(int(value) for value in row) for row in distance]
    candidates = [(total / 2.0) / value for value in row_sums if value > 0]
    return max(candidates) if candidates else None


def _independent_structural_complexity(adjacency, terminal_pairs):
    total = 0
    for source, target in terminal_pairs:
        count = _all_simple_paths_count(adjacency, source, target)
        if count is None:
            return None
        total += count
    return total / len(terminal_pairs) - 1 if terminal_pairs else None


def _independent_betweenness_means(n, vertex_load, edge_load):
    vertex_denominator = ((n - 1) * (n - 2) / 2) if n > 2 else 1
    vertex_mean = sum(value / vertex_denominator for value in vertex_load) / n
    pair_denominator = n * (n - 1) / 2
    edge_mean = sum(value / pair_denominator for value in edge_load.values()) / len(edge_load) if edge_load else 0.0
    return vertex_mean, edge_mean

def independent_topology(matrix: Iterable[Iterable[int]]) -> dict[str, Any]:
    """Вычисляет десять характеристик независимыми эталонными алгоритмами."""
    adjacency = _graph(matrix)
    n = len(adjacency)
    distance = _floyd_warshall(adjacency)
    degrees = [sum(row) for row in adjacency]
    pairs = list(combinations(range(n), 2))
    edge_count = sum(degrees) // 2
    pair_distances, vertex_load, edge_load = _independent_pair_loads(adjacency, distance, pairs)
    terminal_vertices = [vertex for vertex, degree in enumerate(degrees) if degree == 1]
    terminal_pairs = list(combinations(terminal_vertices, 2))
    k_paths = _independent_k_paths(adjacency, pairs)
    z_max = _independent_z_max(distance, n)
    denominator = z_max * (n - 2) if z_max is not None else 0
    centralization = (
        ((n - 1) * (2 * z_max - n)) / denominator if denominator else None
    )
    structural_complexity = _independent_structural_complexity(adjacency, terminal_pairs)
    vertex_betweenness, edge_betweenness = _independent_betweenness_means(
        n, vertex_load, edge_load
    )
    mean_distance = sum(pair_distances) / len(pair_distances)
    return {
        "k_paths": k_paths,
        "average_degree": 2 * edge_count / n,
        "diameter": float(max(pair_distances)),
        "average_path_length": mean_distance,
        "pair_shortest_path": mean_distance,
        "reliability_reserve": (edge_count - (n - 1)) / edge_count,
        "vertex_betweenness": vertex_betweenness,
        "edge_betweenness": edge_betweenness,
        "degree_centralization": centralization,
        "structural_complexity": structural_complexity,
    }


def _decimalize_sample(values):
    numbers = [value if isinstance(value, Decimal) else Decimal(str(value)) for value in values]
    if any(not value.is_finite() for value in numbers):
        raise ValueError("Выборка содержит нечисловые или бесконечные значения.")
    return numbers


def _independent_decimal_shape(numbers, raw, mean, second, count):
    all_decimal_input = all(isinstance(value, Decimal) for value in raw)
    tolerance = max(Decimal("1e-15"), abs(mean) * Decimal("1e-12"))
    effectively_constant = not all_decimal_input and all(abs(value - mean) <= tolerance for value in numbers)
    if second == 0 or effectively_constant:
        return Decimal(0), None, None
    sd = second.sqrt()
    centered = [value - mean for value in numbers]
    third = sum((value ** 3 for value in centered), Decimal(0)) / count
    fourth = sum((value ** 4 for value in centered), Decimal(0)) / count
    return sd, third / (sd ** 3), fourth / (sd ** 4) - Decimal(3)

def independent_descriptors(values: Iterable[Any]) -> dict[str, Any]:
    """Независимый расчёт генеральных моментных характеристик через Decimal."""
    raw = list(values)
    if not raw:
        raise ValueError("Нельзя рассчитать статистики пустой выборки.")
    with localcontext() as context:
        context.prec = 70
        numbers = _decimalize_sample(raw)
        count = Decimal(len(numbers))
        mean = sum(numbers, Decimal(0)) / count
        centered = [value - mean for value in numbers]
        second = sum((value * value for value in centered), Decimal(0)) / count
        sd, skewness, excess = _independent_decimal_shape(numbers, raw, mean, second, count)
        return {
            "count": len(numbers), "mean": +mean, "std": +sd,
            "skewness": +skewness if skewness is not None else None,
            "excess": +excess if excess is not None else None,
        }


def _validate_histogram_numeric_values(numbers, edge_values):
    if any(not value.is_finite() for value in numbers + edge_values):
        raise ValueError("Для гистограммы допустимы только конечные числа.")


def _validate_histogram_edge_order(edge_values):
    if any(edge_values[i] >= edge_values[i + 1] for i in range(len(edge_values) - 1)):
        raise ValueError("Границы интервалов должны строго возрастать.")

def _validate_independent_histogram_values(values, edges):
    if not values or len(edges) < 2:
        raise ValueError("Для гистограммы нужны значения и не менее двух границ.")
    edge_values = [value if isinstance(value, Decimal) else Decimal(str(value)) for value in edges]
    numbers = [value if isinstance(value, Decimal) else Decimal(str(value)) for value in values]
    _validate_histogram_numeric_values(numbers, edge_values)
    _validate_histogram_edge_order(edge_values)
    return numbers, edge_values


def _independent_histogram_bin(value, edges):
    from bisect import bisect_right
    if value < edges[0] or value > edges[-1]:
        raise ValueError("Значение находится за границами гистограммы.")
    if value == edges[-1]:
        return len(edges) - 2
    return bisect_right(edges, value) - 1

def independent_histogram_counts(values: Iterable[Any], edges: Iterable[Any]) -> list[int]:
    """Считает частоты по заданным границам без NumPy/np.histogram."""
    numbers, edge_values = _validate_independent_histogram_values(list(values), list(edges))
    counts = [0] * (len(edge_values) - 1)
    for value in numbers:
        counts[_independent_histogram_bin(value, edge_values)] += 1
    return counts
