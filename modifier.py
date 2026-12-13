"""M2. Случайное удаление рёбер с сохранением связности."""
from __future__ import annotations
import random
from typing import Optional
import numpy as np



def _validate_matrix(matrix: np.ndarray) -> np.ndarray:
    # Проверяем исходные значения ДО приведения типа: иначе 0.5 -> 0,
    # 1.8 -> 1 и ошибочная матрица могла бы пройти проверку бинарности.
    raw = np.asarray(matrix)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or raw.shape[0] < 2:
        raise ValueError("Матрица смежности должна быть квадратной размерности не менее 2×2.")
    if not np.isin(raw, [0, 1]).all():
        raise ValueError("Матрица смежности должна содержать только 0 и 1 без дробных значений.")
    a = raw.astype(np.int8, copy=True)
    if not np.array_equal(a, a.T):
        raise ValueError("Матрица неориентированного графа должна быть симметричной.")
    if not np.all(np.diag(a) == 1):
        raise ValueError("Диагональные единицы должны сохраняться.")
    return a


def is_connected(matrix: np.ndarray) -> bool:
    a = _validate_matrix(matrix)
    n = a.shape[0]
    seen = {0}
    stack = [0]
    while stack:
        v = stack.pop()
        for u in np.flatnonzero(a[v]):
            u = int(u)
            if u != v and u not in seen:
                seen.add(u)
                stack.append(u)
    return len(seen) == n


def _spanning_tree_edges(matrix: np.ndarray) -> set[tuple[int, int]]:
    """Строит один остов фактического входного графа обходом в глубину."""
    n = matrix.shape[0]
    adjacency = [
        [int(v) for v in np.flatnonzero(matrix[u]) if int(v) != u]
        for u in range(n)
    ]
    seen = {0}
    stack = [0]
    tree: set[tuple[int, int]] = set()
    while stack:
        u = stack[-1]
        next_vertex = next((v for v in adjacency[u] if v not in seen), None)
        if next_vertex is None:
            stack.pop()
            continue
        v = next_vertex
        seen.add(v)
        tree.add((min(u, v), max(u, v)))
        stack.append(v)
    if len(seen) != n:
        raise ValueError("Входной граф должен быть связным до удаления рёбер.")
    return tree


def _tree_component(tree_adj: list[set[int]], start: int, blocked: tuple[int, int]) -> set[int]:
    """Возвращает компоненту дерева после мысленного удаления blocked."""
    a, b = blocked
    seen = {start}
    stack = [start]
    while stack:
        v = stack.pop()
        for u in tree_adj[v]:
            if (v == a and u == b) or (v == b and u == a):
                continue
            if u not in seen:
                seen.add(u)
                stack.append(u)
    return seen



def _replacement_across_tree_cut(
    tree_adj: list[set[int]], graph_adj: list[set[int]], edge: tuple[int, int], n: int
) -> tuple[int, int] | None:
    """Находит действующее ребро, заменяющее удаляемое ребро текущего остова."""
    i, j = edge
    side = _tree_component(tree_adj, i, edge)
    other_side = set(range(n)) - side
    for vertex in side:
        crossing = graph_adj[vertex].intersection(other_side)
        crossing.discard(j if vertex == i else i if vertex == j else -1)
        if crossing:
            other = min(crossing)
            return (min(vertex, other), max(vertex, other))
    return None



def _build_removal_state(a, rng):
    n = a.shape[0]
    tree_edges = _spanning_tree_edges(a)
    tree_adj = [set() for _ in range(n)]
    for i, j in tree_edges:
        tree_adj[i].add(j)
        tree_adj[j].add(i)
    graph_adj = [set(int(v) for v in np.flatnonzero(a[i]) if int(v) != i) for i in range(n)]
    candidates = [(i, j) for i in range(n) for j in range(i + 1, n) if a[i, j] == 1]
    rng.shuffle(candidates)
    return tree_adj, graph_adj, candidates, set(tree_edges)


def _remove_candidate_sequence(a, candidates, m, tree_adj, graph_adj, active_tree_edges):
    """Обрабатывает кандидатов и поддерживает остов при каждом принятом удалении."""
    removed = []
    n = a.shape[0]
    for edge in candidates:
        if len(removed) == m:
            break
        i, j = edge
        if edge in active_tree_edges:
            replacement = _replacement_across_tree_cut(tree_adj, graph_adj, edge, n)
            if replacement is None:
                continue
            tree_adj[i].remove(j)
            tree_adj[j].remove(i)
            active_tree_edges.remove(edge)
            u, v = replacement
            tree_adj[u].add(v)
            tree_adj[v].add(u)
            active_tree_edges.add(replacement)
        a[i, j] = a[j, i] = 0
        graph_adj[i].remove(j)
        graph_adj[j].remove(i)
        removed.append(edge)
    return removed


def remove_edges_random(matrix: np.ndarray, m: int,
                         rng: Optional[random.Random] = None) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Удаляет M различных рёбер в случайном порядке с проверкой связности.

    Все существующие пары i<j один раз включаются в список и перемешиваются
    перед обработкой. Удаление принимается только если для ребра найдётся
    замена в текущем остове; иначе ребро является мостом и пропускается.
    Это случайная перестановка кандидатов с ограничением связности, а не
    равномерная выборка из множества всех возможных связных подграфов.
    Передача rng с фиксированным seed делает результат воспроизводимым.
    """
    a = _validate_matrix(matrix)
    n = a.shape[0]
    if isinstance(m, bool) or not isinstance(m, int):
        raise ValueError("M должно быть неотрицательным целым числом.")
    if m < 0:
        raise ValueError("M должно быть неотрицательным целым числом.")
    actual_edges = int(np.count_nonzero(np.triu(a, 1)))
    removable_here = actual_edges - (n - 1)
    if m > removable_here:
        raise ValueError(
            f"Из текущего графа можно удалить не более {removable_here} рёбер, сохранив связность."
        )
    if m == 0:
        return a, []
    if rng is None:
        rng = random.Random()
    tree_adj, graph_adj, candidates, active_tree_edges = _build_removal_state(a, rng)
    removed = _remove_candidate_sequence(
        a, candidates, m, tree_adj, graph_adj, active_tree_edges
    )
    if len(removed) != m:
        raise RuntimeError(
            f"Не удалось удалить заданное число рёбер: удалено {len(removed)} из {m}."
        )
    if not is_connected(a):
        raise RuntimeError("Внутренняя ошибка: после удаления рёбер граф оказался несвязным.")
    return a, removed


