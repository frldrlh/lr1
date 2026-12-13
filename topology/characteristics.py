"""M3. Алгоритмы расчёта топологических характеристик неориентированного графа.

Матрица проекта хранит единицы на диагонали, но здесь диагональ принудительно
обнуляется: петли не участвуют в топологических расчётах.
"""
from __future__ import annotations
from collections import deque
from itertools import combinations
import numpy as np


class TopologyError(ValueError):
    pass


def _adjacency(matrix) -> np.ndarray:
    # Сначала проверяем исходные значения, чтобы не округлить дроби при
    # приведении к int64 и не принять, например, 0.5 или 1.7 за 0/1.
    raw = np.asarray(matrix)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or raw.shape[0] < 2:
        raise TopologyError("Ожидается квадратная матрица смежности размером не менее 2×2.")
    if not np.isin(raw, [0, 1]).all():
        raise TopologyError("Матрица смежности должна содержать только 0 и 1 без дробных значений.")
    a = raw.astype(np.int64, copy=True)
    if not np.array_equal(a, a.T):
        raise TopologyError("Матрица неориентированного графа должна быть симметричной.")
    if not np.all(np.diag(a) == 1):
        raise TopologyError("Диагональные единицы матрицы должны сохраняться.")
    b = a.copy()
    np.fill_diagonal(b, 0)
    return b


def _require_connected(a: np.ndarray) -> None:
    n = a.shape[0]
    seen = {0}
    q = deque([0])
    while q:
        v = q.popleft()
        for u in np.flatnonzero(a[v]):
            u = int(u)
            if u not in seen:
                seen.add(u)
                q.append(u)
    if len(seen) != n:
        raise TopologyError("Топологическая характеристика не вычисляется: граф несвязный.")


def _bfs_shortest_paths_from_source(neighbors, source, n):
    dist = [-1] * n
    sigma = [0] * n
    dist[source] = 0
    sigma[source] = 1
    queue = deque([source])
    while queue:
        vertex = queue.popleft()
        for neighbor in neighbors[vertex]:
            if dist[neighbor] < 0:
                dist[neighbor] = dist[vertex] + 1
                queue.append(neighbor)
            if dist[neighbor] == dist[vertex] + 1:
                sigma[neighbor] += sigma[vertex]
    return dist, sigma


def _all_pairs_shortest_paths_python(a):
    n = a.shape[0]
    distances = np.full((n, n), np.inf, dtype=float)
    sigma_all = [[0] * n for _ in range(n)]
    neighbors = [list(map(int, np.flatnonzero(a[v]))) for v in range(n)]
    for source in range(n):
        dist, sigma = _bfs_shortest_paths_from_source(neighbors, source, n)
        for target in range(n):
            if dist[target] >= 0:
                distances[source, target] = dist[target]
                sigma_all[source][target] = sigma[target]
    return distances, sigma_all

def _all_pairs_shortest_paths(a: np.ndarray):
    """Возвращает расстояния и число кратчайших путей для каждой пары."""
    if _all_pairs_numba is not None:
        distance_array, sigma_array = _all_pairs_numba(a.astype(np.int64))
        return distance_array, sigma_array.tolist()
    return _all_pairs_shortest_paths_python(a)


try:
    from numba import njit

    @njit(cache=True)
    def _all_pairs_numba(a):
        n = a.shape[0]
        all_distances = np.full((n, n), np.inf, dtype=np.float64)
        all_sigma = np.zeros((n, n), dtype=np.float64)
        for source in range(n):
            distance = np.full(n, -1, dtype=np.int64)
            sigma = np.zeros(n, dtype=np.float64)
            distance[source] = 0
            sigma[source] = 1.0
            queue = np.empty(n, dtype=np.int64)
            head = 0
            tail = 1
            queue[0] = source
            while head < tail:
                v = queue[head]
                head += 1
                for w in range(n):
                    if a[v, w] != 0:
                        if distance[w] < 0:
                            distance[w] = distance[v] + 1
                            queue[tail] = w
                            tail += 1
                        if distance[w] == distance[v] + 1:
                            sigma[w] += sigma[v]
            for target in range(n):
                if distance[target] >= 0:
                    all_distances[source, target] = distance[target]
                    all_sigma[source, target] = sigma[target]
        return all_distances, all_sigma


    @njit(cache=True)
    def _count_simple_paths_numba(a, source, target, limit, step_limit):
        """Итеративный DFS; возвращает код результата и число поисковых шагов."""
        n = a.shape[0]
        visited = np.zeros(n, dtype=np.uint8)
        path = np.empty(n, dtype=np.int64)
        next_neighbor = np.zeros(n, dtype=np.int64)
        depth = 0
        path[0] = source
        visited[source] = 1
        count = 0
        steps = 0

        while depth >= 0:
            steps += 1
            if 0 <= step_limit < steps:
                return -2, steps
            current = path[depth]
            if current == target:
                count += 1
                if count > limit:
                    return -1, steps
                visited[current] = 0
                depth -= 1
                continue

            neighbor = next_neighbor[depth]
            while neighbor < n and (a[current, neighbor] == 0 or visited[neighbor] != 0):
                neighbor += 1

            if neighbor < n:
                next_neighbor[depth] = neighbor + 1
                depth += 1
                path[depth] = neighbor
                next_neighbor[depth] = 0
                visited[neighbor] = 1
            else:
                visited[current] = 0
                depth -= 1

        return count, steps


    @njit(cache=True)
    def _brandes_numba_bfs(a, source):
        n = a.shape[0]
        stack = np.empty(n, dtype=np.int64)
        stack_size = 0
        predecessors = np.full((n, n), -1, dtype=np.int64)
        pred_count = np.zeros(n, dtype=np.int64)
        sigma = np.zeros(n, dtype=np.float64)
        sigma[source] = 1.0
        distance = np.full(n, -1, dtype=np.int64)
        distance[source] = 0
        queue = np.empty(n, dtype=np.int64)
        head, tail = 0, 1
        queue[0] = source
        while head < tail:
            vertex = queue[head]
            head += 1
            stack[stack_size] = vertex
            stack_size += 1
            for neighbor in range(n):
                if a[vertex, neighbor] == 0:
                    continue
                if distance[neighbor] < 0:
                    distance[neighbor] = distance[vertex] + 1
                    queue[tail] = neighbor
                    tail += 1
                if distance[neighbor] == distance[vertex] + 1:
                    sigma[neighbor] += sigma[vertex]
                    predecessors[neighbor, pred_count[neighbor]] = vertex
                    pred_count[neighbor] += 1
        return stack, stack_size, predecessors, pred_count, sigma

    @njit(cache=True)
    def _brandes_numba_accumulate(source, stack, stack_size, predecessors, pred_count, sigma, n):
        vertex = np.zeros(n, dtype=np.float64)
        edge = np.zeros((n, n), dtype=np.float64)
        dependency = np.zeros(n, dtype=np.float64)
        while stack_size > 0:
            stack_size -= 1
            w = stack[stack_size]
            for index in range(pred_count[w]):
                v = predecessors[w, index]
                contribution = (sigma[v] / sigma[w]) * (1.0 + dependency[w])
                if v < w:
                    edge[v, w] += contribution
                else:
                    edge[w, v] += contribution
                dependency[v] += contribution
            if w != source:
                vertex[w] += dependency[w]
        return vertex, edge

    @njit(cache=True)
    def _brandes_numba(a):
        n = a.shape[0]
        vertex = np.zeros(n, dtype=np.float64)
        edge = np.zeros((n, n), dtype=np.float64)
        for source in range(n):
            stack, stack_size, predecessors, pred_count, sigma = _brandes_numba_bfs(a, source)
            vertex_part, edge_part = _brandes_numba_accumulate(
                source, stack, stack_size, predecessors, pred_count, sigma, n
            )
            vertex += vertex_part
            edge += edge_part
        vertex /= 2.0
        edge /= 2.0
        return vertex, edge

except Exception:  # Numba необязателен; ниже предусмотрен чистый Python fallback.
    _all_pairs_numba = None
    _brandes_numba = None
    _count_simple_paths_numba = None


def _brandes_python_bfs(neighbors, n, source):
    stack = []
    predecessors = [[] for _ in range(n)]
    sigma = [0.0] * n
    sigma[source] = 1.0
    distance = [-1] * n
    distance[source] = 0
    queue = deque([source])
    while queue:
        vertex = queue.popleft()
        stack.append(vertex)
        for neighbor in neighbors[vertex]:
            if distance[neighbor] < 0:
                distance[neighbor] = distance[vertex] + 1
                queue.append(neighbor)
            if distance[neighbor] == distance[vertex] + 1:
                sigma[neighbor] += sigma[vertex]
                predecessors[neighbor].append(vertex)
    return stack, predecessors, sigma


def _brandes_python_accumulate(source, stack, predecessors, sigma, vertex, edge):
    dependency = [0.0] * len(vertex)
    while stack:
        w = stack.pop()
        for v in predecessors[w]:
            contribution = (sigma[v] / sigma[w]) * (1.0 + dependency[w])
            key = (min(v, w), max(v, w))
            edge[key] += contribution
            dependency[v] += contribution
        if w != source:
            vertex[w] += dependency[w]


def _brandes_python(a):
    n = a.shape[0]
    vertex = [0.0] * n
    edge = {(i, j): 0.0 for i in range(n) for j in range(i + 1, n) if a[i, j]}
    neighbors = [list(map(int, np.flatnonzero(a[v]))) for v in range(n)]
    for source in range(n):
        stack, predecessors, sigma = _brandes_python_bfs(neighbors, n, source)
        _brandes_python_accumulate(source, stack, predecessors, sigma, vertex, edge)
    return [value / 2.0 for value in vertex], {key: value / 2.0 for key, value in edge.items()}

def _brandes_undirected(a: np.ndarray):
    """Ненормированные посредничества вершин и рёбер (граф невзвешенный)."""
    if _brandes_numba is not None:
        vertex_array, edge_array = _brandes_numba(a.astype(np.int64))
        n = a.shape[0]
        edge = {
            (i, j): float(edge_array[i, j])
            for i in range(n) for j in range(i + 1, n) if a[i, j]
        }
        return vertex_array.tolist(), edge
    return _brandes_python(a)


def path_share(Ck: np.ndarray) -> float:
    """Возвращает долю упорядоченных пар с хотя бы одним k-путём.

    В долю входит каждая пара (i, j), i != j, независимо от количества
    маршрутов между вершинами. Диагональ не учитывается.
    """
    matrix = np.asarray(Ck)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise TopologyError("Матрица C(k) должна быть квадратной.")
    n = matrix.shape[0]
    if n < 2:
        return 0.0
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    connected_pairs = np.count_nonzero(off_diagonal > 0)
    return float(connected_pairs / (n * (n - 1)))


def _k_path_share_for_length(a: np.ndarray, k: int) -> float:
    """Вычисляет долю пар по матрице C(k)=C(1)^k.

    Для матрицы маршрутов сохраняются единицы на диагонали: ожидание в
    вершине не меняет достижимость пары на следующих шагах.
    """
    c1 = a.astype(bool)
    np.fill_diagonal(c1, True)
    return path_share(np.linalg.matrix_power(c1, k))


def _average_k_walks(a: np.ndarray, k: int) -> float | None:
    """Доля пар, между которыми существует хотя бы один маршрут длины k."""
    n = a.shape[0]
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= n - 1:
        raise TopologyError(f"Длина маршрута k должна быть целым числом от 1 до {n - 1}.")
    return _k_path_share_for_length(a, k)


def _average_k_walks_all_lengths(a: np.ndarray) -> dict[int, float]:
    """Доли пар для всех допустимых длин k=1..N−1."""
    n = a.shape[0]
    c1 = a.astype(bool)
    np.fill_diagonal(c1, True)
    reachable = c1
    result = {}
    for k in range(1, n):
        share = path_share(reachable)
        result[k] = share
        if share == 1:
            result.update(dict.fromkeys(range(k + 1, n), 1.0))
            break
        if k < n - 1:
            reachable = c1 @ reachable
    return result


def calculate_k_paths_all_lengths(matrix) -> dict[int, float]:
    """Рассчитывает долю пар с путём длины k для всех k=1..N−1."""
    a = _adjacency(matrix)
    _require_connected(a)
    return _average_k_walks_all_lengths(a)


# Верхний предел нужен для контроля времени точного перебора всех простых путей.
# Для N>=50 лимит ниже: число пар резко растёт, а точный подсчёт простых путей
# имеет экспоненциальную сложность. Любое возвращаемое числовое значение Q остаётся
# точным; при превышении лимита значение не усечается, а отмечается как недоступное.
MAX_SIMPLE_PATHS_PER_PAIR = 1_000_000
MAX_SIMPLE_PATHS_PER_PAIR_LARGE_GRAPH = 1_000_000


def _simple_path_limits(n: int) -> tuple[int, int | None]:
    """Возвращает совместную пару ограничений: число путей и бюджет DFS."""
    path_limit = MAX_SIMPLE_PATHS_PER_PAIR_LARGE_GRAPH if n >= 50 else MAX_SIMPLE_PATHS_PER_PAIR
    search_budget = None if n < 50 else max(5_000_000, n * 50_000)
    return path_limit, search_budget


def _count_simple_paths_with_steps(
    a: np.ndarray,
    source: int,
    target: int,
    limit: int = MAX_SIMPLE_PATHS_PER_PAIR,
    step_limit: int | None = None,
    neighbors: list[list[int]] | None = None,
):
    """Возвращает (число путей или None, шаги DFS, причину остановки)."""
    if source == target:
        return 1, 0, None
    effective_step_limit = -1 if step_limit is None else int(step_limit)
    if _count_simple_paths_numba is not None:
        result, steps = _count_simple_paths_numba(
            a.astype(np.int64), source, target, int(limit), effective_step_limit
        )
        if result == -1:
            return None, int(steps), "path_limit"
        if result == -2:
            return None, int(steps), "search_budget"
        return int(result), int(steps), None

    n = a.shape[0]
    if neighbors is None:
        neighbors = [list(map(int, np.flatnonzero(a[v]))) for v in range(n)]
    count = 0
    steps = 0
    stop_reason = None
    visited = {source}

    def visit(vertex: int) -> bool:
        nonlocal count, steps, stop_reason
        steps += 1
        if step_limit is not None and steps > step_limit:
            stop_reason = "search_budget"
            return True
        if vertex == target:
            count += 1
            if count > limit:
                stop_reason = "path_limit"
                return True
            return False
        for neighbor in neighbors[vertex]:
            if neighbor in visited:
                continue
            visited.add(neighbor)
            stopped = visit(neighbor)
            visited.remove(neighbor)
            if stopped:
                return True
        return False

    if visit(source):
        return None, steps, stop_reason
    return count, steps, None


def _subset_dp_source_counts(a, source, limit, neighbors, full_size, cap):
    n = a.shape[0]
    start_mask = 1 << source
    dp = np.zeros((full_size, n), dtype=np.int64)
    dp[start_mask, source] = 1
    totals = [0] * n
    for mask in range(full_size):
        if not (mask & start_mask):
            continue
        row = dp[mask]
        for current in range(n):
            path_count = int(row[current])
            if path_count == 0:
                continue
            if current > source:
                totals[current] = min(cap, totals[current] + path_count)
                if totals[current] > limit:
                    return None, (source, current), "path_limit"
            for neighbor in neighbors[current]:
                bit = 1 << neighbor
                if not (mask & bit):
                    new_mask = mask | bit
                    dp[new_mask, neighbor] = min(
                        cap, int(dp[new_mask, neighbor]) + path_count
                    )
    return totals, None, None

def _subset_dp_simple_path_counts(
    a: np.ndarray, pairs: list[tuple[int, int]], limit: int
) -> tuple[dict[tuple[int, int], int] | None, tuple[int, int] | None, str | None]:
    """Точный подсчёт всех пар методом динамики по подмножествам (N≤10)."""
    n = a.shape[0]
    counts = {}
    cap = limit + 1
    neighbors = [list(map(int, np.flatnonzero(a[v]))) for v in range(n)]
    full_size = 1 << n
    for source in range(n - 1):
        totals, exceeded_pair, failure_reason = _subset_dp_source_counts(
            a, source, limit, neighbors, full_size, cap
        )
        if failure_reason is not None:
            return None, exceeded_pair, failure_reason
        for target in range(source + 1, n):
            counts[(source, target)] = totals[target]
    return counts, None, None


def _dfs_simple_path_counts(
    a: np.ndarray, pairs: list[tuple[int, int]], limit: int, search_step_limit: int | None
) -> tuple[dict[tuple[int, int], int] | None, tuple[int, int] | None, str | None]:
    """Точно считает пары DFS, соблюдая общий бюджет шагов для всего графа."""
    counts: dict[tuple[int, int], int] = {}
    steps_used = 0
    neighbors = [list(map(int, np.flatnonzero(a[v]))) for v in range(a.shape[0])]
    for i, j in pairs:
        remaining_steps = None if search_step_limit is None else search_step_limit - steps_used
        if remaining_steps is not None and remaining_steps <= 0:
            return None, (i, j), "search_budget"
        value, used_steps, stop_reason = _count_simple_paths_with_steps(
            a, i, j, limit=limit, step_limit=remaining_steps, neighbors=neighbors
        )
        steps_used += used_steps
        if stop_reason is not None:
            return None, (i, j), stop_reason
        counts[(i, j)] = value
    return counts, None, None


def _simple_path_closed_form_counts(a, pairs):
    n = a.shape[0]
    edge_count = int(np.sum(a) // 2)
    if edge_count == n - 1:
        return {pair: 1 for pair in pairs}
    degrees = np.sum(a, axis=1)
    terminal_vertices, terminal_pairs = _degree_one_pairs(a)
    if len(terminal_vertices) == 2:
        terminals = set(terminal_vertices)
        internal = [vertex for vertex in range(n) if vertex not in terminals]
        if all(int(degrees[vertex]) == 2 for vertex in internal):
            return {pair: 1 for pair in pairs}
    if edge_count == n and int(np.max(degrees)) <= 2:
        return {pair: 2 for pair in pairs}
    return None


def _dispatch_simple_path_algorithm(a, pairs, limit, search_step_limit):
    n = a.shape[0]
    if n <= 10 and len(pairs) == n * (n - 1) // 2:
        return _subset_dp_simple_path_counts(a, pairs, limit)
    a_int = a.astype(np.int64, copy=False)
    a2 = a_int @ a_int
    a3 = a2 @ a_int
    degrees = np.sum(a_int, axis=1, dtype=np.int64)
    repeated_walks = a_int * (degrees[:, None] + degrees[None, :] - 1)
    lower_bound = a_int + a2 + a3 - repeated_walks
    exceeded_pair = next(
        ((i, j) for i, j in pairs if int(lower_bound[i, j]) > limit), None
    )
    if exceeded_pair is not None:
        return None, exceeded_pair, "path_limit"
    return _dfs_simple_path_counts(a, pairs, limit, search_step_limit)

def _all_pair_simple_path_counts(
    a: np.ndarray,
    limit: int | None = None,
    search_step_limit: int | None = None,
    pairs: list[tuple[int, int]] | None = None,
):
    """Считает простые пути по парам i<j без возврата частичного результата."""
    n = a.shape[0]
    default_limit, default_budget = _simple_path_limits(n)
    limit = default_limit if limit is None else limit
    search_step_limit = default_budget if search_step_limit is None else search_step_limit
    selected_pairs = list(combinations(range(n), 2)) if pairs is None else list(pairs)
    if not selected_pairs:
        return {}, None, "no_terminal_pairs"
    closed_form = _simple_path_closed_form_counts(a, selected_pairs)
    if closed_form is not None:
        return closed_form, None, None
    return _dispatch_simple_path_algorithm(a, selected_pairs, limit, search_step_limit)

def _degree_one_pairs(a: np.ndarray) -> tuple[list[int], list[tuple[int, int]]]:
    """Возвращает вершины степени 1 и все неупорядоченные пары i<j среди них."""
    degrees = np.sum(a, axis=1)
    terminal_vertices = [int(v) for v in np.flatnonzero(degrees == 1)]
    return terminal_vertices, list(combinations(terminal_vertices, 2))


def _structural_complexity_with_reason(a: np.ndarray) -> tuple[float | None, str | None]:
    """Рассчитывает сложность Q по формуле методички.

    Для неориентированной сети висячие/тупиковые вершины имеют степень 1.
    Поэтому берутся все неупорядоченные пары таких вершин, а из среднего
    числа различных простых путей вычитается единица:

        Q = (1 / (m1*m2)) * sum(rho_ij) - 1.

    При единой группе вершин степени 1 знаменатель равен числу пар
    ``C(m, 2)``. Это эквивалентно текущему представлению пар в детализации.
    """
    _terminal_vertices, pairs = _degree_one_pairs(a)
    if not pairs:
        return None, "no_terminal_pairs"
    counts, _stopped_pair, failure_reason = _all_pair_simple_path_counts(a, pairs=pairs)
    if failure_reason is not None or counts is None:
        return None, failure_reason or "search_budget"
    mean_paths = sum(counts[pair] for pair in pairs) / len(pairs)
    return float(mean_paths - 1), None


def _betweenness_means(a: np.ndarray) -> tuple[float, float]:
    """Возвращает среднее посредничество вершин и рёбер.

    Brandes вычисляет вклад всех неупорядоченных пар s<t. Если между парой
    существует несколько кратчайших путей, вклад распределяется между ними
    пропорционально 1/σ_st. После нормирования показатель каждой вершины
    усредняется по всем N вершинам, показатель каждого канала — по всем
    существующим рёбрам E.
    """
    n = a.shape[0]
    vertex_raw, edge_raw = _brandes_undirected(a)
    vertex_denominator = ((n - 1) * (n - 2) / 2) if n > 2 else 1
    pair_denominator = n * (n - 1) / 2

    vertex_mean = float(np.mean([value / vertex_denominator for value in vertex_raw]))
    edge_mean = (
        float(np.mean([value / pair_denominator for _, value in sorted(edge_raw.items())]))
        if edge_raw else 0.0
    )
    return vertex_mean, edge_mean


def _degree_centralization(a: np.ndarray, distance_matrix) -> float | None:
    """Степень центральности β по формуле с z_max из задания.

    z_i = (1/2 * сумма всех упорядоченных расстояний) / сумма расстояний
    от вершины i до остальных. z_max = max_i z_i.
    """
    n = a.shape[0]
    if n <= 2:
        return None
    total_distance = float(np.sum(distance_matrix))
    row_sums = np.sum(distance_matrix, axis=1, dtype=np.float64)
    positive_row_sums = row_sums[row_sums > 0]
    if positive_row_sums.size == 0:
        return None
    z_max = max((total_distance / 2.0) / float(value) for value in positive_row_sums)
    denominator = z_max * (n - 2)
    if denominator == 0:
        return None
    beta = ((n - 1) * (2.0 * z_max - n)) / denominator
    return float(beta)



def calculate_characteristics(matrix, selected, diagnostics: dict | None = None, k: int = 1) -> dict:
    """Рассчитывает выбранные характеристики; diagnostics получает пояснение недоступного Q."""
    a = _adjacency(matrix)
    _require_connected(a)
    n = a.shape[0]
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= n - 1:
        raise TopologyError(f"Длина маршрута k должна быть целым числом от 1 до {n - 1}.")
    selected = tuple(selected)
    if not selected:
        raise TopologyError("Не выбрана ни одна топологическая характеристика.")
    unknown = set(selected) - {
        "k_paths", "average_degree", "diameter", "average_path_length",
        "pair_shortest_path", "reliability_reserve", "vertex_betweenness",
        "edge_betweenness", "degree_centralization", "structural_complexity"
    }
    if unknown:
        raise TopologyError(f"Неизвестные характеристики: {', '.join(sorted(unknown))}.")

    edge_count = int(np.sum(a) // 2)
    if edge_count < n - 1:
        raise TopologyError("Связный граф должен содержать не менее N−1 рёбер.")

    cache = {}

    def get_distances():
        if "distances" not in cache:
            distances, sigma = _all_pairs_shortest_paths(a)
            if not np.isfinite(distances).all():
                raise TopologyError("Невозможно получить расстояния между всеми парами вершин.")
            cache["distances"] = distances
            cache["sigma"] = sigma
        return cache["distances"], cache["sigma"]

    def get_betweenness_means():
        if "betweenness_means" not in cache:
            cache["betweenness_means"] = _betweenness_means(a)
        return cache["betweenness_means"]

    def calculate_q():
        value, failure_reason = _structural_complexity_with_reason(a)
        if diagnostics is not None and failure_reason is not None:
            diagnostics["structural_complexity_failure_reason"] = failure_reason
        return value

    def calculate_k_paths():
        return _average_k_walks(a, k)

    calculators = {
        "k_paths": calculate_k_paths,
        # Однострочные формулы размещены в реестре характеристик, а не
        # вынесены в отдельные функции-обёртки без собственной логики.
        "average_degree": lambda: float(np.mean(np.sum(a, axis=1))),
        "diameter": lambda: float(np.max(get_distances()[0])),
        "average_path_length": lambda: float(np.mean([
            get_distances()[0][i, j] for i, j in combinations(range(n), 2)
        ])),
        # По принятому правилу характеристики 4 и 5 используют одно усреднение.
        "pair_shortest_path": lambda: float(np.mean([
            get_distances()[0][i, j] for i, j in combinations(range(n), 2)
        ])),
        # Доля существующих рёбер, которые можно удалить без потери связности.
        "reliability_reserve": lambda: float((edge_count - (n - 1)) / edge_count),
        "vertex_betweenness": lambda: get_betweenness_means()[0],
        "edge_betweenness": lambda: get_betweenness_means()[1],
        "degree_centralization": lambda: _degree_centralization(a, get_distances()[0]),
        "structural_complexity": calculate_q,
    }
    return {name: calculators[name]() for name in selected}
