"""Белый ящик: 40 адресных тестов, каждый проверяет одну ветвь."""
from decimal import Decimal
import random

import numpy as np
import pytest

import experiment
import modifier
import topology.characteristics as topology
from config import max_removable_edges
from experiment import ExperimentRunner, ValidationError, validate_parameters
from generator import generate_complete_graph
from modifier import is_connected, remove_edges_random
from results_store import ResultsStore
from stats.descriptors import calculate_descriptors
from stats.histogram import build_histogram


def _path_matrix(n: int) -> np.ndarray:
    a = np.eye(n, dtype=np.int8)
    for i in range(n - 1):
        a[i, i + 1] = a[i + 1, i] = 1
    return a


def _path_without_diagonal(n: int) -> np.ndarray:
    a = _path_matrix(n)
    np.fill_diagonal(a, 0)
    return a.astype(np.int64)


def test_wb01_generate_complete_graph_valid_size():
    """Проверяет ветвь успешного формирования полного графа."""
    graph = generate_complete_graph(10)
    assert graph.shape == (10, 10)
    assert np.all(graph == 1)


def test_wb02_generate_complete_graph_rejects_boolean_size():
    """Проверяет отказ генератора при логическом значении вместо размера."""
    with pytest.raises(ValueError):
        generate_complete_graph(True)


def test_wb03_validate_matrix_rejects_non_square_matrix():
    """Проверяет ветвь отклонения неквадратной матрицы."""
    with pytest.raises(ValueError, match="квадратной"):
        modifier._validate_matrix([[1, 0, 1], [0, 1, 0]])


def test_wb04_validate_matrix_rejects_non_binary_values():
    """Проверяет ветвь отклонения значений вне множества 0 и 1."""
    with pytest.raises(ValueError, match="только 0 и 1"):
        modifier._validate_matrix([[1, 0.5], [0.5, 1]])


def test_wb05_validate_matrix_rejects_asymmetric_matrix():
    """Проверяет ветвь отклонения несимметричной матрицы."""
    with pytest.raises(ValueError, match="симметричной"):
        modifier._validate_matrix([[1, 1], [0, 1]])


def test_wb06_validate_matrix_rejects_zero_diagonal():
    """Проверяет ветвь сохранения единиц на главной диагонали."""
    with pytest.raises(ValueError, match="Диагональные единицы"):
        modifier._validate_matrix([[0, 1], [1, 1]])


def test_wb07_is_connected_returns_true_for_connected_graph():
    """Проверяет положительную ветвь обхода связного графа."""
    assert is_connected(_path_matrix(4)) is True


def test_wb08_is_connected_returns_false_for_disconnected_graph():
    """Проверяет ветвь, в которой обход не достигает всех вершин."""
    graph = np.eye(3, dtype=np.int8)
    assert is_connected(graph) is False


def test_wb09_spanning_tree_edges_rejects_disconnected_graph():
    """Проверяет отказ построения остова для несвязного входа."""
    with pytest.raises(ValueError, match="связным"):
        modifier._spanning_tree_edges(np.eye(3, dtype=np.int8))


def test_wb10_remove_edges_zero_returns_unchanged_graph():
    """Проверяет ранний возврат при M=0."""
    original = generate_complete_graph(4)
    result, removed = remove_edges_random(original, 0, random.Random(1))
    assert removed == []
    assert np.array_equal(result, original)


def test_wb11_remove_edges_positive_count_removes_unique_pairs():
    """Проверяет ветвь обычного удаления заданного числа различных рёбер."""
    result, removed = remove_edges_random(generate_complete_graph(6), 3, random.Random(5))
    assert len(removed) == len(set(removed)) == 3
    assert np.array_equal(result, result.T)
    assert is_connected(result)


def test_wb12_remove_edges_maximum_leaves_spanning_tree():
    """Проверяет предельную ветвь удаления с сохранением остова."""
    result, removed = remove_edges_random(generate_complete_graph(5), max_removable_edges(5), random.Random(8))
    assert len(removed) == 6
    assert int(np.count_nonzero(np.triu(result, 1))) == 4
    assert is_connected(result)


def test_wb13_remove_edges_rejects_negative_count():
    """Проверяет ветвь отклонения отрицательного количества удалений."""
    with pytest.raises(ValueError, match="неотрицательным"):
        remove_edges_random(generate_complete_graph(4), -1)


def test_wb14_remove_edges_rejects_removal_that_breaks_tree():
    """Проверяет отказ при попытке удалить мост из дерева."""
    with pytest.raises(ValueError, match="не более 0"):
        remove_edges_random(_path_matrix(4), 1)


def test_wb15_validate_n_and_m_accepts_allowed_size():
    """Проверяет положительную ветвь проверки N и M."""
    assert validate_parameters(20, 0, repetitions=1).n == 20


def test_wb16_validate_n_and_m_accepts_any_size():
    """Проверяет, что произвольное целое N (не меньше 2) допускается."""
    assert validate_parameters(11, 0, repetitions=1).n == 11


def test_wb17_validate_n_and_m_rejects_negative_m():
    """Проверяет ветвь отклонения отрицательного M."""
    with pytest.raises(ValidationError, match="не может быть отрицательным"):
        validate_parameters(10, -1, repetitions=1)


def test_wb18_validate_n_and_m_rejects_m_above_limit():
    """Проверяет ветвь превышения максимально допустимого M."""
    with pytest.raises(ValidationError, match="не может превышать"):
        validate_parameters(10, max_removable_edges(10) + 1, repetitions=1)


def test_wb19_validate_experiment_options_builds_all_k_values():
    """Проверяет автоматическое формирование диапазона k=1..N−1."""
    params = validate_parameters(10, 0, repetitions=1)
    assert params.k_values == tuple(range(1, 10))


def test_wb20_calculate_k_paths_all_lengths_matches_single_k():
    """Проверяет расчёт числа k-звенных маршрутов сразу для всех k."""
    from topology.characteristics import calculate_k_paths_all_lengths

    matrix = generate_complete_graph(10)
    all_values = calculate_k_paths_all_lengths(matrix)
    assert list(all_values) == list(range(1, 10))
    for k in (1, 2, 9):
        expected = topology.calculate_characteristics(matrix, ["k_paths"], k=k)["k_paths"]
        assert all_values[k] == expected


def test_wb21_adjacency_rejects_asymmetric_topology_matrix():
    """Проверяет ветвь отклонения несимметричной матрицы топологическим модулем."""
    with pytest.raises(topology.TopologyError, match="симметричной"):
        topology._adjacency([[1, 1], [0, 1]])


def test_wb22_require_connected_rejects_disconnected_topology():
    """Проверяет ветвь отказа топологического расчёта для несвязного графа."""
    with pytest.raises(topology.TopologyError, match="несвязный"):
        topology._require_connected(np.zeros((3, 3), dtype=np.int64))


def test_wb23_calculate_characteristics_computes_path_diameter():
    """Проверяет расчёт диаметра на линейном графе."""
    result = topology.calculate_characteristics(_path_matrix(4), ["diameter"])
    assert result["diameter"] == 3


def test_wb24_calculate_characteristics_computes_average_degree():
    """Проверяет формулу средней степени вершины на полном графе K4."""
    result = topology.calculate_characteristics(generate_complete_graph(4), ["average_degree"])
    assert result["average_degree"] == pytest.approx(3.0)


def test_wb25_all_pairs_shortest_paths_python_counts_equal_routes():
    """Проверяет подсчёт двух равных кратчайших маршрутов в ромбовидном графе."""
    diamond = np.array([[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]])
    distances, routes = topology._all_pairs_shortest_paths_python(diamond)
    assert distances[0, 3] == 2
    assert routes[0][3] == 2


def test_wb26_average_k_walks_returns_mean_for_all_vertex_pairs():
    """Проверяет усреднение k-маршрутов по всем неупорядоченным парам вершин."""
    star = np.array([[0, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]])
    assert topology._average_k_walks(star, 1) == Decimal("0.5")


def test_wb27_path_share_rejects_non_square_matrix():
    """Проверяет отклонение неквадратной матрицы маршрутов."""
    with pytest.raises(topology.TopologyError, match="квадратной"):
        topology.path_share(np.zeros((2, 3), dtype=np.int64))


def test_wb28_count_simple_paths_stops_when_path_limit_exceeded():
    """Проверяет остановку поиска после превышения лимита простых путей."""
    complete = np.ones((5, 5), dtype=np.int64) - np.eye(5, dtype=np.int64)
    count, _steps, reason = topology._count_simple_paths_with_steps(
        complete, 0, 1, limit=1, step_limit=None
    )
    assert count is None
    assert reason == "path_limit"


def test_wb29_dfs_simple_path_counts_stops_on_search_budget():
    """Проверяет ветвь исчерпания общего бюджета шагов DFS."""
    diamond = np.array([[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]])
    counts, pair, reason = topology._dfs_simple_path_counts(
        diamond, [(0, 3)], limit=10, search_step_limit=1
    )
    assert counts is None and pair == (0, 3)
    assert reason == "search_budget"


def test_wb30_degree_one_pairs_finds_leaf_pair():
    """Проверяет выделение пары вершин степени один для расчёта Q."""
    vertices, pairs = topology._degree_one_pairs(_path_without_diagonal(4))
    assert vertices == [0, 3]
    assert pairs == [(0, 3)]


def test_wb31_structural_complexity_reports_unavailable_without_leaf_pair():
    """Проверяет ветвь отсутствия Q, если в графе нет пары листьев."""
    value, reason = topology._structural_complexity_with_reason(np.ones((4, 4), dtype=np.int64) - np.eye(4, dtype=np.int64))
    assert value is None
    assert reason is not None


def test_wb32_degree_centralization_returns_none_for_two_vertices():
    """Проверяет особую ветвь β для графа из двух вершин."""
    graph = np.array([[0, 1], [1, 0]], dtype=np.int64)
    distances = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert topology._degree_centralization(graph, distances) is None


def test_wb33_decimal_descriptors_calculate_exact_mean():
    """Проверяет Decimal-ветвь расчёта статистических дескрипторов."""
    result = calculate_descriptors([Decimal("0.1"), Decimal("0.2"), Decimal("0.3")])
    assert result["mean"] == Decimal("0.2")


def test_wb34_float_descriptors_handle_constant_sample():
    """Проверяет ветвь постоянной выборки с нулевым СКО."""
    result = calculate_descriptors([4.0, 4.0, 4.0])
    assert result["std"] == 0.0
    assert result["skewness"] is None and result["excess"] is None


def test_wb35_build_histogram_handles_constant_decimal_sample():
    """Проверяет построение гистограммы для постоянной Decimal-выборки."""
    result = build_histogram([Decimal("2.5")] * 4)
    assert result["counts"] == [4]
    assert result["relative_frequencies"] == [1.0]
    assert result["constant_sample"] is True
    assert result["constant_value"] == "2.5"


def test_wb36_build_histogram_rejects_empty_sample():
    """Проверяет ветвь отказа построения гистограммы для пустой выборки."""
    with pytest.raises(ValueError, match="пустой"):
        build_histogram([])


def test_wb37_relative_frequencies_reject_wrong_total():
    """Проверяет отказ нормировки, когда сумма частот не равна размеру выборки."""
    with pytest.raises(ValueError, match="совпадать"):
        from stats.histogram import _relative_frequencies_from_counts
        _relative_frequencies_from_counts([1, 2], expected_total=4)


def test_wb38_normalize_removed_edges_rejects_duplicate_edge_records():
    """Проверяет ветвь отклонения повторной записи одного удалённого ребра."""
    base = generate_complete_graph(4)
    modified = base.copy()
    modified[0, 1] = modified[1, 0] = 0
    normalized = experiment._normalize_removed_edges(base, modified, [(0, 1), (0, 1)], 4)
    assert normalized == [(0, 1), (0, 1)]
    assert experiment._modified_graph_is_valid(base, modified, [(0, 1), (0, 1)], 2, 4) is False


def test_wb39_results_store_rejects_non_finite_value():
    """Проверяет защиту хранилища от бесконечного значения характеристики."""
    store = ResultsStore()
    with pytest.raises(ValueError, match="бесконечное"):
        store.add(10, 0, "diameter", float("inf"))


def test_wb40_cancelled_experiment_raises_before_next_iteration():
    """Проверяет ветвь отмены эксперимента по установленному событию."""
    import threading
    event = threading.Event()
    event.set()
    with pytest.raises(experiment.ExperimentCancelled):
        experiment._raise_if_cancelled(event)


def test_wb41_remove_edges_random_order_depends_on_seed_and_is_reproducible():
    """Проверяет рандомизацию порядка рёбер и воспроизводимость при фиксированном seed."""
    graph = generate_complete_graph(10)
    first, first_edges = remove_edges_random(graph, 10, random.Random(2026))
    repeat, repeat_edges = remove_edges_random(graph, 10, random.Random(2026))
    other, other_edges = remove_edges_random(graph, 10, random.Random(2027))
    assert first_edges == repeat_edges
    assert np.array_equal(first, repeat)
    assert set(first_edges) != set(other_edges)
    assert is_connected(first) and is_connected(other)
    assert len(first_edges) == len(set(first_edges)) == 10
    assert len(other_edges) == len(set(other_edges)) == 10

    # Разные seed должны давать разные допустимые наборы удалённых рёбер.
    sampled_sets = set()
    for seed in range(50):
        _modified, removed_edges = remove_edges_random(
            generate_complete_graph(10), 5, random.Random(seed)
        )
        sampled_sets.add(frozenset(removed_edges))
    assert len(sampled_sets) == 50
