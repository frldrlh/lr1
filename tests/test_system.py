"""Системная верификация сквозных сценариев от параметров до результата."""
import copy
import pytest

from config import CHARACTERISTIC_ORDER
from experiment import ExperimentRunner, ValidationError, validate_parameters
from generator import generate_complete_graph
from topology.characteristics import calculate_characteristics
from stats.descriptors import calculate_descriptors
from stats.histogram import build_histogram
from verification import verify_control_graph


def test_st01_full_experiment_completes_1000_repetitions_for_all_metrics():
    """Полная серия формирует десять выборок, статистики и гистограммы по 1000 наблюдений."""
    params = validate_parameters(10, 36, CHARACTERISTIC_ORDER, repetitions=1000)
    result = ExperimentRunner(seed=20261202).run(params)
    assert result["repetitions"] == 1000
    assert len(result["results"]) == len(CHARACTERISTIC_ORDER) + (params.n - 2)
    for item in result["results"].values():
        assert item["statistics"] is not None
        assert item["statistics"]["count"] == 1000
        assert item["histogram"] is not None
        assert item["histogram"]["total_count"] == 1000
        assert sum(item["histogram"]["counts"]) == 1000
        assert item["histogram"]["relative_sum"] == pytest.approx(1.0)
    average_degree = result["results"]["average_degree"]
    expected = 2 * (45 - 36) / 10
    assert average_degree["sample"] == pytest.approx([expected] * 1000)
    assert average_degree["statistics"]["std"] == 0
    assert result["results"]["average_path_length"]["sample"] == result["results"]["pair_shortest_path"]["sample"]
    checks = {item["name"]: item["status"] for item in result["quality_checks"]}
    assert checks["Полнота эксперимента"] == "ВЫПОЛНЕНО"
    assert checks["Топологические расчёты"] == "ВЫПОЛНЕНО"
    assert checks["Статистическая обработка"] == "ВЫПОЛНЕНО"
    assert checks["Построение гистограмм"] == "ВЫПОЛНЕНО"


def test_st02_invalid_parameters_prevent_system_run():
    """Негативный системный сценарий завершается диагностикой до создания серии."""
    for n, m in ((10, 37), (10, -1), (1, 0)):
        with pytest.raises(ValidationError):
            validate_parameters(n, m)


def test_st03_control_graph_verification_is_complete_and_does_not_change_run_result():
    """Пять контрольных графов проходят сверку, а отдельная проверка не меняет ранее полученные данные."""
    params = validate_parameters(10, 2, ["average_degree", "diameter"], repetitions=5)
    result = ExperimentRunner(seed=17).run(params)
    before = copy.deepcopy(result)
    reports = verify_control_graph()
    assert len(reports) == 5
    assert sum(row["passed_count"] for row in reports) == 50
    assert sum(row["total_count"] for row in reports) == 50
    assert all(row["passed"] for row in reports)
    assert result["results"] == before["results"]
    assert result["quality_checks"] == before["quality_checks"]
    assert result["removed_edges"] == before["removed_edges"]


def test_st04_result_view_contains_statistics_and_normalized_histogram():
    """Сквозная подготовка представления возвращает полную таблицу статистик и нормированную гистограмму."""
    params = validate_parameters(10, 1, ["average_degree"], repetitions=10)
    item = ExperimentRunner(seed=7).run(params)["results"]["average_degree"]
    assert set(item["statistics"]) == {"count", "mean", "std", "skewness", "excess"}
    assert item["statistics"]["count"] == 10
    assert item["histogram"]["total_count"] == 10
    assert len(item["histogram"]["edges"]) == len(item["histogram"]["counts"]) + 1
    assert item["histogram"]["relative_sum"] == pytest.approx(1.0)


def test_st05_all_k_lengths_and_large_network_are_independent_of_control_graphs(monkeypatch):
    """Все k=1..N−1 рассчитываются автоматически и не ограничены контрольными графами."""
    from topology.characteristics import calculate_characteristics

    params = validate_parameters(10, 0, ["k_paths"], repetitions=2)
    result = ExperimentRunner(seed=44).run(params)
    matrix = generate_complete_graph(10)
    assert result["k_values"] == list(range(1, 10))
    for k in range(1, 10):
        expected = calculate_characteristics(matrix, ["k_paths"], k=k)["k_paths"]
        assert result["results"][f"k_paths|k={k}"]["sample"] == [expected, expected]
    assert validate_parameters(200, 0, ["average_degree"], repetitions=1).k_values == tuple(range(1, 200))
    assert validate_parameters(11, 0, ["k_paths"], repetitions=1).k_values == tuple(range(1, 11))

    # Большая сеть: все длины k допустимы и не ограничиваются размером контрольных графов.
    import experiment as experiment_module
    def forbidden_control_check(*args, **kwargs):
        raise AssertionError("Основной эксперимент не должен запускать контрольные графы автоматически")
    monkeypatch.setattr(experiment_module, "_run_topology_control_check", forbidden_control_check, raising=False)
    large_params = validate_parameters(200, 0, ["average_degree", "k_paths"], repetitions=1)
    large_result = ExperimentRunner(seed=41).run(large_params)
    assert large_result["n"] == 200 and large_result["k_values"] == list(range(1, 200))
    assert large_result["results"]["average_degree"]["sample"] == [199.0]
    assert large_result["results"]["k_paths|k=50"]["sample"][0] > 0


def test_manual_chain_reports_pair_shares_for_every_length():
    import numpy as np

    matrix = np.eye(10, dtype=int)
    for i in range(9):
        matrix[i, i + 1] = matrix[i + 1, i] = 1
    params = validate_parameters(10, 36, ["k_paths"], repetitions=1)
    result = ExperimentRunner(seed=44).run(params, fixed_matrix=matrix)
    expected = [18, 34, 48, 60, 70, 78, 84, 88, 90]
    actual = [result["results"][f"k_paths|k={k}"]["sample"][0] for k in result["k_values"]]
    assert actual == pytest.approx([count / 90 for count in expected])


def test_st06_undamaged_complete_network_runs_full_series_and_marks_q_unavailable():
    """Позитивный сквозной сценарий M=0: K10 сохраняется, а Q не подменяется нулём."""
    params = validate_parameters(10, 0, CHARACTERISTIC_ORDER, repetitions=1000)
    result = ExperimentRunner(seed=20261202).run(params)
    assert result["repetitions"] == 1000
    assert result["results"]["average_degree"]["sample"] == [9.0] * 1000
    assert result["results"]["diameter"]["sample"] == [1.0] * 1000
    q = result["results"]["structural_complexity"]
    assert q["status"] == "not_computable"
    assert q["sample"] == [] and q["statistics"] is None and q["histogram"] is None
    quality = {row["name"]: row["status"] for row in result["quality_checks"]}
    assert quality["Проверка параметров N и M"] == "ВЫПОЛНЕНО"
    assert quality["Удаление рёбер и связность"] == "ВЫПОЛНЕНО"


def test_st07_degraded_network_keeps_partial_q_observation_count_consistent():
    """Позитивный сквозной сценарий частичной выборки Q после глубокой деградации."""
    params = validate_parameters(10, 34, ["average_degree", "structural_complexity"], repetitions=40)
    result = ExperimentRunner(seed=20261202).run(params)
    q = result["results"]["structural_complexity"]
    assert q["status"] == "partial"
    assert len(q["sample"]) == q["statistics"]["count"] == 38
    assert q["missing_observations"] == 2
    assert q["histogram"]["total_count"] == 38
    assert q["histogram"]["relative_sum"] == pytest.approx(1.0)


def test_st08_repeated_runs_with_same_seed_are_reproducible():
    """Позитивный системный сценарий воспроизводимости при одинаковом начальном состоянии ГСЧ."""
    params = validate_parameters(10, 12, ["average_degree", "diameter", "k_paths"], repetitions=20)
    first = ExperimentRunner(seed=1055).run(params)
    second = ExperimentRunner(seed=1055).run(params)
    assert first["results"] == second["results"]
    assert first["quality_checks"] == second["quality_checks"]
