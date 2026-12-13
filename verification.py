"""Независимая проверка алгоритмов и результатов эксперимента.

Эталонные расчёты выполняются модулем independent_oracle.py, который НЕ
импортирует вычислительные функции приложения. Для графов применяются
Флойд—Уоршелл, перебор кратчайших путей и прямое целочисленное умножение
списков. Для статистики и гистограмм используются отдельные реализации.

Здесь функции приложения вызываются только для получения фактического
результата, который сравнивается с независимым эталоном.
"""
from __future__ import annotations

from decimal import Decimal
import math
from typing import Any

import numpy as np

from config import CHARACTERISTICS
from topology.characteristics import calculate_characteristics
from stats.descriptors import calculate_descriptors
from stats.histogram import build_histogram
from independent_oracle import (
    independent_topology,
    independent_descriptors,
    independent_histogram_counts,
)


CONTROL_GRAPHS: dict[str, dict[str, Any]] = {
    "K10": {
        "name": "Полный граф K₁₀ (10 вершин)",
        "description": "Все 45 неориентированных рёбер присутствуют; для проверки K задаётся длина маршрута k.",
        "matrix": [[1] * 10 for _ in range(10)],
        "expected": {
            "k_paths": None, "average_degree": 9.0, "diameter": 1.0,
            "average_path_length": 1.0, "pair_shortest_path": 1.0,
            "reliability_reserve": 0.8, "vertex_betweenness": 0.0,
            "edge_betweenness": 0.022222222222222223,
            "degree_centralization": 0.0, "structural_complexity": None,
        },
    },
    "P10": {
        "name": "Цепь P₁₀ (10 вершин)",
        "description": "Десять вершин соединены последовательно девятью рёбрами; листья — крайние вершины.",
        "matrix": [[int(i == j or abs(i - j) == 1) for j in range(10)] for i in range(10)],
        "expected": {
            "k_paths": None, "average_degree": 1.8, "diameter": 9.0,
            "average_path_length": 3.6666666666666665, "pair_shortest_path": 3.6666666666666665,
            "reliability_reserve": 0.0, "vertex_betweenness": 1 / 3,
            "edge_betweenness": 0.40740740740740744,
            "degree_centralization": 0.5454545454545454, "structural_complexity": 0.0,
        },
    },
    "C10": {
        "name": "Цикл C₁₀ (10 вершин)",
        "description": "Десять вершин образуют цикл; для K проверяется число маршрутов заданной длины k.",
        "matrix": [[int(i == j or (j == (i + 1) % 10) or (i == (j + 1) % 10)) for j in range(10)] for i in range(10)],
        "expected": {
            "k_paths": None, "average_degree": 2.0, "diameter": 5.0,
            "average_path_length": 2.7777777777777777, "pair_shortest_path": 2.7777777777777777,
            "reliability_reserve": 0.1, "vertex_betweenness": 2 / 9,
            "edge_betweenness": 5 / 18,
            "degree_centralization": 0.0, "structural_complexity": None,
        },
    },
    "K1_9": {
        "name": "Звезда K₁,₉ (10 вершин)",
        "description": "Одна центральная вершина соединена с девятью листьями; K рассчитывается по всем 45 парам для выбранной длины k.",
        "matrix": [[int(i == j or i == 0 or j == 0) for j in range(10)] for i in range(10)],
        "expected": {
            "k_paths": None, "average_degree": 1.8, "diameter": 2.0,
            "average_path_length": 1.8, "pair_shortest_path": 1.8,
            "reliability_reserve": 0.0, "vertex_betweenness": 0.1,
            "edge_betweenness": 0.2,
            "degree_centralization": 1.0, "structural_complexity": 0.0,
        },
    },
    "C4_L2": {
        "name": "Цикл C₄ с двумя висячими вершинами (6 вершин)",
        "description": (
            "Цикл из четырёх вершин с двумя висячими вершинами, присоединёнными "
            "к противоположным вершинам; между двумя листьями существуют два простых пути, Q=2−1=1."
        ),
        "matrix": [
            [1, 1, 0, 1, 1, 0],
            [1, 1, 1, 0, 0, 0],
            [0, 1, 1, 1, 0, 1],
            [1, 0, 1, 1, 0, 0],
            [1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 1],
        ],
        "expected": {
            "k_paths": None, "average_degree": 2.0, "diameter": 4.0,
            "average_path_length": 1.8666666666666667,
            "pair_shortest_path": 1.8666666666666667,
            "reliability_reserve": 1 / 6,
            "vertex_betweenness": 0.21666666666666667,
            "edge_betweenness": 0.3111111111111111,
            "degree_centralization": 0.35714285714285715, "structural_complexity": 1.0,
        },
    },

}


def _decimal(value: Any) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _value_equal(actual: Any, expected: Any, tolerance: float = 1e-9) -> bool:
    if expected is None:
        return actual is None
    if actual is None:
        return False
    try:
        left, right = _decimal(actual), _decimal(expected)
        difference = abs(left - right)
        bound = Decimal(str(tolerance)) + Decimal(str(tolerance)) * max(abs(left), abs(right))
        return difference <= bound
    except Exception:
        return False


def _difference(actual: Any, expected: Any) -> Any:
    if actual is None or expected is None:
        return "—" if actual is expected else "не определено"
    try:
        return abs(_decimal(actual) - _decimal(expected))
    except Exception:
        return "не рассчитано"


def validate_control_graph_k(graph_id: str, k: int) -> int:
    """Проверяет k относительно размера выбранного контрольного графа.

    Размер N на вкладке основного эксперимента здесь не используется:
    контрольные графы имеют фиксированные матрицы и собственный размер.
    """
    if graph_id not in CONTROL_GRAPHS:
        raise ValueError(f"Неизвестный контрольный граф: {graph_id}.")
    graph = CONTROL_GRAPHS[graph_id]
    graph_n = len(graph["matrix"])
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError("Для контрольного графа длина маршрута k должна быть целым числом.")
    if not 1 <= k <= graph_n - 1:
        raise ValueError(
            f"Для выбранного контрольного графа «{graph['name']}» (N={graph_n}) "
            f"параметр k должен быть от 1 до {graph_n - 1}. "
            "Размер N на вкладке «Эксперимент» на эту проверку не влияет."
        )
    return k


def _validate_theoretical_k(n, k):
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= n - 1:
        raise ValueError(f"Для контрольного графа k должно быть от 1 до {n - 1}.")


def _multiply_integer_matrices(left, matrix):
    n = len(left)
    return [
        [sum(left[i][r] * int(matrix[r][j]) for r in range(n))
         for j in range(n)]
        for i in range(n)
    ]


def _theoretical_k_walk_mean(matrix: list[list[int]], k: int) -> float:
    """Точная доля пар с хотя бы одним маршрутом ровно длины k."""
    n = len(matrix)
    _validate_theoretical_k(n, k)
    power = [row[:] for row in matrix]
    for _ in range(1, k):
        power = _multiply_integer_matrices(power, matrix)
    connected_pairs = sum(
        power[i][j] > 0
        for i in range(n)
        for j in range(n)
        if i != j
    )
    return connected_pairs / (n * (n - 1))


def _control_graph_comparison_rows(fixture, k, actual, oracle, tolerance, keys=None):
    rows = []
    selected_keys = tuple(fixture["expected"]) if keys is None else tuple(keys)
    for key in selected_keys:
        fixture_expected = fixture["expected"][key]
        expected = _theoretical_k_walk_mean(fixture["matrix"], k) if key == "k_paths" else fixture_expected
        got = actual.get(key)
        oracle_value = expected if key == "k_paths" else oracle.get(key)
        manual_matches = _value_equal(oracle_value, expected, tolerance)
        application_matches = _value_equal(got, expected, tolerance)
        passed = manual_matches and application_matches
        rows.append({
            "key": key,
            "name": f"{CHARACTERISTICS[key]} (k={k})" if key == "k_paths" else CHARACTERISTICS[key],
            "expected": expected, "oracle": oracle_value, "actual": got,
            "difference": _difference(got, expected),
            "oracle_difference": _difference(oracle_value, expected),
            "status": "СОВПАДАЕТ" if passed else "РАСХОЖДЕНИЕ",
            "explanation": (
                "Эталон подтверждён независимым алгоритмом; результат приложения совпадает."
                if passed else
                "Проверить отдельно ручной эталон, независимый расчёт и результат приложения."
            ),
        })
    return rows


def _verify_graph_fixture(graph_id: str, fixture: dict[str, Any], k: int | None = 1,
                          tolerance: float = 1e-9) -> dict[str, Any]:
    """Сравнивает точный эталон с основной реализацией для одного k или для всех k."""
    matrix = np.asarray(fixture["matrix"], dtype=np.int8)
    keys = tuple(fixture["expected"])
    n = len(matrix)
    if k is not None:
        validate_control_graph_k(graph_id, k)
        k_values = [k]
    else:
        k_values = list(range(1, n))
    oracle = independent_topology(fixture["matrix"])
    if k is not None:
        actual = calculate_characteristics(matrix, keys, k=k)
        rows = _control_graph_comparison_rows(fixture, k, actual, oracle, tolerance)
    else:
        rows = []
        independent_keys = tuple(key for key in keys if key != "k_paths")
        if independent_keys:
            independent_actual = calculate_characteristics(matrix, independent_keys)
            rows.extend(_control_graph_comparison_rows(
                fixture, 1, independent_actual, oracle, tolerance, keys=independent_keys
            ))
        if "k_paths" in keys:
            for value in k_values:
                actual_k = calculate_characteristics(matrix, ["k_paths"], k=value)
                rows.extend(_control_graph_comparison_rows(
                    fixture, value, actual_k, oracle, tolerance, keys=("k_paths",)
                ))
    passed_count = sum(row["status"] == "СОВПАДАЕТ" for row in rows)
    edges = [
        (i + 1, j + 1)
        for i in range(len(matrix))
        for j in range(i + 1, len(matrix))
        if matrix[i, j] == 1
    ]
    return {
        "id": graph_id, "k": k, "k_values": k_values, "name": fixture["name"],
        "description": fixture["description"], "matrix": matrix.tolist(),
        "edges": edges, "rows": rows,
        "passed": passed_count == len(rows), "passed_count": passed_count,
        "total_count": len(rows), "tolerance": tolerance,
        "method": (
            "Теоретическое целочисленное A^k для всех k=1..N−1 "
            "и независимые алгоритмы для остальных характеристик"
            if k is None else
            "Теоретическое целочисленное A^k для выбранного k "
            "и независимые алгоритмы для остальных характеристик"
        ),
    }


def verify_control_graph(
    graph_id: str | None = None, tolerance: float = 1e-9, k: int | None = 1
) -> dict[str, Any] | list[dict[str, Any]]:
    """Проверяет один контрольный граф либо весь каталог.

    Если k=None, число k-звенных маршрутов проверяется для всех k=1..N−1.
    """
    if graph_id is None:
        return [
            _verify_graph_fixture(item_id, fixture, k=k, tolerance=tolerance)
            for item_id, fixture in CONTROL_GRAPHS.items()
        ]
    if graph_id not in CONTROL_GRAPHS:
        raise ValueError(f"Неизвестный контрольный граф: {graph_id}")
    return _verify_graph_fixture(graph_id, CONTROL_GRAPHS[graph_id], k=k, tolerance=tolerance)


# Десять независимых выборок для ручного контроля статистических формул.
# Теоретические значения зафиксированы заранее и не вычисляются из результата
# тестируемой функции. СКО, асимметрия и эксцесс используют генеральные моменты.
STATISTICS_CONTROL_SAMPLES: dict[str, dict[str, Any]] = {
    "S01": {
        "name": 'Последовательность из 30 целых чисел',
        "description": 'Тридцать последовательно возрастающих значений; проверка симметрии распределения.',
        "values": list(range(1, 31)),
        "expected": {'count': 30, 'mean': '15.5', 'std': '8.655441448399189920238214640987475749350865582836258043711310570173833', 'skewness': '0', 'excess': '-1.202669632925472747497219132369299221357063403781979977753058954393771'},
        "histogram_counts": [8, 7, 7, 8],
    },
    "S02": {
        "name": 'Постоянная выборка из 30 значений',
        "description": 'Все тридцать наблюдений одинаковы; СКО равно нулю, асимметрия и эксцесс не определены.',
        "values": [4] * 30,
        "expected": {'count': 30, 'mean': '4', 'std': '0', 'skewness': None, 'excess': None},
        "histogram_counts": [30],
    },
    "S03": {
        "name": 'Симметричная выборка из 30 значений',
        "description": 'Пятнадцать отрицательных и пятнадцать положительных значений, симметричных относительно нуля.',
        "values": list(range(-15, 0)) + list(range(1, 16)),
        "expected": {'count': 30, 'mean': '0', 'std': '9.092121131323903928505731701286394823400056296525837953195518815292484', 'skewness': '0', 'excess': '-1.260483870967741935483870967741935483870967741935483870967741935483871'},
        "histogram_counts": [8, 7, 7, 8],
    },
    "S04": {
        "name": 'Выборка из 30 значений с правой асимметрией',
        "description": 'Преобладают небольшие значения, присутствуют несколько удалённых справа наблюдений.',
        "values": [1] * 14 + [2] * 8 + [3] * 4 + [4] * 2 + [5, 8],
        "expected": {'count': 30, 'mean': '2.1', 'std': '1.535143858622593932261638069289548463268018800510328887444503614705808', 'skewness': '2.098499938420695013965681755858594643545894632204320749292447178760357', 'excess': '4.992319680543524144291576055968902608587793513641119618124673651442743'},
        "histogram_counts": [22, 6, 1, 1],
    },
    "S05": {
        "name": 'Выборка из 30 значений с повторяющимися группами',
        "description": 'Три различных значения повторяются с разной кратностью; проверяется обработка совпадающих наблюдений.',
        "values": [1] * 9 + [2] * 12 + [3] * 9,
        "expected": {'count': 30, 'mean': '2', 'std': '0.7745966692414833770358530799564799221665843410583181653175147532226966', 'skewness': '0', 'excess': '-1.333333333333333333333333333333333333333333333333333333333333333333333'},
        "histogram_counts": [9, 0, 12, 9],
    },
    "S06": {
        "name": 'Выборка из 30 значений с единичным выбросом',
        "description": 'Двадцать девять нулевых значений и одно большое значение; проверяется влияние выброса на моменты распределения.',
        "values": [0] * 29 + [100],
        "expected": {'count': 30, 'mean': '3.333333333333333333333333333333333333333333333333333333333333333333333', 'std': '17.95054935711501343750236830513443185431706720548262945893462890005549', 'skewness': '5.199469468957452168104134267694111295733219466415658188105202853809174', 'excess': '25.03448275862068965517241379310344827586206896551724137931034482758620'},
        "histogram_counts": [29, 0, 0, 1],
    },
    "S07": {
        "name": 'Выборка из 30 десятичных значений',
        "description": 'Тридцать возрастающих десятичных значений с шагом 0,05; расчёт выполняется с десятичной точностью.',
        "values": [Decimal(i) / Decimal(20) for i in range(1, 31)],
        "expected": {'count': 30, 'mean': '0.775', 'std': '0.4327720724199594960119107320493737874675432791418129021855655285086917', 'skewness': '0', 'excess': '-1.202669632925472747497219132369299221357063403781979977753058954393772'},
        "histogram_counts": [8, 7, 7, 8],
    },
    "S08": {
        "name": 'Смешанная выборка из 30 значений',
        "description": 'Тридцать наблюдений расположены по обе стороны от нуля; распределение не является симметричным.',
        "values": [-10, -8, -6, -4, -2, -1, -1, -1, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 8, 10, -10, -8, -6, -4, -2, -1, -1, -1, 0, 0],
        "expected": {'count': 30, 'mean': '-0.9', 'std': '4.749385925218824188478511844792165146135985774553585963956650034744564', 'skewness': '0.06097247066460561436277508519647091775889218634920307470305394479026010', 'excess': '-0.045222329899254435610327319518794965676426439394632576676828712362467'},
        "histogram_counts": [6, 10, 10, 4],
    },
    "S09": {
        "name": 'Равномерно расположенные 30 значений',
        "description": 'Тридцать равноотстоящих положительных наблюдений с шагом 10.',
        "values": list(range(10, 301, 10)),
        "expected": {'count': 30, 'mean': '155', 'std': '86.55441448399189920238214640987475749350865582836258043711310570173833', 'skewness': '0', 'excess': '-1.202669632925472747497219132369299221357063403781979977753058954393771'},
        "histogram_counts": [8, 7, 7, 8],
    },
    "S10": {
        "name": 'Два равновеликих кластера по 15 значений',
        "description": 'Пятнадцать нулевых и пятнадцать одинаковых положительных значений; проверяется симметричное двухвершинное распределение.',
        "values": [0] * 15 + [10] * 15,
        "expected": {'count': 30, 'mean': '5', 'std': '5', 'skewness': '0', 'excess': '-2'},
        "histogram_counts": [15, 0, 0, 15],
    },
}

_STATISTIC_LABELS = {
    "count": "Количество наблюдений",
    "mean": "Математическое ожидание",
    "std": "Среднеквадратическое отклонение",
    "skewness": "Асимметрия",
    "excess": "Эксцесс",
}


def _expected_statistic_values(fixture):
    return {
        key: (value if value is None or key == "count" else Decimal(str(value)))
        for key, value in fixture["expected"].items()
    }


def _statistics_control_rows(sample, expected, actual, oracle, tolerance):
    rows = []
    for key, expected_value in expected.items():
        actual_value = actual[key]
        oracle_value = oracle[key]
        passed = (
            _value_equal(oracle_value, expected_value, tolerance)
            and _value_equal(actual_value, expected_value, tolerance)
        )
        rows.append({
            "key": key, "name": _STATISTIC_LABELS[key],
            "expected": expected_value, "oracle": oracle_value,
            "actual": actual_value,
            "status": "СОВПАДАЕТ" if passed else "РАСХОЖДЕНИЕ",
        })
    return rows


def _control_histogram_data(sample, fixture, sample_id):
    histogram = build_histogram(sample, bins=4)
    raw_edges = histogram.get("edge_values", histogram["edges"])
    oracle_counts = independent_histogram_counts(sample, raw_edges)
    expected_counts = list(fixture["histogram_counts"])
    actual_counts = [int(value) for value in histogram["counts"]]
    if not (len(expected_counts) == len(actual_counts) == len(oracle_counts)):
        raise AssertionError(f"Для {sample_id} число интервалов гистограммы не совпало с эталоном.")
    return histogram, oracle_counts, expected_counts, actual_counts


def _control_histogram_rows(histogram, expected_counts, actual_counts, oracle_counts, n, tolerance):
    rows = []
    for index, (expected_count, actual_count, oracle_count) in enumerate(
        zip(expected_counts, actual_counts, oracle_counts)
    ):
        expected_relative = expected_count / n
        actual_relative = float(histogram["relative_frequencies"][index])
        count_ok = expected_count == actual_count == oracle_count
        relative_ok = math.isclose(actual_relative, expected_relative, rel_tol=0.0, abs_tol=tolerance)
        passed = count_ok and relative_ok
        rows.append({
            "bin": index + 1, "left": float(histogram["edges"][index]),
            "right": float(histogram["edges"][index + 1]),
            "expected_count": expected_count, "oracle_count": oracle_count,
            "count": actual_count, "expected_relative_frequency": expected_relative,
            "relative_frequency": actual_relative,
            "status": "СОВПАДАЕТ" if passed else "РАСХОЖДЕНИЕ",
        })
    return rows


def _control_histogram_invariants(histogram, actual_counts, n):
    absolute_ok = sum(actual_counts) == n == histogram.get("total_count")
    relative_sum = math.fsum(float(value) for value in histogram["relative_frequencies"])
    relative_ok = math.isclose(relative_sum, 1.0, rel_tol=0.0, abs_tol=1e-12)
    invariants = [
        {"name": "Сумма абсолютных частот равна числу наблюдений", "status": "СОВПАДАЕТ" if absolute_ok else "РАСХОЖДЕНИЕ"},
        {"name": "Сумма относительных частот равна 1", "status": "СОВПАДАЕТ" if relative_ok else "РАСХОЖДЕНИЕ"},
    ]
    return invariants, relative_sum

def verify_statistics_control_sample(sample_id: str = "S01", tolerance: float = 1e-9) -> dict[str, Any]:
    """Проверяет одну из десяти выборок по заранее зафиксированным значениям."""
    if sample_id not in STATISTICS_CONTROL_SAMPLES:
        raise ValueError(f"Неизвестная контрольная выборка: {sample_id}")
    fixture = STATISTICS_CONTROL_SAMPLES[sample_id]
    sample = fixture["values"]
    expected = _expected_statistic_values(fixture)
    actual = calculate_descriptors(sample)
    oracle = independent_descriptors(sample)
    stats_rows = _statistics_control_rows(sample, expected, actual, oracle, tolerance)
    histogram, oracle_counts, expected_counts, actual_counts = _control_histogram_data(
        sample, fixture, sample_id
    )
    n = len(sample)
    hist_rows = _control_histogram_rows(
        histogram, expected_counts, actual_counts, oracle_counts, n, tolerance
    )
    invariant_rows, relative_sum = _control_histogram_invariants(histogram, actual_counts, n)
    statuses = [row["status"] for row in stats_rows + hist_rows + invariant_rows]
    passed_count = sum(status == "СОВПАДАЕТ" for status in statuses)
    total_count = len(statuses)
    return {
        "id": sample_id, "name": fixture["name"], "description": fixture["description"],
        "sample": list(sample), "statistics": stats_rows, "histogram": hist_rows,
        "histogram_total": int(sum(actual_counts)), "relative_sum": relative_sum,
        "expected_histogram_frequencies": expected_counts,
        "oracle_histogram_frequencies": oracle_counts, "invariants": invariant_rows,
        "passed": passed_count == total_count, "passed_count": passed_count,
        "total_count": total_count,
        "method": "Заранее рассчитанные теоретические значения + независимый расчёт Decimal/подсчёт интервалов + функции приложения",
    }


def verify_all_statistics_control_samples(tolerance: float = 1e-9) -> dict[str, Any]:
    """Проверяет весь фиксированный набор из десяти статистических выборок."""
    reports = [verify_statistics_control_sample(sample_id, tolerance) for sample_id in STATISTICS_CONTROL_SAMPLES]
    passed_count = sum(report["passed_count"] for report in reports)
    total_count = sum(report["total_count"] for report in reports)
    return {
        "reports": reports,
        "passed": passed_count == total_count,
        "passed_count": passed_count,
        "total_count": total_count,
        "sample_count": len(reports),
    }
