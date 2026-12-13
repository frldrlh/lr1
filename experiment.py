"""M1/M4. Проверка параметров, управление 1000 повторениями и выборками."""
from __future__ import annotations

from dataclasses import dataclass
import secrets
from typing import Callable, Iterable, Optional
import math
import numpy as np

from config import (
    DEFAULT_REPETITIONS, CHARACTERISTIC_ORDER, CHARACTERISTICS,
    max_removable_edges,
)
from generator import generate_complete_graph
from modifier import remove_edges_random, is_connected
from results_store import ResultsStore
from topology.characteristics import (
    calculate_characteristics, calculate_k_paths_all_lengths, _simple_path_limits
)
from stats.descriptors import calculate_descriptors
from stats.histogram import build_histogram


def _run_statistics_control_check() -> tuple[bool, str]:
    """Проверяет статистику и гистограммы на десяти заранее заданных выборках."""
    from verification import verify_all_statistics_control_samples
    report = verify_all_statistics_control_samples()
    failed = [
        f"{sample['id']} ({sample['name']}): " + ", ".join(
            row["name"] for row in sample["statistics"] + sample["histogram"] + sample["invariants"]
            if row["status"] != "СОВПАДАЕТ"
        )
        for sample in report["reports"] if not sample["passed"]
    ]
    detail = (
        f"Контроль статистики: выборок {report['sample_count']}; "
        f"совпало {report['passed_count']}/{report['total_count']} проверок "
        "теоретических значений, частот и нормировки гистограмм."
    )
    if failed:
        detail += " Расхождения: " + "; ".join(failed) + "."
    return report["passed"], detail


def _run_negative_input_control_check() -> tuple[bool, str]:
    """Проверяет отклонение недопустимых значений N и M."""
    cases = [
        ("M<0", (10, -1), {}),
        ("M выше предела", (10, max_removable_edges(10) + 1), {}),
        ("N меньше 2", (1, 0), {}),
        ("дробное M", (10, 1.5), {}),
    ]
    rejected = []
    for name, args, kwargs in cases:
        try:
            validate_parameters(*args, **kwargs)
        except (ValidationError, TypeError):
            rejected.append(name)
    return len(rejected) == len(cases), (
        f"Отклонено ошибочных вводов: {len(rejected)}/{len(cases)} "
        f"({', '.join(rejected)})."
    )


class ValidationError(ValueError):
    """Ошибка проверки входных параметров."""


class ExperimentCancelled(RuntimeError):
    """Эксперимент остановлен пользователем командой сброса."""


@dataclass(frozen=True)
class ExperimentParameters:
    n: int
    m: int
    repetitions: int = DEFAULT_REPETITIONS
    characteristics: tuple[str, ...] = CHARACTERISTIC_ORDER

    @property
    def k_values(self) -> tuple[int, ...]:
        """Все допустимые длины маршрута для выбранного размера сети."""
        return tuple(range(1, self.n))



def _validate_n_and_m(n: int, m: int) -> None:
    """Проверяет размер сети и число удаляемых рёбер в заданном порядке."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValidationError("Размер сети N должен быть целым числом.")
    if n < 2:
        raise ValidationError("Размер сети N должен быть не меньше 2.")
    if isinstance(m, bool) or not isinstance(m, int):
        raise ValidationError("Количество удаляемых рёбер M должно быть целым числом.")
    maximum = max_removable_edges(n)
    if m < 0:
        raise ValidationError("Количество удаляемых рёбер M не может быть отрицательным.")
    if m > maximum:
        raise ValidationError(f"M не может превышать {maximum}, чтобы граф оставался связным.")



def _validate_experiment_options(repetitions: int,
                                 characteristics: Iterable[str]) -> tuple[str, ...]:
    """Проверяет число повторений и выбранный набор характеристик."""
    if type(repetitions) is not int:
        raise ValidationError("Число повторений должно быть целым числом.")
    if not 1 <= repetitions <= DEFAULT_REPETITIONS:
        raise ValidationError(
            f"Число повторений должно находиться в диапазоне 1..{DEFAULT_REPETITIONS}. "
            f"Для полного эксперимента укажите {DEFAULT_REPETITIONS}."
        )
    selected = tuple(characteristics)
    if not selected:
        raise ValidationError("Выберите хотя бы одну топологическую характеристику.")
    if len(set(selected)) != len(selected):
        raise ValidationError("Одна и та же топологическая характеристика выбрана несколько раз.")
    unknown = set(selected) - set(CHARACTERISTIC_ORDER)
    if unknown:
        raise ValidationError(f"Неизвестные характеристики: {', '.join(sorted(unknown))}.")
    return selected


def validate_parameters(n: int, m: int,
                        characteristics: Iterable[str] = CHARACTERISTIC_ORDER,
                        repetitions: int = DEFAULT_REPETITIONS) -> ExperimentParameters:
    """Проверяет параметры эксперимента; длина маршрута k задаётся автоматически."""
    _validate_n_and_m(n, m)
    selected = _validate_experiment_options(repetitions, characteristics)
    return ExperimentParameters(n=n, m=m, repetitions=repetitions, characteristics=selected)


def _is_finite_value(value) -> bool:
    if value is None:
        return True
    if hasattr(value, "is_finite"):
        return bool(value.is_finite())
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _initial_matrix_is_valid(matrix, n: int) -> bool:
    return (
        matrix.shape == (n, n)
        and bool(np.all(matrix == 1))
        and bool(np.array_equal(matrix, matrix.T))
    )


def _removed_edge_pair_has_valid_types(i, j):
    return (
        not isinstance(i, bool) and not isinstance(j, bool)
        and isinstance(i, (int, np.integer))
        and isinstance(j, (int, np.integer))
    )


def _removed_edge_matches_matrices(base, modified, i, j):
    return base[i, j] == 1 and base[j, i] == 1 and modified[i, j] == 0 and modified[j, i] == 0

def _normalize_removed_edges(base, modified, removed_edges, n):
    normalized = []
    for edge in removed_edges:
        if len(edge) != 2:
            return None
        i, j = edge
        if not _removed_edge_pair_has_valid_types(i, j):
            return None
        i, j = int(i), int(j)
        if not (0 <= i < j < n):
            return None
        if not _removed_edge_matches_matrices(base, modified, i, j):
            return None
        normalized.append((i, j))
    return normalized


def _removed_graph_invariants_match(base, modified, normalized, removed_edges, expected_m, n):
    removed_count = int(
        np.count_nonzero(np.triu(base, 1)) - np.count_nonzero(np.triu(modified, 1))
    )
    no_isolates = bool(np.all(np.sum(modified - np.eye(n, dtype=np.int8), axis=1) > 0))
    return (
        len(removed_edges) == expected_m
        and removed_count == expected_m
        and len(set(normalized)) == expected_m
        and bool(np.array_equal(modified, modified.T))
        and bool(np.all(np.diag(modified) == 1))
        and is_connected(modified)
        and no_isolates
    )

def _modified_graph_is_valid(base, modified, removed_edges, expected_m: int, n: int) -> bool:
    try:
        normalized = _normalize_removed_edges(base, modified, removed_edges, n)
        if normalized is None:
            return False
        return _removed_graph_invariants_match(
            base, modified, normalized, removed_edges, expected_m, n
        )
    except (TypeError, ValueError, IndexError):
        return False


def _histogram_counts_are_valid(counts):
    return not any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0
        for value in counts
    )


def _histogram_totals_match(hist, sample, counts):
    if hist.get("total_count") != len(sample):
        return False
    if sum(counts) != len(sample):
        return False
    return hist.get("relative_denominator", len(sample)) == len(sample)

def _histogram_structure(hist: dict, sample: list) -> tuple[list, list, list] | None:
    """Проверяет форму гистограммы и возвращает Decimal-границы, частоты и доли."""
    from decimal import Decimal
    edges = hist.get("edge_values", hist.get("edges", []))
    counts = hist.get("counts", [])
    relative = hist.get("relative_frequencies", [])
    if len(edges) != len(counts) + 1 or len(relative) != len(counts):
        return None
    if not _histogram_counts_are_valid(counts):
        return None
    decimal_edges = [value if isinstance(value, Decimal) else Decimal(str(value)) for value in edges]
    if any(decimal_edges[index] >= decimal_edges[index + 1] for index in range(len(decimal_edges) - 1)):
        return None
    if not _histogram_totals_match(hist, sample, counts):
        return None
    return decimal_edges, counts, relative


def _histogram_relative_values_match(hist, counts, relative, denominator):
    expected_relative = [int(count) / denominator for count in counts]
    values_match = all(
        math.isfinite(float(actual)) and
        math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12)
        for actual, expected in zip(relative, expected_relative)
    )
    relative_sum = math.fsum(float(value) for value in relative)
    reported_sum_matches = math.isclose(
        float(hist.get("relative_sum", -1.0)), relative_sum,
        rel_tol=0.0, abs_tol=1e-12,
    )
    return values_match and math.isclose(relative_sum, 1.0, rel_tol=0.0, abs_tol=1e-12) and reported_sum_matches


def _histogram_distribution_matches(
    hist: dict, sample: list, decimal_edges: list, counts: list, relative: list
) -> bool:
    """Сверяет распределение интервалов с независимым подсчётом по выборке."""
    from decimal import Decimal
    from independent_oracle import independent_histogram_counts

    manual_counts = independent_histogram_counts(sample, decimal_edges)
    if manual_counts != [int(value) for value in counts]:
        return False
    denominator = sum(int(count) for count in counts)
    if denominator != len(sample):
        return False
    if not _histogram_relative_values_match(hist, counts, relative, denominator):
        return False
    minimum = min(Decimal(str(value)) for value in sample)
    maximum = max(Decimal(str(value)) for value in sample)
    return decimal_edges[0] <= minimum and decimal_edges[-1] >= maximum


def _histogram_is_valid(item: dict) -> bool:
    """Проверяет гистограмму по исходной выборке и независимому подсчёту интервалов."""
    hist = item.get("histogram")
    sample = item.get("sample", [])
    if hist is None:
        return not sample
    try:
        structure = _histogram_structure(hist, sample)
        return structure is not None and _histogram_distribution_matches(
            hist, sample, *structure
        )
    except (ArithmeticError, TypeError, ValueError, KeyError, OverflowError):
        return False


def _missing_observation_message(name, sample_count, repetitions, k, n, q_failure_counts):
    if name == "k_paths":
        return (
            f"Доля пар с k-звенным путём рассчитана для {sample_count} из {repetitions} графов. "
            f"Для каждого графа используется длина k={k}; "
            "учитываются упорядоченные пары различных вершин, для которых C(k)>0."
        )
    if name == "structural_complexity":
        path_limit, search_budget = _simple_path_limits(n)
        counts = q_failure_counts or {}
        parts = []
        if counts.get("no_terminal_pairs", 0):
            parts.append(f"нет двух и более вершин степени 1 — {counts['no_terminal_pairs']} ит.")
        if counts.get("path_limit", 0):
            parts.append(f"лимит {path_limit} простых путей на пару — {counts['path_limit']} ит.")
        if counts.get("search_budget", 0):
            parts.append(f"бюджет DFS {search_budget} состояний на граф — {counts['search_budget']} ит.")
        reason = "; ".join(parts) or "точный перебор не завершён в пределах вычислительных ограничений"
        return (
            f"Сложность структуры Q рассчитана для {sample_count} из {repetitions} графов. "
            f"Причины пропуска наблюдений: {reason}. "
            "Q рассчитывается по парам различных вершин степени 1; если таких пар нет, "
            "наблюдение отсутствует. Значение не заменяется нулём или приближением."
        )
    if name == "degree_centralization":
        return (
            f"Степень центральности β рассчитана для {sample_count} из {repetitions} графов. "
            "Для пропущенных наблюдений проверьте матрицу кратчайших расстояний и z_max: "
            "значение не формируется только при невозможности получить корректный знаменатель."
        )
    return "Для характеристики не получено ни одного корректного наблюдения."


def _result_key(name: str, k: int | None = None) -> str:
    """Уникальный ключ результата: для k-маршрутов учитывается длина k."""
    return name if k is None else f"{name}|k={k}"


def _build_result_item(name: str, k: int | None, sample: list, repetitions: int,
                       n: int, q_failure_counts: dict[str, int] | None) -> dict:
    missing_count = max(0, repetitions - len(sample))
    message = ""
    if missing_count:
        message = _missing_observation_message(
            name, len(sample), repetitions, k, n, q_failure_counts
        )
    elif not sample:
        message = "Для характеристики не получено ни одного корректного наблюдения."
    if sample:
        item = {
            "sample": sample,
            "statistics": calculate_descriptors(sample),
            # Диаметр — целочисленная характеристика по определению.
            # Задаём режим явно, чтобы график не зависел от типа float/Decimal.
            "histogram": build_histogram(sample, discrete=(name == "diameter")),
            "status": "partial" if missing_count else "ok",
            "message": message,
            "missing_observations": missing_count,
        }
    else:
        item = {
            "sample": [], "statistics": None, "histogram": None,
            "status": "not_computable", "message": message,
            "missing_observations": missing_count,
        }
    item["characteristic"] = name
    item["k"] = k
    item["label"] = (
        f"{CHARACTERISTICS[name]} (k={k})" if name == "k_paths" else CHARACTERISTICS[name]
    )
    return item


def _assemble_results(
    params: ExperimentParameters,
    store: ResultsStore,
    repetitions: int,
    q_failure_counts: dict[str, int] | None = None,
) -> dict:
    output = {}
    for name in params.characteristics:
        if name == "k_paths":
            # Длина маршрута не вводится пользователем: строим отдельную
            # выборку для каждого допустимого k=1..N−1.
            for k in params.k_values:
                sample = store.get(params.n, params.m, name, k)
                output[_result_key(name, k)] = _build_result_item(
                    name, k, sample, repetitions, params.n, q_failure_counts
                )
        else:
            sample = store.get(params.n, params.m, name, 1)
            output[name] = _build_result_item(
                name, None, sample, repetitions, params.n, q_failure_counts
            )
    return output


def _quality_parameters_and_graph_checks(
    params: ExperimentParameters, repetitions: int, matrix_passed: int, edge_passed: int
) -> list[dict]:
    """Формирует связанные проверки входных параметров и изменения графа."""
    complete = repetitions == DEFAULT_REPETITIONS
    success = "ВЫПОЛНЕНО"
    return [
        {
            "name": "Проверка параметров N и M", "status": success,
            "details": (
                f"N={params.n} (не меньше 2); "
                f"M={params.m} (диапазон 0..{max_removable_edges(params.n)}); "
                f"длины маршрутов k рассчитываются для всего диапазона 1..{params.n - 1}; "
                f"повторений задано {params.repetitions}."
            ),
        },
        {
            "name": "Формирование исходной матрицы",
            "status": success if matrix_passed == repetitions else "ОШИБКА",
            "details": f"Матрица {params.n}×{params.n}; все элементы равны 1, симметрия проверена: {matrix_passed}/{repetitions} итераций.",
        },
        {
            "name": "Удаление рёбер и связность",
            "status": success if edge_passed == repetitions else "ОШИБКА",
            "details": (
                f"Удалено ровно {params.m} уникальных неориентированных рёбер (изменено {2*params.m} ячеек); "
                f"симметрия, диагональ и связность: {edge_passed}/{repetitions} итераций."
            ),
        },
        {
            "name": "Полнота эксперимента",
            "status": success if complete else "НЕ ВЫПОЛНЕНО",
            "details": f"Выполнено {repetitions} из {DEFAULT_REPETITIONS} предусмотренных повторений.",
        },
    ]


def _quality_topology_check(params: ExperimentParameters, repetitions: int,
                            finite_count: int, output: dict) -> dict:
    """Проверяет результаты основного эксперимента без запуска фиксированных контрольных графов.

    Эталонные контрольные графы проверяются отдельно на своей вкладке.
    Длины k рассчитываются автоматически для каждого графа серии.
    """
    details = (
        f"Проверка конечности результатов основного эксперимента: "
        f"{finite_count}/{repetitions} итераций."
    )
    degree_ok = True
    if "average_degree" in output:
        degree_item = output["average_degree"]
        degree_sample = degree_item.get("sample", [])
        expected_degree = (params.n - 1) - (2 * params.m / params.n)
        degree_ok = (
            len(degree_sample) == repetitions
            and all(math.isfinite(float(value)) and math.isclose(
                float(value), expected_degree, rel_tol=0.0, abs_tol=1e-12
            ) for value in degree_sample)
        )
        details += (
            f" Средняя степень проверена по всем повторениям: {len(degree_sample)}/{repetitions}; "
            f"ожидаемое значение 2E/N={expected_degree:.12g}; "
            f"число различных значений в выборке={len(set(map(float, degree_sample)))}."
        )
    else:
        details += " Средняя степень не входила в запрошенный набор характеристик."
    topology_ok = finite_count == repetitions and degree_ok
    details += (
        " Эталонные контрольные графы в этом этапе не запускаются и проверяются "
        "отдельно на вкладке «Контрольные графы»."
    )
    return {
        "name": "Топологические расчёты",
        "status": "ВЫПОЛНЕНО" if topology_ok else "ОШИБКА",
        "details": details,
    }


def _all_statistic_samples_complete(repetitions, output):
    return repetitions == DEFAULT_REPETITIONS and all(
        item["statistics"] is not None
        and item["statistics"]["count"] == DEFAULT_REPETITIONS
        for item in output.values()
    )


def _statistics_sample_counts_consistent(output):
    return all(
        item["statistics"] is None or item["statistics"]["count"] == len(item["sample"])
        for item in output.values()
    )


def _observed_statistic_counts(output):
    return "; ".join(
        f"{item['label']} — {item['statistics']['count'] if item['statistics'] else 0}"
        for item in output.values()
    )

def _quality_statistics_check(params: ExperimentParameters, repetitions: int, output: dict) -> dict:
    all_samples_complete = _all_statistic_samples_complete(repetitions, output)
    stats_consistent = _statistics_sample_counts_consistent(output)
    control_ok, control_details = _run_statistics_control_check()
    if stats_consistent and control_ok and all_samples_complete:
        status = "ВЫПОЛНЕНО"
    elif stats_consistent and control_ok:
        status = "ЧАСТИЧНО"
    else:
        status = "ОШИБКА"
    suffix = (
        ". Все выбранные характеристики имеют по 1000 допустимых наблюдений."
        if all_samples_complete else ". Есть характеристики без 1000 допустимых наблюдений."
    )
    return {
        "name": "Статистическая обработка", "status": status,
        "details": control_details + " Число наблюдений: " + _observed_statistic_counts(output) + suffix,
    }


def _quality_histogram_check(output: dict) -> dict:
    valid = all(_histogram_is_valid(item) for item in output.values())
    all_available = all(item["histogram"] is not None for item in output.values())
    status = "ВЫПОЛНЕНО" if valid and all_available else "ЧАСТИЧНО" if valid else "ОШИБКА"
    return {
        "name": "Построение гистограмм", "status": status,
        "details": (
            "Для каждой гистограммы проверены границы интервалов, сумма абсолютных частот, "
            "сумма относительных частот (=1); фактическое число значений сопоставлено с выборкой. "
            "Десять контрольных статистических выборок по 30 значений также проверены."
        ),
    }


def _quality_interface_checks(output: dict) -> list[dict]:
    """Формирует проверки полноты отображения и обработки ошибочного ввода."""
    complete = all(item["statistics"] is not None and item["histogram"] is not None for item in output.values())
    passed, details = _run_negative_input_control_check()
    return [
        {
            "name": "Полнота представления результатов",
            "status": "ВЫПОЛНЕНО" if complete else "ЧАСТИЧНО",
            "details": (
                "Таблица содержит N, M, название характеристики, число наблюдений и четыре статистики; "
                "гистограмма доступна для каждой рассчитанной характеристики."
            ),
        },
        {
            "name": "Обработка ошибочных ситуаций",
            "status": "ВЫПОЛНЕНО" if passed else "ОШИБКА",
            "details": details + " Ошибки ввода в интерфейсе выводятся с указанием параметра и допустимого диапазона.",
        },
    ]



def _raise_if_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise ExperimentCancelled("Эксперимент остановлен командой сброса.")

class ExperimentRunner:
    def __init__(self, seed: Optional[int] = None):
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("Начальное значение генератора случайных чисел должно быть целым числом.")
        # Для обычного запуска seed берётся из системного источника случайности.
        # Seed сохраняется в результате, чтобы полный эксперимент можно было повторить.
        self.seed = secrets.randbits(64) if seed is None else seed

    def run(self, params: ExperimentParameters,
            progress_callback: Optional[Callable[[int, int], None]] = None,
            *, cancel_event=None, fixed_matrix=None) -> dict:
        """Выполняет случайный или заданный матрицей эксперимент."""
        if fixed_matrix is not None:
            fixed_matrix = np.asarray(fixed_matrix)
            if fixed_matrix.shape != (params.n, params.n):
                raise ValidationError("Размер введённой матрицы не совпадает с N.")
            if (
                not np.array_equal(fixed_matrix, fixed_matrix.T)
                or not np.all(np.diag(fixed_matrix) == 1)
            ):
                raise ValidationError("Введённая матрица должна быть симметричной и иметь единицы на диагонали.")
            if not np.isin(fixed_matrix, [0, 1]).all():
                raise ValidationError("Матрица должна содержать только 0 и 1.")
            fixed_matrix = fixed_matrix.astype(np.int64)
            if not is_connected(fixed_matrix):
                raise ValidationError("Введённый граф должен быть связным.")
            expected_m = int(params.n * (params.n - 1) // 2 - np.count_nonzero(np.triu(fixed_matrix, 1)))
            if expected_m != params.m:
                raise ValidationError("Число удалённых рёбер не совпадает с матрицей.")

        import random
        rng = random.Random(self.seed)
        store = ResultsStore()
        matrix_checks = edge_checks = topology_checks = 0
        preview_base = preview_modified = None
        preview_removed_edges = []
        q_failure_counts = {"no_terminal_pairs": 0, "path_limit": 0, "search_budget": 0}

        for iteration in range(1, params.repetitions + 1):
            _raise_if_cancelled(cancel_event)
            base = generate_complete_graph(params.n)
            matrix_checks += int(_initial_matrix_is_valid(base, params.n))
            if fixed_matrix is None:
                modified, removed_edges = remove_edges_random(base, params.m, rng=rng)
            else:
                modified = fixed_matrix.copy()
                removed_edges = [
                    (i + 1, j + 1)
                    for i in range(params.n) for j in range(i + 1, params.n)
                    if base[i, j] == 1 and modified[i, j] == 0
                ]
            if preview_base is None:
                preview_base = base.copy()
                preview_modified = modified.copy()
                preview_removed_edges = list(removed_edges)
            edge_checks += int(_modified_graph_is_valid(base, modified, removed_edges, params.m, params.n))
            iteration_diagnostics = {}
            independent_characteristics = tuple(
                name for name in params.characteristics if name != "k_paths"
            )
            values = (
                calculate_characteristics(
                    modified, independent_characteristics, diagnostics=iteration_diagnostics, k=1
                )
                if independent_characteristics else {}
            )
            k_path_values = (
                calculate_k_paths_all_lengths(modified)
                if "k_paths" in params.characteristics else {}
            )
            _raise_if_cancelled(cancel_event)
            failure_reason = iteration_diagnostics.get("structural_complexity_failure_reason")
            if failure_reason in q_failure_counts:
                q_failure_counts[failure_reason] += 1
            all_values = list(values.values()) + list(k_path_values.values())
            topology_checks += int(all(_is_finite_value(value) for value in all_values))
            for name, value in values.items():
                if value is not None:
                    store.add(params.n, params.m, name, value, 1)
            for k, value in k_path_values.items():
                if value is not None:
                    store.add(params.n, params.m, "k_paths", value, k)
            if progress_callback:
                progress_callback(iteration, params.repetitions)

        output = _assemble_results(params, store, params.repetitions, q_failure_counts=q_failure_counts)
        quality_checks = (
            _quality_parameters_and_graph_checks(params, params.repetitions, matrix_checks, edge_checks)
            + [
                {
                    "name": "Случайный выбор удаляемых рёбер",
                    "status": "ВЫПОЛНЕНО",
                    "details": (
                        "Перед каждым повторением полный список существующих неориентированных рёбер "
                        "(i<j) перемешивается генератором псевдослучайных чисел. Рёбра, являющиеся мостами "
                        "на момент рассмотрения, пропускаются; остальные удаляются до достижения M, "
                        "а связность сохраняется заменой ребра остова. Это случайный порядок удаления "
                        "с ограничением связности, но не равномерная выборка среди всех возможных "
                        f"связных итоговых графов. Seed={self.seed}."
                    ),
                },
                _quality_topology_check(params, params.repetitions, topology_checks, output),
                _quality_statistics_check(params, params.repetitions, output),
                _quality_histogram_check(output),
            ]
            + _quality_interface_checks(output)
        )
        return {
            "n": params.n, "m": params.m, "k_values": list(params.k_values),
            "repetitions": params.repetitions,
            "random_seed": self.seed,
            "preview_base": preview_base,
            "preview_modified": preview_modified,
            "removed_edges": preview_removed_edges,
            "results": output, "quality_checks": quality_checks,
        }
