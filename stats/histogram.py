"""M5. Группировка выборки и формирование данных гистограммы."""
from __future__ import annotations
from bisect import bisect_right
from decimal import Decimal, localcontext
import math
import numpy as np


def _validated_histogram_counts(counts):
    normalized = []
    for count in counts:
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or int(count) < 0:
            raise ValueError("Абсолютные частоты должны быть неотрицательными целыми числами.")
        normalized.append(int(count))
    return normalized


def _relative_frequencies_from_counts(counts: list[int], expected_total: int) -> tuple[list[float], int]:
    """Нормирует частоты по фактическому числу наблюдений."""
    normalized_counts = _validated_histogram_counts(counts)
    denominator = sum(normalized_counts)
    if denominator <= 0 or denominator != int(expected_total):
        raise ValueError(
            "Сумма абсолютных частот должна совпадать с фактическим числом "
            f"наблюдений: получено {denominator}, ожидалось {expected_total}."
        )
    relative = [count / denominator for count in normalized_counts]
    # denominator > 0 guarantees at least one nonzero bin.
    last = int(np.flatnonzero(normalized_counts)[-1])
    relative[last] = 1.0 - math.fsum(relative[:last]) - math.fsum(relative[last + 1:])
    relative[last] += 1.0 - math.fsum(relative)
    if any(not math.isfinite(value) or value < 0.0 for value in relative):
        raise ValueError("Не удалось получить корректные относительные частоты.")
    if not math.isclose(math.fsum(relative), 1.0, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError("Сумма относительных частот не равна единице.")
    return relative, denominator


def _decimal_axis_tick_labels(edges: list[Decimal]) -> list[str]:
    """Формирует различимые подписи границ для очень близких Decimal."""
    for precision in (3, 6, 9, 12, 16, 20, 28, 36, 48, 64, 96, 128):
        labels = [format(edge, f".{precision}E").replace(".", ",") for edge in edges]
        if len(set(labels)) == len(labels):
            return labels
    # Крайний случай: различия глубже 128 значащих цифр. Подпись остаётся
    # однозначной, а точные значения границ хранятся в edge_values.
    labels = [format(edge, ".128E").replace(".", ",") for edge in edges]
    return [f"{label} [{index + 1}]" for index, label in enumerate(labels)]


def _decimal_edges_and_counts(values: list[Decimal], bins: int, n: int) -> tuple[list[Decimal], list[int], Decimal, Decimal]:
    """Строит точные Decimal-границы и распределяет значения по интервалам."""
    low, high = min(values), max(values)
    if low == high:
        delta = max(abs(low) * Decimal("0.01"), Decimal("0.5"))
        return [low - delta, low + delta], [n], low, high

    span = high - low
    edges = [low + span * Decimal(i) / Decimal(bins) for i in range(bins)]
    edges.append(high)
    if any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
        raise ValueError("Не удалось сформировать строго возрастающие границы интервалов.")

    # Внутренняя граница относится к правому интервалу; правый край
    # последнего интервала включается в последний интервал.
    counts = [0] * bins
    for value in values:
        index = bisect_right(edges, value) - 1
        counts[min(max(index, 0), bins - 1)] += 1
    return edges, counts, low, high



def _transform_decimal_edges(edges, low):
    if low > 0:
        return [edge.log10() for edge in edges], True, False, "Значение характеристики (логарифмическая шкала)"
    transformed = [
        Decimal(0) if edge == 0 else
        (Decimal(1) if edge > 0 else Decimal(-1)) * (Decimal(1) + abs(edge)).log10()
        for edge in edges
    ]
    return transformed, False, True, "Значение характеристики (знаковая логарифмическая шкала)"


def _decimal_axis_data(edges: list[Decimal], values: list[Decimal], low: Decimal) -> tuple[list[float], list[str] | None, bool, bool, str]:
    """Преобразует точные границы Decimal в координаты и подписи оси."""
    requires_log = any(
        abs(value) > Decimal("1e300")
        or (value != 0 and abs(value) < Decimal("1e-300"))
        for value in values
    )
    if not requires_log:
        return [float(edge) for edge in edges], None, False, False, "Значение характеристики"
    transformed, logarithmic, signed_logarithmic, x_label = _transform_decimal_edges(edges, low)
    span = transformed[-1] - transformed[0]
    if span == 0:
        plot_edges = [index / (len(transformed) - 1) for index in range(len(transformed))]
    else:
        plot_edges = [float((value - transformed[0]) / span) for value in transformed]
    return plot_edges, _decimal_axis_tick_labels(edges), logarithmic, signed_logarithmic, x_label


def _decimal_integer_edges_and_counts(values: list[Decimal], n: int):
    """Формирует единичные интервалы вокруг целых значений (центр каждого — целое)."""
    low, high = min(values), max(values)
    first, last = int(low), int(high)
    # Защита от чрезмерно большого количества категорий. В этом случае
    # используется обычная интервальная гистограмма.
    if last - first > 1000 or max(abs(first), abs(last)) > 2**53:
        return None
    edges = [Decimal(first) - Decimal("0.5") + Decimal(index) for index in range(last - first + 2)]
    counts = [0] * (last - first + 1)
    for value in values:
        counts[int(value) - first] += 1
    return edges, counts, low, high


def _float_integer_edges_and_counts(x: np.ndarray):
    """Формирует единичные интервалы вокруг целочисленных наблюдений."""
    nearest = np.rint(x)
    if not np.array_equal(x, nearest):
        return None
    first, last = int(np.min(nearest)), int(np.max(nearest))
    if last - first > 1000 or max(abs(first), abs(last)) > 2**53:
        return None
    edges = np.arange(first - 0.5, last + 1.5, 1.0, dtype=float)
    counts = np.bincount((nearest.astype(np.int64) - first), minlength=last - first + 1)
    return edges, counts.astype(int)


def _validate_decimal_histogram(values, bins):
    if not values or any(not value.is_finite() for value in values):
        raise ValueError("Невозможно построить гистограмму по пустой или некорректной выборке.")
    n = len(values)
    bins = max(1, math.ceil(1 + math.log2(n))) if bins is None else bins
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("Количество интервалов должно быть положительным целым числом.")
    return n, bins


def _decimal_required_precision(values, bins):
    nonzero = [value for value in values if value]
    max_adjusted = max((value.adjusted() for value in nonzero), default=0)
    min_exponent = min((value.as_tuple().exponent for value in values), default=0)
    precision = max(60, max_adjusted - min_exponent + len(str(bins)) + 24)
    if precision > 10000:
        raise ValueError("Слишком большой диапазон точности для построения гистограммы.")
    return precision



def _validate_float_histogram_input(raw, bins):
    x = np.asarray(raw, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Невозможно построить гистограмму по пустой или некорректной выборке.")
    if bins is None:
        bins = max(1, math.ceil(1 + math.log2(int(x.size))))
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("Количество интервалов должно быть положительным целым числом.")
    return x, bins


def _float_histogram_counts(x, bins):
    n = int(x.size)
    low, high = float(np.min(x)), float(np.max(x))
    span = high - low
    constant_or_narrow = low == high or not np.isfinite(span) or np.nextafter(low, high) >= high
    if constant_or_narrow:
        delta = max(abs(low) * 1e-9, 0.5)
        return np.array([low - delta, high + delta], dtype=float), np.array([n], dtype=int)
    edges = np.linspace(low, high, bins + 1, dtype=float)
    if len(np.unique(edges)) != bins + 1:
        delta = max(abs(low), abs(high), 1.0) * 1e-9
        edges = np.linspace(low - delta, high + delta, bins + 1, dtype=float)
    counts, edges = np.histogram(x, bins=edges)
    return edges, counts


def build_histogram(values, bins: int | None = None, *, discrete: bool | None = None) -> dict:
    if discrete not in (None, True, False):
        raise ValueError("Признак дискретной характеристики должен быть True, False или None.")
    raw = list(values)
    if raw and any(isinstance(value, Decimal) for value in raw):
        decimal_values = [value if isinstance(value, Decimal) else Decimal(str(value)) for value in raw]
        n, decimal_bins = _validate_decimal_histogram(decimal_values, bins)
        required_precision = _decimal_required_precision(decimal_values, decimal_bins)
        with localcontext() as ctx:
            ctx.prec = required_precision
            integer_sample = all(value == value.to_integral_value() for value in decimal_values)
            use_discrete = (discrete is True) or (
                discrete is None and bins is None and integer_sample
            )
            if use_discrete and not integer_sample:
                raise ValueError("Дискретная характеристика должна содержать только целочисленные наблюдения.")
            discrete_data = _decimal_integer_edges_and_counts(decimal_values, n) if use_discrete else None
            if use_discrete and discrete_data is None:
                raise ValueError("Диапазон целочисленных категорий слишком велик для дискретной диаграммы.")
            if discrete_data is None:
                decimal_edges, decimal_counts, low, _high = _decimal_edges_and_counts(
                    decimal_values, decimal_bins, n
                )
                discrete = False
            else:
                decimal_edges, decimal_counts, low, _high = discrete_data
                discrete = True
            axis_data = _decimal_axis_data(decimal_edges, decimal_values, low)
            relative, denominator = _relative_frequencies_from_counts(decimal_counts, n)
            plot_edges, tick_labels, logarithmic, signed_logarithmic, x_label = axis_data
            return {
                "edges": plot_edges, "edge_values": [str(edge) for edge in decimal_edges],
                "axis_tick_labels": tick_labels, "counts": decimal_counts,
                "relative_frequencies": relative, "total_count": int(sum(decimal_counts)),
                "relative_denominator": denominator, "relative_sum": float(math.fsum(relative)),
                "logarithmic_x": logarithmic, "signed_logarithmic_x": signed_logarithmic,
                "x_label": x_label,
                "constant_sample": low == decimal_values[-1] and all(value == low for value in decimal_values),
                "constant_value": str(low) if all(value == low for value in decimal_values) else None,
                "discrete": discrete,
            }
    explicit_bins = bins is not None
    x, bins = _validate_float_histogram_input(raw, bins)
    integer_sample = bool(np.array_equal(x, np.rint(x)))
    use_discrete = (discrete is True) or (
        discrete is None and not explicit_bins and integer_sample
    )
    if use_discrete and not integer_sample:
        raise ValueError("Дискретная характеристика должна содержать только целочисленные наблюдения.")
    discrete_data = _float_integer_edges_and_counts(x) if use_discrete else None
    if use_discrete and discrete_data is None:
        raise ValueError("Диапазон целочисленных категорий слишком велик для дискретной диаграммы.")
    if discrete_data is None:
        edges, counts = _float_histogram_counts(x, bins)
        discrete = False
    else:
        edges, counts = discrete_data
        discrete = True
    count_values = counts.astype(int).tolist()
    relative_values, denominator = _relative_frequencies_from_counts(count_values, int(x.size))
    edge_values = edges.astype(float).tolist()
    return {
        "edges": edge_values, "edge_values": edge_values,
        "counts": count_values, "relative_frequencies": relative_values,
        "total_count": int(np.sum(counts)), "relative_denominator": denominator,
        "relative_sum": float(math.fsum(relative_values)),
        "logarithmic_x": False, "signed_logarithmic_x": False,
        "x_label": "Значение характеристики",
        "constant_sample": bool(np.all(x == x[0])),
        "constant_value": float(x[0]) if np.all(x == x[0]) else None,
        "discrete": discrete,
    }
