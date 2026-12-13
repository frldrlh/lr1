"""Межмодульное тестирование: контракты входов, выходов и состояний сопряжений."""
from decimal import Decimal
import threading

import numpy as np
import pytest

from config import CHARACTERISTIC_ORDER, DEFAULT_REPETITIONS
from experiment import ExperimentCancelled, ExperimentRunner, ValidationError, validate_parameters
from generator import generate_complete_graph
from modifier import remove_edges_random
from topology.characteristics import TopologyError, calculate_characteristics
from results_store import ResultsStore
from stats.descriptors import calculate_descriptors
from stats.histogram import build_histogram
from verification import CONTROL_GRAPHS, verify_control_graph


def test_if01_parameters_and_generator_contract():
    """Проверяет передачу валидированных параметров в генератор и отказ для ошибочного N."""
    params = validate_parameters(10, 2)
    assert (params.n, params.m, params.repetitions) == (10, 2, DEFAULT_REPETITIONS)
    assert params.characteristics == CHARACTERISTIC_ORDER
    matrix = generate_complete_graph(params.n)
    assert matrix.shape == (10, 10) and np.all(matrix == 1)
    with pytest.raises(ValidationError):
        validate_parameters(1, 0)


def test_if02_modified_matrix_contract_to_topology():
    """Матрица после удаления принимается вычислителем; нарушение симметрии отклоняется."""
    original = generate_complete_graph(10)
    modified, removed = remove_edges_random(original.copy(), 3)
    assert len(removed) == 3
    assert modified.shape == (10, 10)
    assert set(np.unique(modified)).issubset({0, 1})
    assert np.array_equal(modified, modified.T)
    assert np.all(np.diag(modified) == 1)
    values = calculate_characteristics(modified, ["average_degree", "diameter"])
    assert values["average_degree"] == pytest.approx(8.4)
    assert values["diameter"] >= 1
    with pytest.raises(TopologyError, match="симметричной"):
        calculate_characteristics([[1, 1], [0, 1]], ["diameter"])


def test_if03_topology_to_results_store_keeps_available_and_unavailable_values():
    """Расчётные значения принимаются хранилищем, а неопределённый результат не записывается как число."""
    values = calculate_characteristics(CONTROL_GRAPHS["K10"]["matrix"], CHARACTERISTIC_ORDER)
    store = ResultsStore()
    for key, value in values.items():
        if value is None:
            with pytest.raises(ValueError, match="отсутствующее значение"):
                store.add(10, 0, key, value)
        else:
            store.add(10, 0, key, value)
    assert store.get(10, 0, "average_degree") == [9.0]
    assert store.get(10, 0, "degree_centralization") == [0.0]
    assert store.get(10, 0, "structural_complexity") == []


def test_if04_experiment_samples_are_stored_under_separate_keys():
    """Серия передаёт выборки в хранилище без смешивания разных N и M."""
    store = ResultsStore()
    for n, m in ((10, 2), (20, 2)):
        params = validate_parameters(n, m, ["average_degree"], repetitions=4)
        result = ExperimentRunner(seed=1234).run(params)
        sample = result["results"]["average_degree"]["sample"]
        assert result["repetitions"] == 4 and len(sample) == 4
        for value in sample:
            store.add(n, m, "average_degree", value)
    assert len(store.get(10, 2, "average_degree")) == 4
    assert len(store.get(20, 2, "average_degree")) == 4
    assert store.get(10, 2, "average_degree") != store.get(20, 2, "average_degree")


def test_if05_statistics_and_histogram_use_the_same_sample_and_reject_empty_data():
    """Количество наблюдений и нормировка гистограммы соответствуют одной выборке."""
    sample = [1, 2, 3, 4, 5]
    stats = calculate_descriptors(sample)
    histogram = build_histogram(sample, bins=2)
    assert stats["count"] == histogram["total_count"] == 5
    assert len(histogram["edges"]) == len(histogram["counts"]) + 1
    assert sum(histogram["counts"]) == 5
    assert histogram["relative_sum"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="пуст"):
        calculate_descriptors([])
    with pytest.raises(ValueError, match="пуст"):
        build_histogram([])


def test_if06_experiment_statistics_histogram_and_display_labels_share_one_sample():
    """Сопряжение M4→M5→M6: статистика, интервалы и подписи строятся из одной выборки."""
    from main import histogram_bar_labels
    params = validate_parameters(10, 2, ["average_degree"], repetitions=12)
    item = ExperimentRunner(seed=39).run(params)["results"]["average_degree"]
    sample = item["sample"]
    assert item["statistics"]["count"] == len(sample)
    assert item["histogram"]["total_count"] == len(sample)
    labels = histogram_bar_labels(item["histogram"], decimals=4)
    assert len(labels) == len(item["histogram"]["counts"])
    percentages = [float(label.split("p=")[1].replace(",", ".")) for label in labels]
    assert sum(percentages) == pytest.approx(1.0)


def test_if07_background_worker_transfers_progress_and_result_to_ui_queue():
    """Сопряжение M4→M6: рабочий поток передаёт прогресс и итоговый результат очередью."""
    import queue
    import threading
    from main import GraphResearchApp
    app = GraphResearchApp.__new__(GraphResearchApp)
    app.events = queue.Queue()
    params = validate_parameters(10, 0, ["average_degree"], repetitions=3)
    app._worker(params, 17, threading.Event())
    events = []
    while not app.events.empty():
        events.append(app.events.get_nowait())
    assert [event[0] for event in events] == ["progress", "progress", "progress", "done"]
    assert all(event[1] == 17 for event in events)
    assert events[-1][2]["repetitions"] == 3


def test_if08_control_graph_oracle_and_topology_module_agree_on_q_fixture():
    """Сверяет Q=1 на контрольном графе C4_L2 с независимым расчётом."""
    from verification import verify_control_graph
    from topology.characteristics import calculate_characteristics
    fixture = CONTROL_GRAPHS["C4_L2"]["matrix"]
    actual = calculate_characteristics(fixture, ["structural_complexity"])["structural_complexity"]
    report = verify_control_graph("C4_L2", k=1)
    assert actual == pytest.approx(1.0)
    assert report["passed"] is True
    assert report["passed_count"] == report["total_count"]


def test_if09_constant_float_histogram_marks_single_value_for_compact_plot():
    """Постоянная дробная выборка помечается для отображения узкого столбца."""
    histogram = build_histogram([0.736842] * 1000)
    assert histogram["constant_sample"] is True
    assert histogram["constant_value"] == pytest.approx(0.736842)
    assert histogram["counts"] == [1000]
    assert histogram["relative_frequencies"] == [1.0]
    from main import histogram_render_mode
    assert histogram_render_mode(histogram) == "constant"


def test_if10_integer_histogram_centers_bars_on_integer_values():
    """Диаметры контрольных графов 2 и 3 отображаются на целых отметках."""
    cycle_four = np.array([
        [1, 1, 0, 1],
        [1, 1, 1, 0],
        [0, 1, 1, 1],
        [1, 0, 1, 1],
    ])
    path_four = np.array([
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [0, 1, 1, 1],
        [0, 0, 1, 1],
    ])
    diameter_two = calculate_characteristics(cycle_four, ["diameter"])["diameter"]
    diameter_three = calculate_characteristics(path_four, ["diameter"])["diameter"]
    assert diameter_two == 2.0 and diameter_three == 3.0
    sample = [diameter_two] * 624 + [diameter_three] * 376
    histogram = build_histogram(sample)
    assert histogram["discrete"] is True
    assert histogram["edges"] == pytest.approx([1.5, 2.5, 3.5])
    assert histogram["counts"] == [624, 376]
    assert histogram["relative_frequencies"] == pytest.approx([0.624, 0.376])
    assert histogram["total_count"] == 1000
    assert histogram["relative_sum"] == pytest.approx(1.0)


def test_if11_integer_histogram_preserves_gaps_without_drawing_zero_frequency_values():
    """Для дискретной шкалы сохраняются пустые категории в данных, но визуально их можно скрыть."""
    histogram = build_histogram([2, 2, 4, 4])
    assert histogram["discrete"] is True
    assert histogram["edges"] == pytest.approx([1.5, 2.5, 3.5, 4.5])
    assert histogram["counts"] == [2, 0, 2]
    from main import discrete_histogram_plot_data
    plot_data = discrete_histogram_plot_data(histogram, ["2\np=0,5000", "0\np=0,0000", "2\np=0,5000"])
    assert plot_data["centers"] == pytest.approx([2.0, 4.0])
    assert plot_data["heights"] == pytest.approx([0.5, 0.5])
    assert plot_data["tick_labels"] == ["2", "4"]
    assert len(plot_data["labels"]) == 2
    assert sum(histogram["counts"]) == 4
    assert histogram["relative_sum"] == pytest.approx(1.0)


def test_if12_decimal_integer_histogram_uses_integer_categories():
    """Decimal-выборка из целых значений получает единичные интервалы с целыми центрами."""
    sample = [Decimal("2")] * 3 + [Decimal("3")] * 2
    histogram = build_histogram(sample)
    assert histogram["discrete"] is True
    assert histogram["edge_values"] == ["1.5", "2.5", "3.5"]
    assert histogram["counts"] == [3, 2]


def test_if13_explicit_histogram_bin_count_keeps_interval_mode_for_integer_values():
    """Явно заданное число интервалов сохраняет интервальный режим даже для целых данных."""
    histogram = build_histogram([1, 2, 3, 4, 5], bins=2)
    assert histogram["discrete"] is False
    assert len(histogram["counts"]) == 2

def test_if14_constant_integer_histogram_keeps_discrete_category_mode():
    """Постоянный целочисленный диаметр строится полноценным дискретным столбцом."""
    from main import discrete_histogram_plot_data, histogram_bar_labels, histogram_render_mode

    histogram = build_histogram([2.0] * 1000)
    assert histogram["constant_sample"] is True
    assert histogram["discrete"] is True
    assert histogram_render_mode(histogram) == "discrete"
    labels = histogram_bar_labels(histogram)
    plot_data = discrete_histogram_plot_data(histogram, labels)
    assert plot_data["centers"] == [2.0]
    assert plot_data["heights"] == [1.0]
    assert plot_data["tick_labels"] == ["2"]



def test_if15_experiment_forces_diameter_to_discrete_mode_even_when_constant():
    """Диаметр остаётся дискретной целочисленной характеристикой на уровне итогов эксперимента."""
    from experiment import _assemble_results
    from results_store import ResultsStore
    from config import CHARACTERISTIC_ORDER

    params = validate_parameters(10, 2, ["diameter"], repetitions=4)
    store = ResultsStore()
    for value in (2.0, 2.0, 3.0, 3.0):
        store.add(10, 2, "diameter", value)
    output = _assemble_results(params, store, 4)
    hist = output["diameter"]["histogram"]
    assert hist["discrete"] is True
    assert hist["edges"] == pytest.approx([1.5, 2.5, 3.5])
    assert hist["counts"] == [2, 2]


def test_if16_discrete_axis_formatter_does_not_replace_integer_ticks():
    """Форматирование общей оси не сдвигает подписи дискретного диаметра к границам интервалов."""
    from matplotlib.figure import Figure
    from main import GraphResearchApp

    histogram = build_histogram([2.0] * 624 + [3.0] * 376, discrete=True)
    # Имитируем дополнительные подписи границ, которые могли бы прийти от Decimal-оси.
    histogram["axis_tick_labels"] = ["1,5", "2,5", "3,5"]
    app = GraphResearchApp.__new__(GraphResearchApp)
    app._current_histogram_title = "Диаметр графа"
    figure = Figure()
    ax = figure.add_subplot(111)
    labels = ["624\np=0,6240", "376\np=0,3760"]
    from main import discrete_histogram_plot_data
    plot = discrete_histogram_plot_data(histogram, labels)
    ax.bar(plot["centers"], plot["heights"], width=0.72, align="center")
    ax.set_xticks(plot["centers"])
    ax.set_xticklabels(plot["tick_labels"])
    ax.set_xlim(min(plot["centers"]) - 0.55, max(plot["centers"]) + 0.55)
    app._configure_histogram_axis(ax, histogram, histogram["edges"], render_mode="discrete")
    assert list(ax.get_xticks()) == pytest.approx([2.0, 3.0])
    assert [label.get_text() for label in ax.get_xticklabels()] == ["2", "3"]
    assert ax.get_xlim() == pytest.approx((1.45, 3.55))



def test_if17_discrete_histogram_uses_unit_width_and_fixed_axis_padding():
    """Дискретные столбцы занимают единичные интервалы и не растягиваются на всю ось."""
    from matplotlib.figure import Figure
    from main import GraphResearchApp, discrete_histogram_plot_data

    histogram = build_histogram([2.0] * 624 + [3.0] * 376, discrete=True)
    labels = ["624\np=0,6240", "376\np=0,3760"]
    plot = discrete_histogram_plot_data(histogram, labels)
    assert plot["centers"] == [2.0, 3.0]
    assert plot["bar_widths"] == [1.0, 1.0]
    assert plot["x_limits"] == (0.5, 4.5)

    fig = Figure()
    ax = fig.add_subplot(111)
    bars = ax.bar(plot["centers"], plot["heights"], width=1.0, align="center")
    ax.set_xlim(*plot["x_limits"])
    assert [bar.get_width() for bar in bars] == [1.0, 1.0]
    assert ax.get_xlim() == pytest.approx((0.5, 4.5))
