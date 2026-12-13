"""Чёрный ящик: внешние реакции продукта на допустимые и ошибочные данные."""

import pytest

from experiment import ExperimentRunner, ValidationError, validate_parameters


def test_bb01_accepts_allowed_sizes_and_parameter_boundaries():
    """Пять разрешённых N, крайние M и полный автоматический диапазон k принимаются."""
    for n, maximum in ((10, 36), (20, 171), (50, 1176), (100, 4851), (200, 19701)):
        assert validate_parameters(n, 0).m == 0
        assert validate_parameters(n, maximum).m == maximum
        assert validate_parameters(n, 0).k_values == tuple(range(1, n))


def test_bb02_rejects_invalid_parameters():
    """Недопустимые N и M отклоняются до запуска расчёта."""
    invalid = ((1, 0), (10, -1), (10, 37), (10, 1.5))
    for n, m in invalid:
        with pytest.raises(ValidationError):
            validate_parameters(n, m)


def test_bb03_gui_start_uses_entered_parameters_and_starts_run(monkeypatch):
    """Кнопка запуска передаёт введённые N, M и фиксированные 1000 повторов."""
    import main
    from main import GraphResearchApp

    class Var:
        def __init__(self, value): self.value = value
        def get(self): return self.value
        def set(self, value): self.value = value

    class Widget:
        def __init__(self): self.options = {}
        def configure(self, **kwargs): self.options.update(kwargs)
        def __setitem__(self, key, value): self.options[key] = value

    started = {}

    class FakeThread:
        def __init__(self, target, args, daemon):
            started.update(target=target, args=args, daemon=daemon)
        def start(self):
            started["started"] = True

    monkeypatch.setattr(main.threading, "Thread", FakeThread)
    app = GraphResearchApp.__new__(GraphResearchApp)
    app._experiment_running = False
    app._experiment_run_id = 0
    app._experiment_cancel_event = None
    app.n_var, app.m_var = Var("10"), Var("1")
    app.last_result = {"old": True}
    app._clear_experiment_output = lambda: setattr(app, "output_cleared", True)
    app._set_experiment_controls = lambda enabled: setattr(app, "controls_enabled", enabled)

    app._start()
    params, run_id, _cancel_event = started["args"]
    assert started["started"] is True
    assert (params.n, params.m, params.repetitions) == (10, 1, 1000)
    assert params.k_values == tuple(range(1, 10))
    assert run_id == 1 and app._experiment_running is True
    assert app.last_result is None and app.output_cleared is True


def test_bb04_gui_rejects_invalid_input_without_starting(monkeypatch):
    """Пустое поле, дробное M и превышение Mmax блокируют запуск."""
    import main
    from main import GraphResearchApp

    class Value:
        def __init__(self, value): self.value = value
        def get(self): return self.value

    errors = []
    monkeypatch.setattr(main.messagebox, "showerror", lambda title, message: errors.append((title, message)))
    monkeypatch.setattr(
        main.threading, "Thread",
        lambda *args, **kwargs: pytest.fail("При ошибочном вводе поток не должен создаваться"),
    )
    invalid_sets = (("", "1"), ("10", "1.5"), ("10", "37"))
    for n_text, m_text in invalid_sets:
        app = GraphResearchApp.__new__(GraphResearchApp)
        app._experiment_running = False
        app.n_var, app.m_var = Value(n_text), Value(m_text)
        app._start()
        assert app._experiment_running is False
    assert len(errors) == len(invalid_sets)
    assert all(title == "Ошибка входных данных" and message for title, message in errors)


def test_bb05_edge_removal_returns_exact_connected_symmetric_graph():
    """После удаления заданного M рёбер сохраняются симметрия, диагональ и связность."""
    import numpy as np
    from generator import generate_complete_graph
    from modifier import is_connected, remove_edges_random

    original = generate_complete_graph(10)
    modified, removed = remove_edges_random(original, 12)
    assert len(removed) == len(set(removed)) == 12
    assert np.array_equal(modified, modified.T)
    assert np.all(np.diag(modified) == 1)
    assert is_connected(modified)
    assert np.all(original == 1)


def test_bb06_unavailable_metric_is_not_replaced_with_zero():
    """При отсутствии пары висячих вершин Q помечается как нерассчитываемая."""
    params = validate_parameters(10, 1, ["structural_complexity"])
    item = ExperimentRunner(seed=103).run(params)["results"]["structural_complexity"]
    assert item["status"] == "not_computable"
    assert item["sample"] == []
    assert item["statistics"] is None and item["histogram"] is None
    assert "степени 1" in item["message"]


def test_bb07_statistics_and_histogram_match_known_sample_and_constant_case():
    """МО, СКО, асимметрия, эксцесс и частоты совпадают с ручным эталоном."""
    import pytest
    from verification import verify_statistics_control_sample

    report = verify_statistics_control_sample()
    actual = {row["key"]: row["actual"] for row in report["statistics"]}
    assert report["passed"]
    assert actual["count"] == 30
    assert actual["mean"] == pytest.approx(15.5)
    assert actual["std"] == pytest.approx(8.65544144839919)
    assert actual["skewness"] == pytest.approx(0.0)
    assert actual["excess"] == pytest.approx(-1.2026696329254727)
    assert [row["count"] for row in report["histogram"]] == [8, 7, 7, 8]
    assert report["histogram_total"] == 30
    assert report["relative_sum"] == pytest.approx(1.0)

    constant = verify_statistics_control_sample("S02")
    values = {row["key"]: row["actual"] for row in constant["statistics"]}
    assert values["std"] == 0
    assert values["skewness"] is None and values["excess"] is None


def test_bb08_full_graph_run_returns_defined_metrics_and_unavailable_q():
    """Позитивный сценарий: нулевое повреждение сохраняет K_N и корректно обрабатывает Q."""
    params = validate_parameters(
        10, 0, ["average_degree", "diameter", "structural_complexity"],
        repetitions=8,
    )
    result = ExperimentRunner(seed=101).run(params)
    degree = result["results"]["average_degree"]
    diameter = result["results"]["diameter"]
    complexity = result["results"]["structural_complexity"]
    assert degree["sample"] == [9.0] * 8
    assert diameter["sample"] == [1.0] * 8
    assert degree["statistics"]["std"] == 0
    assert complexity["status"] == "not_computable"
    assert complexity["sample"] == [] and complexity["statistics"] is None


def test_bb09_large_allowed_boundary_n_is_accepted_and_calculated():
    """Позитивный граничный сценарий: N=200 и весь диапазон k допускаются основным запуском."""
    params = validate_parameters(200, 0, ["average_degree"], repetitions=1)
    result = ExperimentRunner(seed=2026).run(params)
    assert result["n"] == 200 and result["k_values"] == list(range(1, 200))
    assert result["results"]["average_degree"]["sample"] == [199.0]


def test_bb10_invalid_repeat_count_and_metric_selection_are_rejected():
    """Негативный сценарий: ошибочное число повторов и состав характеристик блокируют запуск."""
    invalid_options = (
        {"repetitions": 0}, {"repetitions": 1001},
        {"characteristics": []},
        {"characteristics": ["average_degree", "average_degree"]},
        {"characteristics": ["unknown_metric"]},
    )
    for options in invalid_options:
        values = {"characteristics": ["average_degree"], "repetitions": 1}
        values.update(options)
        with pytest.raises(ValidationError):
            validate_parameters(10, 0, **values)
