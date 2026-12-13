"""Проверяет запуск эксперимента, отображение результатов и сброс в Tkinter."""
import time
import tkinter as tk

import pytest

import main
from main import GraphResearchApp


def test_system_gui_experiment_shows_results_and_resets(monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Не удалось создать окно Tk: {exc}")
    try:
        monkeypatch.setattr(main, "DEFAULT_REPETITIONS", 3)
        validate_parameters = main.validate_parameters
        monkeypatch.setattr(
            main, "validate_parameters",
            lambda n, m: validate_parameters(n, m, repetitions=3),
        )
        app = GraphResearchApp(root)
        app.run_button.invoke()
        deadline = time.monotonic() + 5
        while app.last_result is None and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)

        assert app.last_result is not None
        assert app.status_var.get() == "3/3"
        rows = app.table.get_children()
        assert "diameter" in rows
        assert int(app.table.set("diameter", "count")) == 3
        assert len(app.chart_area.winfo_children()) > 1

        app.reset_button.invoke()
        assert app.n_var.get() == app.m_var.get() == ""
        assert app.status_var.get() == "0/3"
        assert not app.table.get_children()
        assert app.last_result is None
    finally:
        root.destroy()
