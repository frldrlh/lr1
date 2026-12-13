"""M6. Интерфейс, визуализация и отображение результатов."""
from __future__ import annotations
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox
import math
from functools import partial

import numpy as np

from config import APP_TITLE, ALLOWED_SIZES, DEFAULT_REPETITIONS, CHARACTERISTICS
from experiment import ExperimentRunner, validate_parameters, ValidationError


def _validate_histogram_label_totals(histogram, counts, total):
    declared_total = histogram.get("total_count")
    denominator = histogram.get("relative_denominator", total)
    if declared_total is not None and int(declared_total) != total:
        raise ValueError("Сумма абсолютных частот не совпадает с числом наблюдений.")
    if int(denominator) != total:
        raise ValueError("Знаменатель относительных частот не совпадает с фактическим числом наблюдений.")
    if not counts or total <= 0:
        raise ValueError("Невозможно подписать гистограмму без наблюдений.")


def _validate_histogram_relative_values(relative, counts, total):
    expected = [count / total for count in counts]
    matches = all(
        math.isfinite(float(actual)) and
        math.isclose(float(actual), value, rel_tol=0.0, abs_tol=1e-12)
        for actual, value in zip(relative, expected)
    )
    if not matches:
        raise ValueError("Относительные частоты рассчитаны не по фактическому числу наблюдений.")

def _validate_histogram_label_data(histogram, decimals):
    counts = histogram.get("counts", [])
    relative = histogram.get("relative_frequencies", [])
    if len(counts) != len(relative):
        raise ValueError("Количество абсолютных и относительных частот не совпадает.")
    if isinstance(decimals, bool) or not isinstance(decimals, int) or not 0 <= decimals <= 10:
        raise ValueError("Точность подписей должна быть целым числом от 0 до 10.")
    normalized = []
    for count in counts:
        if isinstance(count, bool) or int(count) != count or int(count) < 0:
            raise ValueError("Абсолютные частоты должны быть неотрицательными целыми числами.")
        normalized.append(int(count))
    total = sum(normalized)
    _validate_histogram_label_totals(histogram, normalized, total)
    _validate_histogram_relative_values(relative, normalized, total)
    return normalized, total



def histogram_bar_labels(histogram: dict, decimals: int = 4) -> list[str]:
    """Формирует подписи частот методом наибольших остатков с суммой долей 1."""
    counts, total = _validate_histogram_label_data(histogram, decimals)
    scale = 10 ** decimals
    floors = [(count * scale) // total for count in counts]
    remainders = [(count * scale) % total for count in counts]
    units_left = scale - sum(floors)
    order = sorted(range(len(remainders)), key=remainders.__getitem__, reverse=True)
    for index in order[:units_left]:
        floors[index] += 1
    labels = []
    for count, probability in zip(counts, floors):
        whole, fraction = divmod(probability, scale)
        formatted = f"{whole},{fraction:0{decimals}d}" if decimals else str(whole)
        labels.append(f"{count}\np={formatted}")
    return labels



def histogram_render_mode(histogram: dict) -> str:
    """Выбирает вид диаграммы с приоритетом дискретных значений над постоянной выборкой."""
    if histogram.get("discrete", False):
        return "discrete"
    if histogram.get("constant_sample", False):
        return "constant"
    return "interval"


def discrete_histogram_plot_data(histogram: dict, labels: list[str]) -> dict | None:
    """Возвращает только наблюдавшиеся целочисленные категории для столбчатой диаграммы."""
    if not histogram.get("discrete", False):
        return None
    counts = histogram.get("counts", [])
    relative = histogram.get("relative_frequencies", [])
    edges = histogram.get("edges", [])
    if len(edges) != len(counts) + 1 or len(relative) != len(counts) or len(labels) != len(counts):
        raise ValueError("Структура дискретной гистограммы некорректна.")
    indexes = [index for index, count in enumerate(counts) if int(count) > 0]
    centers = [(float(edges[index]) + float(edges[index + 1])) / 2.0 for index in indexes]
    return {
        "indexes": indexes,
        "centers": centers,
        "heights": [float(relative[index]) for index in indexes],
        "labels": [labels[index] for index in indexes],
        "tick_labels": [str(int(round(center))) for center in centers],
        "bar_widths": [1.0 for _ in centers],
        "x_limits": (min(centers) - 1.5, max(centers) + 1.5) if centers else None,
    }


class GraphResearchApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1280x820")
        self.root.minsize(1080, 700)
        self.events: queue.Queue = queue.Queue()
        self.last_result = None
        self._experiment_run_id = 0
        self._experiment_cancel_event = None
        self._experiment_running = False
        self._build_ui()
        self.root.after(100, self._poll_events)

    def _build_ui(self):
        self.main_notebook = ttk.Notebook(self.root)
        self.main_notebook.pack(fill="both", expand=True)
        experiment_page = ttk.Frame(self.main_notebook)
        self.main_notebook.add(experiment_page, text="Эксперимент")

        outer = ttk.Frame(experiment_page, padding=10)
        outer.pack(fill="both", expand=True)
        controls = ttk.LabelFrame(outer, text="Параметры эксперимента", padding=8)
        controls.pack(fill="x", pady=(0, 8))

        ttk.Label(controls, text="Размер сети N").grid(row=0, column=0, sticky="w", padx=5)
        self.n_var = tk.StringVar(value="10")
        self.n_combo = ttk.Combobox(controls, textvariable=self.n_var,
                                    values=[str(v) for v in ALLOWED_SIZES], width=10, state="normal")
        self.n_combo.grid(row=1, column=0, sticky="ew", padx=5)
        self.n_var.trace_add("write", lambda *_: self._on_n_change())

        ttk.Label(controls, text="Количество удаляемых рёбер M").grid(row=0, column=1, sticky="w", padx=5)
        self.m_var = tk.StringVar(value="1")
        self.m_entry = ttk.Entry(controls, textvariable=self.m_var, width=10)
        self.m_entry.grid(row=1, column=1, sticky="ew", padx=5)

        self.m_hint_var = tk.StringVar(value="")
        ttk.Label(controls, textvariable=self.m_hint_var, wraplength=310).grid(
            row=0, column=3, rowspan=2, sticky="w", padx=8
        )
        self._on_n_change()

        controls.columnconfigure(3, weight=1)
        for column in (0, 1, 2, 4, 5, 6, 7):
            controls.columnconfigure(column, weight=0)

        # Кнопки находятся в отдельной адаптивной строке и при узком окне
        # переносятся, сохраняя доступность всех команд.
        action_row = ttk.Frame(controls)
        action_row.grid(row=2, column=0, columnspan=8, sticky="ew", pady=(8, 0))
        for column in range(5):
            action_row.columnconfigure(column, weight=1)
        self.run_button = ttk.Button(action_row, text="Запустить эксперимент", command=self._start)
        self.run_button.grid(row=0, column=0, sticky="ew", padx=3)
        self.graph_button = ttk.Button(
            action_row, text="Просмотр графа", command=self._show_original_graph, state="disabled"
        )
        self.graph_button.grid(row=0, column=1, sticky="ew", padx=3)
        self.removed_graph_button = ttk.Button(
            action_row, text="Граф с удалёнными рёбрами", command=self._show_removed_graph, state="disabled"
        )
        self.removed_graph_button.grid(row=0, column=2, sticky="ew", padx=3)
        self.reset_button = ttk.Button(action_row, text="Сбросить", command=self._reset_experiment)
        self.reset_button.grid(row=0, column=3, sticky="ew", padx=3)

        self.matrix_button = ttk.Button(action_row, text="Ввести матрицу", command=self._open_matrix_editor)
        self.matrix_button.grid(row=0, column=4, sticky="ew", padx=3)
        self.status_var = tk.StringVar(value=f"0/{DEFAULT_REPETITIONS}")
        ttk.Label(controls, textvariable=self.status_var).grid(
            row=3, column=0, columnspan=8, sticky="w", padx=5,
        )

        output = ttk.Frame(outer)
        output.pack(fill="both", expand=True)
        result_frame = ttk.LabelFrame(output, text="Статистические результаты", padding=8)
        result_frame.pack(fill="x", pady=(0, 8))
        table_container = ttk.Frame(result_frame)
        table_container.pack(fill="x")
        columns = ("n", "m", "k", "name", "count", "mean", "std", "skew", "excess")
        self.table = ttk.Treeview(table_container, columns=columns, show="headings", height=5)
        headings = {
            "n": "N", "m": "M", "k": "k", "name": "Характеристика", "count": "Наблюдений",
            "mean": "МО", "std": "СКО", "skew": "Асимметрия", "excess": "Эксцесс"
        }
        widths = {"n": 45, "m": 45, "k": 45, "name": 245, "count": 90, "mean": 90,
                  "std": 90, "skew": 95, "excess": 85}
        for col in columns:
            self.table.heading(col, text=headings[col])
            self.table.column(col, width=widths[col], anchor="center")
        table_scroll = ttk.Scrollbar(table_container, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=table_scroll.set)
        self.table.pack(side="left", fill="x", expand=True)
        table_scroll.pack(side="right", fill="y")

        chart_frame = ttk.LabelFrame(output, text="Гистограмма (выберите строку в таблице выше)", padding=8)
        chart_frame.pack(fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self._show_selected)
        self.result_note_var = tk.StringVar(value="")
        self.result_note_label = ttk.Label(
            chart_frame, textvariable=self.result_note_var, wraplength=880, justify="left"
        )
        self.result_note_label.pack(anchor="w", fill="x", pady=(0, 4))
        self.chart_area = ttk.Frame(chart_frame)
        self.chart_area.pack(fill="both", expand=True)
        self.chart_label = ttk.Label(self.chart_area, text="")
        self.chart_label.pack(expand=True)

        self._graph_matrix = None
        self._removed_graph_matrix = None
        self._removed_edges = []

    def _open_matrix_editor(self):
        if self._experiment_running:
            return
        window = tk.Toplevel(self.root)
        window.title("Ручной ввод матрицы смежности")
        top = ttk.Frame(window, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text="Размер матрицы N").grid(row=0, column=0, sticky="w")
        size_var = tk.StringVar(value=self.n_var.get() or "4")
        ttk.Entry(top, textvariable=size_var, width=8).grid(row=0, column=1, padx=8)
        ttk.Label(
            top,
            text="Введите 0 и 1. Матрица должна быть симметричной, на диагонали — 1.",
        ).grid(row=0, column=2, sticky="w")

        matrix_frame = ttk.Frame(window, padding=(10, 0))
        matrix_frame.pack(fill="both", expand=True)
        entries = []

        def build_matrix():
            try:
                n = self._parse_int(size_var.get(), "N")
                if n < 2:
                    raise ValueError("Размер матрицы N должен быть не меньше 2.")
            except ValueError as exc:
                messagebox.showerror("Ошибка размера матрицы", str(exc), parent=window)
                return
            for child in matrix_frame.winfo_children():
                child.destroy()
            entries.clear()
            for i in range(n):
                row = []
                for j in range(n):
                    value = "1" if i == j else "0"
                    entry = ttk.Entry(matrix_frame, width=4, justify="center")
                    entry.insert(0, value)
                    entry.grid(row=i, column=j, padx=2, pady=2)
                    row.append(entry)
                entries.append(row)

        def calculate_custom():
            try:
                n = self._parse_int(size_var.get(), "N")
                if len(entries) != n:
                    raise ValueError("Сначала нажмите «Построить матрицу».")
                rows = []
                for row in entries:
                    values = [self._parse_int(entry.get(), "элемент матрицы") for entry in row]
                    if any(value not in (0, 1) for value in values):
                        raise ValueError("Элементы матрицы должны быть только 0 или 1.")
                    rows.append(values)
                matrix = np.asarray(rows, dtype=np.int64)
                if not np.array_equal(matrix, matrix.T):
                    raise ValueError("Матрица неориентированного графа должна быть симметричной.")
                if not np.all(np.diag(matrix) == 1):
                    raise ValueError("На диагонали матрицы должны находиться единицы.")
                from modifier import is_connected
                if not is_connected(matrix):
                    raise ValueError("Введённый граф должен быть связным.")
                edge_count = int(np.count_nonzero(np.triu(matrix, 1)))
                total_edges = n * (n - 1) // 2
                removed = total_edges - edge_count
                self.n_var.set(str(n))
                self.m_var.set(str(removed))
                window.destroy()
                self._start(fixed_matrix=matrix)
            except (ValueError, TypeError, OverflowError, ValidationError) as exc:
                messagebox.showerror("Ошибка матрицы", str(exc), parent=window)

        ttk.Button(top, text="Построить матрицу", command=build_matrix).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(10, 0)
        )
        ttk.Button(top, text="Рассчитать характеристики", command=calculate_custom).grid(
            row=1, column=2, sticky="w", pady=(10, 0)
        )
        build_matrix()

    def _on_n_change(self, _event=None):
        try:
            n = int(self.n_var.get())
            if n < 2:
                raise ValueError
        except (TypeError, ValueError):
            self.m_hint_var.set("Сначала выберите размер сети N. M: 0..(N−1)(N−2)/2; k: 1..N−1.")
            return
        maximum = (n - 1) * (n - 2) // 2
        total_edges = n * (n - 1) // 2
        self.m_hint_var.set(
            f"В полном графе {total_edges} рёбер. Можно удалить M=0..{maximum} "
            f"(после этого останется не менее {n - 1} рёбер и сеть будет связной). "
            f"Длины k=1..{n - 1} рассчитываются автоматически."
        )

    @staticmethod
    def _parse_int(value: str, field_name: str) -> int:
        """Преобразует значение поля интерфейса в целое число с понятной ошибкой."""
        text = str(value).strip()
        if not text:
            raise ValueError(f"Поле «{field_name}» не должно быть пустым.")
        try:
            # int() намеренно не принимает дробные значения вроде 10.0.
            return int(text)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Поле «{field_name}» должно содержать целое число. Получено: «{text}»."
            ) from exc

    def _set_experiment_controls(self, enabled: bool):
        state = "normal" if enabled else "disabled"
        self.n_combo.configure(state=state)
        self.m_entry.configure(state=state)
        self.matrix_button.configure(state=state)
        self.run_button.configure(state=state)
        if hasattr(self, "reset_button"):
            self.reset_button.configure(state="normal")
        if hasattr(self, "graph_button") and self.last_result is None:
            self.graph_button.configure(state="disabled")
        if hasattr(self, "removed_graph_button") and self.last_result is None:
            self.removed_graph_button.configure(state="disabled")

    def _start(self, *, fixed_matrix=None):
        if self._experiment_running:
            return
        try:
            n = self._parse_int(self.n_var.get(), "N")
            m = self._parse_int(self.m_var.get(), "M")
            # Все характеристики и нормативные 1000 повторений рассчитываются автоматически.
            params = validate_parameters(n, m, repetitions=1) if fixed_matrix is not None else validate_parameters(n, m)
        except (ValueError, ValidationError) as exc:
            messagebox.showerror("Ошибка входных данных", str(exc))
            return

        # Новый запуск полностью заменяет предыдущие выборки и их отображение.
        self._clear_experiment_output()
        self.last_result = None
        self._graph_matrix = None
        self._removed_graph_matrix = None
        self._removed_edges = []
        self._experiment_run_id += 1
        run_id = self._experiment_run_id
        cancel_event = threading.Event()
        self._experiment_cancel_event = cancel_event
        self._experiment_running = True
        self._set_experiment_controls(False)
        target = self._worker if fixed_matrix is None else partial(self._worker, fixed_matrix=fixed_matrix)
        worker = threading.Thread(target=target, args=(params, run_id, cancel_event), daemon=True)
        worker.start()

    def _worker(self, params, run_id: int, cancel_event: threading.Event, *, fixed_matrix=None):
        try:
            runner = ExperimentRunner()
            options = {} if fixed_matrix is None else {"fixed_matrix": fixed_matrix}
            result = runner.run(
                params, lambda done, total: self.events.put(("progress", run_id, done, total)),
                cancel_event=cancel_event, **options,
            )
            self.events.put(("done", run_id, result))
        except Exception as exc:  # передача ошибки в главный поток Tk
            self.events.put(("error", run_id, str(exc)))

    def _ensure_chart_placeholder(self):
        """Гарантирует наличие живого label-заполнителя внутри области графика."""
        try:
            label_exists = bool(self.chart_label.winfo_exists())
        except (AttributeError, tk.TclError):
            label_exists = False
        if not label_exists:
            self.chart_label = ttk.Label(self.chart_area, text="")
        return self.chart_label

    def _clear_chart_widgets(self):
        """Удаляет только динамические элементы графика, но не placeholder label."""
        placeholder = self._ensure_chart_placeholder()
        for widget in self.chart_area.winfo_children():
            if widget is not placeholder:
                try:
                    widget.destroy()
                except tk.TclError:
                    # Виджет мог быть уничтожен вместе с предыдущим canvas.
                    pass
        placeholder.configure(text="")
        if not placeholder.winfo_manager():
            placeholder.pack(expand=True)

    def _clear_experiment_output(self):
        for item in self.table.get_children():
            self.table.delete(item)
        self._clear_chart_widgets()
        self.result_note_var.set("")

    def _reset_experiment(self):
        """Очищает параметры и результаты текущего эксперимента."""
        if self._experiment_cancel_event is not None:
            self._experiment_cancel_event.set()
        self._experiment_run_id += 1  # игнорировать события уже сброшенного фонового запуска
        self._experiment_running = False
        self._experiment_cancel_event = None
        self._set_experiment_controls(True)
        self._clear_experiment_output()
        self.last_result = None
        self._graph_matrix = None
        self._removed_graph_matrix = None
        self._removed_edges = []
        self.graph_button.configure(state="disabled")
        self.removed_graph_button.configure(state="disabled")
        self.n_var.set("")
        self.m_var.set("")
        self.status_var.set(f"0/{DEFAULT_REPETITIONS}")

    def _handle_progress_event(self, event):
        _kind, run_id, done, total = event
        if run_id == self._experiment_run_id and self._experiment_running:
            self.status_var.set(f"{done}/{total}")

    def _handle_done_event(self, event):
        _kind, run_id, result = event
        if run_id != self._experiment_run_id or not self._experiment_running:
            return
        self.last_result = result
        self._experiment_running = False
        self._experiment_cancel_event = None
        self._set_experiment_controls(True)
        self.graph_button.configure(state="normal")
        self.removed_graph_button.configure(state="normal")
        self._graph_matrix = result.get("preview_base")
        self._removed_graph_matrix = result.get("preview_modified")
        self._removed_edges = result.get("removed_edges", [])
        self._populate_results()

    def _handle_error_event(self, event):
        _kind, run_id, error_text = event
        if run_id != self._experiment_run_id:
            return
        self._experiment_running = False
        self._experiment_cancel_event = None
        self._set_experiment_controls(True)
        messagebox.showerror("Ошибка эксперимента", error_text)

    def _poll_events(self):
        handlers = {
            "progress": self._handle_progress_event,
            "done": self._handle_done_event,
            "error": self._handle_error_event,
        }
        try:
            while True:
                event = self.events.get_nowait()
                handler = handlers.get(event[0])
                if handler is not None:
                    handler(event)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _populate_results(self):
        for item in self.table.get_children():
            self.table.delete(item)
        result = self.last_result
        inserted = []
        for key, item in result["results"].items():
            s = item["statistics"]
            k_label = item["k"] if item["k"] is not None else "—"
            label = item["label"]
            if s is None:
                row = (result["n"], result["m"], k_label, label, 0,
                       "не рассчитано", "не рассчитано", "не рассчитано", "не рассчитано")
            else:
                row = (result["n"], result["m"], k_label, label, s["count"],
                       f"{s['mean']:.6g}", f"{s['std']:.6g}",
                       (f"{s['skewness']:.6g}" if s["skewness"] is not None else "не определено"),
                       (f"{s['excess']:.6g}" if s["excess"] is not None else "не определено"))
            self.table.insert("", "end", iid=key, values=row)
            inserted.append(key)
        if inserted:
            self.table.selection_set(inserted[0])
            self.table.focus(inserted[0])
            self._show_selected()

    def _selected_result(self):
        if not self.last_result:
            return None
        selected = self.table.selection()
        if not selected:
            return None
        key = selected[0]
        if key not in self.last_result["results"]:
            return None
        return key, self.last_result["results"][key]

    def _prepare_chart_area(self):
        placeholder = self._ensure_chart_placeholder()
        for widget in self.chart_area.winfo_children():
            if widget is not placeholder:
                widget.destroy()
        return placeholder

    def _draw_histogram_annotations(self, ax, bars, labels):
        for bar, annotation in zip(bars, labels):
            height = float(bar.get_height())
            ax.annotate(
                annotation,
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=7,
            )

    def _configure_histogram_axis(self, ax, hist, edges, render_mode="interval"):
        ax.set_ylabel("Относительная частота")
        ax.set_xlabel(hist.get("x_label", "Значение характеристики"))
        ax.set_title(self._current_histogram_title)
        ax.grid(axis="y", alpha=0.25)
        max_frequency = max(hist["relative_frequencies"], default=0.0)
        ax.set_ylim(0, max(0.05, max_frequency * 1.28))
        axis_tick_labels = hist.get("axis_tick_labels")
        if render_mode != "discrete" and axis_tick_labels and not hist.get("constant_sample", False):
            tick_count = min(6, len(axis_tick_labels))
            tick_indexes = sorted({
                round(index * (len(axis_tick_labels) - 1) / max(1, tick_count - 1))
                for index in range(tick_count)
            })
            ax.set_xticks([edges[index] for index in tick_indexes])
            ax.set_xticklabels(
                [axis_tick_labels[index] for index in tick_indexes],
                rotation=25, ha="right", fontsize=7,
            )
        elif hist.get("logarithmic_x"):
            from matplotlib.ticker import FuncFormatter
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"10^{value:.0f}"))

    def _render_histogram(self, title, item, labels):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        hist = item["histogram"]
        placeholder = self._prepare_chart_area()
        if hist is None:
            placeholder.configure(text="")
            placeholder.pack(expand=True)
            return
        placeholder.pack_forget()
        fig = Figure(figsize=(7.5, 4.2), dpi=100)
        ax = fig.add_subplot(111)
        edges = hist["edges"]
        render_mode = histogram_render_mode(hist)
        if render_mode == "discrete":
            # Целочисленные характеристики отображаем как дискретное
            # распределение: даже при единственном значении столбец имеет
            # обычную ширину категории и центрируется на целом числе.
            # Категории с нулевой частотой не рисуются.
            plot_data = discrete_histogram_plot_data(hist, labels)
            centers = plot_data["centers"]
            # Каждая целочисленная категория занимает ровно одну единицу по X:
            # столбец для значения d лежит в интервале [d-0.5, d+0.5].
            # Дополнительный запас по краям не даёт единственному столбцу
            # визуально растянуться на всю ширину области построения.
            bars = ax.bar(centers, plot_data["heights"], width=1.0,
                          align="center", edgecolor="black")
            if centers:
                first_tick = int(min(centers)) - 1
                last_tick = int(max(centers)) + 1
                all_ticks = list(range(first_tick, last_tick + 1))
                if len(all_ticks) > 13:
                    tick_indexes = sorted({
                        round(index * (len(all_ticks) - 1) / 12) for index in range(13)
                    })
                    shown_ticks = [all_ticks[index] for index in tick_indexes]
                else:
                    shown_ticks = all_ticks
                ax.set_xticks(shown_ticks)
                ax.set_xticklabels([str(value) for value in shown_ticks])
                ax.set_xlim(min(centers) - 1.5, max(centers) + 1.5)
            labels = plot_data["labels"]
        elif render_mode == "constant":
            # Для постоянной дробной выборки не растягиваем столбец на
            # искусственный интервал, добавленный только для построения.
            center = (float(edges[0]) + float(edges[-1])) / 2.0
            axis_span = max(abs(center) * 0.04, 0.02)
            visual_width = axis_span * 0.14
            bars = ax.bar([center], hist["relative_frequencies"], width=visual_width,
                          align="center", edgecolor="black")
            ax.set_xlim(center - axis_span, center + axis_span)
            value_label = str(hist.get("constant_value", center)).replace(".", ",")
            ax.set_xticks([center])
            ax.set_xticklabels([value_label])
        else:
            widths = [edges[index + 1] - edges[index] for index in range(len(edges) - 1)]
            bars = ax.bar(edges[:-1], hist["relative_frequencies"], width=widths,
                          align="edge", edgecolor="black")
        self._draw_histogram_annotations(ax, bars, labels)
        self._current_histogram_title = title
        self._configure_histogram_axis(ax, hist, edges, render_mode=render_mode)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.chart_area)
        canvas.draw()
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(fill="both", expand=True)

        # Подстраиваем размер самой Figure под фактический размер области Tk,
        # чтобы график не оставался фиксированным по размеру при изменении окна.
        resize_state = {"width": 0, "height": 0}
        def _resize_figure(event):
            width = max(1, int(event.width))
            height = max(1, int(event.height))
            if width == resize_state["width"] and height == resize_state["height"]:
                return
            resize_state["width"], resize_state["height"] = width, height
            dpi = fig.get_dpi()
            fig.set_size_inches(width / dpi, height / dpi, forward=False)
            canvas.draw_idle()

        canvas_widget.bind("<Configure>", _resize_figure, add="+")

    def _show_selected(self, _event=None):
        selected = self._selected_result()
        if selected is None:
            return
        _, item = selected
        label = item["label"]
        self.result_note_var.set(item.get("message", ""))
        hist = item["histogram"]
        try:
            labels = histogram_bar_labels(hist) if hist is not None else []
            self._render_histogram(label, item, labels)
        except ImportError:
            placeholder = self._ensure_chart_placeholder()
            placeholder.configure(text="")
            placeholder.pack(expand=True)

    def _show_original_graph(self):
        if self._graph_matrix is None:
            messagebox.showerror("Граф", "Сначала завершите эксперимент, чтобы построить граф.")
            return
        self._open_graph_window("Граф, построенный в эксперименте", self._graph_matrix)

    def _show_removed_graph(self):
        if self._removed_graph_matrix is None:
            messagebox.showerror("Граф", "Сначала завершите эксперимент, чтобы построить граф.")
            return
        edges = ", ".join(f"({i + 1}, {j + 1})" for i, j in self._removed_edges)
        self._open_graph_window(
            "Граф с удалёнными рёбрами",
            self._removed_graph_matrix,
            f"Удалённые рёбра ({len(self._removed_edges)}): {edges or 'нет'}",
        )

    def _open_graph_window(self, title, matrix, note=""):
        window = tk.Toplevel(self.root)
        window.title(title)
        window.geometry("900x700")
        if note:
            ttk.Label(window, text=note, wraplength=860, justify="left").pack(fill="x", padx=10, pady=8)
        matrix_frame = ttk.LabelFrame(window, text="Матрица смежности (строки и столбцы нумеруются с 1)", padding=6)
        matrix_frame.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        text = tk.Text(matrix_frame, wrap="none", font=("Courier New", 10), state="normal")
        y_scroll = ttk.Scrollbar(matrix_frame, orient="vertical", command=text.yview)
        x_scroll = ttk.Scrollbar(matrix_frame, orient="horizontal", command=text.xview)
        text.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        text.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        matrix_frame.rowconfigure(0, weight=1)
        matrix_frame.columnconfigure(0, weight=1)
        n = len(matrix)
        header = "    " + " ".join(f"{index + 1:2}" for index in range(n))
        lines = [header]
        for index, row in enumerate(matrix):
            lines.append(f"{index + 1:2}  " + " ".join(f"{int(value):2}" for value in row))
        text.insert("1.0", "\n".join(lines))
        text.configure(state="disabled")

def main():
    root = tk.Tk()
    GraphResearchApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
