"""Константы и настройки приложения."""

APP_TITLE = "Исследование топологических характеристик сети"

# Окончательно принятый набор размеров сети.
ALLOWED_SIZES = (10, 20, 50, 100, 200)
DEFAULT_REPETITIONS = 1000

CHARACTERISTICS = {
    "k_paths": "Доля пар с k-звенным путём",
    "average_degree": "Средняя степень узла",
    "diameter": "Диаметр графа",
    "average_path_length": "Средняя длина пути",
    "pair_shortest_path": "Средняя длина кратчайшего пути",
    "reliability_reserve": "Запас структурной надёжности",
    "vertex_betweenness": "Посредничество вершины",
    "edge_betweenness": "Посредничество канала",
    "degree_centralization": "Степень центральности β",
    "structural_complexity": "Сложность структуры Q",
}

CHARACTERISTIC_ORDER = tuple(CHARACTERISTICS)


def max_removable_edges(n: int) -> int:
    """Максимум рёбер, удаляемых из полного неориентированного графа без потери связности."""
    if n < 2:
        return 0
    return (n - 1) * (n - 2) // 2
