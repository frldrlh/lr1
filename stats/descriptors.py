"""M5. Расчёт математического ожидания, СКО, асимметрии и эксцесса."""
from __future__ import annotations
from decimal import Decimal, localcontext
import math
import numpy as np



def _decimal_centered_moments(values, mean):
    centered = [value - mean for value in values]
    n = Decimal(len(values))
    second = sum((value ** 2 for value in centered), Decimal(0)) / n
    if second == 0:
        return centered, second, None, None
    std = second.sqrt()
    third = sum((value ** 3 for value in centered), Decimal(0)) / n
    fourth = sum((value ** 4 for value in centered), Decimal(0)) / n
    return centered, second, third / (std ** 3), fourth / (std ** 4) - Decimal(3)


def _float_descriptors(x):
    if x.ndim != 1 or x.size == 0:
        raise ValueError("Недостаточно данных для статистической обработки: выборка пуста.")
    if not np.isfinite(x).all():
        raise ValueError("Выборка содержит NaN или бесконечные значения.")
    n = int(x.size)
    mean = float(np.mean(x))
    centered = x - mean
    std = math.sqrt(float(np.mean(centered ** 2)))
    tolerance = max(1e-15, abs(mean) * 1e-12)
    effectively_constant = bool(np.all(np.abs(centered) <= tolerance))
    if std == 0 or effectively_constant:
        return {"count": n, "mean": mean, "std": 0.0, "skewness": None, "excess": None}
    return {
        "count": n, "mean": mean, "std": std,
        "skewness": float(np.mean(centered ** 3) / (std ** 3)),
        "excess": float(np.mean(centered ** 4) / (std ** 4) - 3.0),
    }

def _decimal_descriptors(values: list[Decimal]) -> dict:
    if not values:
        raise ValueError("Недостаточно данных для статистической обработки: выборка пуста.")
    if not all(value.is_finite() for value in values):
        raise ValueError("Выборка содержит NaN или бесконечные значения.")
    with localcontext() as ctx:
        ctx.prec = 60
        n = len(values)
        mean = sum(values, Decimal(0)) / Decimal(n)
        _centered, second, skewness, excess = _decimal_centered_moments(values, mean)
        std = second.sqrt() if second else Decimal(0)
        return {
            "count": n, "mean": +mean, "std": +std,
            "skewness": +skewness if skewness is not None else None,
            "excess": +excess if excess is not None else None,
        }


def calculate_descriptors(values) -> dict:
    raw = list(values)
    if raw and any(isinstance(value, Decimal) for value in raw):
        try:
            decimal_values = [value if isinstance(value, Decimal) else Decimal(str(value)) for value in raw]
        except Exception as exc:
            raise ValueError("Выборка содержит некорректное числовое значение.") from exc
        return _decimal_descriptors(decimal_values)
    return _float_descriptors(np.asarray(raw, dtype=float))
