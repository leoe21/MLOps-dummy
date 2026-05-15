"""
Métricas simples para comparar datos de referencia vs datos recientes.

PSI (Population Stability Index): muy usado en riesgo crediticio.
  - < 0.10  → estable
  - 0.10–0.25 → vigilancia
  - > 0.25  → posible drift
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from monitoring.rutas import ruta_config


def cargar_config() -> dict[str, Any]:
    return json.loads(ruta_config().read_text(encoding="utf-8"))


def resumen_columna(serie: pd.Series) -> dict[str, float]:
    """Estadísticas básicas de una columna numérica."""
    s = serie.dropna().astype(float)
    return {
        "n": int(s.count()),
        "media": float(s.mean()),
        "std": float(s.std(ddof=0)) if len(s) > 0 else 0.0,
        "min": float(s.min()),
        "max": float(s.max()),
        "p05": float(s.quantile(0.05)),
        "p50": float(s.quantile(0.50)),
        "p95": float(s.quantile(0.95)),
    }


def histograma(serie: pd.Series, n_bins: int) -> dict[str, Any]:
    """Histograma con bordes fijos (se guardan en el baseline)."""
    valores = serie.dropna().astype(float).to_numpy()
    if len(valores) == 0:
        bordes = np.linspace(0.0, 1.0, n_bins + 1)
        return {"bordes": bordes.tolist(), "conteos": [0] * n_bins}
    conteos, bordes = np.histogram(valores, bins=n_bins)
    return {"bordes": bordes.tolist(), "conteos": conteos.astype(int).tolist()}


def conteos_en_bordes(serie: pd.Series, bordes: list[float]) -> list[int]:
    """Cuenta filas usando los mismos bordes del baseline."""
    valores = serie.dropna().astype(float).to_numpy()
    conteos, _ = np.histogram(valores, bins=np.asarray(bordes, dtype=float))
    return conteos.astype(int).tolist()


def calcular_psi(conteos_ref: list[int], conteos_act: list[int]) -> float:
    """
    PSI entre dos histogramas con los mismos bins.

    Se añade un epsilon pequeño para evitar log(0).
    """
    ref = np.asarray(conteos_ref, dtype=float)
    act = np.asarray(conteos_act, dtype=float)
    ref_sum = ref.sum()
    act_sum = act.sum()
    if ref_sum == 0 or act_sum == 0:
        return 0.0
    ref_pct = ref / ref_sum
    act_pct = act / act_sum
    eps = 1e-6
    ref_pct = np.clip(ref_pct, eps, None)
    act_pct = np.clip(act_pct, eps, None)
    return float(np.sum((act_pct - ref_pct) * np.log(act_pct / ref_pct)))


def clasificar_psi(psi: float, config: dict[str, Any]) -> str:
    """Devuelve: estable | vigilancia | alerta."""
    if psi < config["psi_estable"]:
        return "estable"
    if psi < config["psi_alerta"]:
        return "vigilancia"
    return "alerta"


def cambio_relativo_media(media_ref: float, media_act: float) -> float:
    """Cambio relativo de la media (0 si la referencia es 0)."""
    if abs(media_ref) < 1e-12:
        return 0.0
    return abs(media_act - media_ref) / abs(media_ref)
