"""Rutas del proyecto para el módulo de monitoreo (un solo lugar)."""

from __future__ import annotations

from pathlib import Path


def raiz_proyecto() -> Path:
    return Path(__file__).resolve().parent.parent


def carpeta_monitoring_artifacts() -> Path:
    return raiz_proyecto() / "artifacts" / "monitoring"


def ruta_baseline() -> Path:
    return carpeta_monitoring_artifacts() / "baseline.json"


def ruta_ultimo_reporte() -> Path:
    return carpeta_monitoring_artifacts() / "ultimo_reporte_drift.json"


def ruta_config() -> Path:
    return Path(__file__).resolve().parent / "config.json"
