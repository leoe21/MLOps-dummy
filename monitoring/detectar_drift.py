"""
Compara un CSV reciente contra el baseline y genera un reporte de drift.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from monitoring.metricas import (
    calcular_psi,
    cambio_relativo_media,
    cargar_config,
    clasificar_psi,
    conteos_en_bordes,
    resumen_columna,
)
from monitoring.rutas import (
    raiz_proyecto,
    ruta_baseline,
    ruta_ultimo_reporte,
)
from src.prediccion import cargar_nombres_features, cargar_pipeline_modelo

# Prioridad para el estado global: alerta > vigilancia > estable
_PRIORIDAD = {"estable": 0, "vigilancia": 1, "alerta": 2}


def _peor_estado(estados: list[str]) -> str:
    if not estados:
        return "estable"
    return max(estados, key=lambda e: _PRIORIDAD[e])


def detectar_drift(
    ruta_csv_actual: Path | None = None,
    guardar_reporte: bool = True,
) -> dict[str, Any]:
    """
    Evalúa drift de datos (por variable) y de scores del modelo.

    Returns:
        Diccionario del reporte (también se escribe en ultimo_reporte_drift.json).
    """
    raiz = raiz_proyecto()
    if not ruta_baseline().exists():
        raise FileNotFoundError(
            f"No existe {ruta_baseline()}. Ejecuta: python -m src.entrenar "
            "o python -m monitoring.perfil_referencia"
        )

    baseline = json.loads(ruta_baseline().read_text(encoding="utf-8"))
    config = cargar_config()
    features = cargar_nombres_features()

    ruta_actual = ruta_csv_actual or (raiz / "data" / "creditos_recientes.csv")
    if not ruta_actual.exists():
        raise FileNotFoundError(
            f"No existe {ruta_actual}. Ejecuta: python -m monitoring.simular_drift "
            "(o coloque un CSV con las mismas columnas de entrada)."
        )

    df = pd.read_csv(ruta_actual)
    faltan = [c for c in features if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas en el CSV actual: {faltan}")

    X = df[features]
    detalle_variables: dict[str, Any] = {}
    estados_vars: list[str] = []

    for col in features:
        ref = baseline["variables"][col]
        act_resumen = resumen_columna(X[col])
        conteos_act = conteos_en_bordes(X[col], ref["histograma"]["bordes"])
        psi = calcular_psi(ref["histograma"]["conteos"], conteos_act)
        estado_psi = clasificar_psi(psi, config)
        cambio_media = cambio_relativo_media(
            ref["resumen"]["media"], act_resumen["media"]
        )
        alerta_media = cambio_media > config["cambio_media_relativo"]
        estado = _peor_estado(
            [estado_psi, "alerta" if alerta_media else "estable"]
        )
        estados_vars.append(estado)
        detalle_variables[col] = {
            "psi": round(psi, 4),
            "estado": estado,
            "media_referencia": ref["resumen"]["media"],
            "media_actual": act_resumen["media"],
            "cambio_relativo_media": round(cambio_media, 4),
            "alerta_por_media": alerta_media,
        }

    modelo = cargar_pipeline_modelo()
    scores_act = modelo.predict_proba(X)[:, 1]
    ref_scores = baseline["scores"]
    conteos_score = conteos_en_bordes(
        pd.Series(scores_act), ref_scores["histograma"]["bordes"]
    )
    psi_score = calcular_psi(ref_scores["histograma"]["conteos"], conteos_score)
    estado_score = clasificar_psi(psi_score, config)
    cambio_media_score = cambio_relativo_media(
        ref_scores["resumen"]["media"], float(pd.Series(scores_act).mean())
    )

    estado_global = _peor_estado(estados_vars + [estado_score])

    reporte: dict[str, Any] = {
        "evaluado_en": datetime.now(timezone.utc).isoformat(),
        "csv_evaluado": str(ruta_actual.relative_to(raiz)).replace("\\", "/"),
        "n_filas": len(df),
        "estado_global": estado_global,
        "umbrales": {
            "psi_estable": config["psi_estable"],
            "psi_alerta": config["psi_alerta"],
            "cambio_media_relativo": config["cambio_media_relativo"],
        },
        "variables": detalle_variables,
        "scores_modelo": {
            "psi": round(psi_score, 4),
            "estado": estado_score,
            "media_referencia": ref_scores["resumen"]["media"],
            "media_actual": float(pd.Series(scores_act).mean()),
            "cambio_relativo_media": round(cambio_media_score, 4),
        },
        "mensaje": _mensaje_recomendacion(estado_global),
    }

    if guardar_reporte:
        ruta_ultimo_reporte().parent.mkdir(parents=True, exist_ok=True)
        ruta_ultimo_reporte().write_text(
            json.dumps(reporte, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return reporte


def _mensaje_recomendacion(estado: str) -> str:
    if estado == "estable":
        return "Sin señales fuertes de drift. Seguir monitoreando de forma periódica."
    if estado == "vigilancia":
        return "Hay desviaciones moderadas. Revisar origen de datos antes de reentrenar."
    return "Posible drift relevante. Revisar datos y valorar reentrenamiento del modelo."


def main() -> None:
    reporte = detectar_drift()
    print(f"Estado global: {reporte['estado_global'].upper()}")
    print(f"Archivo evaluado: {reporte['csv_evaluado']} ({reporte['n_filas']} filas)")
    print(f"Mensaje: {reporte['mensaje']}")
    print("\nVariables:")
    for col, info in reporte["variables"].items():
        print(f"  - {col}: PSI={info['psi']:.3f} → {info['estado']}")
    sc = reporte["scores_modelo"]
    print(f"\nScores del modelo: PSI={sc['psi']:.3f} → {sc['estado']}")
    print(f"\nReporte completo: {ruta_ultimo_reporte()}")


if __name__ == "__main__":
    main()
