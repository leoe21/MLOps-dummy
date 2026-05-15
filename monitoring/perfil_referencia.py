"""
Genera el perfil de referencia (baseline) tras el entrenamiento.

Se guarda en artifacts/monitoring/baseline.json y sirve para comparar
datos y scores futuros contra lo que el modelo vio al entrenar.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from monitoring.metricas import cargar_config, histograma, resumen_columna
from monitoring.rutas import carpeta_monitoring_artifacts, raiz_proyecto, ruta_baseline
from src.prediccion import cargar_nombres_features, cargar_pipeline_modelo


def generar_baseline(
    raiz: Path | None = None,
    ruta_csv: Path | None = None,
) -> Path:
    """
    Lee el CSV de referencia, calcula estadísticas + histogramas y scores del modelo.

    Returns:
        Ruta del archivo baseline.json generado.
    """
    raiz = raiz or raiz_proyecto()
    ruta_csv = ruta_csv or (raiz / "data" / "creditos_sinteticos.csv")
    if not ruta_csv.exists():
        raise FileNotFoundError(f"No existe {ruta_csv}")

    config = cargar_config()
    n_bins = int(config["n_bins"])
    features = cargar_nombres_features()
    df = pd.read_csv(ruta_csv)
    faltan = [c for c in features if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas en el CSV: {faltan}")

    X = df[features]
    perfil_features: dict[str, Any] = {}
    for col in features:
        perfil_features[col] = {
            "resumen": resumen_columna(X[col]),
            "histograma": histograma(X[col], n_bins=n_bins),
        }

    modelo = cargar_pipeline_modelo()
    scores = modelo.predict_proba(X)[:, 1]
    serie_scores = pd.Series(scores, name="probabilidad_incumplimiento")

    baseline = {
        "generado_en": datetime.now(timezone.utc).isoformat(),
        "csv_referencia": str(ruta_csv.relative_to(raiz)).replace("\\", "/"),
        "n_filas": len(df),
        "features": features,
        "variables": perfil_features,
        "scores": {
            "resumen": resumen_columna(serie_scores),
            "histograma": histograma(serie_scores, n_bins=n_bins),
        },
    }

    carpeta = carpeta_monitoring_artifacts()
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_baseline().write_text(
        json.dumps(baseline, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return ruta_baseline()


def main() -> None:
    ruta = generar_baseline()
    print(f"Baseline guardado en: {ruta}")


if __name__ == "__main__":
    main()
