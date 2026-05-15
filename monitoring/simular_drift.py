"""
Crea un CSV de 'producción' con drift artificial para practicar en clase.

Por defecto sube deuda y baja ingreso en parte de las filas → el PSI debería alertar.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from monitoring.rutas import raiz_proyecto


def simular_csv_con_drift(
    n_filas: int = 500,
    semilla: int = 7,
    factor_deuda: float = 1.45,
    factor_ingreso: float = 0.82,
    fraccion_afectada: float = 0.65,
) -> Path:
    """
    Muestrea del histórico y aplica cambios fuertes en deuda/ingreso.

    Returns:
        Ruta de data/creditos_recientes.csv
    """
    raiz = raiz_proyecto()
    ruta_hist = raiz / "data" / "creditos_sinteticos.csv"
    if not ruta_hist.exists():
        raise FileNotFoundError(f"No existe {ruta_hist}. Ejecuta: python -m src.generar_datos")

    df = pd.read_csv(ruta_hist)
    rng = np.random.default_rng(semilla)
    muestra = df.sample(n=min(n_filas, len(df)), random_state=semilla).copy()
    mascara = rng.uniform(size=len(muestra)) < fraccion_afectada
    muestra.loc[mascara, "deuda_total"] = muestra.loc[mascara, "deuda_total"] * factor_deuda
    muestra.loc[mascara, "ingreso_mensual"] = (
        muestra.loc[mascara, "ingreso_mensual"] * factor_ingreso
    )

    ruta_salida = raiz / "data" / "creditos_recientes.csv"
    muestra.to_csv(ruta_salida, index=False)
    return ruta_salida


def simular_csv_sin_drift(n_filas: int = 500, semilla: int = 7) -> Path:
    """Muestrea del histórico sin modificar distribuciones (control en clase)."""
    raiz = raiz_proyecto()
    ruta_hist = raiz / "data" / "creditos_sinteticos.csv"
    df = pd.read_csv(ruta_hist)
    muestra = df.sample(n=min(n_filas, len(df)), random_state=semilla)
    ruta_salida = raiz / "data" / "creditos_recientes.csv"
    muestra.to_csv(ruta_salida, index=False)
    return ruta_salida


def main() -> None:
    import sys

    if "--sin-drift" in sys.argv:
        ruta = simular_csv_sin_drift()
        print(f"CSV de control (sin drift) guardado en: {ruta}")
    else:
        ruta = simular_csv_con_drift()
        print(f"CSV con drift simulado guardado en: {ruta}")
    print("Siguiente paso: python -m monitoring.detectar_drift")


if __name__ == "__main__":
    main()
