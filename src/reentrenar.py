"""
Reentrenamiento con dataset completo: histórico + batch reciente.

Cierra el ciclo del laboratorio de drift:
  1. Entrenamiento inicial (solo histórico)
  2. Llegan datos recientes con drift
  3. Alerta de monitoreo
  4. Reentrenar incorporando esos datos → nuevo modelo + nuevo baseline
  5. Volver a evaluar drift (debería mejorar respecto al batch reciente)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.entrenar import COLUMNA_OBJETIVO, COLUMNAS_FEATURES, _raiz_proyecto, entrenar_desde_csv


def construir_csv_completo(raiz: Path | None = None) -> tuple[Path, int, int, int]:
    """
    Une creditos_sinteticos.csv + creditos_recientes.csv en creditos_completo.csv.

    Returns:
        (ruta_completo, n_historico, n_recientes, n_total)
    """
    raiz = raiz or _raiz_proyecto()
    ruta_hist = raiz / "data" / "creditos_sinteticos.csv"
    ruta_rec = raiz / "data" / "creditos_recientes.csv"

    if not ruta_hist.exists():
        raise FileNotFoundError(
            f"No existe {ruta_hist}. Ejecuta: python -m src.generar_datos"
        )
    if not ruta_rec.exists():
        raise FileNotFoundError(
            f"No existe {ruta_rec}. Ejecuta antes: python -m monitoring.simular_drift"
        )

    df_hist = pd.read_csv(ruta_hist)
    df_rec = pd.read_csv(ruta_rec)
    columnas = COLUMNAS_FEATURES + [COLUMNA_OBJETIVO]
    for nombre, df in [("histórico", df_hist), ("recientes", df_rec)]:
        faltan = [c for c in columnas if c not in df.columns]
        if faltan:
            raise ValueError(f"Faltan columnas en CSV {nombre}: {faltan}")

    df_completo = pd.concat([df_hist, df_rec], ignore_index=True)
    ruta_completo = raiz / "data" / "creditos_completo.csv"
    df_completo.to_csv(ruta_completo, index=False)

    return ruta_completo, len(df_hist), len(df_rec), len(df_completo)


def main() -> None:
    """Ejecutar: python -m src.reentrenar"""
    raiz = _raiz_proyecto()
    ruta_completo, n_hist, n_rec, n_total = construir_csv_completo(raiz)

    print("--- Reentrenamiento con dataset completo ---")
    print(f"  Histórico:  {n_hist} filas ({raiz / 'data' / 'creditos_sinteticos.csv'})")
    print(f"  Recientes:  {n_rec} filas ({raiz / 'data' / 'creditos_recientes.csv'})")
    print(f"  Completo:   {n_total} filas → {ruta_completo}")
    print()

    entrenar_desde_csv(ruta_completo, raiz=raiz, etiqueta_modo="completo")

    print()
    print("Siguiente paso sugerido: python -m monitoring.detectar_drift")
    print("(El PSI respecto a creditos_recientes debería bajar.)")


if __name__ == "__main__":
    main()
