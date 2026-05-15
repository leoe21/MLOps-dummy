"""
Aplicación web de demostración — BancoDeTodos.

Esta capa es solo "presentación + llamada al modelo":
no entrena aquí; carga los artefactos generados por `src/entrenar.py`.
Los comentarios están pensados para estudiantes que ven despliegue por primera vez.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Permite importar el paquete `src` cuando ejecutas: streamlit run app/streamlit_app.py
RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src import prediccion  # noqa: E402
from monitoring.detectar_drift import detectar_drift  # noqa: E402
from monitoring.rutas import ruta_ultimo_reporte  # noqa: E402
from monitoring.simular_drift import simular_csv_con_drift, simular_csv_sin_drift  # noqa: E402
from src.reentrenar import construir_csv_completo  # noqa: E402
from src.entrenar import entrenar_desde_csv  # noqa: E402


def configurar_pagina() -> None:
    """Título de pestaña del navegador y layout amplio."""
    st.set_page_config(
        page_title="BancoDeTodos — Score demo",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded",
    )


@st.cache_resource
def obtener_modelo_y_umbrales():
    """
    Carga modelo y umbrales una sola vez por proceso de Streamlit.

    @st.cache_resource evita releer el disco en cada interacción del usuario;
    en producción real usaríamos patrones similares (singleton, contenedor, etc.).
    """
    modelo = prediccion.cargar_pipeline_modelo()
    umbrales = prediccion.cargar_umbrales()
    return modelo, umbrales


def barra_color_banda(clave: str) -> str:
    """Devuelve un color HTML simple según la banda (solo para la UI)."""
    if clave == "bajo":
        return "#1a7f37"
    if clave == "medio":
        return "#b08900"
    return "#c62828"


def color_estado_drift(estado: str) -> str:
    if estado == "estable":
        return "#1a7f37"
    if estado == "vigilancia":
        return "#b08900"
    return "#c62828"


def vista_score(modelo, umbrales) -> None:
    col_form, col_info = st.columns([1, 1])

    with col_form:
        st.subheader("Datos del solicitante (ficticio)")
        st.caption("Ajuste los controles y pulse **Calcular score**.")

        ingreso = st.number_input(
            "Ingreso mensual (unidades del ejercicio)",
            min_value=0.0,
            value=3_000_000.0,
            step=50_000.0,
            help="Valor positivo; en el CSV sintético están en escala similar.",
        )
        deuda = st.number_input(
            "Deuda total",
            min_value=0.0,
            value=1_500_000.0,
            step=50_000.0,
        )
        antiguedad = st.number_input(
            "Antigüedad laboral (meses)",
            min_value=0,
            value=24,
            step=1,
        )
        num_creditos = st.number_input(
            "Número de créditos activos",
            min_value=0,
            max_value=20,
            value=2,
            step=1,
        )
        moras = st.number_input(
            "Moras en los últimos 12 meses",
            min_value=0,
            max_value=12,
            value=0,
            step=1,
        )

        calcular = st.button("Calcular score", type="primary")

    with col_info:
        st.subheader("Resultado")
        if not calcular:
            st.info("Pulse **Calcular score** para ver la probabilidad y la banda.")
        else:
            fila = {
                "ingreso_mensual": ingreso,
                "deuda_total": deuda,
                "antiguedad_laboral_meses": int(antiguedad),
                "num_creditos_activos": int(num_creditos),
                "moras_ult_12m": int(moras),
            }
            try:
                resultado = prediccion.predecir_fila(fila, modelo=modelo, umbrales=umbrales)
            except Exception as exc:  # noqa: BLE001 — en clase queremos ver el error en pantalla
                st.error(f"Error al predecir: {exc}")
                return

            proba = resultado["probabilidad_incumplimiento"]
            clave = resultado["banda_clave"]
            texto = resultado["banda_texto"]
            color = barra_color_banda(clave)

            st.metric(
                label="Probabilidad de incumplimiento (clase positiva)",
                value=f"{proba:.1%}",
            )
            st.markdown(
                f"<div style='padding:12px;border-radius:8px;background:{color}22;"
                f"border-left:6px solid {color};font-size:1.1rem;'><strong>{texto}</strong></div>",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Umbrales: bajo si la probabilidad es menor que {umbrales['bajo_hasta']:.0%}; "
                f"medio si es menor que {umbrales['medio_hasta']:.0%}; "
                f"alto en cualquier otro caso."
            )

            with st.expander("Ver entradas enviadas al modelo"):
                st.json(resultado["entradas_utilizadas"])


def vista_monitoreo() -> None:
    st.subheader("Monitoreo de drift (datos y scores)")
    st.markdown(
        """
        Comparamos un CSV **reciente** (`data/creditos_recientes.csv`) contra el
        **baseline** guardado al entrenar (`artifacts/monitoring/baseline.json`).
        Métrica principal: **PSI** (índice de estabilidad poblacional).
        """
    )

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("1. Simular datos con drift", use_container_width=True):
            ruta = simular_csv_con_drift()
            st.success(f"Generado: `{ruta.name}` (deuda ↑, ingreso ↓ en parte de filas)")
    with col_b:
        if st.button("1b. Simular datos SIN drift (control)", use_container_width=True):
            ruta = simular_csv_sin_drift()
            st.success(f"Generado: `{ruta.name}` (muestreo del histórico)")

    if st.button("2. Ejecutar detección de drift", type="primary"):
        try:
            reporte = detectar_drift()
            st.session_state["reporte_drift"] = reporte
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))
            return

    st.divider()
    st.markdown("**Cerrar el ciclo:** reentrenar con histórico + batch reciente.")
    if st.button("3. Reentrenar con dataset completo"):
        try:
            ruta_completo, n_hist, n_rec, n_total = construir_csv_completo(RAIZ)
            entrenar_desde_csv(ruta_completo, raiz=RAIZ, etiqueta_modo="completo")
            st.cache_resource.clear()
            st.session_state.pop("reporte_drift", None)
            st.success(
                f"Modelo y baseline actualizados ({n_hist} + {n_rec} = {n_total} filas). "
                "Pulse de nuevo el paso 2 para ver el PSI tras reentrenar."
            )
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))

    reporte = st.session_state.get("reporte_drift")
    if reporte is None and ruta_ultimo_reporte().exists():
        reporte = json.loads(ruta_ultimo_reporte().read_text(encoding="utf-8"))

    if reporte is None:
        st.info(
            "Pulse los botones de arriba o ejecute en terminal: "
            "`python -m monitoring.simular_drift` y luego `python -m monitoring.detectar_drift`"
        )
        return

    estado = reporte["estado_global"]
    color = color_estado_drift(estado)
    st.markdown(
        f"<div style='padding:12px;border-radius:8px;border-left:6px solid {color};'>"
        f"<strong>Estado global: {estado.upper()}</strong><br>{reporte['mensaje']}</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Archivo evaluado: {reporte['csv_evaluado']} · {reporte['n_filas']} filas · "
        f"PSI estable &lt; {reporte['umbrales']['psi_estable']}, "
        f"alerta ≥ {reporte['umbrales']['psi_alerta']}"
    )

    filas = []
    for col, info in reporte["variables"].items():
        filas.append(
            {
                "variable": col,
                "psi": info["psi"],
                "estado": info["estado"],
                "media_ref": round(info["media_referencia"], 0),
                "media_act": round(info["media_actual"], 0),
            }
        )
    sc = reporte["scores_modelo"]
    filas.append(
        {
            "variable": "(scores del modelo)",
            "psi": sc["psi"],
            "estado": sc["estado"],
            "media_ref": round(sc["media_referencia"], 4),
            "media_act": round(sc["media_actual"], 4),
        }
    )
    st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)

    with st.expander("Reporte JSON completo"):
        st.json(reporte)


def main() -> None:
    configurar_pagina()

    st.title("🏦 BancoDeTodos — Laboratorio de score de riesgo (demo)")
    st.markdown(
        """
        Esta aplicación **no usa datos reales** ni constituye asesoría financiera.
        Es un ejercicio académico: score de riesgo y **monitoreo de drift**.
        """
    )

    with st.sidebar:
        st.header("Mapa del laboratorio MLOps")
        st.markdown(
            """
            1. **Datos**: `data/creditos_sinteticos.csv`  
            2. **Entrenar**: `python -m src.entrenar`  
            3. **Inferencia**: `src/prediccion.py`  
            4. **Monitoreo**: carpeta `monitoring/`  
            5. **Esta app**: score + pestaña drift
            """
        )
        st.divider()
        st.caption("Si cambia el modelo, vuelva a entrenar y recargue la app.")

    modelo, umbrales = obtener_modelo_y_umbrales()

    tab_score, tab_monitor = st.tabs(["Score individual", "Monitoreo drift"])

    with tab_score:
        vista_score(modelo, umbrales)
        st.divider()
        st.markdown(
            """
            - **Entrenamiento ≠ despliegue**: la app solo consume artefactos.
            - **Contrato de datos**: columnas en `artifacts/features.json`.
            - **Negocio**: bandas en `artifacts/umbrales_riesgo.json`.
            """
        )

    with tab_monitor:
        vista_monitoreo()


if __name__ == "__main__":
    main()
