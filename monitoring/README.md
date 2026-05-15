# Monitoreo de drift — Guía para estudiantes (BancoDeTodos)

Esta guía recorre **todo el laboratorio de monitoreo**, paso a paso. Pueden seguirla en clase con el profesor o solos en casa.

> **Recuerde:** los datos son 100 % sintéticos. El objetivo es aprender el **flujo MLOps**, no tomar decisiones financieras reales.

---

## Qué van a aprender

1. Qué archivos se crean al **entrenar** y para qué sirve cada uno.
2. Qué es un **baseline** y por qué no es lo mismo que el modelo.
3. Cómo **simular** que llegan datos nuevos (como en producción).
4. Cómo **detectar drift** con la métrica PSI.
5. Cómo ver el resultado en **Streamlit**.
6. Qué hacer cuando hay alerta y cómo **reentrenar con el dataset completo**.
7. Cómo comprobar que el PSI **baja** después del reentreno.

---

## Ideas clave (léalas antes de empezar)

### Tipos de drift

| Tipo | Pregunta que respondemos |
|------|---------------------------|
| **Drift de datos** | ¿Las variables de entrada (ingreso, deuda, etc.) se parecen a las del entrenamiento? |
| **Drift de predicción** | ¿Las probabilidades que devuelve el modelo siguen la misma distribución que antes? |

El **modelo en disco** (`.joblib`) puede ser el mismo; si el **mundo** cambió, las predicciones cambian y el monitoreo debe avisar.

### PSI (Population Stability Index)

Métrica muy usada en riesgo crediticio para comparar dos distribuciones.

| PSI | Estado | Significado didáctico |
|-----|--------|-------------------------|
| &lt; 0,10 | **estable** | Población similar a la de referencia |
| 0,10 – 0,25 | **vigilancia** | Desviación moderada; revisar |
| ≥ 0,25 | **alerta** | Desviación fuerte; posible drift |

Los umbrales están en `monitoring/config.json` y pueden cambiarlos para experimentar.

### Frase que debe quedar clara

> **Entrenar** produce el modelo y una **foto del mundo**.  
> **Monitorear** compara el mundo de hoy con esa foto.  
> **Alerta** no significa “reentrenar ya”; significa **investigar primero**.

---

## Requisitos

- Python 3.10+ con dependencias instaladas (`pip install -r requirements.txt` desde la raíz del proyecto).
- Terminal abierta en la **carpeta raíz** (donde está el `README.md` principal).
- Haber ejecutado al menos una vez: `python -m src.entrenar`.

---

## Paso 0 — Mapa del módulo `monitoring/`

| Archivo | Qué hace (resumen) |
|---------|---------------------|
| `__init__.py` | Marca la carpeta como paquete Python |
| `config.json` | Umbrales de PSI y de cambio de media |
| `rutas.py` | Rutas centralizadas a baseline, reporte y config |
| `metricas.py` | PSI, histogramas y estadísticas (librería interna) |
| `perfil_referencia.py` | Genera el baseline (foto de referencia) |
| `simular_drift.py` | Crea `data/creditos_recientes.csv` para practicar |
| `detectar_drift.py` | Compara datos recientes vs baseline y escribe el reporte |
| `../src/reentrenar.py` | Une histórico + recientes y vuelve a entrenar |
| Este `README.md` | Guía paso a paso |

> **Detalle de cada archivo:** sección [Referencia detallada](#referencia-detallada-qué-hace-cada-archivo-de-monitoring) más abajo.

**Artefactos generados** (no los editen a mano salvo que el profesor lo indique):

| Ruta | Quién lo crea |
|------|----------------|
| `artifacts/monitoring/baseline.json` | Al entrenar (`entrenar`) o con `perfil_referencia` |
| `artifacts/monitoring/ultimo_reporte_drift.json` | Al ejecutar `detectar_drift` |
| `data/creditos_recientes.csv` | Al ejecutar `simular_drift` |
| `data/creditos_completo.csv` | Al ejecutar `src.reentrenar` |

---

## Referencia detallada: qué hace cada archivo de `monitoring/`

En el **Paso 0** hay un resumen en una línea. Aquí va el detalle de **cada archivo** de la carpeta (y el relacionado en `src/`).

### `__init__.py`

- Marca `monitoring` como **paquete de Python** para poder hacer `python -m monitoring.detectar_drift`.
- No contiene lógica de negocio; puede ignorarlo al leer código.

### `config.json`

- Archivo de **configuración** (no es código ejecutable).
- Define:
  - `n_bins`: cantidad de bins del histograma (por defecto 10).
  - `psi_estable` / `psi_alerta`: cortes para clasificar PSI.
  - `cambio_media_relativo`: si la media de una variable cambia más de este % respecto al baseline, suma alerta.
- **Quién lo lee:** `metricas.py` → función `cargar_config()`.
- **Cuándo editarlo:** actividad de sensibilidad (¿qué pasa si endurecemos las alertas?).

### `rutas.py`

- Centraliza **rutas de archivos** para no repetir strings en todos los scripts.
- Funciones principales:
  - `raiz_proyecto()`: carpeta raíz del repo (sube dos niveles desde `monitoring/`).
  - `ruta_baseline()`: `artifacts/monitoring/baseline.json`.
  - `ruta_ultimo_reporte()`: `artifacts/monitoring/ultimo_reporte_drift.json`.
  - `ruta_config()`: `monitoring/config.json`.
- **No calcula métricas**; solo responde “¿dónde está cada archivo?”.

### `metricas.py`

- **Librería de métricas** usada por `perfil_referencia.py` y `detectar_drift.py`.
- Funciones importantes:

| Función | Qué hace |
|---------|----------|
| `resumen_columna()` | Media, desviación, min, max, percentiles p05/p50/p95 |
| `histograma()` | Cuenta filas en N bins (para guardar en el baseline) |
| `conteos_en_bordes()` | Aplica los **mismos** bordes del baseline a datos nuevos |
| `calcular_psi()` | Índice PSI entre dos histogramas |
| `clasificar_psi()` | Devuelve `estable`, `vigilancia` o `alerta` |
| `cambio_relativo_media()` | Cambio porcentual entre media actual y de referencia |

- **No se ejecuta solo**; no tiene `python -m monitoring.metricas`.

### `perfil_referencia.py`

- Crea la **foto de referencia** (`baseline.json`).
- **Entrada:** un CSV (por defecto `data/creditos_sinteticos.csv`; tras reentrenar, `creditos_completo.csv`).
- **Proceso:**
  1. Lee el CSV y las columnas de `artifacts/features.json`.
  2. Por cada variable: calcula resumen + histograma.
  3. Carga `modelo_pipeline.joblib` y calcula `predict_proba` en **todas** las filas.
  4. Guarda también histograma y resumen de esas probabilidades (drift de **scores**).
- **Cuándo se ejecuta:**
  - Automáticamente al final de `python -m src.entrenar` o `python -m src.reentrenar`.
  - Manual: `python -m monitoring.perfil_referencia`.
- **Salida:** `artifacts/monitoring/baseline.json`.

### `simular_drift.py`

- **Simula** un batch de “producción” para practicar sin datos reales.
- **Funciones:**
  - `simular_csv_con_drift()`: muestrea del histórico y en parte de filas sube deuda (×1,45) y baja ingreso (×0,82) → guarda `data/creditos_recientes.csv`.
  - `simular_csv_sin_drift()`: solo muestrea, sin deformar (control en clase).
- **Comandos:**
  - `python -m monitoring.simular_drift` → con drift.
  - `python -m monitoring.simular_drift --sin-drift` → sin drift.
- **No entrena** ni detecta; solo **genera datos**.

### `detectar_drift.py`

- **Compara** `creditos_recientes.csv` contra `baseline.json`.
- **Proceso:**
  1. Carga baseline y config.
  2. Lee CSV reciente (mismas columnas de entrada que el modelo).
  3. Por variable: PSI + cambio de media → estado por variable.
  4. Carga el modelo y calcula PSI de la distribución de scores.
  5. Calcula `estado_global` (el peor estado gana).
  6. Escribe `ultimo_reporte_drift.json` e imprime resumen en consola.
- **Comando:** `python -m monitoring.detectar_drift`.
- **También lo usa** la pestaña Streamlit «Monitoreo drift».

### `README.md` (este archivo)

- Guía paso a paso del laboratorio de monitoreo y reentrenamiento.
- Los demás scripts **no** duplican esta documentación; miren aquí primero.

### Relacionado (fuera de `monitoring/`, pero del mismo ciclo)

| Archivo | Rol en el monitoreo |
|---------|---------------------|
| `src/entrenar.py` | Entrena con histórico y llama a `generar_baseline()` |
| `src/reentrenar.py` | Une histórico + recientes → `creditos_completo.csv` → entrena y renueva baseline |
| `src/prediccion.py` | Carga el modelo para scores en baseline y en drift |
| `app/streamlit_app.py` | Botones para simular, detectar y reentrenar |

### Orden en que se usan (flujo típico)

```text
entrenar.py  →  perfil_referencia.py  →  baseline.json
                      ↑
simular_drift.py  →  creditos_recientes.csv
                      ↓
detectar_drift.py  →  ultimo_reporte_drift.json
                      ↓
reentrenar.py  →  perfil_referencia.py  →  baseline.json (actualizado)
                      ↓
detectar_drift.py  →  reporte con PSI más bajo (esperado)
```

---

## Paso 1 — Qué ocurre cuando ejecutan `python -m src.entrenar`

Este comando es el **punto de partida**. No solo entrena: deja listo el paquete para la app y para el monitoreo.

### 1.1 Qué hace el script (resumen)

1. Lee `data/creditos_sinteticos.csv`.
2. Separa variables de entrada (`X`) y etiqueta `incumplimiento` (`y`).
3. Divide datos: 75 % entrenamiento, 25 % prueba (semilla fija 42).
4. Entrena un pipeline: escalado + regresión logística.
5. Imprime AUC y accuracy en consola (solo referencia).
6. Guarda **cuatro cosas** en disco (ver abajo).
7. Al final llama a `generar_baseline()` para el monitoreo.

### 1.2 Los cuatro archivos que quedan listos

#### A) `artifacts/modelo_pipeline.joblib` — el modelo

- **Qué es:** el cerebro entrenado (escalado + clasificador) en un archivo binario.
- **Quién lo usa:** `src/prediccion.py`, la app Streamlit y el monitoreo (para calcular scores).
- **Analogía:** la receta ya cocinada; la app solo sirve el plato.

#### B) `artifacts/features.json` — contrato de columnas

- **Qué es:** lista y **orden** exacto de las columnas que el modelo espera.
- **No lo aprende** el algoritmo: es una convención del proyecto.
- **Para qué sirve:** al predecir, se arma la entrada igual que en entrenamiento; si falta una columna, hay error.

#### C) `artifacts/umbrales_riesgo.json` — reglas de negocio

- **Qué es:** cortes para traducir probabilidad (0–1) a “Riesgo bajo / medio / alto”.
- **Ejemplo en el laboratorio:** bajo &lt; 30 %, medio hasta 60 %, alto desde 60 %.
- **No lo aprende** el ML: lo define el “banco” del ejercicio.
- **Pueden** editarlo y recargar Streamlit **sin** reentrenar (actividad útil).

#### D) `artifacts/monitoring/baseline.json` — foto de referencia para drift

- **Qué es:** estadísticas del CSV de referencia + histogramas + distribución de scores del modelo.
- **Cómo se genera:** después de guardar el `.joblib`, el script lee **todo** el CSV histórico, calcula medias/percentiles/histogramas por variable y las probabilidades del modelo en cada fila.
- **Para qué sirve:** cuando llegue `creditos_recientes.csv`, se compara contra esta foto.
- **Analogía:** una fotografía del tráfico el día que calibraron el sistema; si la semana siguiente el tráfico es muy distinto, algo cambió aunque el radar sea el mismo.

### 1.3 Comando y salida esperada

```bash
python -m src.entrenar
```

Deberían ver líneas similares a:

```text
Métricas en prueba (solo referencia didáctica): AUC=..., accuracy=...
Modelo guardado en: artifacts/modelo_pipeline.joblib
Umbrales y lista de features en: artifacts/
Baseline de monitoreo (drift) guardado en: artifacts/monitoring/baseline.json
```

### 1.4 Qué abrir en el editor (con el profesor)

| Orden | Archivo | Qué observar |
|------:|---------|--------------|
| 1 | `src/entrenar.py` | Final del archivo: llamada a `generar_baseline` |
| 2 | `monitoring/perfil_referencia.py` | Bucle por variables + scores del modelo |
| 3 | `artifacts/monitoring/baseline.json` | Secciones `variables` y `scores` |

---

## Paso 2 — Entender el baseline por dentro

Abra `artifacts/monitoring/baseline.json`. Estructura conceptual:

| Campo | Significado |
|-------|-------------|
| `generado_en` | Fecha/hora UTC de creación |
| `csv_referencia` | Archivo usado (normalmente `data/creditos_sinteticos.csv`) |
| `n_filas` | Cuántas filas se perfilaron |
| `features` | Lista de columnas monitoreadas |
| `variables` → por cada columna | `resumen` (media, std, percentiles…) y `histograma` (bordes + conteos) |
| `scores` | Lo mismo pero para P(incumplimiento) del modelo en todas las filas |

**Importante:** el baseline describe el **mundo de entrenamiento**, no el archivo `creditos_recientes.csv`.

---

## Paso 3 — Simular datos “recientes” (como si fuera producción)

En la vida real llegaría un batch diario o semanal. Aquí lo simulamos.

### 3.1 Con drift artificial (demo principal)

```bash
python -m monitoring.simular_drift
```

**Qué hace el código:**

1. Lee `data/creditos_sinteticos.csv`.
2. Toma una muestra (por defecto 500 filas).
3. En parte de las filas: **sube la deuda** (factor × 1,45) y **baja el ingreso** (factor × 0,82).
4. Guarda el resultado en `data/creditos_recientes.csv`.

**Qué decir en clase:** “El modelo no cambió; cambió la población que le llega.”

### 3.2 Sin drift (control / comparación)

```bash
python -m monitoring.simular_drift --sin-drift
```

Solo muestrea del histórico **sin** deformar distribuciones. Al detectar drift, el estado debería ser **estable** o vigilancia leve.

### 3.3 Qué abrir

| Archivo | Qué ver |
|---------|---------|
| `monitoring/simular_drift.py` | Factores `factor_deuda`, `factor_ingreso`, `fraccion_afectada` |
| `data/creditos_recientes.csv` | Comparar medias de deuda/ingreso con el histórico |

---

## Paso 4 — Detectar drift

```bash
python -m monitoring.detectar_drift
```

### 4.1 Qué hace por dentro

1. Carga `artifacts/monitoring/baseline.json`.
2. Carga `data/creditos_recientes.csv` (debe existir; si no, ejecuten el Paso 3).
3. Por cada variable: calcula PSI usando **los mismos bins** del baseline.
4. Compara también el cambio relativo de la **media**.
5. Carga el modelo y calcula PSI sobre la distribución de **scores**.
6. Define un **estado por variable** y un **estado global** (el peor caso gana).
7. Guarda `artifacts/monitoring/ultimo_reporte_drift.json`.

### 4.2 Salida en consola

Verán el estado global (`estable`, `vigilancia` o `alerta`), un resumen por variable y la ruta del reporte JSON.

### 4.3 Cómo leer `ultimo_reporte_drift.json`

Ejemplo de interpretación (valores pueden variar):

| Campo en el reporte | Cómo leerlo |
|---------------------|-------------|
| `estado_global` | Semáforo general del batch |
| `variables` → `deuda_total` → `psi` | Si es alto, la deuda del batch no se parece a la del entrenamiento |
| `variables` → `ingreso_mensual` | Igual con ingresos |
| `variables` → `*_` → `estado` | `estable` / `vigilancia` / `alerta` por variable |
| `scores_modelo` → `psi` | Drift en las **predicciones** del modelo |
| `scores_modelo` → `media_actual` vs `media_referencia` | Ej.: si la probabilidad media sube mucho, hay más “riesgo” en el batch |
| `mensaje` | Recomendación didáctica en texto |

**En la demo con drift simulado** suele alertar:

- `deuda_total` (deuda más alta),
- a veces `ingreso_mensual` (vigilancia),
- `scores_modelo` (probabilidades más altas en promedio).

Variables como `antiguedad_laboral_meses` o `moras_ult_12m` suelen quedar **estables** porque el simulador no las tocó.

### 4.4 Qué abrir

| Archivo | Qué ver |
|---------|---------|
| `monitoring/detectar_drift.py` | Flujo de comparación |
| `monitoring/metricas.py` | Función `calcular_psi` |
| `artifacts/monitoring/ultimo_reporte_drift.json` | Resultado completo |

---

## Paso 5 — Ver todo en Streamlit (despliegue + monitoreo)

### 5.1 Levantar la app

Desde la raíz del proyecto:

```bash
streamlit run app/streamlit_app.py
```

Abra el navegador en la URL que indique (por defecto `http://localhost:8501`).

### 5.2 Pestaña «Score individual»

- Ingresan valores del formulario y pulsan **Calcular score**.
- La app usa `modelo_pipeline.joblib` + `umbrales_riesgo.json`.
- **No entrena** nada en esta pestaña.

### 5.3 Pestaña «Monitoreo drift» (demo en vivo)

Orden sugerido en clase:

1. Pulse **«1. Simular datos con drift»**  
   → crea `creditos_recientes.csv` con deuda/ingreso alterados.

2. Pulse **«2. Ejecutar detección de drift»**  
   → muestra tabla con PSI por variable y estado global en color.

3. Pulse **«3. Reentrenar con dataset completo»** y luego **2** otra vez.

4. Opcional: expanda **«Reporte JSON completo»** para ver el mismo contenido que el archivo en disco.

**Control sin drift desde la UI:**

- Use el botón **«1b. Simular datos SIN drift (control)»** y luego el paso 2.

### 5.4 Contraste didáctico entre pestañas

| Pestaña | Pregunta que responde |
|---------|------------------------|
| Score individual | “¿Qué riesgo tiene **este** cliente?” |
| Monitoreo drift | “¿Sigue siendo válido el modelo para **esta población** de clientes?” |

Pueden obtener un score alto en un cliente y, a la vez, tener **alerta** en el batch reciente: no es contradictorio.

---

## Paso 6 — ¿Reentrenar o no? (después de una alerta)

### 6.1 Regla de oro

**La alerta no ordena reentrenar automáticamente.** Ordena **investigar**.

Si confirman que el cambio es **real** y **persistente**, y tienen datos con etiqueta (`incumplimiento`), el siguiente paso en este laboratorio es el **Paso 7** (reentrenar con dataset completo).

### 6.2 Qué NO sirve en este ejercicio

| Acción | Por qué no cierra el ciclo |
|--------|----------------------------|
| Solo ignorar la alerta | El modelo queda desalineado con la población nueva. |
| `python -m src.entrenar` otra vez | Vuelve a entrenar **solo** con `creditos_sinteticos.csv`; el batch reciente **no entra**. |

Para incorporar los datos nuevos usen **`python -m src.reentrenar`** (Paso 7).

---

## Paso 7 — Reentrenar con el dataset completo (cierre del ejercicio)

Este paso completa el ciclo MLOps: **detectamos drift → decidimos adaptar el modelo → volvemos a monitorear**.

### 7.1 Qué hace `src/reentrenar.py`

1. Lee `data/creditos_sinteticos.csv` (histórico, unas 2500 filas).
2. Lee `data/creditos_recientes.csv` (batch simulado, unas 500 filas; debe existir desde el Paso 3).
3. Los **une** en `data/creditos_completo.csv` (histórico + recientes).
4. Entrena de nuevo el pipeline con **todo** ese CSV.
5. Guarda de nuevo: `modelo_pipeline.joblib`, `features.json`, `umbrales_riesgo.json`.
6. Regenera `baseline.json` usando **el CSV completo** (la nueva foto de referencia incluye el mundo reciente).

### 7.2 Comando

```bash
python -m src.reentrenar
```

Salida esperada (aproximada):

```text
--- Reentrenamiento con dataset completo ---
  Histórico:  2500 filas
  Recientes:  500 filas
  Completo:   3000 filas → data/creditos_completo.csv

[completo] Métricas en prueba: AUC=..., accuracy=...
Modelo guardado en: artifacts/modelo_pipeline.joblib
Baseline de monitoreo guardado en: artifacts/monitoring/baseline.json

Siguiente paso sugerido: python -m monitoring.detectar_drift
```

### 7.3 Volver a evaluar drift (momento “¡aha!” en clase)

**Sin cerrar Streamlit**, recarguen el modelo (o reinicien la app) y ejecuten:

```bash
python -m monitoring.detectar_drift
```

O en la pestaña **Monitoreo drift**: botón **«2. Ejecutar detección de drift»** otra vez.

**Qué deberían ver:** el `estado_global` suele pasar de **alerta** a **estable** o **vigilancia leve**, porque:

- El **baseline** ahora incluye filas parecidas a `creditos_recientes.csv`.
- El **modelo** se reajustó con esas filas (tienen etiqueta `incumplimiento`).

Comparen `ultimo_reporte_drift.json` **antes** y **después** del reentrenamiento (PSI de `deuda_total` y de `scores_modelo`).

### 7.4 Desde Streamlit (misma secuencia)

1. Botón **«1. Simular datos con drift»**
2. Botón **«2. Ejecutar detección de drift»** → anoten el estado (alerta).
3. Botón **«3. Reentrenar con dataset completo»**
4. Botón **«2. Ejecutar detección de drift»** otra vez → comparen el estado.

Tras el paso 3, la app recarga el modelo en memoria (`st.cache_resource.clear()`).

### 7.5 Qué abrir en el editor

| Archivo | Qué observar |
|---------|--------------|
| `src/reentrenar.py` | Función `construir_csv_completo` y llamada a `entrenar_desde_csv` |
| `data/creditos_completo.csv` | Unión visible de ambos mundos |
| `artifacts/monitoring/baseline.json` | Campo `csv_referencia` ahora apunta a `creditos_completo.csv` |
| `artifacts/monitoring/ultimo_reporte_drift.json` | PSI después del reentreno |

### 7.6 Frase para cerrar la clase

> “Primero monitoreamos sin tocar el modelo. Cuando el cambio es real, **incorporamos datos nuevos al entrenamiento**, publicamos un modelo nuevo y **actualizamos el baseline**. Volver a medir PSI es la validación de que el ciclo cerró.”

---

## Paso 8 — Ciclo completo en un vistazo

```text
python -m src.entrenar              → modelo + baseline (solo histórico)
python -m monitoring.simular_drift  → creditos_recientes.csv
python -m monitoring.detectar_drift → ALERTA (esperada)
python -m src.reentrenar            → modelo + baseline (histórico + recientes)
python -m monitoring.detectar_drift → estable / vigilancia (esperada)
streamlit run app/streamlit_app.py  → demo visual
```

---

## Paso 9 — Actividades propuestas (para entregar o practicar)

### Actividad 1 — Línea base estable

```bash
python -m monitoring.simular_drift --sin-drift
python -m monitoring.detectar_drift
```

**Entregable:** captura o copia de `estado_global` y PSI de `deuda_total`.

### Actividad 2 — Drift fuerte

```bash
python -m monitoring.simular_drift
python -m monitoring.detectar_drift
```

**Preguntas:**

1. ¿Qué variables dispararon alerta?
2. ¿Subió la media de `scores_modelo`? ¿Por qué tiene sentido?
3. ¿Reentrenarían ya? Justifiquen con el Paso 6.

### Actividad 3 — Cerrar el ciclo (reentrenar)

Después de la Actividad 2:

```bash
python -m src.reentrenar
python -m monitoring.detectar_drift
```

**Entregable:** tabla con `estado_global` y PSI de `deuda_total` **antes** y **después** del reentreno.

### Actividad 4 — Sensibilidad

Editen `monitoring/config.json` (por ejemplo `psi_alerta` de 0,25 a 0,15), vuelvan a ejecutar `detectar_drift` sin regenerar el CSV.

**Pregunta:** ¿Cambió el estado global? ¿Qué implica para un banco real?

### Actividad 5 — Streamlit (ciclo completo)

Botones 1 → 2 → 3 → 2 en la pestaña **Monitoreo drift**. Captura del estado antes y después.

### Actividad 6 — Negocio vs modelo

Editen `artifacts/umbrales_riesgo.json` (por ejemplo bajo hasta 0,20), recarguen Streamlit **sin** reentrenar.

**Pregunta:** ¿Cambió la banda con la misma probabilidad? ¿Es lo mismo que el drift?

---

## Paso 10 — Orden completo de la sesión (checklist del profesor)

| # | Acción | Archivo / comando |
|---|--------|-------------------|
| 1 | Conceptos | Este README (inicio) |
| 2 | Entrenar inicial | `python -m src.entrenar` |
| 3 | Ver artefactos | `artifacts/`, `baseline.json` |
| 4 | Simular drift | `python -m monitoring.simular_drift` |
| 5 | Detectar (alerta) | `python -m monitoring.detectar_drift` |
| 6 | Reentrenar completo | `python -m src.reentrenar` |
| 7 | Detectar otra vez | `python -m monitoring.detectar_drift` |
| 8 | Streamlit | `streamlit run app/streamlit_app.py` → botones 1, 2, 3, 2 |
| 9 | Abrir `src/reentrenar.py` | Explicar unión de CSV |
| 10 | Cierre | Paso 7.6 de esta guía |

---

## Solución de problemas

| Problema | Solución |
|----------|----------|
| `No se encontró el modelo` | `python -m src.entrenar` |
| `No existe baseline.json` | `python -m src.entrenar` o `python -m monitoring.perfil_referencia` |
| `No existe creditos_recientes.csv` | `python -m monitoring.simular_drift` |
| Reentrenar falla por CSV reciente | Ejecutar primero `simular_drift` |
| Streamlit sigue con modelo viejo tras paso 3 | Botón 3 ya limpia caché; si no, F5 o reiniciar Streamlit |
| Error de NumPy al importar pandas | En el venv: `pip install "numpy<2"` y reinstalar requirements |
| Streamlit no actualiza el reporte | Pulse de nuevo «Ejecutar detección» o recargue la página (F5) |

---

## Comandos de referencia rápida

```bash
# Preparación (una vez por sesión o si cambian datos/código)
python -m src.entrenar

# Ciclo drift + reentreno
python -m monitoring.simular_drift
python -m monitoring.detectar_drift
python -m src.reentrenar
python -m monitoring.detectar_drift

# Control sin drift
python -m monitoring.simular_drift --sin-drift
python -m monitoring.detectar_drift

# Solo regenerar baseline (si ya hay modelo)
python -m monitoring.perfil_referencia

# App
streamlit run app/streamlit_app.py
```

---

## Enlace con el README principal

El flujo completo del curso (datos → notebook → entrenar → app) está en el `README.md` de la raíz del proyecto. Este documento profundiza **solo** en la carpeta `monitoring/`.

---

## Preguntas frecuentes (estudiantes)

**¿El notebook genera el baseline?**  
No. El baseline lo genera `entrenar` (o `perfil_referencia`). El notebook es para experimentar.

**¿Puedo cambiar `config.json` sin reentrenar?**  
Sí. Solo afecta cómo se clasifica el PSI en `detectar_drift`.

**¿Drift en scores significa que el modelo está mal?**  
Significa que las **salidas** del modelo en el batch nuevo se distribuyen distinto. Puede ser porque las **entradas** cambiaron, aunque el `.joblib` sea el mismo.

**¿La app entrena en segundo plano?**  
No. Ni la pestaña de score ni la de monitoreo entrenan; solo cargan artefactos y ejecutan comparaciones.

---

*Laboratorio académico BancoDeTodos — uso didáctico.*
