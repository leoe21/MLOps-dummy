# Laboratorio MLOps — BancoDeTodos (local + Docker)

Proyecto **didáctico** para una especialización en analítica: recorre un flujo **miniatura** de MLOps, desde datos sintéticos y notebook hasta una **aplicación Streamlit** que expone un **score de riesgo** (probabilidad de incumplimiento + bandas).

En la rama **`docker-streamlit`** se añade **Docker** para empaquetar y ejecutar la misma app en un contenedor (vea la sección [Empaquetado y ejecución con Docker](#empaquetado-y-ejecución-con-docker)). En la rama **`main`** puede trabajar solo con Python y `venv`, sin contenedores.

> **Aviso:** los datos son **100 % sintéticos**. No es un producto financiero ni constituye asesoría. El nombre **BancoDeTodos** es ficticio.

## Qué aprenderá el estudiante

1. **Generar datos** reproducibles y documentarlos.
2. **Explorar y comparar modelos** en Jupyter.
3. **Entrenar de forma reproducible** con un script (`src/entrenar.py`) que guarda **artefactos**.
4. **Separar entrenamiento de inferencia**: la app solo **carga** el modelo guardado (como en un entorno de producción simplificado).
5. **Definir reglas de negocio** (bandas de riesgo) aparte del algoritmo (`artifacts/umbrales_riesgo.json`).
6. **(Rama docker-streamlit)** Empaquetar la app con **Docker** y entender imagen vs contenedor vs `Dockerfile`.

## Estructura del repositorio

| Ruta | Rol |
|------|-----|
| `data/creditos_sinteticos.csv` | Dataset sintético listo para entrenar. |
| `data/diccionario_datos.json` | Descripción de columnas (metadatos). |
| `notebooks/01_exploracion_y_modelo.ipynb` | Exploración y comparación de modelos en clase. |
| `src/generar_datos.py` | Vuelve a crear el CSV si quiere regenerar datos. |
| `src/entrenar.py` | Entrena y escribe artefactos en `artifacts/`. |
| `src/prediccion.py` | Funciones para cargar el modelo y predecir. |
| `app/streamlit_app.py` | Interfaz web **BancoDeTodos**. |
| `artifacts/` | Modelo entrenado (`modelo_pipeline.joblib`), umbrales y lista de variables. |
| `Dockerfile` | Receta para construir la **imagen** con la app y dependencias (rama `docker-streamlit`). |
| `docker-compose.yml` | Atajo para `build` + `run` con un solo comando. |
| `requirements-docker.txt` | Dependencias mínimas para la imagen (sin Jupyter). |
| `.dockerignore` | Archivos que **no** se envían al contexto de construcción (más rápido y limpio). |

Los artefactos **vienen incluidos** para que pueda ejecutar la app sin entrenar primero. Si cambia datos o código de entrenamiento, debe **volver a entrenar** para actualizarlos.

## Requisitos

- **Python 3.10 o superior** (recomendado 3.11).
- **pip** (gestor de paquetes).
- Navegador web (Chrome, Edge, Firefox, etc.).
- **(Opcional, rama docker-streamlit)** [Docker Desktop](https://www.docker.com/products/docker-desktop/) o motor Docker compatible, y conocimiento básico de terminal.

Si no usa Docker, puede seguir todo el laboratorio con solo Python y `venv` (rama `main` o ignorando los archivos `Docker*`).

## Instalación paso a paso (Windows / macOS / Linux)

Abra una terminal en la **carpeta raíz** del proyecto (donde está este `README.md`).

### 1. Crear un entorno virtual (recomendado)

Un entorno virtual evita mezclar librerías con otros proyectos.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 3. (Opcional) Regenerar datos sintéticos

Solo si desea un nuevo CSV con la misma lógica y semilla fija en el código:

```bash
python -m src.generar_datos
```

### 4. (Opcional) Volver a entrenar el modelo

Después de cambiar el CSV o el código en `src/entrenar.py`:

```bash
python -m src.entrenar
```

Verá en consola métricas básicas (AUC y accuracy) **solo con fines ilustrativos**.

### 5. Ejecutar la aplicación Streamlit

```bash
streamlit run app/streamlit_app.py
```

El navegador abrirá una URL local (por defecto `http://localhost:8501`). Allí puede ingresar valores y ver **probabilidad de incumplimiento** y **banda de riesgo**.

Para detener el servidor, use `Ctrl+C` en la terminal.

---

## Tutorial: recorra el laboratorio en orden (guía del profesor para usted)

Bienvenido. En esta sección **no** solo listamos archivos: vamos a **recorrer el flujo** como lo haríamos en clase, del concepto a la “producción” de juguete. Le recomiendo abrir cada archivo en el editor mientras lee el paso correspondiente.

### La idea que debe quedar clara

> **El notebook sirve para experimentar.** Los **scripts** y la carpeta **`artifacts/`** sirven para **reproducir** lo que decidimos. **Streamlit** no entrena: **solo consume** el modelo ya guardado, como suele ocurrir en un despliegue real (la app y el entrenamiento viven en procesos distintos).

Si puede repetir esa frase con sus propias palabras, ya entendió el corazón del laboratorio.

### Paso 0 — Orientación

**Archivo:** este `README.md`.

**Qué hace:** le da el mapa del repositorio, los comandos y el aviso legal/didáctico. Vuelva aquí cuando se pierda.

### Paso 1 — El problema y los datos (aún sin modelos)

**Archivos (ábralos en este orden):**

1. `data/diccionario_datos.json` — lea qué significa cada columna. Es el **diccionario de datos** del ejercicio.
2. `data/creditos_sinteticos.csv` — observe las primeras filas (desde el editor o Excel). La columna **`incumplimiento`** es lo que el modelo intentará predecir.

**Qué debe entender:** aquí definimos el **contrato de datos**. Si mañana cambian los nombres o el significado de las columnas, el entrenamiento y la app deben actualizarse de forma coherente.

### Paso 2 — Exploración y comparación de modelos

**Archivo:** `notebooks/01_exploracion_y_modelo.ipynb`.

**Qué hace:** carga el CSV, muestra estadísticas, divide entrenamiento/prueba y compara al menos dos enfoques (por ejemplo, regresión logística y un bosque aleatorio).

**Qué debe entender:** el cuaderno es el lugar de **preguntas abiertas** y pruebas rápidas. En la industria también se usa Jupyter, pero **no** se “sube el notebook” tal cual como sistema productivo: se traduce lo aprendido a **scripts** y **versiones** de artefactos.

**Cómo ejecutarlo:** instale dependencias, luego `jupyter notebook` desde la raíz del proyecto y abra el cuaderno. Si tiene dudas con el kernel, vea la sección **Uso del notebook** más abajo en este mismo documento.

### Paso 3 — ¿De dónde salen los datos sintéticos? (opcional pero muy formativo)

**Archivo:** `src/generar_datos.py`.

**Qué hace:** genera de nuevo `data/creditos_sinteticos.csv` con una **semilla fija** (reproducibilidad) y reglas documentadas en comentarios.

**Comando (si lo prueba):**

```bash
python -m src.generar_datos
```

**Qué debe entender:** en un caso real los datos vendrían de otro lado; aquí **simulamos** el mundo para que usted practique el flujo sin datos personales. Si regenera el CSV, recuerde **volver a entrenar** (`python -m src.entrenar`) antes de confiar en las predicciones de la app.

### Paso 4 — Entrenamiento reproducible y artefactos

**Archivo:** `src/entrenar.py`.

**Qué hace:** lee el CSV, entrena un **pipeline** de scikit-learn (escalado + modelo), imprime métricas sencillas y **escribe** los archivos en `artifacts/`.

**Comando:**

```bash
python -m src.entrenar
```

**Archivos que debe reconocer en `artifacts/` después de entrenar:**

| Archivo | Para qué sirve |
|---------|----------------|
| `modelo_pipeline.joblib` | El modelo ya entrenado listo para cargar (no es texto legible: es binario). |
| `features.json` | Lista y **orden** de las variables que el modelo exige al predecir. |
| `umbrales_riesgo.json` | Cortes para pasar de probabilidad a **bajo / medio / alto** (decisión de negocio). |

**Qué debe entender:** este script es el análogo de “**entrenamiento en pipeline**”: mismo código, mismos datos (versionados), mismos artefactos. Eso es lo que luego se automatiza con CI/CD en empresas.

### Paso 5 — Inferencia: separar “entrenar” de “predecir”

**Archivo:** `src/prediccion.py`.

**Qué hace:** carga el `.joblib` y los JSON, arma la entrada como el modelo la espera y devuelve probabilidad + banda.

**Qué debe entender:** la **inferencia** es un contrato: entradas válidas → salida. La aplicación web **no** debe duplicar esta lógica a mano; debe **importarla** o llamar a un servicio que la encapsule. Aquí lo hacemos con importaciones de Python para mantener el ejemplo corto.

### Paso 6 — La cara al usuario: Streamlit como “despliegue” de demostración

**Archivo:** `app/streamlit_app.py`.

**Qué hace:** muestra el formulario **BancoDeTodos**, llama a las funciones de `prediccion.py` y enseña la probabilidad y el color de la banda. Usa caché para no recargar el modelo en cada clic.

**Comando:**

```bash
streamlit run app/streamlit_app.py
```

**Qué debe entender:** en producción real habría autenticación, monitoreo, escalado, etc. Aquí solo ilustramos el **último eslabón**: servir predicciones a partir de artefactos versionados.

**Extensión (rama `docker-streamlit`):** la misma interfaz puede ejecutarse **dentro de un contenedor** para practicar empaquetado. Siga la sección **Empaquetado y ejecución con Docker** al final de este documento.

### Paso 7 — Tabla resumen (léala antes del examen o la defensa)

| Orden | Archivo o carpeta | Etapa MLOps |
|------:|-------------------|-------------|
| 0 | `README.md` | Orientación |
| 1 | `data/` + `diccionario_datos.json` | Datos y significado |
| 2 | `notebooks/01_exploracion_y_modelo.ipynb` | Experimentación |
| 3 | `src/generar_datos.py` | Origen sintético (opcional) |
| 4 | `src/entrenar.py` → `artifacts/` | Entrenamiento reproducible |
| 5 | `src/prediccion.py` | Lógica de inferencia |
| 6 | `app/streamlit_app.py` | Interfaz / despliegue local |
| 7 | `Dockerfile` + `docker-compose.yml` | Empaquetado y despliegue en contenedor (opcional) |

### Actividades que le sugiero probar

1. **Cambiar negocio sin reentrenar:** edite `artifacts/umbrales_riesgo.json`, guarde, recargue la app en el navegador y observe cómo cambia la **banda** con la misma probabilidad del modelo.
2. **Coherencia notebook → script:** si en el cuaderno el bosque aleatorio le gusta más, intente (como debería) modificar `src/entrenar.py` para guardar ese modelo, vuelva a entrenar y compare en Streamlit.
3. **Misma app, otro envoltorio:** si está en la rama `docker-streamlit`, construya la imagen y ejecute el contenedor (sección [Empaquetado y ejecución con Docker](#empaquetado-y-ejecución-con-docker)). Compare con `streamlit run`: la lógica de negocio es la misma; cambia **cómo** se empaqueta el proceso.

---

## Uso del notebook

1. Instale dependencias (incluye Jupyter).
2. Desde la raíz del proyecto:

   ```bash
   jupyter notebook
   ```

3. Abra `notebooks/01_exploracion_y_modelo.ipynb`.

Si Jupyter no encuentra el kernel del entorno virtual, seleccione el kernel asociado a `.venv` o ejecute:

```bash
python -m ipykernel install --user --name=bancodetodos --display-name "Python (BancoDeTodos)"
```

## Bandas de riesgo (decisión de negocio)

El modelo entrega una **probabilidad** entre 0 y 1. Las **bandas** se definen en `artifacts/umbrales_riesgo.json`:

- **Riesgo bajo:** probabilidad menor que 30 %.
- **Riesgo medio:** entre 30 % y 60 % (sin incluir 60 % en “bajo”).
- **Riesgo alto:** 60 % o más.

Puede editar ese archivo para enseñar que **negocio** y **modelo** son decisiones distintas (siempre coordinando con buenas prácticas de riesgo en la vida real).

## Empaquetado y ejecución con Docker

Esta sección corresponde a la rama **`docker-streamlit`**. Si usted clonó el repositorio y está en otra rama, ejecute:

```bash
git checkout docker-streamlit
```

### Qué es Docker (intuición para el curso)

**Docker** permite empaquetar una aplicación con **todo lo que necesita para ejecutarse** (en nuestro caso: un intérprete Python, librerías y archivos del proyecto) en una unidad llamada **imagen**. Cuando usted **corre** esa imagen, obtiene un **contenedor**: un proceso aislado que comparte el kernel del sistema operativo host pero tiene su propio sistema de archivos y red **acotados**.

En MLOps, los contenedores ayudan a que **en su laptop y en el servidor** corra “lo mismo”: mismas versiones, mismos archivos, menos sorpresas del tipo “en mi máquina sí funcionaba”.

### Tres palabras que no debe confundir

| Término | Qué es en este laboratorio |
|---------|----------------------------|
| **Dockerfile** | Archivo de texto con instrucciones para **construir** la imagen (pasos tipo “instala Python, copia código, define comando de arranque”). |
| **Imagen** | Resultado de `docker build`: una “foto” instalable de la app y dependencias. |
| **Contenedor** | Una **instancia en ejecución** de una imagen: vive mientras el proceso principal (aquí, Streamlit) siga arriba. |

### Qué hace **nuestro** `Dockerfile` (resumen)

1. Parte de `python:3.11-slim` (imagen base oficial, liviana).
2. Instala dependencias desde `requirements-docker.txt` (sin Jupyter: la imagen solo **sirve** la app).
3. Copia `app/`, `src/` y `artifacts/` al interior del contenedor.  
   **Importante:** el modelo que ve la app es el que estaba en `artifacts/` **en el momento del build**. Si entrena de nuevo en su PC, debe **reconstruir** la imagen para que el contenedor lleve el modelo nuevo.
4. Arranca Streamlit escuchando en `0.0.0.0:8501`, necesario para que el puerto sea accesible desde fuera del contenedor (su navegador en `localhost`).

Abra el `Dockerfile` en el editor: los comentarios línea por línea repiten esta idea con más detalle.

### Requisitos

- Docker Desktop (Windows/macOS) o motor Docker en Linux, en funcionamiento.
- Estar en la carpeta raíz del proyecto (donde está el `Dockerfile`).

### Opción A — Comandos `docker` directos

**1. Construir la imagen** (el punto final `.` significa “contexto = carpeta actual”):

```bash
docker build -t bancodetodos-streamlit:lab .
```

- `-t bancodetodos-streamlit:lab` asigna **nombre:etiqueta** a la imagen (puede cambiarlos; es solo un alias humano).

**2. Ejecutar un contenedor** a partir de esa imagen:

```bash
docker run --rm -p 8501:8501 bancodetodos-streamlit:lab
```

- `-p 8501:8501` **mapea** el puerto 8501 del contenedor al 8501 de su máquina: por eso el navegador abre `http://localhost:8501`.
- `--rm` borra el contenedor al detenerlo (práctico en laboratorio).

Para detener: `Ctrl+C` en la terminal.

### Opción B — Docker Compose (un atajo)

El archivo `docker-compose.yml` describe el mismo servicio en formato declarativo.

Desde la raíz del proyecto:

```bash
docker compose up --build
```

- `up` levanta el servicio; `--build` reconstruye la imagen si hubo cambios.
- La app quedará en `http://localhost:8501`.

Para bajar el servicio: `Ctrl+C` o, en otra terminal, `docker compose down`.

### Rol de `.dockerignore`

Al hacer `docker build`, Docker envía un **contexto** (archivos de la carpeta) al demonio. `.dockerignore` evita incluir `.venv`, `notebooks/`, `data/`, etc. Eso **acelera** el build y **reduce** el riesgo de copiar basura. No afecta su proyecto en el disco: solo el empaquetado.

### Si cambia el modelo o el código

1. Edite y entrene de nuevo en su máquina: `python -m src.entrenar` (y, si aplica, regenere datos).
2. Vuelva a ejecutar **`docker build`** o **`docker compose up --build`** para que la imagen incorpore los archivos nuevos.

### Preguntas frecuentes (Docker)

**¿El contenedor entrena el modelo?**  
No en este diseño didáctico. El contenedor **sirve** inferencia con lo que ya está en `artifacts/`. El entrenamiento lo hace en el host (o en otro job de CI/CD en la vida real).

**¿Por qué `requirements-docker.txt` y no `requirements.txt`?**  
La app en producción no necesita Jupyter. Menos paquetes → build más rápido e imagen más pequeña.

**En Windows me falla el puerto 8501**  
Cierre otras apps que usen ese puerto o cambie el mapeo, por ejemplo `-p 8502:8501` y abra `http://localhost:8502`.

---

## Preguntas frecuentes

**¿Por qué hay un script si ya tengo el notebook?**  
El notebook sirve para explorar; el script garantiza **reproducibilidad** y es lo que se automatizaría en pipelines (CI/CD) en empresas.

**¿Puedo subir mi propio CSV?**  
Sí, si mantiene **exactamente** las columnas esperadas (`features.json`). De lo contrario, debe adaptar `src/entrenar.py` y la app.

**¿Puedo usar Docker con Streamlit?**  
Sí. Este repositorio (rama `docker-streamlit`) incluye `Dockerfile` y `docker-compose.yml`; la sección [Empaquetado y ejecución con Docker](#empaquetado-y-ejecución-con-docker) explica el flujo.

**¿Los resultados son financieramente válidos?**  
No. Es un **dummy** para enseñar flujo técnico y conceptos de despliegue.

## Licencia educativa

Uso libre en contexto académico. Cite el repositorio si lo reutiliza en otro curso.
