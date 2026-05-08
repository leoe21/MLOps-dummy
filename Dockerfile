# =============================================================================
# Dockerfile — BancoDeTodos (laboratorio MLOps)
# =============================================================================
# Un Dockerfile es una "receta" que Docker lee para construir una IMAGEN.
# Esa imagen es como una plantilla congelada: Python + librerías + su código.
# Cuando usted ejecuta un CONTENEDOR, arranca un proceso aislado a partir de esa imagen.
#
# En este ejemplo solo empaquetamos la CAPA DE SERVICIO (Streamlit + inferencia).
# El entrenamiento sigue haciéndose en su máquina con: python -m src.entrenar
# Luego copia los artefactos actualizados o reconstruye la imagen.
# =============================================================================

# Imagen base oficial, variante "slim" (más liviana que la imagen completa).
FROM python:3.11-slim

# Evita que Python genere archivos .pyc y fuerza salida sin buffer (logs más claros en consola).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Directorio de trabajo dentro del contenedor: todo lo que copiamos quedará bajo /app.
WORKDIR /app

# Paso 1: copiamos solo el archivo de dependencias y las instalamos primero.
# Así Docker puede CACHEAR esta capa: si no cambia requirements-docker.txt, no reinstala pip en cada build.
COPY requirements-docker.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-docker.txt

# Paso 2: copiamos lo necesario para SERVIR predicciones (misma estructura que en el repo).
COPY app ./app
COPY src ./src
COPY artifacts ./artifacts

# Streamlit usa el puerto 8501 por defecto; lo documentamos para quien mapee puertos con -p.
EXPOSE 8501

# Comando que se ejecuta al arrancar el contenedor:
# - server.address=0.0.0.0  → escucha en todas las interfaces de red del contenedor (necesario para que
#   desde su navegador en Windows/Mac pueda entrar vía localhost:8501).
# - server.headless=true    → no intenta abrir un navegador dentro del contenedor (no existe interfaz gráfica).
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
