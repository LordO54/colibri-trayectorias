# Imagen de contenedor del Sistema de trayectorias: la segunda forma de uso del analista (SR-C-10) y el entorno de
# pruebas de la CI (CI-F-12). Lleva el detector vigente y su procedencia (RD-10). Diseño aprobado en S19 (S19-02), y
# reordenado en S21 (S21-06, H3 de S21) para que el entorno, que pesa 6,6 GB, esté una sola vez y no se copie.
#
# Se construye con imagen/construir.py, que le pasa el commit, los cambios sin commit y la huella del detector, y
# después hace la prueba de humo. Se usa montando una carpeta del equipo en /datos, y con la zona horaria del equipo en
# TZ, para que las ejecuciones se nombren con su hora (sin TZ, en UTC; S19-10). Los datos de zonas (tzdata) vienen en la
# base:
#
#   docker run --rm --gpus all -e TZ=America/Bogota -v "C:\mis_colibries:/datos" colibri:dev procesar videos --regiones regiones.yaml
#
# La base es la decisión A-14 (estudio de S19): la imagen oficial de Python 3.14.10, la versión del lock y del clon
# (SR-C-06), fijada por su digest. PyTorch trae sus bibliotecas de CUDA en las ruedas del lock, y el controlador de la
# GPU lo pone el equipo al arrancar el contenedor: la base no necesita CUDA.
#
# El orden de las capas sigue la regla de la caché de Docker: «los pasos caros, cerca del principio; los que cambian a
# menudo, al final». El entorno (el 80 % es PyTorch con CUDA) va primero y solo cambia con el lock; el código, al final.
# La imagen que se entrega hereda la capa del entorno, en lugar de copiarla de otra etapa: así está una sola vez en el
# disco y en la caché. uv no queda en ninguna capa: se monta solo mientras instala (guía de uv, «Using uv temporarily»).
#
# Las etapas:  uv · base · entorno → construccion (VDA; no se entrega)
#                              entorno → imagen (la que se entrega; --target imagen) → pruebas (solo para la CI)

ARG BASE=python:3.14.10-slim-trixie@sha256:9aaa474097d094040649f2162a627c0049b408f52138d980916788d80f04802f

# --- uv, fijado por su digest: se monta en cada RUN que lo usa, y no se copia -----------------------------------------
FROM ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d AS uv

# --- Etapa «base»: la de todas ---------------------------------------------------------------------------------------
FROM ${BASE} AS base
# opencv-python necesita en Linux libGL y GLib, de Debian (componente main)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 \
 && rm -rf /var/lib/apt/lists/*

# --- Etapa «entorno»: las dependencias del lock, sin el código. La capa grande, que cambia poco ----------------------
FROM base AS entorno
WORKDIR /app
# El lock sin comprobar, porque faltan los pyproject.toml de los miembros del workspace (guía de uv para Docker,
# «Intermediate layers in workspaces»). UV_LINK_MODE=copy: la caché montada es otro sistema de archivos
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=entrenamiento/pyproject.toml,target=entrenamiento/pyproject.toml     --mount=type=bind,source=evaluador/pyproject.toml,target=evaluador/pyproject.toml \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0 UV_NO_DEV=1 \
    uv sync --frozen --no-install-workspace

# --- Etapa «construccion»: prepara Video Depth Anything; no se entrega -----------------------------------------------
# Con la misma función que usa el clon: el código en su commit y el checkpoint con su huella (SR-I-09), con sus
# reintentos si falla la red (RD-15). Sin sus videos de ejemplo, que son de terceros (SR-C-05). Necesita git y el
# código de la herramienta, que se importa desde /app sin instalarla
FROM entorno AS construccion
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY . /app
RUN /app/.venv/bin/python -c "from colibri.flujo import preparar_modelo_profundidad; preparar_modelo_profundidad()" \
 && rm -rf /app/modelos/Video-Depth-Anything/assets

# --- Etapa «imagen»: la que se entrega. Hereda el entorno; encima, lo que cambia ------------------------------------
FROM entorno AS imagen
# El usuario y las carpetas no dependen del código: van antes, y quedan en la caché. /app/videos y /app/salidas, las
# carpetas de config.yaml, apuntan a la carpeta montada: la configuración es la del repositorio, y las ejecuciones y la
# caché quedan en el equipo del analista
RUN useradd --uid 1000 --create-home colibri \
 && mkdir /datos \
 && ln -s /datos/videos /app/videos \
 && ln -s /datos/salidas /app/salidas
# El código, y la herramienta instalada como en el clon: editable, porque colibri/config.py busca config.yaml y
# modelos/ junto al código. --locked comprueba que el lock está al día con pyproject.toml. Es una capa pequeña: las
# dependencias ya están en la capa del entorno
COPY . /app
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0 UV_NO_DEV=1 \
    uv sync --locked
COPY --from=construccion /app/modelos/Video-Depth-Anything /app/modelos/Video-Depth-Anything
# La procedencia, al final: sus valores cambian en cada construcción (la fecha, el commit), y un ARG que cambia obliga a
# repetir cada RUN que viene después de declararlo. Sin .git dentro, el gestor de ejecuciones lee el commit de
# /app/imagen.json (IC-2, RD-10)
ARG COMMIT="" CAMBIOS_SIN_COMMIT="" VERSION="" DETECTOR="" HUELLA_DETECTOR="" CREADA=""
LABEL org.opencontainers.image.title="colibri" \
      org.opencontainers.image.description="Sistema de trayectorias: trayectorias de colibríes en video" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${COMMIT}" \
      org.opencontainers.image.created="${CREADA}" \
      org.opencontainers.image.licenses="AGPL-3.0-only" \
      org.opencontainers.image.base.name="docker.io/library/python:3.14.10-slim-trixie" \
      org.opencontainers.image.base.digest="sha256:9aaa474097d094040649f2162a627c0049b408f52138d980916788d80f04802f" \
      colibri.cambios_sin_commit="${CAMBIOS_SIN_COMMIT}" \
      colibri.detector="${DETECTOR}" \
      colibri.detector.huella="${HUELLA_DETECTOR}"
RUN COMMIT="${COMMIT}" CAMBIOS="${CAMBIOS_SIN_COMMIT}" VERSION="${VERSION}" DETECTOR="${DETECTOR}" \
    HUELLA="${HUELLA_DETECTOR}" CREADA="${CREADA}" /app/.venv/bin/python -c "\
import json, os; e = os.environ; commit = e['COMMIT'] or None; \
json.dump({'commit': commit, 'cambios_sin_commit': {'true': True, 'false': False}.get(e['CAMBIOS']) if commit else None, \
'version': e['VERSION'], 'creada': e['CREADA'], 'detector': {'nombre': e['DETECTOR'], 'huella': e['HUELLA']}}, \
open('/app/imagen.json', 'w', encoding='utf-8'), indent=2)"
ENV PATH="/app/.venv/bin:${PATH}" \
    COLIBRI_DATOS=/datos \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib
USER colibri
WORKDIR /datos
ENTRYPOINT ["colibri"]
CMD ["--help"]

# --- Etapa «pruebas»: solo para la CI (H5 de S21). La imagen, capa por capa, más las dependencias de las pruebas ------
# Las pruebas no se copian: se montan desde el clon limpio al ejecutarla, así que la imagen del analista no las lleva y
# esta etapa no cambia cuando cambian las pruebas. La CI la ejecuta con /app como directorio de trabajo, para que
# `colibri` se importe desde la imagen:
#   docker run --rm -v <clon>:/repo:ro -w /app --entrypoint python colibri:ci-pruebas -m pytest -p no:cacheprovider /repo/tests/...
FROM imagen AS pruebas
USER root
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    cd /app && UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0 UV_NO_DEV=1 \
    uv sync --locked --extra pruebas
ENV PYTHONDONTWRITEBYTECODE=1
USER colibri
