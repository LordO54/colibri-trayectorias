"""Ingesta de video, gestor de modelos y lo que muestra la interfaz de uso. Lo usa notebooks/trayectorias.ipynb; las
ejecuciones las lleva colibri/ejecuciones.py."""
import hashlib
import http.client
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .cache import huella_archivo  # noqa: F401  (vive en cache.py; se usa también como flujo.huella_archivo)
from .config import CARPETAS, CFG, DETECTOR, RAIZ, modelo_de_profundidad
from .regiones import comprobar_regiones
from .registro import publicados
from .video import NoSeAbre, abrir

EXT_VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
INTENTOS_DESCARGA = 3          # hasta tres intentos en total si falla la red
ESPERAS_DESCARGA = (5, 15)     # segundos antes del segundo y del tercer intento
SIN_RESPUESTA_S = 60           # sin respuesta durante este tiempo, el intento falla, en lugar de esperar para siempre


def _nombre(stem, maxlen=48):
    return re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")[:maxlen].rstrip("_")


class Videos(dict):
    """{nombre: datos del video}, con la lista de los archivos que no se pudieron abrir en `omitidos`."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.omitidos = []


def descargar_urls(urls, carpeta=None):
    """Baja cada URL con yt-dlp (solo la imagen: no hace falta ffmpeg). Lo ya descargado no se repite. Devuelve la
    ruta de cada video descargado, en el orden de las URL."""
    carpeta = Path(carpeta or CARPETAS["videos"]); carpeta.mkdir(parents=True, exist_ok=True)
    rutas = []
    for u in urls or []:
        r = subprocess.run([sys.executable, "-m", "yt_dlp", "--no-playlist", "--restrict-filenames",
                            "-f", "bv*[ext=mp4]/b[ext=mp4]/b",
                            "-o", str(carpeta / "%(title).60s_%(id)s.%(ext)s"), "--print", "after_move:filepath", u],
                           check=True, capture_output=True, text=True)
        rutas += [Path(linea.strip()) for linea in r.stdout.splitlines() if linea.strip()]
    return rutas


def _videos_de(fuente):
    """Los videos de una carpeta (sin subcarpetas) o el propio archivo."""
    fuente = Path(fuente)
    if not fuente.exists():
        raise FileNotFoundError(f"No existe {fuente}")
    if fuente.is_file():
        return [fuente]
    rutas = sorted(p for p in fuente.iterdir() if p.suffix.lower() in EXT_VIDEO)
    if not rutas:
        raise FileNotFoundError(f"No hay videos en {fuente}. Copia ahí tus archivos "
                                f"({', '.join(sorted(EXT_VIDEO))}) o usa URLS.")
    return rutas


def leer_videos(fuente=None, archivos=None) -> Videos:
    """{nombre: datos del video} de una carpeta (sin subcarpetas), de un archivo, o de `archivos` dentro de la carpeta.
    Un archivo que no se puede abrir se omite y se anota en `omitidos`."""
    fuente = Path(fuente or CARPETAS["videos"])
    if archivos:
        if not fuente.exists():
            raise FileNotFoundError(f"No existe {fuente}")
        return abrir_videos([fuente / a for a in archivos])
    return abrir_videos(_videos_de(fuente))


def leer_entradas(entradas, carpeta_descargas=None) -> Videos:
    """Los videos de varias entradas, como las recibe la línea de comandos: archivos, carpetas y enlaces que
    empiezan por https://, que se descargan en `carpeta_descargas` (por defecto, la carpeta de videos de config.yaml).
    Dos videos con el mismo nombre en carpetas distintas reciben nombres distintos, como en una sola carpeta."""
    rutas, enlaces = [], []
    for e in entradas:
        (enlaces if str(e).startswith("https://") else rutas).append(e)
    rutas = [r for e in rutas for r in _videos_de(e)]
    if enlaces:
        rutas += descargar_urls(enlaces, carpeta_descargas)
    unicas, vistas = [], set()          # un mismo archivo nombrado dos veces se procesa una sola vez
    for r in rutas:
        if str(Path(r).resolve()) not in vistas:
            vistas.add(str(Path(r).resolve())); unicas.append(Path(r))
    return abrir_videos(unicas)


def abrir_videos(rutas) -> Videos:
    """{nombre: datos del video} de una lista de archivos. Un archivo que no se puede abrir se omite y se anota en
    `omitidos`."""
    out = Videos()
    for p in rutas:
        try:
            with abrir(p) as video:          # el lector de video
                datos = dict(path=p, ancho=video.ancho, alto=video.alto, fps=video.fps, frames=video.cuadros)
        except NoSeAbre:
            print(f"✗ no se puede abrir {p.name}; se omite")
            out.omitidos.append(dict(archivo=p.name, mensaje=(
                "No se puede abrir como video. Comprueba que se reproduce en otro programa y que es uno de estos "
                f"formatos: {', '.join(sorted(EXT_VIDEO))}.")))
            continue
        nombre = _nombre(p.stem)
        if nombre in out:                   # con el sufijo, también 48 caracteres como mucho
            nombre = f"{_nombre(p.stem, 41)}_{hashlib.sha1(p.name.encode(), usedforsecurity=False).hexdigest()[:6]}"
        if nombre in out:                   # el mismo archivo en otra carpeta (varias entradas): por su ruta
            nombre = f"{_nombre(p.stem, 41)}_{hashlib.sha1(str(Path(p).resolve()).encode(),
                                                           usedforsecurity=False).hexdigest()[:6]}"
        out[nombre] = datos
    return out


def detector_publicado(nombre=None):
    """La ruta del best.pt de un detector publicado (modelos/<nombre>/best.pt). Sin nombre, el de config.yaml. Si no
    está publicado, el error dice cuáles hay."""
    if nombre is None:
        return DETECTOR
    hay = publicados(RAIZ / "modelos")
    if nombre not in hay:               # un nombre, no una ruta: «../» no sale del registro
        raise ValueError(f"El detector «{nombre}» no está publicado en modelos/. Los publicados son: "
                         f"{', '.join(hay) or 'ninguno'}. Ver modelos/README.md.")
    return RAIZ / "modelos" / nombre / "best.pt"


def _nombre_detector(detector):
    """modelos/x/best.pt -> x; también una ruta con la forma de Ultralytics, x/weights/best.pt -> x."""
    d = Path(detector).parent
    return d.parent.name if d.name == "weights" else d.name


def ver_cuadro(nombre, v, carpeta=None, divisiones=10):
    """Muestra el cuadro central de la trayectoria con una rejilla de 0 a 1, para escribir las regiones. carpeta: la de
    la ejecución, donde está <nombre>/trayectoria.csv; sin ella, o sin trayectoria, el cuadro central del video."""
    fig = cuadro_con_rejilla(nombre, v, carpeta, divisiones=divisiones)
    plt.show(); plt.close(fig)


COLORES_REGION = {"flor": "#2ca02c", "fondo": "#1f77b4"}      # verde y azul, en el dibujo y en el texto del notebook


def ver_regiones(regiones, videos, carpeta=None):
    """La flor y el fondo de cada video, dibujados sobre su cuadro con rejilla, para comprobarlos antes de la
    profundidad. Antes, comprueba que están bien escritos (colibri.regiones), y avisa del nombre
    que no es de ningún video."""
    regiones = comprobar_regiones(regiones or {})
    if not regiones:
        print("REGIONES está vacío: escribe la flor y el fondo de cada video en la celda de arriba.")
    for nombre, r in regiones.items():
        if nombre not in videos:
            print(f"✗ «{nombre}» no es ninguno de los videos ({', '.join(videos)}). Copia el nombre del título de su "
                  "imagen con la rejilla.")
            continue
        fig = cuadro_con_rejilla(nombre, videos[nombre], carpeta, regiones=r)
        plt.show(); plt.close(fig)


def cuadro_con_rejilla(nombre, v, carpeta=None, salida=None, divisiones=10, regiones=None):
    """El cuadro de `ver_cuadro`, con su rejilla de 0 a 1. Con `regiones` ({"flor": rectángulo, "fondo":
    rectángulo}), las dibuja encima. Con `salida`, lo guarda en ese archivo y lo cierra, para quien usa la línea de
    comandos; sin ella, devuelve la figura."""
    f = Path(carpeta) / nombre / "trayectoria.csv" if carpeta else None
    i = int(pd.read_csv(f).frame.median()) if f and f.exists() else v["frames"] // 2
    with abrir(v["path"]) as video:
        fr = video.cuadro(i)
    fig, ax = plt.subplots(figsize=(10, 10 * v["alto"] / v["ancho"]))
    ax.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), extent=(0, 1, 1, 0), aspect="auto")
    ax.set_xticks(np.linspace(0, 1, divisiones + 1)); ax.set_yticks(np.linspace(0, 1, divisiones + 1))
    ax.grid(color="white", alpha=0.6, lw=0.8)
    ax.set_title(nombre if not regiones else f"{nombre}: la flor, en verde, y el fondo, en azul", fontsize=10)
    for k, (x0, y0, x1, y1) in (regiones or {}).items():
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=2.5, ec=COLORES_REGION[k]))
        ax.text(x0 + 0.005, y0 + 0.005, k, color="white", fontsize=11, weight="bold", ha="left", va="top",
                bbox=dict(fc=COLORES_REGION[k], ec="none", pad=1.5))
    if salida is None:
        return fig
    fig.savefig(salida, dpi=100); plt.close(fig)


def _es_de_la_red(error):
    """¿Es un fallo de la red, de los que pueden no repetirse en el intento siguiente? Un 404, un archivo que no
    existe o una huella distinta no lo son: intentarlo otra vez daría lo mismo."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code == 429 or error.code >= 500
    if isinstance(error, urllib.error.URLError):
        error = error.reason
    if isinstance(error, FileNotFoundError):
        return False
    return isinstance(error, (OSError, http.client.HTTPException))


def _diagnostico_red(url):
    """Qué pasa al conectar con el sitio de `url`, por familia de direcciones. Cuando fallan todas, Python informa solo
    del último error, que con un sitio que tiene IPv6 es el de IPv6 aunque la causa sea otra."""
    partes = urlsplit(url)
    if not partes.hostname:
        return ""
    puerto = partes.port or (443 if partes.scheme == "https" else 80)
    try:
        direcciones = socket.getaddrinfo(partes.hostname, puerto, type=socket.SOCK_STREAM)
    except OSError as e:
        return f"El nombre {partes.hostname} no se resuelve ({e}): falta la conexión o falla el DNS."
    lineas = []
    for familia, nombre in ((socket.AF_INET, "IPv4"), (socket.AF_INET6, "IPv6")):
        de_la_familia = [d[4][:2] for d in direcciones if d[0] == familia]
        if not de_la_familia:
            lineas.append(f"{nombre}, sin direcciones")
            continue
        errores = []
        for direccion in de_la_familia:
            try:
                socket.create_connection(direccion, timeout=5).close()
                lineas.append(f"{nombre}, conecta con {direccion[0]}")
                break
            except OSError as e:
                errores.append(e)
        else:
            lineas.append(f"{nombre}, no conecta ({errores[0]})")
    return f"Al probar la conexión con {partes.hostname}: " + "; ".join(lineas) + "."


def _sin_red(que, url, error):
    """El error que se ve cuando no llega una descarga después de todos los intentos."""
    sitio = urlsplit(url).hostname or url
    return ConnectionError(
        f"No se pudo descargar {que} de {sitio} después de {INTENTOS_DESCARGA} intentos. El último error: {error}. "
        f"{_diagnostico_red(url)} Qué puedes hacer: comprueba que el equipo tiene conexión a Internet y vuelve a "
        "ejecutar. No queda nada a medias: lo descargado se comprueba (el código por su commit y el modelo por su "
        "huella) antes de usarse.")


def descargar_verificado(url, destino, huella):
    """Descarga `url` en `destino` solo si su huella es `huella`. Si no coincide, no deja nada y avisa. Si falla
    la red, lo intenta otra vez, hasta INTENTOS_DESCARGA veces, y si no llega dice la causa."""
    destino = Path(destino); parcial = destino.with_name(destino.name + ".part")
    destino.parent.mkdir(parents=True, exist_ok=True)
    try:
        for intento in range(INTENTOS_DESCARGA):
            try:
                with urllib.request.urlopen(url, timeout=SIN_RESPUESTA_S) as r, open(parcial, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                    esperado = r.headers.get("Content-Length")
                    if esperado is not None and f.tell() != int(esperado):   # la conexión se cortó a mitad
                        raise http.client.IncompleteRead(b"", int(esperado) - f.tell())
                break
            except (OSError, http.client.HTTPException) as e:
                if not _es_de_la_red(e):
                    raise
                if intento == INTENTOS_DESCARGA - 1:
                    raise _sin_red(destino.name, url, e) from e
                time.sleep(ESPERAS_DESCARGA[intento])
        real = huella_archivo(parcial)
        if real != huella:
            raise ValueError(f"Lo descargado de {url} no es el archivo fijado en config.yaml: su huella es {real} y "
                             f"debería ser {huella}. No se ha guardado.")
        parcial.replace(destino)
    finally:
        parcial.unlink(missing_ok=True)


def _clonar(url, destino, que="el código del modelo de profundidad"):
    """`git clone`, hasta INTENTOS_DESCARGA veces. git no dice si un fallo es de la red, así que se reintenta
    cualquiera; un intento fallido no deja la carpeta a medias."""
    for intento in range(INTENTOS_DESCARGA):
        r = subprocess.run(["git", "clone", "-q", url, str(destino)], capture_output=True, text=True)
        if r.returncode == 0:
            return
        shutil.rmtree(destino, ignore_errors=True)
        if intento == INTENTOS_DESCARGA - 1:
            raise _sin_red(que, url, r.stderr.strip() or f"git salió con {r.returncode}")
        time.sleep(ESPERAS_DESCARGA[intento])


def commit_de(repo):
    """El commit en el que está un clon de git, leído de su carpeta .git sin el programa git, que la imagen no lleva.
    None si no es un clon o no se puede leer."""
    git = Path(repo) / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head                                     # HEAD separado: es el commit mismo
        ref = head[5:]
        if (git / ref).exists():
            return (git / ref).read_text(encoding="utf-8").strip()
        for linea in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
            if linea.endswith(" " + ref):
                return linea.split()[0]
    except OSError:
        return None
    return None


def preparar_modelo_profundidad(prof=None, modelo=None, con_pesos=True):
    """Prepara un modelo de profundidad en la versión fijada en la configuración: su código, si lo trae, en su commit, y
    cada archivo de sus pesos con su huella. Lo que falte se descarga la primera vez que se elige; lo que ya está se
    comprueba, y no se usa si no es lo fijado. `prof` es la sección `profundidad` de la configuración de la ejecución
    (sin ella, la de config.yaml) y `modelo`, su nombre (sin él, el de por defecto). Con con_pesos=False, solo el
    código: así lo prepara la imagen para el modelo cuyos pesos se bajan al elegirlo.
    Devuelve {"nombre", "codigo": carpeta del código o None, "pesos": rutas de los archivos de los pesos}."""
    prof = prof or CFG["profundidad"]
    nombre, m = modelo_de_profundidad(prof, modelo)
    repo = None
    if m.get("codigo"):
        c = m["codigo"]
        repo = RAIZ / c["carpeta"]
        if not repo.exists():
            print(f"Descargando el código de {m['nombre']}...", flush=True)
            _clonar(c["url"], repo, f"el código de {m['nombre']}")
            subprocess.run(["git", "checkout", "-q", c["commit"]], cwd=repo, check=True)
        commit = commit_de(repo)
        if commit != c["commit"]:
            raise RuntimeError(f"El código de {m['nombre']} en {repo} no está en el commit fijado en config.yaml "
                               f"({c['commit']}), sino en {commit or 'ninguno: no es un clon de git'}. Borra esa "
                               "carpeta y vuelve a ejecutar la celda para descargarlo de nuevo.")
    pesos = []
    for w in m["pesos"]:
        destino = (RAIZ / w["ruta"]).resolve()      # en la imagen, puede ser un enlace a la carpeta montada
        pesos.append(destino)
        if not con_pesos:
            continue
        if destino.exists():
            real = huella_archivo(destino)
            if real != w["huella"]:
                raise ValueError(f"El archivo {destino} de {m['nombre']} no es el fijado en config.yaml: su huella es "
                                 f"{real} y debería ser {w['huella']}. Bórralo y vuelve a ejecutar la celda para "
                                 "descargarlo de nuevo.")
        else:
            print(f"Descargando {m['nombre']} ({destino.name})...", flush=True)
            descargar_verificado(w["url"], destino, w["huella"])
    return {"nombre": nombre, "codigo": repo, "pesos": pesos}
