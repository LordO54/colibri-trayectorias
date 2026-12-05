"""Gestor de ejecuciones (contrato IC-2). Cada ejecución vive en su propia carpeta, con su procedencia, y no toca las
anteriores (SR-F-22, RD-01). Los cálculos caros se guardan en la caché por huella (SR-F-26, RD-02). Un video que falla
no detiene a los demás (SR-F-03). Lo usan notebooks/trayectorias.ipynb y la línea de comandos (colibri/cli.py):

    EJECUCION = abrir_ejecucion(DETECTOR)
    RESUMEN = EJECUCION.procesar_2d(VIDEOS)
    CONTROL = EJECUCION.procesar_3d(VIDEOS, REGIONES)
    EJECUCION.cerrar()
"""
import copy
import itertools
import json
import os
import subprocess
from datetime import datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as version_de
from pathlib import Path

import cv2
import pandas as pd

from .cache import CONTRATO, VERSION, Cache, ahora, huella_objeto
from .config import CARPETAS, CFG, RAIZ
from .flujo import _nombre_detector, cuadro_con_rejilla, huella_archivo, preparar_modelo_profundidad
from .informe import escribir_informe
from .profundidad import (background, cargar_vda, control_ruido, figura_3d, hay_gpu, leer_puntos_z, liberar_memoria,
                          make_backend, mapas_video, rect_px, tira_puntos)
from .puntos import METHODS, lamina_fondo, lamina_trazo, puntos_clave, tabla_puntos
from .regiones import comprobar_regiones
from .seguimiento import PARAMETROS_CORTES, bridges, cortes_de_escena, draw, escribir_tracker, track_video, union_tuned
from .video import abrir, identidad

METODOS = {"salientes": "b_salientes", "uniforme": "a_uniforme_tiempo"}
COLUMNAS_TRAYECTORIA = ["frame", "t_s", "cx_px", "cy_px", "w_px", "h_px", "conf", "track_id", "segment_id", "es_puente"]
COLUMNAS_RESUMEN = ["video", "detector", "duracion_s", "segmentos", "tiempo_con_ave_s", "pct_con_ave", "confianza_mediana",
                    "listo", "puentes", "puentes_largos", "error_medio_px", "error_forma_pct"]   # la última, IC-2 1.4
COLUMNAS_CONTROL = ["video", "dif_entre_puntos", "rango_z", "ruido_vecinos", "ruido_tta", "forma_supera_ruido", "recortes",
                    "min_den"]


def tabla_trayectoria(traj):
    """La trayectoria como la pide SR-I-01: sus diez columnas, en su orden, y los enteros como enteros. `track_id` queda
    vacío en los puentes, que son cuadros interpolados (IC-2, hallazgo 5)."""
    return traj[COLUMNAS_TRAYECTORIA].astype({"frame": "int64", "segment_id": "int64", "track_id": "Int64",
                                              "es_puente": "bool"})


def abrir_ejecucion(detector=None, forma_de_uso="notebook", salidas=None, configuracion=None, registro="instalado",
                    nombre_detector=None):
    """Abre una ejecución nueva en <salidas>/ejecuciones/, con su procedencia en estado «abierta» (F1). Sin detector, el
    de config.yaml; sin salidas, la carpeta de config.yaml; sin configuración, una copia de config.yaml. `registro` dice
    de dónde salió el detector: «instalado», o «prueba» si viene de un registro de prueba (--registro, IC-5), con su
    nombre en ese catálogo."""
    return Ejecucion(detector, forma_de_uso, salidas, configuracion, registro, nombre_detector)


def _ruta_relativa(ruta):
    """La ruta relativa a la raíz del repositorio, con «/» (regla 8 de IC-2); si está fuera, tal como viene."""
    try:
        return Path(ruta).resolve().relative_to(RAIZ.resolve()).as_posix()
    except ValueError:
        return Path(ruta).as_posix()


def _sistema():
    """La versión del paquete y el commit; y si hay cambios sin commit en lo que da los resultados (H4 de S18). En la
    imagen de contenedor no hay .git: el commit y los cambios los guardó al construirla imagen/construir.py, en
    imagen.json (RD-10, US-09.3)."""
    try:
        version = version_de("colibri")
    except PackageNotFoundError:
        version = "desconocida"
    commit = cambios = None
    if (RAIZ / ".git").exists():
        try:
            git = lambda *a: subprocess.run(["git", *a], cwd=RAIZ, capture_output=True, text=True, check=True).stdout.strip()
            commit = git("rev-parse", "HEAD")
            cambios = bool(git("status", "--porcelain", "--", *CODIGO))     # también un módulo nuevo (H7 de S19)
        except (OSError, subprocess.CalledProcessError):
            commit = cambios = None
    elif (RAIZ / IMAGEN).exists():
        imagen = json.loads((RAIZ / IMAGEN).read_text(encoding="utf-8"))
        commit, cambios = imagen.get("commit"), imagen.get("cambios_sin_commit")
        if commit is None:
            cambios = None
    return {"version": version, "commit": commit, "cambios_sin_commit": cambios,
            "lector": identidad()}            # el lector de video y la huella de sus cuadros (IC-2 1.3, RD-14)


IMAGEN = "imagen.json"      # la procedencia de la imagen de contenedor, junto a config.yaml (imagen/construir.py)


# Lo que decide los resultados y no queda escrito en la procedencia: el código y las versiones de las librerías. La
# configuración ya va entera en la procedencia, y el notebook es donde el analista escribe sus opciones.
CODIGO = ["colibri", "pyproject.toml", "uv.lock"]


def _carpeta_nueva(padre, base):
    """Crea <padre>/<base>; si ya existe, <base>_2, <base>_3… Crearla es la forma de reservar el nombre."""
    padre.mkdir(parents=True, exist_ok=True)
    for i in itertools.count(1):
        carpeta = padre / (base if i == 1 else f"{base}_{i}")
        try:
            carpeta.mkdir()
            return carpeta
        except FileExistsError:
            continue


class Ejecucion:
    """Una ejecución: su carpeta, su configuración congelada al abrirla y su procedencia (IC-2). Se usa con
    `abrir_ejecucion`."""

    def __init__(self, detector=None, forma_de_uso="notebook", salidas=None, configuracion=None, registro="instalado",
                 nombre_detector=None):
        self.cfg = copy.deepcopy(configuracion if configuracion is not None else CFG)
        self.detector = Path(detector) if detector else RAIZ / self.cfg["detector"]
        self.cfg["detector"] = _ruta_relativa(self.detector)          # la configuración, con el detector que se usa
        self.salidas = Path(salidas) if salidas else CARPETAS["salidas"]
        self.cache = Cache(self.salidas / "_cache")
        inicio = datetime.now().astimezone()
        nombre_detector = nombre_detector or _nombre_detector(self.detector)
        self.carpeta = _carpeta_nueva(self.salidas / "ejecuciones", f"{inicio:%Y%m%d-%H%M%S}_{nombre_detector}")
        self.procedencia = {
            "contrato": CONTRATO, "version": VERSION, "ejecucion": self.carpeta.name, "estado": "abierta",
            "inicio": inicio.isoformat(timespec="seconds"), "fin": None, "forma_de_uso": forma_de_uso,
            "sistema": _sistema(),
            "detector": {"nombre": nombre_detector, "huella": huella_archivo(self.detector), "registro": registro},
            "profundidad": None,
            "configuracion": {"huella": huella_objeto(self.cfg), "valores": self.cfg},
            "videos": [], "omitidos": [], "avisos": [],
        }
        self._huellas, self._resumen, self._control = {}, [], []
        self._escribir("procedencia.json", json.dumps(self.procedencia, indent=2, ensure_ascii=False))
        print(f"Ejecución abierta: {self.carpeta}")

    # --- La 2D -------------------------------------------------------------------------------------------------------

    def procesar_2d(self, videos):
        """Detecta y sigue al ave, une los fragmentos y calcula los puntos clave de cada video. Un video que falla queda
        anotado y no detiene a los demás (SR-F-03). Devuelve el resumen, que también queda en resumen.csv (SR-F-27)."""
        self._comprobar_abierta()
        for o in getattr(videos, "omitidos", []):
            if o not in self.procedencia["omitidos"]:
                self.procedencia["omitidos"].append(dict(o))
        for nombre, v in videos.items():
            if self._video(nombre) is not None:
                raise ValueError(f"{nombre} ya está en esta ejecución. Para procesarlo otra vez, abre otra ejecución.")
            try:
                huella = self._huella(v["path"])
            except OSError as e:
                self._omitir(Path(v["path"]).name, f"No se pudo leer el archivo: {e}.")
                continue
            entrada = dict(nombre=nombre, archivo=Path(v["path"]).name, huella=huella, fps=v["fps"], cuadros=v["frames"],
                           ancho=v["ancho"], alto=v["alto"], estado="procesado", mensaje=None, regiones=None,
                           tamano_profundidad=None, cache=dict(detecciones=None, cortes=None, profundidad=None),
                           tiempos_2d=None)
            try:
                fila = self._procesar_2d(nombre, v, entrada)
            except Exception as e:
                entrada.update(estado="fallo", mensaje=f"Falló al procesarse ({type(e).__name__}: {e}). Los demás "
                                                       "videos de la ejecución siguen.")
                print(f"✗ {nombre}: {entrada['mensaje']}")
                fila = dict(video=nombre, detector=self.procedencia["detector"]["nombre"],
                            duracion_s=round(v["frames"] / v["fps"], 1) if v["fps"] else None, listo=False)
            self.procedencia["videos"].append(entrada)
            self._resumen.append(fila)
            self._escribir_csv("resumen.csv", self.resumen)
            self._guardar_procedencia()
        return self.resumen

    @property
    def resumen(self):
        """Una fila por video, siempre con las columnas de SR-F-27."""
        return pd.DataFrame(self._resumen).reindex(columns=COLUMNAS_RESUMEN)

    def _procesar_2d(self, nombre, v, entrada):
        seg, u, p = self.cfg["seguimiento"], self.cfg["union"], self.cfg["puntos"]
        W, H, fps = v["ancho"], v["alto"], v["fps"]
        metodo, n_puntos = METODOS[p["metodo"]], p["n"]

        # Detecciones: de la caché si salen del mismo video, detector, seguimiento y librerías; si no, se calculan
        clave_det = {"video": entrada["huella"], "detector": self.procedencia["detector"]["huella"], "seguimiento": seg,
                     "entorno": {"ultralytics": version_de("ultralytics"), "torch": version_de("torch"),
                                 "lector": identidad()}}     # otros cuadros, otras detecciones (IC-2 1.3)
        carpeta = self.cache.buscar("detecciones", clave_det)
        if carpeta is None:
            calculadas = []

            def detectar(tmp):
                yaml_tracker = escribir_tracker(seg["tracker"], seg["parametros"], tmp / "tracker.yaml")
                tr = track_video(self.detector, v["path"], seg["tracker"], yaml_tracker, conf=seg["confianza"],
                                 imgsz=seg["tamano_imagen"])
                tr.attrs["cfg"] = "tracker.yaml"          # dentro de la entrada de la caché
                tr.to_csv(tmp / "detecciones.csv", index=False)
                (tmp / "detecciones.json").write_text(json.dumps(tr.attrs, indent=2), encoding="utf-8")
                calculadas.append(tr)

            carpeta = self.cache.guardar("detecciones", clave_det, detectar)
            tr = calculadas[0]
            entrada["tiempos_2d"] = tr.attrs.get("tiempos_2d")
        else:
            tr = pd.read_csv(carpeta / "detecciones.csv")
            tr.attrs.update(json.loads((carpeta / "detecciones.json").read_text(encoding="utf-8")))
        entrada["cache"]["detecciones"] = carpeta.name

        # Cortes de escena, igual
        clave_cortes = {"video": entrada["huella"], "parametros": PARAMETROS_CORTES,
                        "entorno": {"opencv": cv2.__version__, "lector": identidad()}}   # los histogramas, con OpenCV
        carpeta = self.cache.buscar("cortes", clave_cortes) or self.cache.guardar(
            "cortes", clave_cortes, lambda tmp: (tmp / "cortes.json").write_text(json.dumps(cortes_de_escena(v["path"]))))
        cortes = json.loads((carpeta / "cortes.json").read_text())
        entrada["cache"]["cortes"] = carpeta.name

        traj = union_tuned(tr, u["hueco_max_s"], u["distancia_max"], cortes).copy()
        traj["es_puente"] = traj.interpolado.astype(bool)
        fila = dict(video=nombre, detector=self.procedencia["detector"]["nombre"], duracion_s=round(v["frames"] / fps, 1),
                    segmentos=int(traj.segment_id.nunique()) if len(traj) else 0, tiempo_con_ave_s=round(len(traj) / fps, 1),
                    pct_con_ave=round(100 * len(traj) / max(v["frames"], 1), 1),
                    confianza_mediana=round(float(tr.conf.median()), 3) if len(tr) else None, listo=False)
        if len(traj) < n_puntos:
            entrada.update(estado="sin_ave", mensaje=f"Solo {len(traj)} cuadros con ave. ¿Sale un colibrí? Prueba con "
                                                     "otro video o con otro detector publicado.")
            print(f"✗ {nombre}: solo {len(traj)} cuadros con ave. ¿Sale un colibrí? Prueba con otro video o detector.")
            return fila
        d = self.carpeta / nombre
        d.mkdir()
        traj = traj.sort_values("frame").reset_index(drop=True)
        tabla_trayectoria(traj).to_csv(d / "trayectoria.csv", index=False)
        br, largos = bridges(traj, W, H); fila.update(puentes=len(br), puentes_largos=largos)
        draw(v["path"], traj, pd.DataFrame(dict(boxes=[])), f"{nombre} | {fila['segmentos']} segmentos | {fila['pct_con_ave']} % de cuadros con ave", d / "trayectoria.png")
        sp = puntos_clave(traj, fps, n_puntos); r = sp["metodos"][metodo]
        tabla_puntos(r, W, H).to_csv(d / "puntos.csv", index=False)
        with abrir(v["path"]) as video:
            fr = video.cuadro(int(traj.frame.median()))
        lamina_fondo(sp, r, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), W, H, f"{nombre} | {METHODS[metodo]} | {len(r['gaps'])} huecos | error medio {r['e_mean']:.0f} px", d / "puntos_sobre_video.png")
        lamina_trazo(r, d / "puntos.png")
        cuadro_con_rejilla(nombre, v, self.carpeta, d / "rejilla.jpg")    # para escribir sus regiones (SR-F-16, IC-5)
        # El error de forma en % de la diagonal de la trayectoria suavizada, como lo define 03 §6 (SR-P-05, IC-2 1.4)
        fila.update(error_medio_px=round(r["e_mean"], 1), listo=True,
                    error_forma_pct=round(100 * r["e_mean"] / r["size"], 2) if r["size"] > 0 else None)
        return fila

    # --- La 3D -------------------------------------------------------------------------------------------------------

    def procesar_3d(self, videos, regiones):
        """Estima la profundidad relativa de los videos procesados que tienen regiones y la lee en sus puntos clave.
        regiones: {nombre: {"flor": rectángulo, "fondo": rectángulo}}, con rectángulos (x0, y0, x1, y1) de 0 a 1.
        Devuelve el control de señal frente a ruido (SR-F-18), que también queda en control_3d.csv."""
        self._comprobar_abierta()
        regiones = comprobar_regiones(regiones or {})     # antes de calcular nada (US-10.3, DR-1; SR-F-28)
        procesados = [x["nombre"] for x in self.procedencia["videos"] if x["estado"] == "procesado"]
        sin_regiones = [n for n in procesados if n not in regiones]
        if sin_regiones:
            print("Sin regiones, no pasan por este paso:", sin_regiones)
        sin_2d = [n for n in regiones if n not in procesados]
        if sin_2d:
            print("Tienen regiones, pero no una 2D procesada en esta ejecución:", sin_2d)
        con = {n: videos[n] for n in procesados if n in regiones}
        for n in con:
            if self._video(n)["regiones"] is not None:
                raise ValueError(f"{n} ya tiene profundidad en esta ejecución. Para otras regiones, abre otra ejecución.")
        for n in con:                  # las regiones que se usan, dibujadas sobre la rejilla (C8, S25-13)
            cuadro_con_rejilla(n, con[n], self.carpeta, self.carpeta / n / "regiones.jpg", regiones=regiones[n])
        if not con:
            return self.control

        prof = self.cfg["profundidad"]
        modelo = {"commit": prof["commit"], "huella_checkpoint": prof["huella_checkpoint"]}
        claves = {n: {"video": self._video(n)["huella"], "modelo": modelo, "tamanos": list(prof["tamanos"]),
                      "entorno": {"torch": version_de("torch"), "lector": identidad()}} for n in con}
        carpetas = {n: self.cache.buscar("profundidad", c) for n, c in claves.items()}
        faltan = [n for n, c in carpetas.items() if c is None]
        if faltan and not hay_gpu():   # sin GPU no se calculan mapas; los que ya están en la caché sí se usan (IC-5)
            for n in faltan:
                self.avisar(n, "profundidad_sin_gpu", (
                    "No hay una GPU disponible, así que este video se queda sin profundidad; su 2D está completa. Para "
                    "la 3D, usa un equipo con GPU NVIDIA o, con la imagen, añade --gpus all a docker run."))
            print(f"Sin GPU: {len(faltan)} video(s) se quedan sin profundidad; su 2D está completa.")
            faltan = []
        if faltan:                     # si el modelo no se puede preparar, el error sale aquí y la ejecución sigue abierta
            repo, ckpt = preparar_modelo_profundidad(prof)
            vda = cargar_vda(repo, ckpt)
            try:
                for n in faltan:
                    try:
                        carpetas[n] = self.cache.guardar("profundidad", claves[n], lambda tmp: mapas_video(
                            vda, con[n]["path"], tmp, prof["tamanos"], n))
                    except Exception as e:
                        self._fallo_3d(n, e, regiones[n])
            finally:
                del vda
                liberar_memoria()

        for n, v in con.items():
            if carpetas.get(n) is None:
                continue
            entrada = self._video(n)      # antes de leer la profundidad: si falla, la procedencia dice con qué (DR-1)
            entrada["regiones"] = {k: list(regiones[n][k]) for k in ("flor", "fondo")}
            entrada["tamano_profundidad"] = json.loads((carpetas[n] / "info.json").read_text(encoding="utf-8"))["tamano"]
            entrada["cache"]["profundidad"] = carpetas[n].name
            try:
                self._control.append(self._procesar_3d(n, v, regiones[n], carpetas[n]))
            except Exception as e:
                self._fallo_3d(n, e)
                continue
            if entrada["tamano_profundidad"] < max(prof["tamanos"]):
                self.procedencia["avisos"].append(dict(video=n, tipo="resolucion_reducida", mensaje=(
                    f"La profundidad no cupo en la memoria de la GPU a {max(prof['tamanos'])} px y se calculó a "
                    f"{entrada['tamano_profundidad']} px. Compara solo resultados con la misma resolución (SR-F-29).")))
            self.procedencia["profundidad"] = {"modelo": Path(prof["checkpoint"]).stem, **modelo}
        if self._control:
            self._escribir_csv("control_3d.csv", self.control)
        self._guardar_procedencia()
        return self.control

    @property
    def control(self):
        return pd.DataFrame(self._control).reindex(columns=COLUMNAS_CONTROL)

    def _procesar_3d(self, nombre, v, regiones, carpeta_mapas):
        d = self.carpeta / nombre; t = pd.read_csv(d / "trayectoria.csv").set_index("frame")
        cap = abrir(v["path"]); W, H = v["ancho"], v["alto"]       # el lector de video (A-15)
        try:
            bg = background(cap, v["frames"]); be = make_backend("vda", "vda-small", None, (H, W), cache_dir=carpeta_mapas)
            rr, ff = regiones["flor"], regiones["fondo"]
            D = leer_puntos_z(pd.read_csv(d / "puntos.csv"), t, cap, be, bg, rect_px(rr, W, H), rect_px(ff, W, H), W, H)
            D.drop(columns=["box"]).to_csv(d / "puntos_3d.csv", index=False)
            figura_3d(D, nombre, rr, "flor", H / W, d / "trayectoria_3d")
            tira_puntos(D, cap, rr, W, H, d / "revision_3d.jpg")
        finally:
            cap.close()
        return dict(video=nombre, **control_ruido(D))

    def _fallo_3d(self, nombre, e, regiones=None):
        """El video queda en «fallo», con su 2D completa. Con regiones, la procedencia dice con cuáles falló (DR-1)."""
        entrada = self._video(nombre)
        if regiones is not None and entrada["regiones"] is None:
            entrada["regiones"] = {k: list(regiones[k]) for k in ("flor", "fondo")}
        entrada.update(estado="fallo", mensaje=f"Su 2D está completa, pero la profundidad falló ({type(e).__name__}: "
                                               f"{e}). Los demás videos de la ejecución siguen.")
        print(f"✗ {nombre}: {entrada['mensaje']}")

    # --- Cerrar ------------------------------------------------------------------------------------------------------

    def cerrar(self):
        """Cierra la ejecución: desde aquí no se modifica (SR-F-22). Cerrarla otra vez no hace nada."""
        if self.procedencia["estado"] == "cerrada":
            print(f"La ejecución ya estaba cerrada: {self.carpeta}")
            return
        self.procedencia.update(estado="cerrada", fin=ahora())
        self._guardar_procedencia()
        try:                           # todo en una página (SR-F-33, US-10.4); es para mirar, así que no detiene el cierre
            print(f"Informe, para abrir en el navegador: {escribir_informe(self.carpeta)}")
        except Exception as e:
            print(f"! No se pudo escribir el informe ({type(e).__name__}: {e}). Los resultados de la ejecución están "
                  "completos en su carpeta.")
        print(f"Ejecución cerrada: {self.carpeta}")

    def _comprobar_abierta(self):
        if self.procedencia["estado"] == "cerrada":
            raise RuntimeError(
                f"La ejecución {self.carpeta.name} está cerrada, y una ejecución cerrada no se modifica (SR-F-22). Para "
                "volver a procesar, ejecuta otra vez desde la sección 2: se abre una ejecución nueva, y lo ya calculado "
                "sale de la caché.")

    # --- Lo demás ----------------------------------------------------------------------------------------------------

    def avisar(self, video, tipo, mensaje):
        """Añade un aviso a la procedencia (IC-2): `video` es su nombre, o None si el aviso es de toda la ejecución."""
        self._comprobar_abierta()
        self.procedencia["avisos"].append(dict(video=video, tipo=tipo, mensaje=mensaje))
        self._guardar_procedencia()

    def _video(self, nombre):
        return next((x for x in self.procedencia["videos"] if x["nombre"] == nombre), None)

    def _huella(self, ruta):
        """La huella de un video, calculada una vez por ejecución (IC-2)."""
        ruta = str(Path(ruta).resolve())
        if ruta not in self._huellas:
            self._huellas[ruta] = huella_archivo(ruta)
        return self._huellas[ruta]

    def _omitir(self, archivo, mensaje):
        print(f"✗ {archivo}: {mensaje} Se omite.")
        self.procedencia["omitidos"].append(dict(archivo=archivo, mensaje=mensaje))
        self._guardar_procedencia()

    def _guardar_procedencia(self):
        self._escribir("procedencia.json", json.dumps(self.procedencia, indent=2, ensure_ascii=False))

    def _escribir_csv(self, nombre, tabla):
        self._escribir(nombre, tabla.to_csv(index=False, lineterminator="\n"))

    def _escribir(self, nombre, texto):
        """Escribe en un archivo temporal y lo renombra: el archivo nunca queda a medias."""
        temporal = self.carpeta / f".{nombre}.tmp"
        temporal.write_text(texto, encoding="utf-8", newline="")
        os.replace(temporal, self.carpeta / nombre)
