"""La orden `colibri`: la otra forma de usar la herramienta, además del notebook, desde el clon o desde la imagen de
contenedor, con las regiones de flor y fondo en un archivo:

    colibri procesar ENTRADA... [--regiones ARCHIVO] [--detector NOMBRE] [--salida CARPETA] [--config ARCHIVO]
                                [--metodo salientes|uniforme] [--puntos N] [--profundidad MODELO]
                                [--sin-profundidad]
    colibri detectores
    colibri --version

`procesar` devuelve 0 si todos los videos se procesaron, 1 si alguno falló, no tenía ave o no se pudo abrir, y 2 ante un
error de uso o de configuración, sin procesar nada. Su última línea es siempre `ejecucion=<ruta absoluta>`, vacía con el
código 2, para que otro programa la encuentre sin interpretar los mensajes. Los mensajes van por la
salida estándar, en español y en UTF-8.

Lo pesado (OpenCV, matplotlib, PyTorch) se importa solo para `procesar`, así que `--version` y `detectores` responden
enseguida. Y la orden dibuja sin ventana: fuera de Jupyter, `plt.show()` abriría una y esperaría a que alguien la
cerrara.

`--registro CARPETA`, que no sale en la ayuda, usa un registro de prueba: sirve para probar un detector nuevo antes de
publicarlo (colibri.registro).
"""
import argparse
import contextlib
import copy
import os
import re
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as version_de
from pathlib import Path

import yaml

from . import config, registro
from .regiones import RegionNoValida, comprobar_rectangulo

# El formato del archivo de regiones y su versión. Desde la 1.1, las líneas «contrato» y «version» son opcionales: el
# archivo lo escribe una persona, y sin ellas se lee como el de esta versión
CONTRATO_REGIONES, VERSION_REGIONES = "IC-5", "1.1"
MAYOR_REGIONES = VERSION_REGIONES.split(".")[0]
NOMBRE_VIDEO = re.compile(r"[a-z0-9_]{1,48}")
SECCIONES = ("carpetas", "detector", "seguimiento", "union", "puntos", "profundidad")
DATOS = "COLIBRI_DATOS"          # en la imagen: la carpeta donde se monta la del analista (Dockerfile)

SOLO_2D = " Si solo quieres el recorrido en 2D, añade --sin-profundidad."

EJEMPLO_REGIONES = """regiones:
  nombre_del_video:       # el que imprime la orden, y el de su carpeta
    flor: [x0, y0, x1, y1]    # la referencia cercana, en fracciones del cuadro (de 0 a 1)
    fondo: [x0, y0, x1, y1]   # la lejana"""

AYUDA = f"""Ejemplos:
  colibri procesar videos
      La 2D de cada video de la carpeta videos/. Deja en la carpeta de cada video su cuadro con una
      rejilla de 0 a 1 (rejilla.jpg), para escribir sus regiones.
  colibri procesar videos --regiones regiones.yaml
      Otra ejecución: la 2D sale de la caché, y la 3D se calcula para los videos que tienen regiones.
  colibri procesar videos --regiones regiones.yaml --profundidad da3-mono-large
      La 3D con otro modelo de profundidad. Los tres son experimentales: no está demostrado que acierten si
      el ave está delante o detrás de la flor.
  colibri detectores
      Los detectores publicados, con el vigente marcado.

El archivo de regiones:
{EJEMPLO_REGIONES}

En la imagen de contenedor, monta tu carpeta en /datos y pasa tu zona horaria, para que cada ejecución
se nombre con tu hora (sin TZ, la imagen usa UTC):
  docker run --rm --gpus all -e TZ=America/Bogota -v "C:\\mis_colibries:/datos" <imagen> procesar videos \
--regiones regiones.yaml"""


class ErrorDeUso(Exception):
    """Un error de uso o de configuración: la orden termina con código 2, sin procesar nada."""


# --- El archivo de regiones -----------------------------------------------------------------------------------------

def leer_regiones(ruta):
    """{nombre del video: {"flor": (x0, y0, x1, y1), "fondo": (…)}} de un archivo de regiones. Lo comprueba un lector
    propio, y no jsonschema, para que cada mensaje diga en español qué video y qué región corregir. Sin «version», el
    archivo es de esta versión. Con esta versión o una anterior de la misma mayor, es tan estricto como el esquema: un
    campo de más suele ser una errata. Con una versión menor más alta, ignora los campos que no conoce. Con otra versión
    mayor, no adivina."""
    ruta = Path(ruta)
    if not ruta.is_file():
        raise ErrorDeUso(f"No existe el archivo de regiones {ruta}.")
    try:
        datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as e:
        donde = getattr(e, "problem_mark", None)
        linea = f" (línea {donde.line + 1})" if donde else ""
        raise ErrorDeUso(f"El archivo de regiones {ruta} no se puede leer como YAML{linea}. Compáralo con el ejemplo "
                         "de colibri procesar --help.") from None
    if not isinstance(datos, dict):
        raise ErrorDeUso(f"{ruta} no es un archivo de regiones: tiene que empezar por la línea «regiones:». Compáralo "
                         "con el ejemplo de colibri procesar --help.")
    if "contrato" in datos and datos["contrato"] != CONTRATO_REGIONES:
        raise ErrorDeUso(f"{ruta} no es un archivo de regiones: su línea «contrato» dice «{datos['contrato']}». "
                         "Bórrala, o compara el archivo con el ejemplo de colibri procesar --help.")
    version = datos.get("version", VERSION_REGIONES)
    if not isinstance(version, str):
        raise ErrorDeUso(f"En {ruta}, la versión va entre comillas: version: \"1.0\". Sin ellas, YAML la lee como un "
                         "número.")
    if version.split(".")[0] != MAYOR_REGIONES:
        raise ErrorDeUso(f"Este archivo de regiones es de otra versión de la herramienta (version: \"{version}\"), y "
                         f"esta lee la {MAYOR_REGIONES}. La orden no adivina: escríbelo con la versión "
                         f"\"{VERSION_REGIONES}\".")
    estricto = _menor(version) <= _menor(VERSION_REGIONES)
    if estricto:
        _sin_campos_de_mas(datos, {"contrato", "version", "regiones"}, f"{ruta}")
    regiones = datos.get("regiones")
    if not isinstance(regiones, dict):
        raise ErrorDeUso(f"En {ruta} falta la sección «regiones:», con un video por línea.")
    salida = {}
    for nombre, r in regiones.items():
        if not isinstance(nombre, str) or not NOMBRE_VIDEO.fullmatch(nombre):
            raise ErrorDeUso(f"«{nombre}» no es un nombre de video de la herramienta: minúsculas, dígitos y «_», 48 "
                             "caracteres como mucho. Cópialo de lo que imprime la orden al procesar, o del nombre de "
                             "la carpeta del video.")
        if not isinstance(r, dict):
            raise ErrorDeUso(f"El video «{nombre}» necesita sus dos regiones, flor y fondo, una en cada línea.")
        if estricto:
            _sin_campos_de_mas(r, {"flor", "fondo"}, f"el video «{nombre}»")
        salida[nombre] = {k: _rectangulo(r.get(k), nombre, k) for k in ("flor", "fondo")}
    return salida


def _menor(version):
    """La versión menor de un texto «MAYOR.MENOR»; un texto que no es así cuenta como una menor más alta."""
    try:
        return int(version.split(".")[1])
    except (IndexError, ValueError):
        return float("inf")


def _sin_campos_de_mas(datos, conocidos, donde):
    de_mas = sorted(str(k) for k in datos if k not in conocidos)
    if de_mas:
        raise ErrorDeUso(f"En {donde} hay campos que no conozco: {', '.join(de_mas)}. Los que van son: "
                         f"{', '.join(sorted(conocidos))}. ¿Una errata?")


def _rectangulo(valor, nombre, region):
    """La regla de colibri.regiones, la misma que en el notebook. En el archivo, cada rectángulo es una lista entre
    corchetes, y la rejilla está en rejilla.jpg."""
    if valor is not None and not isinstance(valor, list):
        raise ErrorDeUso(f"La región «{region}» del video «{nombre}» tiene que ser cuatro números entre corchetes: "
                         "[x0, y0, x1, y1].")
    try:
        return comprobar_rectangulo(valor, nombre, region)
    except RegionNoValida as e:
        raise ErrorDeUso(f"{e} La rejilla de cada video está en su carpeta, en rejilla.jpg.") from None


# --- La configuración y el detector ---------------------------------------------------------------------------------

def _configuracion(ruta):
    """Una copia de config.yaml, o del archivo de --config, con sus secciones comprobadas."""
    if ruta is None:
        return copy.deepcopy(config.CFG)
    ruta = Path(ruta)
    try:
        cfg = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    except OSError:
        raise ErrorDeUso(f"No existe el archivo de configuración {ruta}.") from None
    except yaml.YAMLError:
        raise ErrorDeUso(f"El archivo de configuración {ruta} no se puede leer como YAML.") from None
    faltan = [s for s in SECCIONES if not isinstance(cfg, dict) or s not in cfg]
    if faltan:
        raise ErrorDeUso(f"A la configuración {ruta} le faltan estas secciones: {', '.join(faltan)}. Parte de una "
                         "copia de config.yaml.")
    return cfg


def _detector(cfg, args):
    """(ruta de los pesos, nombre, registro) del detector de la ejecución. Siempre de un registro: el de
    prueba con --registro; si no, uno publicado en modelos/, por su nombre. Una configuración que apunta a otros pesos
    se rechaza: --config no es una puerta para pesos sueltos."""
    if args.registro:
        ruta, nombre = registro.detector_de_registro(args.registro, args.detector)
        return ruta, nombre, "prueba"
    hay = registro.publicados(config.RAIZ / "modelos")
    if args.detector:
        nombre = args.detector
    else:
        en_config = (config.RAIZ / cfg["detector"]).resolve()
        nombre = en_config.parent.name
        if en_config != (config.RAIZ / "modelos" / nombre / "best.pt").resolve():
            raise registro.ErrorDeRegistro(f"La configuración usa unos pesos de fuera del registro de modelos "
                                           f"({cfg['detector']}). La herramienta solo usa detectores publicados en "
                                           f"modelos/: {', '.join(hay) or 'ninguno'}.")
    if nombre not in hay:
        raise registro.ErrorDeRegistro(f"El detector «{nombre}» no está publicado en modelos/. Los publicados son: "
                                       f"{', '.join(hay) or 'ninguno'}. Míralos con colibri detectores.")
    return config.RAIZ / "modelos" / nombre / "best.pt", nombre, "instalado"


# --- Las órdenes ----------------------------------------------------------------------------------------------------

def _procesar(args):
    cfg = _configuracion(args.config)
    if args.metodo:
        cfg["puntos"]["metodo"] = args.metodo
    if args.puntos is not None:
        if args.puntos < 2:
            raise ErrorDeUso(f"--puntos tiene que ser 2 o más, no {args.puntos}.")
        cfg["puntos"]["n"] = args.puntos
    hay_3d = bool(args.regiones) and not args.sin_profundidad
    if args.profundidad or hay_3d:           # la 2D no depende de la 3D: sin ella, esta sección no se mira
        try:
            cfg["profundidad"]["modelo"] = config.modelo_de_profundidad(cfg["profundidad"], args.profundidad)[0]
        except ValueError as e:
            raise ErrorDeUso(f"{e}{SOLO_2D if hay_3d else ''}") from None
    regiones = leer_regiones(args.regiones) if args.regiones else {}
    ruta_detector, nombre_detector, origen = _detector(cfg, args)
    datos = os.environ.get(DATOS)
    if datos and not os.path.ismount(datos):
        raise ErrorDeUso(f"No hay ninguna carpeta de tu equipo montada en {datos}, así que los resultados se perderían "
                         f"al terminar. Añade a docker run: -v \"<tu carpeta>:{datos}\".")
    # resolve(): en la imagen, /app/salidas y /app/videos son enlaces a la carpeta montada, y sus destinos no existen
    # todavía en una carpeta nueva; mkdir no crea una carpeta a través de un enlace roto
    carpetas = {k: (config.RAIZ / v).resolve() for k, v in cfg["carpetas"].items()}
    salidas = Path(args.salida).resolve() if args.salida else carpetas["salidas"]

    import matplotlib
    matplotlib.use("Agg", force=True)        # sin ventanas
    import warnings
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
    from . import ejecuciones, flujo
    try:
        videos = flujo.leer_entradas(args.entradas, carpetas["videos"])
    except FileNotFoundError as e:
        raise ErrorDeUso(str(e)) from None
    except OSError as e:
        raise ErrorDeUso(f"No se pudo descargar un enlace ({e}). Comprueba la conexión y el enlace.") from None

    e = ejecuciones.abrir_ejecucion(ruta_detector, forma_de_uso="linea_de_comandos", salidas=salidas,
                                    configuracion=cfg, registro=origen, nombre_detector=nombre_detector)
    for n in regiones:
        if n not in videos:
            e.avisar(n, "regiones_sin_video", (
                f"El archivo de regiones nombra «{n}», que no es ninguno de los videos de esta ejecución. Revisa el "
                "nombre: es el que imprime la orden y el de la carpeta del video."))
            print(f"! El archivo de regiones nombra «{n}», que no está entre los videos. ¿Una errata?")
    e.procesar_2d(videos)
    con_regiones = {n: r for n, r in regiones.items() if n in videos}
    if con_regiones and not args.sin_profundidad:
        try:
            e.procesar_3d(videos, con_regiones)
        except Exception as err:         # el modelo no se pudo preparar: la 2D sigue valiendo
            for n in con_regiones:
                if e._video(n)["estado"] == "procesado":
                    e._fallo_3d(n, err, con_regiones[n])
    e.cerrar()
    return _resumen(e, videos, bool(regiones))


def _resumen(e, videos, hubo_regiones):
    p = e.procedencia
    print()
    for v in p["videos"]:
        tres_d = " + 3D" if v["regiones"] and v["estado"] == "procesado" else ""
        print(f"{'✓' if v['estado'] == 'procesado' else '✗'} {v['nombre']}: {v['estado']}{tres_d}"
              + (f". {v['mensaje']}" if v["mensaje"] else ""))
    for o in p["omitidos"]:
        print(f"✗ {o['archivo']}: {o['mensaje']}")
    procesados = [v["nombre"] for v in p["videos"] if v["estado"] == "procesado"]
    if procesados and not hubo_regiones:
        print("\nPara la profundidad, mira el cuadro con rejilla de cada video (rejilla.jpg, en su carpeta) y escribe "
              "un archivo de regiones como este; después, vuelve a procesar con --regiones:")
        print("regiones:")
        for n in procesados:
            print(f"  {n}:\n    flor: [x0, y0, x1, y1]\n    fondo: [x0, y0, x1, y1]")
    bien = all(v["estado"] == "procesado" for v in p["videos"]) and not p["omitidos"]
    print(f"\nResultados en {e.carpeta.resolve()}")
    print(f"ejecucion={e.carpeta.resolve()}")
    return 0 if bien else 1


def _detectores(args):
    if args.registro:
        catalogo = registro.leer_catalogo(args.registro)
        print(f"Detectores del registro de prueba {args.registro}:")
        for d in catalogo.get("detectores") or []:
            marca = "*" if d.get("nombre") == catalogo.get("vigente") else " "
            print(f"{marca} {d.get('nombre')}  {d.get('estado')}  {(d.get('pesos') or {}).get('huella')}")
        print("* el vigente del catálogo")
        return 0
    from .cache import huella_archivo
    hay = registro.publicados(config.RAIZ / "modelos")
    vigente = Path(config.CFG["detector"]).parent.name
    print("Detectores publicados en el registro de modelos (modelos/):")
    for n in hay:
        print(f"{'*' if n == vigente else ' '} {n}  {huella_archivo(config.RAIZ / 'modelos' / n / 'best.pt')}")
    print("* el vigente, el que se usa si no eliges otro con --detector")
    return 0


# --- La orden en español --------------------------------------------------------------------------------------------

TRADUCCIONES = {
    "usage: ": "uso: ",
    "positional arguments": "argumentos",
    "options": "opciones",
    "subcommands": "órdenes",
    "show this help message and exit": "muestra esta ayuda y termina",
    "show program's version number and exit": "muestra la versión y termina",
    "the following arguments are required: %s": "faltan estos argumentos: %s",
    "unrecognized arguments: %s": "no conozco estos argumentos: %s",
    "invalid choice: %(value)r (choose from %(choices)s)": "%(value)r no es una opción; elige entre %(choices)s",
    "argument %(argument_name)s: %(message)s": "%(argument_name)s: %(message)s",
    "expected one argument": "le falta su valor",
    "invalid %(type)s value: %(value)r": "%(value)r no es un valor válido",
    "ambiguous option: %(option)s could match %(matches)s": "%(option)s es ambigua: puede ser %(matches)s",
}


@contextlib.contextmanager
def _en_espanol():
    """argparse escribe sus textos con gettext; mientras dura la orden, se cambian por los de TRADUCCIONES."""
    original = argparse._
    argparse._ = lambda texto: TRADUCCIONES.get(texto, original(texto))
    try:
        yield
    finally:
        argparse._ = original


class _Analizador(argparse.ArgumentParser):
    """Un error de uso sale por la salida estándar, como los demás mensajes, y termina con código 2."""

    def error(self, message):
        raise ErrorDeUso(f"{message}. Mira {self.prog} --help.")


def _version():
    try:
        return version_de("colibri")
    except PackageNotFoundError:
        return "desconocida"


def analizador():
    p = _Analizador(prog="colibri", description="Trayectorias de colibríes en video.", epilog=AYUDA,
                    formatter_class=argparse.RawDescriptionHelpFormatter, color=False)
    p.add_argument("--version", action="version",
                   version=f"colibri {_version()}")
    ordenes = p.add_subparsers(dest="orden", metavar="ORDEN", parser_class=_Analizador)
    pr = ordenes.add_parser("procesar", help="procesa videos: la 2D y, con --regiones, la 3D", epilog=AYUDA,
                            formatter_class=argparse.RawDescriptionHelpFormatter, color=False)
    pr.add_argument("entradas", nargs="+", metavar="ENTRADA",
                    help="videos, carpetas con videos o enlaces que empiezan por https://")
    pr.add_argument("--regiones", metavar="ARCHIVO", help="el archivo de regiones; sin él, solo la 2D")
    pr.add_argument("--detector", metavar="NOMBRE", help="un detector publicado (colibri detectores); por defecto, el "
                                                         "vigente")
    pr.add_argument("--salida", metavar="CARPETA", help="la carpeta de salidas: la ejecución va en "
                                                        "CARPETA/ejecuciones/ y la caché en CARPETA/_cache/; por "
                                                        "defecto, la de config.yaml")
    pr.add_argument("--config", metavar="ARCHIVO", help="otro archivo de configuración; por defecto, config.yaml")
    pr.add_argument("--metodo", choices=("salientes", "uniforme"), help="cómo se eligen los puntos clave")
    pr.add_argument("--puntos", type=int, metavar="N", help="cuántos puntos clave por video (7 en config.yaml)")
    prof = config.CFG["profundidad"] or {}   # con el config.yaml de una versión anterior, sin lista de modelos
    modelos = f": {', '.join(prof['modelos'])}; por defecto, {prof.get('modelo')}" if prof.get("modelos") else ""
    pr.add_argument("--profundidad", metavar="MODELO", help=f"el modelo de la profundidad, experimental{modelos}")
    pr.add_argument("--sin-profundidad", action="store_true", help="solo la 2D, aunque haya regiones")
    # --registro: un registro de prueba (colibri.registro)
    pr.add_argument("--registro", metavar="CARPETA", help=argparse.SUPPRESS)
    de = ordenes.add_parser("detectores", help="lista los detectores publicados y marca el vigente", color=False)
    de.add_argument("--registro", metavar="CARPETA", help=argparse.SUPPRESS)
    return p


def main(argv=None):
    """La orden `colibri`. Devuelve su código de salida."""
    for flujo_de_texto in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            flujo_de_texto.reconfigure(encoding="utf-8")
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        with _en_espanol():
            args = analizador().parse_args(argv)
        if args.orden is None:
            with _en_espanol():
                analizador().print_help()
            return 2
        if args.orden == "detectores":
            return _detectores(args)
        return _procesar(args)
    except (ErrorDeUso, registro.ErrorDeRegistro) as e:
        print(f"✗ {e}")
        if argv[:1] != ["detectores"]:
            print("ejecucion=")             # la última línea de procesar, vacía: no se abrió ninguna ejecución
        return 2
