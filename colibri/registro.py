"""Los detectores: los publicados en modelos/ y los de un registro de prueba.

La herramienta solo usa detectores publicados, cada uno con su ficha. Lo publicado es lo que hay en
`modelos/<nombre>/best.pt`.

Un **registro de prueba** es una carpeta con su `catalogo.json`, los pesos y la ficha de cada detector. Sirve para probar
un detector nuevo con la misma herramienta que se va a usar, antes de publicarlo, sin cargar pesos sueltos: la orden
sigue su regla de siempre, detectores solo de un registro y con su huella comprobada (`--registro`).

Este módulo es ligero a propósito: no importa OpenCV ni PyTorch, para que `colibri detectores` responda enseguida.
"""
import json
from pathlib import Path

from .cache import huella_archivo

CONTRATO, VERSION = "IC-1", "1.0"        # el formato del catálogo, y su versión
MAYOR = VERSION.split(".")[0]


class ErrorDeRegistro(ValueError):
    """Un detector que no se puede usar: no está en el registro, o su catálogo, su ficha o sus pesos no son válidos.
    La línea de comandos termina con código 2, sin procesar nada."""


def publicados(carpeta):
    """Los nombres de los detectores publicados en un registro sin catálogo: las carpetas con su best.pt."""
    return sorted(p.parent.name for p in Path(carpeta).glob("*/best.pt"))


def leer_catalogo(carpeta):
    """El catálogo de un registro de prueba. Comprueba solo lo que hace falta para leerlo: que sea un catálogo, y de la
    versión mayor que esta herramienta conoce. Los campos de una versión menor más alta que no conoce, los ignora."""
    carpeta = Path(carpeta)
    ruta = carpeta / "catalogo.json"
    if not carpeta.is_dir():
        raise ErrorDeRegistro(f"No existe la carpeta del registro de prueba {carpeta}.")
    if not ruta.is_file():
        raise ErrorDeRegistro(f"Falta {ruta}. Un registro de prueba es una carpeta con su catalogo.json, los pesos "
                              "y la ficha de cada detector.")
    try:
        catalogo = json.loads(ruta.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ErrorDeRegistro(f"{ruta} no es un JSON válido ({e}).") from None
    if not isinstance(catalogo, dict) or catalogo.get("contrato") != CONTRATO:
        raise ErrorDeRegistro(f"{ruta} no es un catálogo de detectores: le falta el campo \"contrato\" con el valor "
                              f"\"{CONTRATO}\".")
    version = catalogo.get("version")
    if not isinstance(version, str) or version.split(".")[0] != MAYOR:
        raise ErrorDeRegistro(f"El catálogo de {carpeta} es de otra versión del formato ({version}), y esta versión de la "
                              f"herramienta lee la {MAYOR}. Actualiza la herramienta, o arma el registro con la "
                              f"versión {VERSION}.")
    return catalogo


def _dentro(carpeta, relativa, que, nombre):
    """Una ruta del catálogo, relativa a la carpeta del registro y sin salir de ella (regla 8 de §3.1.5)."""
    if not isinstance(relativa, str) or not relativa:
        raise ErrorDeRegistro(f"El catálogo no dice dónde está {que} del detector «{nombre}».")
    ruta = (carpeta / relativa).resolve()
    if not ruta.is_relative_to(carpeta.resolve()) or Path(relativa).is_absolute():
        raise ErrorDeRegistro(f"{que.capitalize()} del detector «{nombre}» ({relativa}) está fuera del registro de "
                              "prueba. Sus rutas son relativas a su carpeta, sin «..».")
    return ruta


def detector_de_registro(carpeta, nombre=None):
    """(ruta de los pesos, nombre) de un detector de un registro de prueba: el que se pide, o el `vigente` del catálogo.
    Tiene que estar «publicado», con su ficha y con los pesos de la huella del catálogo."""
    carpeta = Path(carpeta)
    catalogo = leer_catalogo(carpeta)
    detectores = {d.get("nombre"): d for d in catalogo.get("detectores") or [] if isinstance(d, dict)}
    nombre = nombre or catalogo.get("vigente")
    if nombre not in detectores:
        raise ErrorDeRegistro(f"El detector «{nombre}» no está en el catálogo de {carpeta}. Los que hay son: "
                              f"{', '.join(sorted(str(n) for n in detectores)) or 'ninguno'}.")
    d = detectores[nombre]
    if d.get("estado") != "publicado":
        motivo = f" ({d['motivo_retiro']})" if d.get("motivo_retiro") else ""
        raise ErrorDeRegistro(f"El detector «{nombre}» está {d.get('estado', 'sin estado')} en el catálogo{motivo}. "
                              "Solo se usan los publicados.")
    pesos = d.get("pesos") if isinstance(d.get("pesos"), dict) else {}
    ruta = _dentro(carpeta, pesos.get("ruta"), "los pesos", nombre)
    ficha = _dentro(carpeta, d.get("ficha"), "la ficha", nombre)
    if not ficha.is_file():
        raise ErrorDeRegistro(f"Falta la ficha del detector «{nombre}» ({d['ficha']}). Un detector se usa junto con su "
                              "ficha.")
    if not ruta.is_file():
        raise ErrorDeRegistro(f"Faltan los pesos del detector «{nombre}» ({pesos['ruta']}).")
    real = huella_archivo(ruta)
    if real != pesos.get("huella"):
        raise ErrorDeRegistro(f"Los pesos de «{nombre}» no son los del catálogo: su huella es {real} y el catálogo "
                              f"dice {pesos.get('huella')}. Vuelve a copiarlos, o corrige el catálogo.")
    return ruta, nombre
