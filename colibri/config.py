"""Lee config.yaml de la raíz del repositorio y resuelve las carpetas.

La herramienta no lee .env: no necesita credenciales de ningún servicio."""
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
CARPETAS = {k: RAIZ / v for k, v in CFG["carpetas"].items()}
DETECTOR = RAIZ / CFG["detector"]
CONFIG_ORIGINAL = "https://github.com/LordO54/colibri-trayectorias/blob/main/config.yaml"


def modelo_de_profundidad(prof, modelo=None):
    """(nombre, definición) del modelo de profundidad `modelo`, o del de por defecto, de la sección `profundidad` de la
    configuración. Si no lo ofrece, un ValueError con los que hay. Si la sección es la de una versión anterior, que
    tenía otra forma (un solo modelo), un ValueError que dice qué copiar. Está aquí, y no con lo que prepara los
    modelos, para que la orden la use sin cargar nada pesado."""
    prof = prof or {}
    modelos, nombre = prof.get("modelos"), modelo or prof.get("modelo")
    if not modelos or not nombre:
        raise ValueError("Tu archivo de configuración es de una versión anterior de la herramienta, y con él no se "
                         f"puede calcular la 3D. Abre el config.yaml de esta versión ({CONFIG_ORIGINAL}), copia la "
                         "parte que empieza por «profundidad:» y ponla en tu archivo, en lugar de la que tienes.")
    if nombre not in modelos:
        raise ValueError(f"No hay ningún modelo de profundidad llamado «{nombre}». Los que hay, todos experimentales, "
                         f"son: {', '.join(modelos)}.")
    return nombre, modelos[nombre]
