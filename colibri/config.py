"""Lee config.yaml de la raíz del repositorio y resuelve las carpetas.

La herramienta no lee .env: no necesita credenciales de ningún servicio."""
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
CARPETAS = {k: RAIZ / v for k, v in CFG["carpetas"].items()}
DETECTOR = RAIZ / CFG["detector"]
