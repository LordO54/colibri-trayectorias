"""Caché de cálculo (contrato IC-2): detecciones, cortes de escena y mapas de profundidad, guardados por la huella de lo
que entra en cada cálculo (RD-02). Vive fuera de las ejecuciones y se puede borrar entera: se recalcula.

Cada entrada es una carpeta <raíz>/<tipo>/<clave>/ con sus archivos de datos y un clave.json que dice de qué salen. Se
escribe en una carpeta temporal que se renombra al terminar, así que una entrada está entera o no está."""
import hashlib
import json
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path

CONTRATO, VERSION = "IC-2", "1.4"        # 1.2 (S19-04), el aviso profundidad_sin_gpu; 1.3 (S20-06), el lector;
                                         # 1.4 (S22-04), error_forma_pct en el resumen
MAYOR = VERSION.split(".")[0]
TIPOS = ("detecciones", "cortes", "profundidad")


def huella_objeto(objeto) -> str:
    """La huella de un objeto (regla 6 de IC-2): sha256 de su JSON canónico. No depende del orden de las claves."""
    texto = json.dumps(objeto, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(texto.encode("utf-8")).hexdigest()


def huella_archivo(ruta) -> str:
    """La huella de un archivo (regla 6 de IC-2), como «sha256:<64 hex>», leída por bloques."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return f"sha256:{h.hexdigest()}"


def clave(tipo, entrada) -> str:
    """Los 16 primeros caracteres hexadecimales de la huella de {tipo, version_mayor, entrada} (IC-2)."""
    if tipo not in TIPOS:
        raise ValueError(f"Tipo de caché desconocido: {tipo}. Los tipos son {', '.join(TIPOS)}.")
    return huella_objeto({"tipo": tipo, "version_mayor": int(MAYOR), "entrada": entrada})[7:23]


def ahora() -> str:
    """La fecha y la hora locales con su desfase, con precisión de segundos (regla 7 de IC-2)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Cache:
    """La caché de una carpeta de salidas: <salidas>/_cache/."""

    def __init__(self, raiz):
        self.raiz = Path(raiz)

    def carpeta(self, tipo, entrada) -> Path:
        return self.raiz / tipo / clave(tipo, entrada)

    def buscar(self, tipo, entrada):
        """La carpeta de la entrada, si existe y su clave.json dice que sale de `entrada`. Si no, None: una entrada
        estropeada, de otra versión mayor o con la misma clave por casualidad se trata como ausente (IC-2)."""
        carpeta = self.carpeta(tipo, entrada)
        try:
            d = json.loads((carpeta / "clave.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        coincide = (isinstance(d, dict) and d.get("contrato") == CONTRATO
                    and str(d.get("version", "")).split(".")[0] == MAYOR
                    and d.get("tipo") == tipo and d.get("clave") == carpeta.name
                    and huella_objeto(d.get("entrada")) == huella_objeto(entrada)
                    and bool(d.get("archivos")) and all((carpeta / a).is_file() for a in d["archivos"]))
        return carpeta if coincide else None

    def guardar(self, tipo, entrada, escribir) -> Path:
        """Calcula una entrada con escribir(carpeta_temporal), que deja ahí sus archivos, y la publica entera. Si
        escribir falla o se interrumpe, no queda ni la entrada ni la carpeta temporal. Devuelve la carpeta de la entrada."""
        final = self.carpeta(tipo, entrada)
        temporal = final.parent / f"_tmp_{final.name}_{uuid.uuid4().hex[:8]}"
        temporal.mkdir(parents=True)
        try:
            escribir(temporal)
            archivos = sorted(p.name for p in temporal.iterdir() if p.is_file())
            if not archivos:
                raise ValueError(f"El cálculo de {tipo} no escribió ningún archivo en la caché.")
            d = dict(contrato=CONTRATO, version=VERSION, tipo=tipo, clave=final.name, entrada=entrada, creada=ahora(),
                     archivos=archivos)
            (temporal / "clave.json").write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
            if final.exists():
                if self.buscar(tipo, entrada) is not None:     # otro proceso la publicó mientras tanto: vale la suya
                    shutil.rmtree(temporal)
                    return final
                shutil.rmtree(final)                           # una entrada que no coincide se sustituye
            os.rename(temporal, final)
        except BaseException:
            shutil.rmtree(temporal, ignore_errors=True)
            raise
        return final
