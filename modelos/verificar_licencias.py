"""Comprueba el registro de licencias de los datos del detector (TR-C-02 y TR-C-05). Uso, desde la raíz del repositorio:

    python modelos/verificar_licencias.py

Para cada video de YouTube de `licencias.csv`, vuelve a leer su licencia en los metadatos públicos con yt-dlp, sin
descargar el video, y la compara con la columna `licencia_en_origen`. Comprueba también que cada fuente tiene un estado
válido. Termina con código 1 si algo no coincide o si alguna fuente está en incumplimiento, así que se puede usar como
gate antes de publicar. Necesita conexión a internet.
"""
import csv
import subprocess
import sys
from collections import Counter
from pathlib import Path

REGISTRO = Path(__file__).with_name("licencias.csv")
ESTADOS = {"aceptada", "aceptada con riesgo", "excluida", "incumplimiento"}
NO_DISPONIBLE = "no disponible"


def licencia_youtube(url):
    """La licencia que declara YouTube para el video, o «no disponible» si el video ya no existe."""
    r = subprocess.run([sys.executable, "-m", "yt_dlp", "--skip-download", "--no-warnings", "--print", "%(license)s",
                        url], capture_output=True, text=True, encoding="utf-8", timeout=120)
    return r.stdout.strip() if r.returncode == 0 else NO_DISPONIBLE


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    filas = list(csv.DictReader(REGISTRO.open(encoding="utf-8")))
    errores = 0
    for f in filas:
        if f["estado"] not in ESTADOS:
            print(f"✗ {f['fuente']}: estado «{f['estado']}» no es uno de {sorted(ESTADOS)}")
            errores += 1
        elif "youtube.com" in f["url"]:
            leida = licencia_youtube(f["url"])
            ok = leida == f["licencia_en_origen"]
            errores += not ok
            print(f"{'✓' if ok else '✗'} {f['fuente']}: {leida}" + ("" if ok else f" (registrada: {f['licencia_en_origen']})"))
        else:
            print(f"· {f['fuente']}: {f['licencia']} (no se comprueba en línea)")
    estados = Counter(f["estado"] for f in filas)
    print("Estados:", ", ".join(f"{n} {e}" for e, n in estados.most_common()))
    if errores:
        print(f"✗ {errores} diferencias con el registro")
    else:
        print("✓ El registro coincide con las fuentes.")
    if estados["incumplimiento"]:
        print(f"✗ {estados['incumplimiento']} fuentes en incumplimiento: no se puede publicar hasta resolverlas (MOP-18)")
    sys.exit(1 if errores or estados["incumplimiento"] else 0)


if __name__ == "__main__":
    main()
