"""Construye la imagen de contenedor de colibri-trayectorias y hace su prueba de humo.

Uso, desde la raíz del repositorio, con Docker en marcha y conexión (la construcción descarga la base, las ruedas del
lock y Video Depth Anything):

    uv run python imagen/construir.py [--etiqueta colibri:dev]

La imagen no lleva .git, así que este guion le pasa su procedencia: la versión, el commit y si había cambios sin commit,
calculados con la misma función que la procedencia de cada ejecución, y el detector vigente con su huella. La imagen
los guarda en sus etiquetas (las lee `docker inspect`) y en /app/imagen.json (las lee la herramienta).

Después de construirla, la prueba de humo, para saber que la imagen quedó entera y lista: `--version` y `detectores`
tienen que responder, el detector que lista la imagen tiene que tener la huella del vigente, y el lector de video tiene
que dar en la imagen los mismos cuadros que en este equipo.
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
from colibri import config                      # noqa: E402
from colibri.cache import huella_archivo        # noqa: E402
from colibri.ejecuciones import _sistema        # noqa: E402


def argumentos_de_construccion():
    """Los --build-arg de la imagen: su procedencia."""
    sistema = _sistema()
    detector = config.RAIZ / config.CFG["detector"]
    cambios = sistema["cambios_sin_commit"]
    return {
        "COMMIT": sistema["commit"] or "",
        "CAMBIOS_SIN_COMMIT": "" if cambios is None else str(cambios).lower(),
        "VERSION": sistema["version"],
        "DETECTOR": detector.parent.name,
        "HUELLA_DETECTOR": huella_archivo(detector),
        "CREADA": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--etiqueta", default="colibri:dev", help="el nombre de la imagen (por defecto, colibri:dev)")
    a.add_argument("--contexto", type=Path, default=config.RAIZ,
                   help="la carpeta que se envía a Docker (por defecto, este repositorio). Sirve para construir "
                        "desde una copia con los bytes exactos de un commit, sin la conversión de finales de línea de "
                        "git en Windows: así el mismo commit da siempre la misma imagen")
    args = a.parse_args(argv)
    arg = argumentos_de_construccion()
    if arg["CAMBIOS_SIN_COMMIT"] == "true":
        print("! Hay cambios sin commit en colibri/, pyproject.toml o uv.lock: la imagen lo dirá en su procedencia.")
    argumentos = [x for k, v in arg.items() for x in ("--build-arg", f"{k}={v}")]
    # La imagen que se usa es la etapa «imagen» del Dockerfile
    orden = ["docker", "build", "--target", "imagen", "-t", args.etiqueta, *argumentos, "."]
    print(" ".join(orden), flush=True)
    subprocess.run(orden, cwd=args.contexto, check=True)

    print("\nPrueba de humo:", flush=True)
    version = subprocess.run(["docker", "run", "--rm", args.etiqueta, "--version"], capture_output=True, text=True,
                             encoding="utf-8", check=True).stdout.strip()
    detectores = subprocess.run(["docker", "run", "--rm", args.etiqueta, "detectores"], capture_output=True, text=True,
                                encoding="utf-8", check=True).stdout
    print(version)
    print(detectores, end="")
    # El lector de video da dentro de la imagen, que es Linux, los mismos cuadros que en este equipo
    lector = subprocess.run(["docker", "run", "--rm", "--entrypoint", "python", args.etiqueta, "-c",
                             "from colibri.video import identidad; print(identidad()['huella_cuadros'])"],
                            capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
    from colibri.video import identidad
    print(f"lector de video: {lector} en la imagen; {identidad()['huella_cuadros']} en este equipo")
    bien = (version.startswith(f"colibri {arg['VERSION']}")
            and f"* {arg['DETECTOR']}  {arg['HUELLA_DETECTOR']}" in detectores)
    bien = bien and lector == identidad()["huella_cuadros"]
    print("✓ la prueba de humo pasa" if bien else "✗ la prueba de humo no pasa")
    return 0 if bien else 1


if __name__ == "__main__":
    for flujo_de_texto in (sys.stdout, sys.stderr):
        flujo_de_texto.reconfigure(encoding="utf-8")
    raise SystemExit(main())
