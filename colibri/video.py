"""El lector de video (componente «Ingesta de video»; A-15, RD-14). Es el único módulo que abre un video para leer sus
cuadros: lo usan la detección, los cortes de escena, la profundidad y las figuras.

    with abrir(ruta) as video:
        video.ancho, video.alto, video.fps, video.cuadros
        for i, t_ms, cuadro in video:      # en orden de presentación; cuadro: BGR, uint8, (alto, ancho, 3)
            ...
        video.cuadro(i)                    # el cuadro i, el mismo que da la lectura en orden; None si no existe

Por qué así (S20, H6 y A-15). De un archivo a un cuadro hay tres pasos: separar los paquetes del contenedor,
decodificarlos a YUV y convertir el YUV a BGR. Los dos primeros los fija la norma de cada códec, y dan lo mismo en
Windows y en Linux. El tercero necesita una matriz de color, y cada versión de FFmpeg elegía una distinta cuando no se
le decía: es la no conformidad 14. Aquí la matriz se indica siempre, MATRIZ, y la conversión la hace el FFmpeg que trae
PyAV, la misma versión en los dos sistemas. Con BT.601, los cuadros son, bit a bit, los que daba OpenCV 5.0 en Windows,
que es con lo que se hizo la investigación y se entrenó el detector vigente (S20-03).

`identidad()` dice qué lector se usó y la huella de los cuadros que da con el video de referencia, que va en
colibri/datos/. Es el identificador de la configuración del lector (SEH 6.5.1.2.2): si otro sistema o otra versión
decodifican distinto, la huella cambia aunque el lock diga lo mismo. Va en la procedencia y en las claves de la caché
(IC-2 1.3), y la prueba tests/unitarias/test_lector.py la fija.
"""
import hashlib
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
from av.video.reformatter import Colorspace

# La matriz con que se pasa de YUV a BGR (S20-03): BT.601, como OpenCV 5.0 en Windows. El rango es el que declara el
# video. Es un parámetro interno, no una opción del analista; con el catálogo (US-09.7), la dirá cada detector.
MATRIZ = "bt601"
_COLORSPACE = {"bt601": Colorspace.ITU601, "bt709": Colorspace.ITU709}
REFERENCIA = Path(__file__).parent / "datos" / "referencia_lector.mp4"
_ADELANTE = 60       # para un cuadro hasta 60 más allá del último leído, se sigue decodificando en lugar de saltar


class NoSeAbre(OSError):
    """El archivo no se puede abrir como video (SR-F-03)."""


class Video:
    """Un video abierto para leer sus cuadros. Se usa con `abrir`, mejor dentro de un `with`."""

    def __init__(self, ruta, matriz=MATRIZ):
        self.ruta, self.matriz = Path(ruta), matriz
        try:
            self._c = av.open(str(self.ruta))
        except (av.FFmpegError, OSError, ValueError) as e:
            raise NoSeAbre(f"No se puede abrir {self.ruta.name} como video ({e})") from e
        try:
            if not self._c.streams.video:
                raise NoSeAbre(f"{self.ruta.name} no tiene video")
            self._s = self._c.streams.video[0]
            self._s.thread_type = "AUTO"
            # El tiempo de presentación de cada cuadro, en orden: el cuadro i es el i-ésimo. Se demultiplexa, sin
            # decodificar, así que es rápido.
            self._pts = sorted(p.pts for p in self._c.demux(self._s) if p.pts is not None)
            if not self._pts:
                raise NoSeAbre(f"{self.ruta.name} no tiene cuadros")
            self.cuadros = len(self._pts)
            tasa = self._s.average_rate or self._s.guessed_rate
            self.fps = float(tasa) if tasa else 0.0
            self._tb = float(self._s.time_base)
            self._dec, self._ultimo = None, None
            primero = self.cuadro(0)              # el ancho y el alto, ya girados, como OpenCV (H9 de S20)
            if primero is None:
                raise NoSeAbre(f"No se puede decodificar {self.ruta.name}")
            self.alto, self.ancho = primero.shape[:2]
        except NoSeAbre:
            self._c.close()
            raise
        except av.FFmpegError as e:
            self._c.close()
            raise NoSeAbre(f"No se puede leer {self.ruta.name} como video ({e})") from e

    def _bgr(self, f):
        """BGR de 8 bits con la matriz indicada y el rango del video; girado según la metadata, como OpenCV 5.0, que
        gira los videos de teléfono grabados en vertical (CAP_PROP_ORIENTATION_AUTO)."""
        b = f.reformat(format="bgr24", src_colorspace=_COLORSPACE[self.matriz]).to_ndarray()
        k = (int(round(f.rotation / 90)) % 4) if f.rotation else 0
        return np.ascontiguousarray(np.rot90(b, k)) if k else b

    def _t_ms(self, pts):
        return (pts - self._pts[0]) * self._tb * 1000

    def __iter__(self):
        """(i, t_ms, cuadro) de cada cuadro, en orden de presentación. t_ms: milisegundos desde el primer cuadro."""
        with av.open(str(self.ruta)) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            for i, f in enumerate(c.decode(s)):
                t_ms = self._t_ms(f.pts) if f.pts is not None else 1000 * i / (self.fps or 1)
                yield i, t_ms, self._bgr(f)

    def cuadro(self, i):
        """El cuadro i (desde 0), el mismo que da la lectura en orden; None si no existe. Salta al cuadro clave anterior
        y decodifica hasta el tiempo del cuadro i; si i está poco más adelante que el último leído, sigue sin saltar."""
        i = int(i)
        if not 0 <= i < self.cuadros:
            return None
        objetivo = self._pts[i]
        if self._ultimo is None or not (self._ultimo < i <= self._ultimo + _ADELANTE):
            self._c.seek(objetivo, stream=self._s, backward=True, any_frame=False)
            self._dec = self._c.decode(self._s)
        for f in self._dec:
            if f.pts is None or f.pts < objetivo:
                continue
            if f.pts != objetivo:
                raise RuntimeError(f"{self.ruta.name}: no se encontró el cuadro {i} (tiempo {objetivo}, llegó {f.pts})")
            self._ultimo = i
            return self._bgr(f)
        self._ultimo = None
        return None

    def close(self):
        self._c.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def abrir(ruta, matriz=MATRIZ):
    """El video de `ruta`, listo para leer sus cuadros. Si no se puede abrir, NoSeAbre."""
    return Video(ruta, matriz)


@lru_cache(maxsize=None)
def identidad(matriz=MATRIZ):
    """Qué lector se usa y la huella de los cuadros que da con el video de referencia (IC-2 1.3, RD-14). Se calcula
    una vez por proceso: el video de referencia tiene 30 cuadros de 160 × 120."""
    h = hashlib.sha256()
    with abrir(REFERENCIA, matriz) as v:
        for _, _, cuadro in v:
            h.update(cuadro.tobytes())
    return {"nombre": "pyav", "version": av.__version__, "ffmpeg": av.ffmpeg_version_info, "matriz": matriz,
            "huella_cuadros": f"sha256:{h.hexdigest()}"}
