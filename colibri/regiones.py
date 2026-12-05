"""Las regiones de la 3D, la flor y el fondo: la regla de un rectángulo, la misma en la orden y en el notebook.

Hasta S25 solo la comprobaba la orden (IC-5). En el notebook, un rectángulo al revés llegaba a la profundidad y fallaba
con un error que no decía qué corregir (US-10.3, DR-1; SR-F-28). Este módulo no importa nada pesado, para que la orden
pueda usarlo antes de elegir el backend de matplotlib.
"""
from numbers import Real


class RegionNoValida(ValueError):
    """Una región de la 3D mal escrita. El mensaje dice qué corregir (SR-F-28)."""


def comprobar_rectangulo(valor, nombre, region):
    """Un rectángulo (x0, y0, x1, y1) de 0 a 1, con x0 < x1 e y0 < y1. Devuelve la tupla de floats, o lanza
    RegionNoValida con qué corregir. Admite una lista (la del archivo de regiones) o una tupla (la del notebook)."""
    donde = f"La región «{region}» del video «{nombre}»"
    if valor is None:
        raise RegionNoValida(f"Al video «{nombre}» le falta la región «{region}». Cada video necesita flor y fondo.")
    numeros = isinstance(valor, (list, tuple)) and all(isinstance(x, Real) and not isinstance(x, bool) for x in valor)
    if not numeros or len(valor) != 4:
        raise RegionNoValida(f"{donde} tiene que ser cuatro números: x0, y0, x1, y1.")
    if not all(0 <= x <= 1 for x in valor):
        raise RegionNoValida(f"{donde} tiene valores fuera de 0 a 1: {list(valor)}. Van en fracciones del cuadro, las de "
                             "la rejilla.")
    x0, y0, x1, y1 = valor
    if not (x0 < x1 and y0 < y1):
        raise RegionNoValida(f"{donde} está al revés o vacía: {list(valor)}. Tiene que ser x0 < x1 e y0 < y1: primero la "
                             "esquina de arriba a la izquierda y después la de abajo a la derecha. En la rejilla, y crece "
                             "hacia abajo.")
    return tuple(float(x) for x in valor)


def comprobar_regiones(regiones):
    """Las regiones de varios videos, {nombre: {"flor": rectángulo, "fondo": rectángulo}}. Devuelve las mismas regiones,
    con los rectángulos como tuplas de floats, o lanza RegionNoValida con la primera que está mal."""
    salida = {}
    for nombre, r in regiones.items():
        if not isinstance(r, dict):
            raise RegionNoValida(f"El video «{nombre}» necesita sus dos regiones, así: "
                                 "{\"flor\": (x0, y0, x1, y1), \"fondo\": (x0, y0, x1, y1)}.")
        salida[nombre] = {k: comprobar_rectangulo(r.get(k), nombre, k) for k in ("flor", "fondo")}
    return salida
