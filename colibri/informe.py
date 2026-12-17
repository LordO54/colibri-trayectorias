"""El informe de una ejecución: un solo HTML con sus tablas, sus figuras y la explicación de cada salida. Es para
mirar, como las figuras: no es parte del formato de las ejecuciones, y nadie lo lee con un programa.

Lo escribe `Ejecucion.cerrar`, así que lo dan el notebook, la orden y la imagen. Lee solo lo que ya está en la carpeta
de la ejecución. No carga nada de fuera del archivo: las figuras van dentro, en JPG, para que se abra en un navegador
sin servidor ni conexión, como la escena 3D, y se pueda enviar solo. El enlace a la escena 3D es la excepción: es otro
archivo de la carpeta.
"""
import base64
import html
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ANCHO_MAX = 1280          # las figuras, recodificadas en JPG a este ancho como mucho: unos 150 KB cada una
CALIDAD_JPG = 85

# Lo que dice cada columna, en las palabras del README y del notebook.
RESUMEN = {
    "video": "El nombre del video en la herramienta, que es también el de su carpeta.",
    "detector": "El detector que lo procesó.",
    "duracion_s": "Cuánto dura el video, en segundos.",
    "segmentos": "Tramos separados de la trayectoria. Muchos indican salidas de cuadro o detecciones perdidas.",
    "tiempo_con_ave_s": "Segundos del video con una posición del ave en la trayectoria, vista o rellenada en un "
                        "puente.",
    "pct_con_ave": "Porcentaje de cuadros con una posición del ave, vista o rellenada en un puente. Si es 0 o muy "
                   "bajo, el detector no encuentra el ave en ese video.",
    "confianza_mediana": "Cuánto confía el detector, de 0 a 1, en los cuadros en que vio el ave (la mediana).",
    "listo": "True si el video tiene trayectoria y puntos clave.",
    "puentes": "Tramos cortos en los que el detector no vio el ave: la herramienta los rellena con una línea recta "
               "entre los dos cuadros con ave que los rodean. Salen en discontinua en la figura del recorrido.",
    "puentes_largos": "Puentes que cruzan mucha distancia. Comprueba que no estén uniendo dos visitas distintas.",
    "error_medio_px": "Distancia media entre el recorrido y la curva de los puntos clave, en píxeles. Cuanto menor, "
                      "mejor resume la curva el recorrido.",
    "error_forma_pct": "Esa misma distancia, en % de la diagonal del recorrido. Por debajo del 10 %, la curva resume "
                       "bien el recorrido.",
}
PUNTOS = {
    "punto": "El número del punto clave, desde 1, en el orden del recorrido.",
    "frame": "El cuadro del punto, desde 0. Un punto clave es siempre un cuadro en el que se vio el ave.",
    "t_s": "Su tiempo, en segundos.",
    "segment_id": "El tramo de la trayectoria en que está.",
    "x_px": "Su posición horizontal, en píxeles.",
    "y_px": "Su posición vertical, en píxeles, desde arriba.",
    "x_norm": "La posición horizontal, en fracción del cuadro: de 0 (izquierda) a 1 (derecha).",
    "y_norm": "La posición vertical, en fracción del cuadro: de 0 (arriba) a 1 (abajo).",
    "es_puente_corregido": "True si el punto caía en un puente y se movió al cuadro observado más cercano.",
    "hueco_antes": "True si la curva se corta justo antes de este punto, porque el punto anterior está en otro tramo.",
}
CONTROL_3D = {
    "forma_supera_ruido": "True si la diferencia de profundidad entre los puntos es mayor que la variación entre "
                          "cuadros vecinos: la forma en z tiene alguna señal. Con False, no la interpretes.",
}
ARCHIVOS = {
    "informe.html": "Este informe.",
    "procedencia.json": "De dónde sale todo: la versión de la herramienta, el detector, la configuración y cada video.",
    "resumen.csv": "El resumen, una fila por video (arriba).",
    "control_3d.csv": "El control de la profundidad, una fila por video con 3D.",
    "trayectoria.csv": "Dónde está el ave en cada cuadro. Las filas con es_puente = True no se vieron: son un puente.",
    "trayectoria.png": "El recorrido, dibujado sobre el video; los puentes, en discontinua.",
    "puntos.csv": "Los puntos clave (arriba, en su tabla).",
    "puntos.png": "La curva de los puntos clave, sola.",
    "puntos_sobre_video.png": "La curva de los puntos clave, sobre un cuadro del video.",
    "rejilla.jpg": "Un cuadro del video con una rejilla de 0 a 1, para escribir las regiones de la 3D.",
    "regiones.jpg": "Las regiones de la 3D que se usaron: la flor, en verde, y el fondo, en azul.",
    "puntos_3d.csv": "La profundidad relativa de cada punto clave: 0, a la altura de la flor; 1, a la del fondo.",
    "trayectoria_3d.html": "La curva 3D, para girarla en el navegador.",
    "trayectoria_3d.jpg": "La curva 3D, en una imagen.",
    "revision_3d.jpg": "El recorte de cada punto clave con su valor de profundidad, para comprobarlo a ojo.",
}

ESTILO = """
body { font-family: system-ui, "Segoe UI", sans-serif; max-width: 1100px; margin: 2em auto; padding: 0 1em;
       color: #222; line-height: 1.45; }
h1 { font-size: 1.6em; } h2 { margin-top: 2em; border-bottom: 2px solid #ddd; padding-bottom: .2em; }
table { border-collapse: collapse; margin: .6em 0 1em; font-size: .92em; }
th, td { border: 1px solid #ccc; padding: .25em .55em; text-align: left; vertical-align: top; }
th { background: #f2f2f2; } figure { margin: 1em 0; } figcaption { color: #555; font-size: .9em; }
img { max-width: 100%; border: 1px solid #ddd; } dt { font-family: monospace; font-weight: bold; margin-top: .4em; }
dd { margin-left: 1.5em; } .aviso { background: #fff4e5; border-left: 4px solid #f0a020; padding: .4em .8em; }
.fallo { background: #fdecea; border-left: 4px solid #d33; padding: .4em .8em; } code { background: #f4f4f4; }
"""


def escribir_informe(carpeta):
    """Escribe <carpeta>/informe.html con lo que hay en la carpeta de una ejecución y devuelve su ruta."""
    carpeta = Path(carpeta)
    p = json.loads((carpeta / "procedencia.json").read_text(encoding="utf-8"))
    resumen = _leer_csv(carpeta / "resumen.csv")
    control = _leer_csv(carpeta / "control_3d.csv")
    experimental = _experimental(p.get("profundidad"))
    partes = [_cabecera(p), _como_leer(), "<h2>Resumen</h2>",
              _tabla(resumen) if resumen is not None else "<p>No hay resumen.</p>",
              _explicaciones(RESUMEN, resumen)]
    for v in p["videos"]:
        partes.append(_video(carpeta, v, control, experimental))
    partes.append(_archivos(carpeta))
    cuerpo = "\n".join(partes)
    texto = (f'<!DOCTYPE html>\n<html lang="es">\n<head>\n<meta charset="utf-8">\n'
             f'<title>Ejecución {_e(p["ejecucion"])}</title>\n<style>{ESTILO}</style>\n</head>\n<body>\n{cuerpo}\n'
             "</body>\n</html>\n")
    ruta = carpeta / "informe.html"
    ruta.write_text(texto, encoding="utf-8")
    return ruta


def _cabecera(p):
    s, d = p["sistema"], p["detector"]
    commit = ((s.get("commit") or "desconocido")[:12]
              + (" con cambios sin commit" if s.get("cambios_sin_commit") else ""))
    filas = [("Inicio", p["inicio"]), ("Fin", p.get("fin") or "—"), ("Estado", p["estado"]),
             ("Forma de uso", p["forma_de_uso"]), ("Detector", f'{d["nombre"]} ({d["huella"][:19]}…), registro '
                                                                f'{d["registro"]}'),
             ("Versión de la herramienta", f'{s.get("version", "—")}, commit {commit}'),
             ("Configuración", p["configuracion"]["huella"][:19] + "…")]
    if p.get("profundidad"):
        filas.append(("Profundidad", f'{p["profundidad"].get("nombre") or p["profundidad"]["modelo"]}, experimental'))
    partes = [f'<h1>Ejecución {_e(p["ejecucion"])}</h1>',
              "<table>" + "".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in filas) + "</table>"]
    for a in p.get("avisos", []):
        partes.append(f'<p class="aviso"><b>Aviso ({_e(a.get("tipo"))}, {_e(a.get("video"))}):</b> '
                      f'{_e(a.get("mensaje"))}</p>')
    for o in p.get("omitidos", []):
        partes.append(f'<p class="fallo"><b>No se pudo abrir {_e(o.get("archivo"))}:</b> {_e(o.get("mensaje"))}</p>')
    return "\n".join(partes)


def _como_leer():
    return """<h2>Cómo leer este informe</h2>
<p>Para cada video, la herramienta encuentra el ave en cada cuadro, une los fragmentos de una misma visita en una
<b>trayectoria</b> y la resume en unos pocos <b>puntos clave</b>, con la curva que pasa por ellos.</p>
<p><b>No todo se vio.</b> Cuando el detector pierde el ave un momento, la herramienta rellena el hueco con una línea
recta entre los dos cuadros con ave que lo rodean. Ese tramo es un <b>puente</b>: en la figura del recorrido sale en
discontinua, y en <code>trayectoria.csv</code> sus filas tienen <code>es_puente</code> = True. Los puntos clave son
siempre cuadros en los que se vio el ave.</p>
<p>No se miden aciertos, porque para tus videos no hay anotaciones con las que comparar: revisa las figuras. Si hiciste
la 3D, su profundidad es relativa a la flor y al fondo que marcaste, y no es una distancia en metros.</p>"""


def _experimental(profundidad):
    """El aviso de que la profundidad es experimental, para la 3D de cada video; vacío si la ejecución no tiene."""
    if not profundidad:
        return ""
    nombre = _e(profundidad.get("nombre") or profundidad["modelo"])
    return (f'<p class="aviso"><b>Profundidad experimental.</b> La calculó {nombre}, y no está demostrado si el ave '
            "está delante o detrás de la flor. Tómala como una exploración, no como una medida.</p>")


def _video(carpeta, v, control, experimental=""):
    d, nombre = carpeta / v["nombre"], v["nombre"]
    partes = [f'<h2>{_e(nombre)}</h2>',
              f'<p>Archivo original: <code>{_e(v["archivo"])}</code> · {v["ancho"]} × {v["alto"]} px · '
              f'{v["cuadros"]} cuadros · estado: <b>{_e(v["estado"])}</b></p>']
    if v.get("mensaje"):
        partes.append(f'<p class="{"aviso" if v["estado"] == "procesado" else "fallo"}">{_e(v["mensaje"])}</p>')
    partes += [_figura(d / "trayectoria.png", "El recorrido del ave, dibujado sobre el video. En discontinua, los "
                                               "puentes: tramos que no se vieron."),
               _figura(d / "puntos_sobre_video.png", "Los puntos clave, numerados, y la curva que pasa por ellos.")]
    puntos = _leer_csv(d / "puntos.csv")
    if puntos is not None:
        partes += ["<h3>Los puntos clave</h3>", _tabla(puntos), _explicaciones(PUNTOS, puntos)]
    if v.get("regiones"):
        partes += ["<h3>La 3D</h3>", experimental,
                   _figura(d / "regiones.jpg", "Las regiones que se usaron: la flor, en verde, y el fondo, en azul."),
                   _figura(d / "revision_3d.jpg", "Cada punto clave, recortado, con su valor de profundidad. "
                                                  "Compruébalo a ojo: ¿el ave está delante o detrás de la flor?")]
        if (d / "trayectoria_3d.html").exists():
            partes.append(f'<p><a href="{_e(nombre)}/trayectoria_3d.html">Abrir la curva 3D</a>, para girarla. Es otro '
                          "archivo de la carpeta: si mueves este informe solo, el enlace deja de funcionar.</p>")
        if control is not None and nombre in set(control.video):
            fila = control[control.video == nombre]
            partes += [_tabla(fila), _explicaciones(CONTROL_3D, fila)]
    return "\n".join(partes)


def _archivos(carpeta):
    filas = [("informe.html", ARCHIVOS["informe.html"])]
    for f in sorted(x for x in carpeta.rglob("*") if x.is_file() and x.name != "informe.html"):
        filas.append((f.relative_to(carpeta).as_posix(), ARCHIVOS.get(f.name, "—")))
    return ("<h2>Los archivos de esta ejecución</h2>\n<p>Todo está en la carpeta de este informe. Las ejecuciones "
            "anteriores no se tocan: si vuelves a procesar, se abre otra.</p>\n<table><tr><th>Archivo</th>"
            "<th>Qué es</th></tr>" + "".join(f"<tr><td><code>{_e(a)}</code></td><td>{_e(q)}</td></tr>"
                                             for a, q in filas) + "</table>")


def _figura(ruta, pie):
    datos = _jpg_base64(ruta)
    if datos is None:
        return ""
    return (f'<figure><img alt="{_e(ruta.name)}" src="data:image/jpeg;base64,{datos}">'
            f"<figcaption><code>{_e(ruta.name)}</code>: {_e(pie)}</figcaption></figure>")


def _jpg_base64(ruta):
    """La figura, en JPG y a ANCHO_MAX como mucho. Se lee con np.fromfile porque cv2.imread no abre rutas con letras
    fuera de ASCII en Windows."""
    if not ruta.is_file():
        return None
    img = cv2.imdecode(np.fromfile(str(ruta), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    if img.shape[1] > ANCHO_MAX:
        img = cv2.resize(img, (ANCHO_MAX, round(img.shape[0] * ANCHO_MAX / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, CALIDAD_JPG])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def _leer_csv(ruta):
    return pd.read_csv(ruta) if ruta.is_file() else None


def _tabla(df):
    cab = "".join(f"<th>{_e(c)}</th>" for c in df.columns)
    filas = "".join("<tr>" + "".join(f"<td>{_e(_valor(x))}</td>" for x in fila) + "</tr>"
                    for fila in df.itertuples(index=False))
    return f"<table><tr>{cab}</tr>{filas}</table>"


def _explicaciones(textos, df):
    columnas = [c for c in (df.columns if df is not None else []) if c in textos]
    if not columnas:
        return ""
    return "<dl>" + "".join(f"<dt>{_e(c)}</dt><dd>{_e(textos[c])}</dd>" for c in columnas) + "</dl>"


def _valor(x):
    return "" if pd.isna(x) else x


def _e(x):
    return html.escape(str(x))
