# Qué cambia en cada versión

colibri-trayectorias saca el recorrido de vuelo de un colibrí a partir de un video.

- **Si la instalas por primera vez**, no necesitas leer esta página: ya tienes la versión más reciente, y el
  [README](README.md) explica cómo empezar.
- **Si ya la usabas**, aquí ves qué vas a notar al actualizar y si tienes que hacer algo. `uv run colibri --version` te
  dice qué versión tienes, y [«Actualiza»](README.md#actualiza), cómo pasar a la más reciente.

La versión más reciente va primero.

## 0.2.0

Ahora puedes elegir cómo se calcula la profundidad del dibujo en 3D. El recorrido en 2D sale igual que antes.

### Qué hay de nuevo

**Tres maneras de calcular la profundidad.** Un video no dice a qué distancia está cada cosa. Para dibujar el recorrido
en 3D, la herramienta lo estima: calcula si el ave estaba más cerca de la flor o del fondo. Esa estimación la hace un
modelo, un programa que aprendió a calcular distancias a partir de muchas imágenes. Antes había uno solo; ahora hay
tres. Si no eliges ninguno, se usa el más rápido. El README
[los compara y dice cómo elegirlos](README.md#la-profundidad-tres-modelos-los-tres-experimentales).

**Un aviso en todo lo que sale en 3D.** No está demostrado que alguno de los tres acierte si el ave estaba delante o
detrás de la flor. Por eso el informe y cada dibujo en 3D dicen ahora que la profundidad es experimental: úsala para
explorar, no para sacar conclusiones.

### Si ya usabas la herramienta

Lo que ya procesaste no cambia: tus resultados siguen en su carpeta. Esto es lo que vas a notar:

| Qué vas a notar | Qué hacer |
|---|---|
| El dibujo en 3D de un mismo video sale distinto que antes, porque ahora lo calcula otro modelo | Para que salga como antes, elige Video Depth Anything Small: escribe `MODELO_PROFUNDIDAD = "vda-small"` en el notebook, o añade `--profundidad vda-small` a la orden. No compares dibujos en 3D hechos con modelos distintos |
| La primera vez que usas un modelo, la herramienta lo descarga. El más grande, Depth Anything 3, ocupa 1,3 GB | Conéctate a internet esa primera vez. Después no hace falta |
| Para la 3D, el README pide ahora una tarjeta gráfica (GPU) con 12 GB de memoria; antes pedía 6 GB | Si la tuya tiene menos, prueba sin elegir modelo: el que se usa entonces necesita menos de 1 GB. No se ha probado en tarjetas más pequeñas |
| Si habías cambiado `config.yaml`, `git pull` no actualiza y avisa de que perderías tus cambios | Ejecuta `git stash`, después `git pull` y después `git stash pop`: guarda tus cambios, actualiza y los vuelve a poner |
| Si usas un archivo de configuración tuyo, con `--config`, el recorrido en 2D sale, pero la 3D no se calcula, y un mensaje te dice que tu archivo es de una versión anterior | Abre el `config.yaml` de esta versión, copia la parte que empieza por `profundidad:` y ponla en tu archivo en lugar de la que tenías |

### Qué puede salir mal

| Qué puede pasar | Qué hacer |
|---|---|
| El dibujo en 3D pone al ave delante de la flor cuando estaba detrás, o al revés | Abre `revision_3d.jpg`, en la carpeta del video: muestra al ave en cada punto, con el valor que se calculó. Si no coincide con lo que ves, no uses ese dibujo |
| Con Depth Anything 3, repetir el cálculo del mismo video puede dar valores un poco distintos | Si necesitas que salga siempre lo mismo, usa uno de los otros dos modelos |

Lo demás que conviene saber antes de grabar o de usar un resultado, como el tamaño que debe tener el ave en el video,
está en [«Limitaciones conocidas»](README.md#limitaciones-conocidas).

## 0.1.1

Tus resultados salen igual que con la 0.1.0, y no tienes que hacer nada. Las instrucciones del README se escribieron de
nuevo, para que empezar sea más fácil.

## 0.1.0

La primera versión. A partir de un video te da:

- el recorrido del ave, cuadro a cuadro;
- unos pocos puntos que resumen ese recorrido;
- si quieres, un dibujo del recorrido en 3D.

Se puede usar desde un notebook, con una orden en la terminal o dentro de un contenedor de Docker.
