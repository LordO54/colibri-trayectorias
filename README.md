# colibri-trayectorias

Extrae la trayectoria de un colibrí a partir de un video. Un detector YOLO encuentra el ave, un tracker la sigue y los
fragmentos de una misma visita se unen en una trayectoria. Esa trayectoria se reduce a unos pocos puntos clave y,
opcionalmente, se les añade una profundidad relativa para obtener una curva 3D.

Aquí está todo lo que hace falta para usar la herramienta. Su desarrollo (los requisitos, las pruebas, el
entrenamiento de los detectores y la evaluación de cada versión) se hace en el repositorio del equipo, que no hace
falta para usarla.

## Estado de esta versión

Es la v1 (la versión 0.1.0 del código). Se verificó contra sus requisitos, pero todavía no se validó con videos nuevos
ni con un juez que no conozca las cifras: eso llega en la v1.1. Por eso:

- **Revisa las figuras de cada ejecución** (las reúne `informe.html`) antes de usar sus cifras.
- **El ave tiene que verse grande:** al menos el 13 % del lado mayor del cuadro. Con un ave más pequeña, el detector
  puede no encontrarla (más abajo, «Si el detector no encuentra bien el ave»).
- **La profundidad es exploratoria:** dice si el ave está más cerca de la flor o del fondo, no a qué distancia.

## Instalación

Necesitas [Git](https://git-scm.com/) y [uv](https://docs.astral.sh/uv/), que instala Python y todo lo demás. Funciona
en Windows 11 y en Linux. Una GPU NVIDIA es muy recomendable, y la profundidad la necesita.

Instala uv una sola vez. En Windows, en PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

En Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`. Después, en una terminal nueva:

```bash
git clone https://github.com/LordO54/colibri-trayectorias.git
cd colibri-trayectorias
uv sync
uv run python -m ipykernel install --user --name colibri --display-name "Python (colibri)"
```

`uv sync` crea el entorno en la carpeta `.venv` con Python 3.14 y las versiones exactas de `uv.lock`, que son las
mismas con las que se probó la herramienta. Si no tienes Python 3.14, uv lo descarga. La primera vez tarda unos
minutos, porque PyTorch pesa unos 2,5 GB. La segunda línea registra el entorno como el kernel **Python (colibri)** de
los notebooks.

PyTorch viene preparado para CUDA 13.2. Con una GPU NVIDIA, hacen falta dos cosas: una tarjeta de la generación Turing o
posterior, es decir, una GTX 16, una RTX 20 o más nueva (este PyTorch ya no admite las GTX 10 ni las anteriores) y un
controlador que admita CUDA 13.2. `nvidia-smi` dice hasta qué CUDA llega el tuyo. Sin GPU, la trayectoria funciona
igual, pero más despacio, y la profundidad no está disponible.

Después de cada `git pull`, vuelve a ejecutar `uv sync`, por si cambiaron las dependencias.

## Sacar la trayectoria de tus videos

1. Copia tus videos a la carpeta `videos/`.
2. Abre JupyterLab con `uv run jupyter lab` y, dentro, `notebooks/trayectorias.ipynb` con el kernel
   **Python (colibri)**. También sirve VS Code, con el mismo kernel.
3. Ejecuta las celdas en orden: selecciona una y pulsa **Mayúsculas + Intro**, o el botón ▶. Las dos ejecutan la celda
   y pasan a la siguiente; en una celda de texto, solo pasan a la siguiente. Una celda de código que no muestra nada
   también se ejecutó: lo dice el número que aparece a su izquierda, como `[1]`. La última celda cierra la ejecución.

Cada vez que procesas se abre una **ejecución** nueva, en `salidas/ejecuciones/<fecha>_<detector>/`, y las anteriores no
se tocan: así puedes comparar, por ejemplo, un detector con otro. **Empieza por `informe.html`**: ábrelo con el navegador.
Reúne en una página el resumen, las figuras y los puntos clave de cada video, con lo que significa cada columna, y se
escribe al cerrar la ejecución. Además, cada ejecución tiene su `procedencia.json`, que dice de dónde sale todo (la
versión, el detector, la configuración y cada video), un `resumen.csv` y una carpeta por video:

| Archivo | Contenido |
|---|---|
| `trayectoria.csv`, `trayectoria.png` | Dónde está el ave en cada cuadro, y ese recorrido dibujado sobre el video. **No todo se vio:** cuando el detector pierde el ave un momento, la herramienta rellena el hueco con una línea recta entre los dos cuadros con ave que lo rodean. Ese tramo se llama **puente**: en la figura sale en discontinua, y en la tabla sus filas tienen `es_puente` = `True` |
| `puntos.csv`, `puntos.png`, `puntos_sobre_video.png` | Los puntos clave (7, por defecto), que resumen el recorrido, y la curva que pasa por ellos: sola, y sobre un cuadro del video |
| `puntos_3d.csv`, `trayectoria_3d.html`, `trayectoria_3d.jpg`, `revision_3d.jpg` | La lectura de profundidad y la curva 3D, si haces el paso opcional |
| `rejilla.jpg` | Un cuadro del video con una rejilla de 0 a 1, para escribir las regiones de la 3D |
| `regiones.jpg` | Las regiones de la 3D que se usaron, dibujadas sobre la rejilla: la flor, en verde, y el fondo, en azul |

Las columnas de las dos tablas:

| Tabla | Columna | Qué es |
|---|---|---|
| `trayectoria.csv` | `frame`, `t_s` | El número del cuadro, desde 0, y su tiempo en segundos |
| | `cx_px`, `cy_px`, `w_px`, `h_px` | El centro del ave y el ancho y el alto de su caja, en píxeles |
| | `conf` | Cuánto confía el detector en que ahí hay un ave, de 0 a 1. Vacía en un puente |
| | `track_id`, `segment_id` | El fragmento que siguió el tracker (vacío en un puente) y el tramo de la trayectoria ya unida. Un tramo nuevo empieza cuando el ave se pierde demasiado tiempo, o reaparece demasiado lejos, para rellenar el hueco (`union` en `config.yaml`) |
| | `es_puente` | `True` si ese cuadro no se vio: es parte de un puente |
| `puntos.csv` | `punto` | El número del punto clave, desde 1, en el orden del recorrido |
| | `frame`, `t_s`, `segment_id` | El cuadro, el tiempo y el tramo del punto. Un punto clave es siempre un cuadro en el que se vio el ave |
| | `x_px`, `y_px`, `x_norm`, `y_norm` | Su posición, en píxeles y en fracciones del cuadro (de 0 a 1, desde arriba a la izquierda) |
| | `es_puente_corregido` | `True` si el punto caía en un puente y se movió al cuadro observado más cercano |
| | `hueco_antes` | `True` si la curva se corta justo antes de este punto, porque el punto anterior está en otro tramo |

Lo que cuesta calcular (las detecciones, los cortes de escena y la profundidad) se guarda en `salidas/_cache/` y no se
repite mientras el video, el detector y la configuración sean los mismos. Puedes borrar esa carpeta si necesitas
espacio: solo se pierde tiempo.

Funciona mejor con cámara fija y un ave a la vez. Usa solo videos sobre los que tengas derechos.

## Con una orden, sin el notebook

Lo mismo se hace con la orden `colibri`, en dos pasadas:

```bash
uv run colibri procesar videos
uv run colibri procesar videos --regiones regiones.yaml
```

La primera hace la trayectoria de cada video y deja en su carpeta `rejilla.jpg`, un cuadro del video con una rejilla de
0 a 1. La orden imprime el nombre de cada video y un modelo del archivo de regiones. Míralo en la rejilla y escribe, para
cada video que quieras en 3D, dos rectángulos `[x0, y0, x1, y1]`: la flor (la referencia cercana) y el fondo (la lejana).
Las coordenadas van de 0 a 1, desde la esquina de arriba a la izquierda:

```yaml
contrato: IC-5
version: "1.0"            # entre comillas
regiones:
  nombre_del_video:       # el que imprime la orden
    flor: [0.54, 0.38, 0.69, 0.58]
    fondo: [0.30, 0.03, 0.62, 0.16]
```

La segunda pasada abre otra ejecución: la trayectoria sale de la caché, y la profundidad se calcula para los videos que
tienen regiones. En la carpeta de cada uno deja `regiones.jpg`, con la flor y el fondo dibujados, para comprobar que
son las que querías. Un video que no está en el archivo se procesa solo en 2D. También puedes darle a la orden archivos
sueltos, varias carpetas o enlaces que empiecen por `https://`, que se descargan en `videos/`. `uv run colibri procesar
--help` explica cada opción, con ejemplos.

La orden termina con 0 si todos los videos se procesaron, con 1 si alguno falló o no tenía ave (los demás sí se
procesan), y con 2 si hay un error en lo que se le pidió, por ejemplo en el archivo de regiones. En ese caso no procesa
nada y dice qué corregir. Su última línea dice dónde quedó la ejecución.

## Con la imagen de contenedor

La imagen trae la herramienta, el detector y el modelo de profundidad, y no hace falta instalar Python. Solo necesitas
Docker. Para la profundidad, además, una GPU NVIDIA con su controlador. En Windows, Docker Desktop con WSL 2 ya sabe
usarla. En Linux, instala también el
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

En esta versión la imagen no se distribuye: se construye desde el clon, con Docker en marcha:
`uv run python imagen/construir.py`. Tarda unos minutos y descarga unos 3 GB. Después, pon tus videos en una carpeta, por
ejemplo `C:\colibries\videos`, y monta esa carpeta en `/datos`:

```powershell
docker run --rm --gpus all -e TZ=America/Bogota -v "C:\colibries:/datos" colibri:dev procesar videos
docker run --rm --gpus all -e TZ=America/Bogota -v "C:\colibries:/datos" colibri:dev procesar videos --regiones regiones.yaml
```

Las ejecuciones y la caché quedan en `C:\colibries\salidas`, igual que en el clon. `-e TZ=America/Bogota` le dice al
contenedor tu zona horaria, para que cada ejecución se llame con tu hora. Si vives en otra zona, cambia
`America/Bogota` por la tuya, con el nombre de la
[lista de zonas](https://en.wikipedia.org/wiki/List_of_tz_database_time_zones) (por ejemplo, `America/Mexico_City`).
Sin `-e TZ`, la imagen usa la hora UTC. Sin `--gpus all` también funciona, pero solo en 2D: la orden lo avisa. Si
olvidas `-v`, la orden no procesa nada y te dice cómo montar la carpeta, porque sin ella los resultados se perderían. En
Linux, si los archivos te quedan con otro dueño, añade `--user "$(id -u):$(id -g)"`.

**El clon y la imagen dan la misma trayectoria del mismo video.** Los dos leen los cuadros con el mismo lector de
video, que da los mismos cuadros en Windows y en Linux, y cada ejecución lo dice en su `procedencia.json`
(`sistema.lector`, con la huella de sus cuadros). La garantía es para el video de 8 bits con color 4:2:0, que es el de
las cámaras y los teléfonos. Un video HDR de 10 bits también se lee, pero sin esa garantía. Los videos grabados con el
teléfono en vertical se procesan derechos, como los muestra el teléfono.

## Si el detector no encuentra bien el ave

Primero mira el tamaño del ave. La herramienta está hecha para videos en los que el ave, de pico a cola o de ala a ala,
mide al menos el **13 % del lado mayor del cuadro**: 250 px en un video de 1920 × 1080, 167 px en uno de 1280 × 720. Lo
puedes comprobar en el cuadro con rejilla de la sección 3 del notebook, que va de 0 a 1 en 10 casillas: en un video horizontal,
el ave tiene que medir al menos una casilla y un tercio de ancho (en uno vertical, de alto). Con un ave más pequeña, el detector puede no encontrarla en ningún cuadro. El mínimo sale
de los tamaños con que se entrenó el detector y puede cambiar con otro (lo dice su ficha, en
[`modelos/README.md`](modelos/README.md)).

Si el ave tiene ese tamaño, prueba otro detector publicado: escribe su nombre en `DETECTOR_A_USAR`, en la sección 1 de `notebooks/trayectorias.ipynb`,
o dáselo a la orden con `--detector NOMBRE`. `uv run colibri detectores` los lista.
Los detectores publicados, con sus cifras y sus límites, están en [`modelos/README.md`](modelos/README.md). La
herramienta solo usa detectores publicados ahí: los entrena y los publica el equipo, con su propio sistema.

## Actualizar el detector

El mejor detector publicado está en `modelos/` y se recibe con `git pull` (y después, `uv sync`). Si cambiaste el
notebook (por ejemplo, tus `REGIONES`), `git pull` puede negarse a actualizarlo: guarda antes tu notebook con otro
nombre, o usa `git stash` antes del `pull` y `git stash pop` después. Más detalles en [`modelos/README.md`](modelos/README.md).

## Configuración

Los parámetros del seguimiento, la unión de fragmentos, los puntos clave y la profundidad están explicados en
[`config.yaml`](config.yaml). Los valores por defecto son los que mejor han funcionado.

## Organización

```
config.yaml      parámetros
pyproject.toml   dependencias; uv.lock fija sus versiones exactas
notebooks/       el notebook de uso
colibri/         el código, con la orden colibri; no hace falta leerlo para usar la herramienta
Dockerfile       la imagen de contenedor; imagen/construir.py la construye
modelos/         detectores publicados
videos/          tus videos (fuera de git)
salidas/         resultados, una carpeta por ejecución, y la caché (fuera de git)
entrenamiento/   los otros dos sistemas del equipo: el que entrena los detectores y el que evalúa cada versión.
evaluador/       Para usar la herramienta solo hace falta su pyproject.toml, con el que uv comprueba uv.lock
```

## Licencias

Este repositorio se distribuye con la licencia [AGPL-3.0](LICENSE), la de Ultralytics YOLO. El detector deriva de Ultralytics YOLO (AGPL-3.0) y se entrenó en parte con datos CC BY 4.0; ver
[`modelos/README.md`](modelos/README.md). La profundidad usa Video Depth Anything Small (Apache-2.0).
