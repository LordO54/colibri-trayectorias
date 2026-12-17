# colibri-trayectorias

Saca la trayectoria de vuelo de un colibrí a partir de un video. Le das tus videos y te devuelve, para cada uno, dónde
estuvo el ave en cada cuadro, unos pocos puntos clave que resumen el recorrido y una figura de ese recorrido. Si
quieres, también estima si el ave estaba más cerca de la flor o del fondo, para dibujar el recorrido en 3D. Esa
profundidad es experimental: no está demostrado que acierte si el ave está delante o detrás de la flor.

## Lo que necesitas

**Un equipo** con Windows 11 o Linux, con [Git](https://git-scm.com/), unos 4 GB libres en el disco y unos 5 GB de
memoria RAM libres mientras procesas.

**Una GPU NVIDIA**, para que vaya rápido y para la profundidad:

- la trayectoria funciona sin GPU, pero mucho más despacio. Con una GPU de 12 GB va unas tres veces más rápido que el
  video, y con una de 6 GB, más o menos a su velocidad;
- la profundidad necesita una GPU NVIDIA de 12 GB, de la generación Turing o posterior: una GTX 16, una RTX 20 o más
  nueva. Su controlador tiene que admitir CUDA 13.2: `nvidia-smi` dice hasta qué CUDA llega el tuyo. El modelo de
  profundidad por defecto usa menos de 1 GB, así que con una GPU más pequeña puede funcionar, pero no se ha probado.

**Videos como estos:**

- con la cámara fija, en un trípode o apoyada;
- con un ave a la vez;
- con el ave grande en el cuadro: de pico a cola o de ala a ala, al menos el **13 % del lado mayor del cuadro**. Son
  250 px en un video de 1920 × 1080 y 167 px en uno de 1280 × 720. El notebook te muestra un cuadro con una rejilla de
  0 a 1 en 10 casillas: en un video horizontal, el ave tiene que medir al menos una casilla y un tercio de ancho (en
  uno vertical, de alto);
- en `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm` o `.m4v`, de unos segundos a unos pocos minutos. Los videos grabados con
  el teléfono en vertical se procesan derechos.

Usa solo videos sobre los que tengas derechos.

## Instala

Instala [uv](https://docs.astral.sh/uv/) una sola vez. uv instala Python y todo lo demás. En Windows, en PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

En Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`.

Después, en una terminal nueva:

```bash
git clone https://github.com/LordO54/colibri-trayectorias.git
cd colibri-trayectorias
uv sync
uv run python -m ipykernel install --user --name colibri --display-name "Python (colibri)"
```

`uv sync` crea el entorno en la carpeta `.venv`, con Python 3.14 y las versiones exactas de `uv.lock`. La primera vez
tarda unos minutos, porque PyTorch pesa unos 2,5 GB. La última línea registra el entorno como el kernel
**Python (colibri)** de los notebooks.

Para comprobar la instalación, ejecuta `uv run colibri --version`. Tiene que mostrar `colibri 0.2.0`.

## Saca la trayectoria de tus videos

1. Copia tus videos a la carpeta `videos/`.
2. Abre JupyterLab con `uv run jupyter lab` y, dentro, `notebooks/trayectorias.ipynb` con el kernel
   **Python (colibri)**. También sirve VS Code, con el mismo kernel.
3. Ejecuta las celdas en orden: selecciona una y pulsa **Mayúsculas + Intro**, o el botón ▶. Las dos ejecutan la celda
   y pasan a la siguiente; en una celda de texto, solo pasan a la siguiente. Una celda de código que no muestra nada
   también se ejecutó: lo dice el número que aparece a su izquierda, como `[1]`.

Al terminar, la última celda muestra `Ejecución cerrada:` con la carpeta de la ejecución, y la ruta de su
`informe.html`. **Abre `informe.html` con el navegador:** reúne en una página el resumen, las figuras y los puntos
clave de cada video, con lo que significa cada columna.

Cada vez que procesas se abre una **ejecución** nueva, en `salidas/ejecuciones/<fecha>_<detector>/`, y las anteriores no
se tocan. Lo que hay en cada archivo está más abajo, en «Lo que deja cada ejecución».

## Revisa los resultados de cada ejecución

La herramienta se probó en un entorno controlado, con videos como los de «Lo que necesitas». Con tus videos, revisa en
cada ejecución estas cifras antes de usar los resultados. Están en `informe.html` y en `resumen.csv`, con una fila por
video:

| Cifra | Qué mirar | Si no sale bien |
|---|---|---|
| `listo` | `True`: el video tiene trayectoria y puntos clave | Con `False`, el detector no encontró el ave. Comprueba el tamaño del ave con la rejilla, y prueba otro detector |
| `pct_con_ave` | El porcentaje de cuadros con una posición del ave. Compáralo con lo que ves en el video | Si es mucho más bajo, el detector pierde el ave: mira en `trayectoria.png` dónde la pierde |
| `segmentos` | Los tramos separados de la trayectoria. Una visita sin salidas del cuadro da 1 | Muchos tramos indican salidas del cuadro o detecciones perdidas: compruébalo en `trayectoria.png` |
| `puentes_largos` | Los tramos rellenados que cruzan mucha distancia | Comprueba en `trayectoria.png` que no unan dos visitas distintas |
| `error_forma_pct` | Cuánto se separa la curva de los puntos clave del recorrido, en % de su tamaño. Por debajo del 10 %, la curva resume bien el recorrido | Si es mayor, pide más puntos clave: `puntos` en `config.yaml`, o `--puntos` en la orden |

Si calculaste la profundidad, mira también `forma_supera_ruido`, en `control_3d.csv`: con `True`, la forma en 3D tiene
señal; con `False`, no la interpretes. Y lee los avisos de la ejecución, que salen en el informe: por ejemplo, si la
profundidad se calculó a una resolución menor porque no cabía en la memoria de la GPU.

## La profundidad: tres modelos, los tres experimentales

La profundidad la estima un modelo, y ninguno de los tres que ofrece la herramienta ha demostrado que acierte si el ave
está delante o detrás de la flor: en la prueba que se hizo, a ciegas, con un video de una persona que marcó cada
cuadro, ninguno llegó a lo que se pedía. Por eso el informe, la procedencia y cada figura 3D dicen que es experimental.
Tómala como una exploración, no como una medida.

| Modelo | Cómo elegirlo | La primera vez descarga | Memoria de la GPU |
|---|---|---|---|
| YOLO26n-Depth, el de por defecto. Calcula solo los cuadros que se leen: es el más rápido | `MODELO_PROFUNDIDAD = None` en el notebook, o nada en la orden | 13 MB | Menos de 1 GB |
| Video Depth Anything Small. Procesa el video completo dos veces | `"vda-small"`, o `--profundidad vda-small` | 110 MB | Unos 3 GB para 20 s |
| Depth Anything 3 MONO-LARGE. Calcula solo los cuadros que se leen | `"da3-mono-large"`, o `--profundidad da3-mono-large` | 1,3 GB | Unos 2 GB |

Una ejecución usa un solo modelo: para probar otro, procesa otra vez; la trayectoria sale de la caché. Compara solo
resultados del mismo modelo.

## Usa la orden `colibri`, sin el notebook

Lo mismo se hace con la orden `colibri`, en dos pasadas:

```bash
uv run colibri procesar videos
uv run colibri procesar videos --regiones regiones.yaml
```

La primera hace la trayectoria de cada video y deja en su carpeta `rejilla.jpg`, un cuadro del video con una rejilla de
0 a 1. La orden imprime el nombre de cada video y un modelo del archivo de regiones. Mira la rejilla y escribe, para
cada video que quieras en 3D, dos rectángulos `[x0, y0, x1, y1]`: la flor (la referencia cercana) y el fondo (la
lejana). Las coordenadas van de 0 a 1, desde la esquina de arriba a la izquierda:

```yaml
regiones:
  nombre_del_video:       # el que imprime la orden
    flor: [0.54, 0.38, 0.69, 0.58]
    fondo: [0.30, 0.03, 0.62, 0.16]
```

La segunda pasada abre otra ejecución: la trayectoria sale de la caché, y la profundidad se calcula para los videos que
tienen regiones. En la carpeta de cada uno deja `regiones.jpg`, con la flor y el fondo dibujados, para que compruebes
que son las que querías. Un video que no está en el archivo se procesa solo en 2D.

A la orden también le puedes dar archivos sueltos, varias carpetas o enlaces que empiecen por `https://`, que se
descargan en `videos/`. `uv run colibri procesar --help` explica cada opción, con ejemplos. La última línea de la orden
dice dónde quedó la ejecución.

## Usa la imagen de contenedor, sin instalar Python

La imagen trae la herramienta, el detector y dos de los modelos de profundidad, YOLO26n-Depth y Video Depth Anything
Small. Depth Anything 3 lo descarga la primera vez que lo eliges, en la carpeta que montas, dentro de `modelos/`, para no
descargarlo cada vez. Necesitas Docker y, para la profundidad, una GPU
NVIDIA con su controlador. En Windows, Docker Desktop con WSL 2 ya sabe usarla. En Linux, instala también el
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

La imagen se construye desde el clon, con Docker en marcha: `uv run python imagen/construir.py`. Tarda unos minutos y
descarga unos 3 GB. Al terminar, muestra `✓ la prueba de humo pasa`.

Después, pon tus videos en una carpeta, por ejemplo `C:\colibries\videos`, y monta esa carpeta en `/datos`:

```powershell
docker run --rm --gpus all -e TZ=America/Bogota -v "C:\colibries:/datos" colibri:dev procesar videos
docker run --rm --gpus all -e TZ=America/Bogota -v "C:\colibries:/datos" colibri:dev procesar videos --regiones regiones.yaml
```

Las ejecuciones y la caché quedan en `C:\colibries\salidas`, igual que en el clon, y la trayectoria es la misma que da
el clon con el mismo video.

- `-e TZ=America/Bogota` le dice al contenedor tu zona horaria, para que cada ejecución se llame con tu hora. Si vives
  en otra zona, usa la tuya, con el nombre de la
  [lista de zonas](https://en.wikipedia.org/wiki/List_of_tz_database_time_zones) (por ejemplo, `America/Mexico_City`).
  Sin `-e TZ`, la imagen usa la hora UTC.
- Sin `--gpus all`, la imagen hace solo la 2D, y lo avisa.
- Sin `-v`, la orden no procesa nada y te dice cómo montar la carpeta.
- En Linux, si los archivos te quedan con otro dueño, añade `--user "$(id -u):$(id -g)"`.

## Prueba otro detector

Si el ave tiene el tamaño de «Lo que necesitas» y el detector no la encuentra bien, prueba otro detector publicado:
escribe su nombre en `DETECTOR_A_USAR`, en la sección 1 del notebook, o dáselo a la orden con `--detector NOMBRE`.
`uv run colibri detectores` los lista. Cada detector, con sus cifras y sus condiciones, está en
[`modelos/README.md`](modelos/README.md).

## Actualiza

Qué cambia en cada versión, y qué hacer con sus problemas conocidos, está en [VERSIONES.md](VERSIONES.md).

Las versiones nuevas se reciben con `git pull`, y después `uv sync`, por si cambiaron las dependencias. Si cambiaste el
notebook (por ejemplo, tus `REGIONES`), `git pull` puede negarse a actualizarlo: guarda antes tu notebook con otro
nombre, o usa `git stash` antes del `pull` y `git stash pop` después.

## Libera espacio

Lo que cuesta calcular (las detecciones, los cortes de escena y la profundidad) se guarda en `salidas/_cache/` y no se
repite mientras el video, el detector y la configuración sean los mismos. Puedes borrar esa carpeta si necesitas
espacio: solo se pierde tiempo.

## Cambia la configuración

Los parámetros del seguimiento, la unión de fragmentos, los puntos clave y la profundidad están explicados en
[`config.yaml`](config.yaml). Los valores por defecto son los que mejor funcionaron.

## Lo que deja cada ejecución

Cada ejecución tiene su `informe.html`; su `procedencia.json`, que dice de dónde sale todo (la versión, el detector, la
configuración y cada video); un `resumen.csv`, con una fila por video; con la profundidad, un `control_3d.csv`; y una
carpeta por video:

| Archivo | Contenido |
|---|---|
| `trayectoria.csv`, `trayectoria.png` | Dónde está el ave en cada cuadro, y ese recorrido dibujado sobre el video. **No todo se vio:** cuando el detector pierde el ave un momento, la herramienta rellena el hueco con una línea recta entre los dos cuadros con ave que lo rodean. Ese tramo se llama **puente**: en la figura sale en discontinua, y en la tabla sus filas tienen `es_puente` = `True` |
| `puntos.csv`, `puntos.png`, `puntos_sobre_video.png` | Los puntos clave (7, por defecto), que resumen el recorrido, y la curva que pasa por ellos: sola, y sobre un cuadro del video |
| `puntos_3d.csv`, `trayectoria_3d.html`, `trayectoria_3d.jpg`, `revision_3d.jpg` | La lectura de profundidad y la curva 3D, si haces ese paso |
| `rejilla.jpg` | Un cuadro del video con una rejilla de 0 a 1, para escribir las regiones de la 3D |
| `regiones.jpg` | Las regiones de la 3D que se usaron, dibujadas sobre la rejilla: la flor, en verde, y el fondo, en azul |

Las columnas de las dos tablas:

| Tabla | Columna | Qué es |
|---|---|---|
| `trayectoria.csv` | `frame`, `t_s` | El número del cuadro, desde 0, y su tiempo en segundos |
| | `cx_px`, `cy_px`, `w_px`, `h_px` | El centro del ave y el ancho y el alto de su caja, en píxeles |
| | `conf` | Cuánto confía el detector en que ahí hay un ave, de 0 a 1. Vacía en un puente |
| | `track_id`, `segment_id` | El fragmento que siguió la herramienta (vacío en un puente) y el tramo de la trayectoria ya unida. Un tramo nuevo empieza cuando el ave se pierde demasiado tiempo, o reaparece demasiado lejos, para rellenar el hueco (`union` en `config.yaml`) |
| | `es_puente` | `True` si ese cuadro no se vio: es parte de un puente |
| `puntos.csv` | `punto` | El número del punto clave, desde 1, en el orden del recorrido |
| | `frame`, `t_s`, `segment_id` | El cuadro, el tiempo y el tramo del punto. Un punto clave es siempre un cuadro en el que se vio el ave |
| | `x_px`, `y_px`, `x_norm`, `y_norm` | Su posición, en píxeles y en fracciones del cuadro (de 0 a 1, desde arriba a la izquierda) |
| | `es_puente_corregido` | `True` si el punto caía en un puente y se movió al cuadro observado más cercano |
| | `hueco_antes` | `True` si la curva se corta justo antes de este punto, porque el punto anterior está en otro tramo |

La orden `colibri` termina con 0 si todos los videos se procesaron; con 1 si alguno falló o no tenía ave, y los demás sí
se procesaron; y con 2 si hay un error en lo que se le pidió, por ejemplo en el archivo de regiones. Con 2 no procesa
nada y dice qué corregir.

## Limitaciones conocidas

| Limitación | Qué hacer |
|---|---|
| Un ave más pequeña que el 13 % del lado mayor del cuadro no siempre se detecta | Acerca la cámara, o recorta el video alrededor de la flor antes de procesarlo |
| Con dos aves en el cuadro, o con la cámara en movimiento, la trayectoria puede mezclar dos recorridos, y la herramienta todavía no lo avisa | Revisa `trayectoria.png`: un salto brusco es la señal. Usa videos de un ave, con la cámara fija |
| Un ave de espaldas, o muy borrosa, se pierde más a menudo, y deja más puentes | Mira los puentes de cada video en `resumen.csv` y en la figura: un tramo largo en discontinua no se vio |
| La profundidad es experimental: no está demostrado que acierte si el ave está delante o detrás de la flor | Tómala como una exploración. Comprueba cada punto a ojo en `revision_3d.jpg` |
| La profundidad es relativa a la flor y al fondo, no está en metros, y la calcula un modelo general, no uno hecho para colibríes | Úsala para comparar, no para medir, y solo cuando `forma_supera_ruido` sea `True` |
| La profundidad de un video depende del modelo y de la resolución con que se calculó | Compara solo resultados del mismo modelo y la misma resolución: si la resolución cambió, lo dice un aviso |
| Un video HDR de 10 bits se procesa, pero sin la garantía de dar los mismos cuadros en Windows y en Linux | Para resultados que se repitan en cualquier equipo, usa video de 8 bits, el normal de cámaras y teléfonos |

## Lo que viene

En las próximas versiones, sin fecha todavía:

- avisos cuando hay dos aves en el cuadro o la cámara se mueve;
- mensajes que digan qué hacer cuando algo falla;
- un detector que encuentre aves más pequeñas;
- un visor 3D en el navegador;
- comparar dos ejecuciones;
- elegir entre varios detectores publicados;
- la imagen de contenedor, lista para descargar;
- la prueba con videos nuevos y con más usuarios.

## Qué hay en el repositorio

```text
config.yaml      parámetros
VERSIONES.md     qué cambia en cada versión
pyproject.toml   dependencias; uv.lock fija sus versiones exactas
notebooks/       el notebook de uso
colibri/         el código, con la orden colibri; no hace falta leerlo para usar la herramienta
Dockerfile       la imagen de contenedor; imagen/construir.py la construye
modelos/         los detectores publicados, con su ficha
videos/          tus videos (fuera de git)
salidas/         resultados, una carpeta por ejecución, y la caché (fuera de git)
```

## Ayuda

Si algo no funciona, o tienes una pregunta, abre un *issue* en la pestaña «Issues» del repositorio. Cuenta qué hiciste,
qué esperabas y qué pasó, y, si puedes, adjunta el `informe.html` de la ejecución (sin videos de terceros).

## Cómo citarla

Si la usas en un trabajo, cítala así (o con el botón «Cite this repository» de GitHub, que lee
[`CITATION.cff`](CITATION.cff)):

> Uniendo Horizontes Verdes (2026). *colibri-trayectorias* (versión 0.2.0). <https://github.com/LordO54/colibri-trayectorias>

## Licencia y derechos de autor

Copyright (C) 2026 [Uniendo Horizontes Verdes](https://sites.google.com/view/uniendohorizontesverdes/home).

Este repositorio se distribuye con la licencia [AGPL-3.0](LICENSE), la de Ultralytics YOLO. El detector deriva de
Ultralytics YOLO (AGPL-3.0) y se entrenó en parte con datos CC BY 4.0; sus atribuciones están en
[`modelos/README.md`](modelos/README.md). La profundidad usa, a tu elección, YOLO26n-Depth (AGPL-3.0), Video Depth
Anything Small (Apache-2.0) o Depth Anything 3 MONO-LARGE (Apache-2.0).
