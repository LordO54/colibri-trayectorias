# Detectores

El detector es la parte de la herramienta que encuentra el ave en cada cuadro. `detector`, en `config.yaml`, dice cuál
se usa, y `uv run colibri detectores` lista los publicados. Cada uno está en `modelos/<nombre>/`, con sus pesos
(`best.pt`), los parámetros con que se entrenó (`args.yaml`) y sus curvas de entrenamiento (`results.csv`).

| Detector | Estado | En una frase |
|---|---|---|
| `yolo26n_v3` | **el que se usa**, desde el 2026-12-05 | Encuentra el ave en 7 de cada 10 cuadros de los videos de prueba, si el ave es grande en el cuadro |
| `yolo26n_ft_v2` | retirado el 2026-12-05 | Aprendió de imágenes cuya licencia no permite entrenar modelos, y ya no se distribuye |

## Ficha de `yolo26n_v3`

### Qué es

- **Un detector de colibríes:** YOLO26n, de Ultralytics, que ya sabía reconocer objetos comunes (se preentrenó con COCO)
  y se entrenó después para encontrar colibríes. Tiene una sola clase: el ave.
- **Publicado** el 2026-12-05. **Licencia:** AGPL-3.0, porque deriva de Ultralytics YOLO.
- **Pesos:** `yolo26n_v3/best.pt`, con la huella
  `sha256:74d4669e9cd139cf3ac90d31395d14042ad99658afad7d17b73dba8b00448257`. En la versión 0.1.1 de la herramienta
  cambió la huella del archivo, pero no los pesos: se quitaron de sus metadatos las rutas de los equipos donde se
  entrenó. Da las mismas detecciones que el archivo de la versión 0.1.0.

### Para qué sirve, y para qué no

- **Sirve para** encontrar un colibrí en los cuadros de un video, para seguir su trayectoria: un ave a la vez, con la
  cámara fija o casi.
- **No sirve para** distinguir especies, contar varias aves en el mismo cuadro ni encontrar aves pequeñas en el cuadro
  (abajo). No se probó con otras aves ni con insectos que vuelan como un colibrí, como las polillas colibrí.

### En qué condiciones funciona

**El ave tiene que verse grande:** su lado mayor, de pico a cola o de ala a ala, tiene que medir al menos el **13 % del
lado mayor del cuadro**. Son 250 px en un video de 1920 × 1080, y 83 px de los 640 con que el detector ve cada cuadro.
El mínimo sale de las aves con que aprendió: es el tamaño por debajo del cual quedaba una de cada veinte, redondeado
hacia arriba. Con un ave más pequeña, puede no
encontrarla en ningún cuadro. El detector anterior aguantaba aves algo más pequeñas, hasta el 10 %.

### Cómo se midió

Con cuatro videos de prueba que el detector no vio al aprender, con el ave marcada a mano en 216 cuadros:

- **encuentra el ave en el 70 % de los cuadros que la tienen** (recall 0,705);
- **acierta la caja** con una medida de 0,82 sobre 1 (mAP50, que premia encontrar el ave y encajar bien su caja);
- **la trayectoria cubre el 71 %** de esos cuadros, y **no inventa tramos**: no dibuja ningún vuelo que no ocurrió.

Con 677 fotos de prueba de colibríes, la medida de la caja es 0,96 (mAP50).

Antes de entrenar, el equipo fijó lo que tenía que cumplir. Cumple todo salvo su meta más exigente para encontrar el
ave, del 73 % de los cuadros, y se publicó así: con las aves del tamaño de arriba, encuentra más que el detector
anterior (80 de 107 cajas, frente a 70). Con aves pequeñas es peor que el anterior.

### Con qué aprendió

5378 imágenes de entrenamiento y 1411 de validación:

- fotos públicas de colibríes con sus cajas (hummingbirds-detect-classify, CC BY 4.0);
- cuadros de cuatro videos de YouTube con licencia Creative Commons, con la caja del ave marcada a mano.

Ninguna imagen sale de los videos de prueba. Las fuentes, con su licencia, están abajo, en «Licencias y atribución».
La receta: 40 épocas, SGD con una tasa de aprendizaje de 0,01 y 3 épocas de calentamiento, imágenes de 640 px, semilla
0 y modo determinista (`yolo26n_v3/args.yaml`; las curvas, en `yolo26n_v3/results.csv`). Se entrenó el 2026-11-26 en
3 h 40 min, en una GPU de 6 GB.

### Advertencias y recomendaciones

| Advertencia | Qué conviene hacer |
|---|---|
| Pierde las aves pequeñas, de menos del 13 % del cuadro | Acerca la cámara, o recorta el video alrededor de la flor |
| Pierde más a menudo un ave de espaldas o muy borrosa | Mira los puentes de cada video: un tramo largo en discontinua no se vio |
| Se probó con pocos videos: las cifras orientan, pero no garantizan el resultado en los tuyos | Revisa las figuras de cada ejecución antes de usar sus cifras |

## Otros detectores

Cuando se publique otro, llegará con `git pull` y aparecerá aquí, con su ficha. Para usarlo, escribe su nombre en
`DETECTOR_A_USAR`, en el notebook, o dáselo a la orden con `--detector NOMBRE`.

## Licencias y atribución

Los pesos derivan de Ultralytics YOLO (AGPL-3.0).

**Datos de entrenamiento de `yolo26n_v3`:**

- [hummingbirds-detect-classify](https://universe.roboflow.com/modelodevisinartificialcolibres/hummingbirds-detect-classify-gcm5s),
  de modelodevisinartificialcolibres en Roboflow Universe, con licencia
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cambios: ninguno en las fotos ni en sus cajas; se usan
  para entrenar.
- Cuadros de estos videos de YouTube, con licencia [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Cambios:
  se extrajeron cuadros y se marcó en ellos la caja del ave; los cuadros no se redistribuyen.
  - [«Ruby-throated hummingbird»](https://www.youtube.com/watch?v=p8uUX2kbHh0), de Laura McLellan, CC BY 3.0.
  - [«hummingbird visits feeder on deck»](https://www.youtube.com/watch?v=JrsOM3Z-ows), de jerry molaver, CC BY 3.0.
  - [«Ruby Red Hummingbird is back!»](https://www.youtube.com/watch?v=vIMu4V2Jgww), de jerry molaver, CC BY 3.0.
  - «Hummingbirds remember the flower they visited» (`kkImys9GOVE`), que ya no está disponible en YouTube. Se
    descargó con el filtro de Creative Commons de YouTube, pero su licencia ya no se puede comprobar: se usa con ese
    riesgo aceptado.

**Videos de prueba** (miden el detector; no lo entrenan), con la misma licencia CC BY 3.0 y los mismos cambios:
[«Colibri Hummingbird Feeding On Flowers»](https://www.youtube.com/watch?v=DoJ1xA6kSqM) y
[«Ruby-Throated Hummingbird At A Flower, Part 2»](https://www.youtube.com/watch?v=i5bEfvb5mxg), de Gary Crowder;
[«Humming Bird On Flower | Free HD Video»](https://www.youtube.com/watch?v=Gu30NOfexLA), de Free Stock Videos; y
[«Anna's Hummingbird male feeding on Maple sap»](https://www.youtube.com/watch?v=J4PKGwGjAus), de sciloj.
