# Detectores

`config.yaml` → `detector` indica cuál se usa. Cada detector publicado está en `modelos/<nombre>/`, con `best.pt`,
`args.yaml` (parámetros de entrenamiento) y `results.csv` (curvas).

| Detector | Estado | Base | Datos de entrenamiento | Resultado en videos de prueba no vistos |
|---|---|---|---|---|
| `yolo26n_v3` | **actual**, desde el 2026-12-05 | YOLO26n de Ultralytics | Fotos públicas de colibríes (ds2) y cuadros de 4 videos de YouTube, etiquetados a mano | Encuentra el ave en el 70 % de los cuadros que la tienen (recall 0,705, mAP50 0,824), en 4 videos y 216 cuadros etiquetados; la trayectoria la sigue en el 71 % de esos cuadros, sin tramos inventados |
| `yolo26n_ft_v2` | retirado el 2026-12-05 | — | — | Se retiró porque aprendió de datos cuya licencia no permite entrenar modelos (TR-C-05) |

**Limitaciones conocidas:** pierde aves pequeñas, y aves de espaldas. La prueba es pequeña: orienta, pero no garantiza el
resultado en tus videos.

**Tamaño mínimo del ave** (TBD-21): con `yolo26n_v3`, el lado mayor del ave tiene que medir al menos el **13 % del lado
mayor del cuadro** (83 px de los 640 que recibe el detector): 250 px en un video de 1920 × 1080. Es el percentil 5 de
los tamaños con que se entrenó, redondeado hacia arriba. Cada detector publicado tiene el suyo, calculado con la misma
regla, con la orden `envolvente` del sistema de entrenamiento, que está en el repositorio del equipo. Con `yolo26n_ft_v2` era el 10 %: el detector nuevo aprendió de menos
aves pequeñas.

## Ficha de `yolo26n_v3`

- **Qué es:** YOLO26n de Ultralytics, preentrenado en COCO (`yolo26n.pt`, `sha256:9b09cc8b…`), entrenado para encontrar
  colibríes. Pesos: `yolo26n_v3/best.pt`, `sha256:738f2b38f68ed827deaa20447987df3a2c69ad57fc5ae9fcc84615f432487c04`.
- **Datos:** 5378 imágenes de entrenamiento y 1411 de validación. ds2 (CC BY 4.0) y cuadros de 4 videos de YouTube con
  cajas propias (abajo, en «Licencias y atribución»). No aprendió de Adobe Stock, cuyos términos prohíben entrenar
  modelos, ni de ds1. Ninguna imagen sale de un video de prueba ni de los videos de referencia de la CI.
- **Receta:** 40 épocas, SGD con `lr0` 0,01 y 3 de calentamiento, imagen de 640, semilla 0 y determinista
  (`yolo26n_v3/args.yaml`; las curvas, en `yolo26n_v3/results.csv`). Se entrenó el 2026-11-26 en 3 h 40 min, en una
  GPU de 6 GB.
- **Criterio**, fijado antes de entrenar (`criterios/yolo26n_v3.yaml` del sistema de entrenamiento, en el commit
  `9e2f0bf` del repositorio del equipo) y corregido después en el recall, hacia lo más exigente (commit `015ac57`):

  | Regla | Umbral | `yolo26n_v3` |
  |---|---|---|
  | Recall por cuadro, en los 4 videos de prueba | ≥ 0,6892 (`9e2f0bf`); ≥ 0,7339, corregido | 0,7045 |
  | mAP50 en la prueba de ds2 (677 fotos) | ≥ 0,9427 | 0,9603 |
  | Cobertura de la trayectoria, en los 4 videos | ≥ 0,6949 | 0,7062 |
  | Tramos inventados (puentes falsos) | = 0 | 0 |

- **Veredictos:** con el criterio de `9e2f0bf`, **pasa** (4 de 4); con el corregido, **no pasa** (3 de 4), por el
  recall. Los dos están en el historial de evaluaciones (`20261204-224534_detector_yolo26n_v3` y
  `20261204-224955_detector_yolo26n_v3`).
- **Dispensa:** se publica con una dispensa del recall y de la cobertura del video de prueba Gu30, donde el ave es
  pequeña: cubre 14 de sus 26 cajas, y el detector anterior, 23. Con el mínimo del 13 %, Gu30 queda fuera de la
  envolvente. Dentro de ella, `yolo26n_v3` cubre más que el anterior: 80 de 107 cajas, frente a 70. **Riesgo
  aceptado:** con aves pequeñas es peor que el anterior.
- **Aprobado** por el PO el 2026-12-05 (RID S24-09 y S24-12, en el registro de revisiones del repositorio del equipo).

## Publicar un detector mejor

Este registro es el único punto de contacto entre la herramienta y el sistema con el que el equipo entrena detectores,
que está en el repositorio del equipo: la herramienta solo usa detectores publicados aquí (SR-I-07).

1. Fija el criterio de aceptación **antes** de entrenar y usa videos de prueba que el modelo no haya visto en entrenamiento
   ni en validación.
2. Añade `modelos/<nombre>/` con `best.pt`, `args.yaml` y `results.csv`, y su fila en esta tabla.
3. Cambia `detector` en `config.yaml` y `detector_base` en la configuración del entrenamiento (hasta que exista el catálogo,
   US-09.7).

Quien use la herramienta lo recibe con `git pull`.

## Licencias y atribución

Los pesos derivan de Ultralytics YOLO (AGPL-3.0). El registro de cada fuente de datos, con su licencia, la evidencia y
su estado, está en [`licencias.csv`](licencias.csv); `python modelos/verificar_licencias.py` vuelve a comprobar las
licencias de los videos de YouTube.

**Datos de entrenamiento de `yolo26n_v3`:**

- [hummingbirds-detect-classify](https://universe.roboflow.com/modelodevisinartificialcolibres/hummingbirds-detect-classify-gcm5s),
  de modelodevisinartificialcolibres en Roboflow Universe, con licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cambios: ninguno en las fotos ni en
  sus cajas; se usan para entrenar.
- Cuadros de estos videos de YouTube, con licencia [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Cambios: se extrajeron cuadros y se marcó en ellos la caja del ave; los cuadros no
  se redistribuyen.
  - [«Ruby-throated hummingbird»](https://www.youtube.com/watch?v=p8uUX2kbHh0), de Laura McLellan, CC BY 3.0.
  - [«hummingbird visits feeder on deck»](https://www.youtube.com/watch?v=JrsOM3Z-ows), de jerry molaver, CC BY 3.0.
  - [«Ruby Red Hummingbird is back!»](https://www.youtube.com/watch?v=vIMu4V2Jgww), de jerry molaver, CC BY 3.0.
  - «Hummingbirds remember the flower they visited» (`kkImys9GOVE`), que ya no está disponible en YouTube. Se descargó
    con el filtro de Creative Commons de YouTube, pero su licencia ya no se puede comprobar: se usa con ese riesgo
    aceptado (S23-10).

**Videos de prueba** (miden el detector; no lo entrenan), con la misma licencia CC BY 3.0 y los mismos cambios:
[«Colibri Hummingbird Feeding On Flowers»](https://www.youtube.com/watch?v=DoJ1xA6kSqM) y
[«Ruby-Throated Hummingbird At A Flower, Part 2»](https://www.youtube.com/watch?v=i5bEfvb5mxg), de Gary Crowder;
[«Humming Bird On Flower | Free HD Video»](https://www.youtube.com/watch?v=Gu30NOfexLA), de Free Stock Videos; y
[«Anna's Hummingbird male feeding on Maple sap»](https://www.youtube.com/watch?v=J4PKGwGjAus), de sciloj.
