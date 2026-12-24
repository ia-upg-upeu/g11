# Datos

Las fotos **no** están en el repositorio. Se descargan con un script que verifica su huella digital.

| Conjunto | Fuente | Licencia | Tamaño | Uso |
|---|---|---|---|---|
| PeruFoodNet v3 | [Mendeley Data](https://data.mendeley.com/datasets/hxhbbm497d/3), DOI 10.17632/hxhbbm497d.3 | CC BY 4.0 | 4 000 fotos JPG, 40 platos × 100; archivo zip de 758 MB | Entrenamiento, validación y prueba |

## Descarga

```bash
python scripts/download_data.py
```

El script descarga `PeruFoodNet.zip` en `data/raw/`, comprueba su huella SHA-256
(`1409ab250290ffcb707e788a4247ddfaab76e969119e4a8cbf6104b893168fb5`) y lo descomprime en
`data/raw/Dataset PeruFoodNet/<plato>/<número>_<plato>.jpg`. Si ya tiene el zip, use
`python scripts/download_data.py --skip-download`.

## Preparación

```bash
python scripts/prepare_data.py
```

1. Abre las 4 000 fotos y registra tamaño, modo de color y huella SHA-256. Resultado: todas abren, todas en RGB, ninguna copia exacta, lado menor entre 185 y 3 024 píxeles (mediana 1 200).
2. Calcula el vector de cada foto con CLIP ViT-B/32 y la similitud coseno entre fotos del mismo plato.
3. Agrupa las fotos del mismo plato y de la misma sesión: números consecutivos con similitud ≥ 0,88, o cualquier par con similitud ≥ 0,93. Une los grupos encadenados.
4. Reparte los grupos completos: 70 % entrenamiento, 15 % validación y 15 % prueba dentro de cada plato, con semilla 42.
5. Crea también una partición al azar, solo para medir cuánto infla los resultados.

## Archivos generados

| Archivo | Contenido | ¿En el repositorio? |
|---|---|---|
| `eval/split_manifest.csv` | Una fila por foto: archivo, plato, grupo, partición y partición al azar | Sí |
| `eval/data_report.json` | Conteos por partición y plato, tamaños de grupo y comprobación de fuga | Sí |
| `data/processed/` | Vectores de CLIP e histogramas de color en caché | No |
| `data/raw/` | Fotos originales | No |

## Por qué agrupar

Los números de archivo siguen el orden en que se tomaron las fotos. Muchas fotos seguidas son el mismo plato desde otro ángulo o con otra luz. Con una partición al azar, el 23,5 % de las fotos de prueba tiene una foto casi idéntica (similitud ≥ 0,95) en entrenamiento; con la partición por grupos, ninguna. Elegí los umbrales revisando a ojo pares de fotos con similitudes de 0,91 a 0,98.

## Atribución

Arzola Gutiérrez, M. F., Canchari Muñoz, E. A. y Escobedo Cárdenas, E. J. (2025). PeruFoodNet: A unique dataset of traditional Peruvian food for image recognition systems and allergenic ingredient inference. *Data in Brief*, 60, 111604. https://doi.org/10.1016/j.dib.2025.111604
