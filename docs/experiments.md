# Mis experimentos

Todos los experimentos usan la semilla 42 y la partición de `eval/split_manifest.csv`. Equipo: GPU NVIDIA RTX 3050 de 4 GB, PyTorch 2.14.1 y Transformers 5.27.1.

| ID | Fecha | Modelo | Datos | Configuración | Métricas | Conclusión |
|---|---|---|---|---|---|---|
| E01 | 2026-12-16 | — | 4 000 fotos | Revisión de archivos y huellas SHA-256 | 4 000 en RGB; 0 copias exactas; 4 fotos de menos de 224 px | Datos íntegros; no hace falta eliminar fotos |
| E02 | 2026-12-16 | CLIP ViT-B/32 (vectores) | 4 000 fotos | Similitud coseno entre fotos del mismo plato | Consecutivas: mediana 0,89; lejanas: mediana 0,83; 1 810 pares ≥ 0,95 | Las fotos seguidas suelen ser el mismo plato: hay que agrupar |
| E03 | 2026-12-16 | — | 4 000 fotos | Agrupamiento con umbral de casi idénticas de 0,95 | 0 % de fotos de prueba con gemela ≥ 0,95; revisión a ojo: los 4 pares más parecidos eran el mismo plato | Umbral insuficiente |
| E04 | 2026-12-16 | — | 4 000 fotos | Agrupamiento final: consecutivas ≥ 0,88 o pares ≥ 0,93 | 1 244 grupos; 2 931 / 549 / 520 fotos; 0 % con gemela ≥ 0,93 (al azar: 51,8 %) | Partición adoptada |
| E05 | 2026-12-16 | CLIP ViT-B/32 y ViT-B/16 | Validación (549) | *Zero-shot*, plantillas «food» y «Peruvian food» | Top-1 entre 42,1 % y 44,3 %; mejor: ViT-B/16 + Peruvian food | Configuración elegida |
| E06 | 2026-12-16 | CLIP ViT-B/32 y ViT-B/16 | Prueba (520) | Las cuatro configuraciones de E05 | Elegida: top-1 44,0 % [40,0; 48,3], top-3 57,3 %, top-5 64,0 %, F1 macro 0,35 | Línea base oficial |
| E07 | 2026-12-16 | Histograma de color HSV (16×4×4) + regresión logística | Entrenamiento → prueba | C elegido en validación (0,1) | Partición agrupada: 46,0 % [41,7; 50,4]; partición al azar: 69,5 % | La partición al azar infla 23,5 puntos |
| E08 | 2026-12-16 | CLIP elegido frente a E07 | Prueba (520) | Diferencia pareada con bootstrap (2 000 remuestreos) | −1,9 puntos [−8,3; 4,4]; 145 aciertos solo de CLIP, 155 solo del clásico | Empate; fallan en fotos distintas |
| E09 | 2026-12-16 | CLIP elegido | Validación | 12 errores al azar (semilla 7) revisados a ojo | 6 plato parecido, 2 nombre poco conocido, 2 presentación poco común, 2 sin causa visible; 3 ocultan pescado o mariscos | Ver `eval/error_analysis.csv` |
| E10 | 2026-12-19 | CLIP ViT-B/16 congelado + regresión logística | Entrenamiento (2 931) → validación → prueba (520) | C en {0,1; 0,3; 1; 3; 10; 30; 100; 300; 1 000}; elegido 300 en validación; 20 520 parámetros | Validación: 92,3 %. Prueba: top-1 93,5 % [91,3; 95,6], top-3 97,7 %, top-5 99,0 %, F1 macro 0,92 | +49,4 puntos [44,8; 53,8] frente a E06 |
| E11 | 2026-12-19 | E10 | 4 000 fotos en 5 bloques consecutivos por plato | Cada bloque se evalúa sin él ni sus grupos en entrenamiento; C = 300 | Top-1 90,3 % (bloques: 76,1 a 96,0 %); CLIP sin entrenar: 41,5 % | La mejora se mantiene; el bloque 1 baja porque tallarín saltado se queda sin fotos de entrenamiento |
| E12 | 2026-12-19 | E10 | Prueba (520) según similitud con entrenamiento | Similitud coseno ViT-B/16 con la foto más parecida del mismo plato | ≥ 0,90: 99,7 %; 0,85–0,90: 92,0 %; < 0,85: 55,6 % (45 fotos) | El ajuste rinde menos en fotos distintas a las de entrenamiento |
| E13 | 2026-12-24 | CLIP ViT-B/16 + LoRA (rango 8, 315 392 parámetros) | Entrenamiento (2 931) → validación (549) | 8 vueltas, lote 32, AdamW; sin variar fotos (tasa 0,0002) y con fotos variadas (0,0002; 0,0005; 0,001) | Top-1: 94,0 / 94,2 / 94,4 / 92,5 %; pérdida: 0,203 / 0,199 / 0,237 / 0,386 | Casi empate; elegida la de menor pérdida: fotos variadas y 0,0002 |
| E14 | 2026-12-24 | E13 elegida | Prueba (520) | Semilla 42; 292 s; 2,8 GB de GPU | Top-1 93,8 % [91,7; 95,8], top-3 98,8 %, top-5 99,2 %, F1 macro 0,92 | +49,8 puntos frente a E06; empate con E10 (+0,4 [−1,5; 2,3]) |
| E15 | 2026-12-24 | E13 elegida frente a E10 | 4 000 fotos en 5 bloques | Un entrenamiento por bloque, sin él ni sus grupos | LoRA 92,4 %; clasificador lineal 90,4 % | +2,0 puntos [1,3; 2,7]; mejora en los cinco bloques |

## Archivos de resultados

- `eval/data_report.json`: conteos, grupos y comprobación de fuga (E01–E04).
- `eval/baseline/clip_*_{validation,test}.json` y `.csv`: métricas y predicciones de CLIP (E05–E06).
- `eval/baseline/classic_color.json` y `classic_color_test.csv`: referencia clásica (E07).
- `eval/baseline/comparison_test.json`: comparación pareada (E08).
- `eval/adjustment/linear_probe.json` y `linear_probe_test.csv`: primer ajuste (E10).
- `eval/adjustment/linear_probe_check.json`: prueba exigente (E11–E12).
- `eval/finetuning/*.json`: configuración y curva de cada entrenamiento (E13–E15); `comparison.json` reúne la comparación y los errores.
- `eval/error_analysis.csv`: análisis de errores (E09).
