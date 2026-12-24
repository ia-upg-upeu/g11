# Mis decisiones

Aquí registro las decisiones del proyecto, las alternativas que consideré y el motivo de cada una.

| Fecha | Decisión | Alternativas consideradas | Motivo |
|---|---|---|---|
| 2026-12-16 | Tema: reconocer platos peruanos en una foto y avisar sus alérgenos habituales; cliente ficticio (agencia de turismo gastronómico) | Detector de correos de estafa en español (SpaPhish) | Tema propio, fácil de explicar y con datos peruanos abiertos |
| 2026-12-16 | Datos: PeruFoodNet v3 (CC BY 4.0) | Food-101 (platos internacionales) | Es el único conjunto abierto que encontré con 40 platos peruanos y una licencia que permite usarlo y modificarlo |
| 2026-12-16 | Artículo base: Radford et al. (2021), CLIP | Bossard et al. (2014), autores de Food-101; el artículo de PeruFoodNet | CLIP clasifica comida sin entrenamiento y reporta resultados en Food-101; el artículo de PeruFoodNet describe los datos, pero no evalúa modelos |
| 2026-12-16 | Modelos: CLIP ViT-B/16 y ViT-B/32 | CLIP ViT-L/14; SigLIP | Licencia MIT y caben en mi GPU de 4 GB en media precisión; ViT-L/14 es unas tres veces más grande |
| 2026-12-16 | Agrupar fotos del mismo plato y sesión antes de dividir (consecutivas ≥ 0,88 o cualquier par ≥ 0,93) | Partición al azar; agrupar solo copias exactas | El 23,5 % de las fotos de prueba tendría una gemela en entrenamiento con partición al azar; no hay copias exactas, así que agrupar solo esas no cambia nada |
| 2026-12-16 | Bajar el umbral de «casi idénticas» de 0,95 a 0,93 | Mantener 0,95 | Con 0,95, en una revisión a ojo los 4 pares más parecidos entre prueba y entrenamiento seguían siendo el mismo plato |
| 2026-12-16 | Partición 70 / 15 / 15 por plato, semilla 42 | 80 / 10 / 10 | Más fotos de validación y prueba dan intervalos de confianza más estrechos; las fotos de entrenamiento solo las usa la referencia clásica |
| 2026-12-16 | Frases en inglés con el nombre del plato sin tildes | Frases en español | CLIP se entrenó sobre todo con textos en inglés; los nombres de platos se mantienen en español porque así aparecen en internet |
| 2026-12-16 | Elegir la configuración por acierto top-1 en validación: ViT-B/16 con «a type of Peruvian food» | Elegir por top-3 (ganaría ViT-B/32) | El top-1 es la respuesta principal que ve el usuario; la prueba se mide una sola vez por configuración |
| 2026-12-16 | Referencia clásica: histograma de color + regresión logística | Ninguna referencia entrenada | Muestra cuánto se puede lograr sin aprendizaje profundo y permite medir cuánto infla una partición al azar |
| 2026-12-16 | Conservar las 4 fotos de menos de 224 píxeles | Eliminarlas | CLIP redimensiona todas las fotos a 224 píxeles y las cuatro se reconocen a simple vista |
| 2026-12-19 | Primer ajuste: clasificador lineal sobre CLIP ViT-B/16 congelado | Ajuste fino completo; LoRA | Es el método que evalúa el artículo base, entrena solo 20 520 parámetros y corre en mi equipo en menos de un minuto |
| 2026-12-19 | Reportar también el acierto por bloques y por similitud con el entrenamiento | Reportar solo la prueba oficial | Las fotos vienen de pocos hogares y un acierto tan alto puede depender de fotos parecidas |
| 2026-12-24 | Mejora del CP3: ajustar el codificador de imágenes de CLIP con LoRA y fotos variadas | Ajuste fino completo; mantener solo el clasificador lineal | El clasificador lineal falla en fotos poco parecidas a las de entrenamiento; LoRA adapta CLIP y cabe en 4 GB |
| 2026-12-24 | Elegir la configuración por pérdida en validación cuando el top-1 difiere en dos fotos o menos | Elegir solo por top-1 | Una o dos fotos no distinguen configuraciones; la pérdida también refleja la confianza |
