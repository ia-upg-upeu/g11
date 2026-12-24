# PlatoSeguro: reconocer platos peruanos en una foto y avisar posibles alérgenos

| | |
|---|---|
| **Grupo** | g11 |
| **Autor** | Marvin Aguilar (@marvin-aguilar) |
| **Curso** | Inteligencia Artificial · Especialización en Ciencia de Datos · UPeU · Dr. Marcondes Ricarte |
| **Cliente** | Ficticio: agencia de turismo gastronómico de Lima |
| **Modalidad** | Imagen (visión por computadora con un modelo imagen-texto) |
| **Estado** | CP1 ☑ · CP2 ☑ · CP3 ☑ |

## En pocas palabras

Una persona con alergia a los mariscos llega a un restaurante peruano y ve un plato que no conoce. La idea de PlatoSeguro es recibir una foto del plato, decir qué plato es (con tres opciones y su nivel de confianza) y avisar qué ingredientes que suelen causar alergia lleva normalmente ese plato, siempre con la indicación de confirmarlo con el restaurante.

En el CP1 definí el problema, el cliente y el artículo base. En el CP2 preparé las 4 000 fotos de PeruFoodNet sin trampas (descubrí que muchas son el mismo plato fotografiado varias veces) y medí cuánto acierta CLIP, un modelo que reconoce imágenes sin entrenamiento previo: **44 % en el primer intento y 64 % entre sus cinco primeras opciones**, frente al 2,5 % que daría el azar. Con un primer ajuste (un clasificador sencillo entrenado sobre CLIP) el acierto en las mismas fotos de prueba sube a **93,5 %**. En el CP3 ajusté el propio CLIP con LoRA: **93,8 %** en prueba y, en la comprobación más exigente, de 90,4 % a **92,4 %**.

## Mis entregas

| Entrega | Qué contiene | Dónde verlo |
|---|---|---|
| **CP1**: problema, cliente y artículo base | Problema, cliente, métricas, PEAS, artículo base y viabilidad | [Sección 1](#1-problema-y-cliente-cp1) · [Sección 2](#2-artículo-científico-base-cp1) · [Decisiones](docs/decisions.md) · [Diapositivas](docs/presentations/cp1/cp1-problema-cliente-y-articulo.pdf) · [Informe PDF](docs/presentations/cp1/informe-cp1.pdf) · [Informe Word](docs/presentations/cp1/informe-cp1.docx) |
| **CP2**: datos y línea base | Datos sin fuga, línea base medida y análisis de errores | [Sección 3](#3-datos-cp2) · [Sección 4](#4-línea-base-cp2) · [Detalle de los datos](data/README.md) · [Experimentos](docs/experiments.md) · [Diapositivas](docs/presentations/cp2/cp2-datos-y-linea-base.pdf) · [Informe PDF](docs/presentations/cp2/informe-cp2.pdf) · [Informe Word](docs/presentations/cp2/informe-cp2.docx) |
| **CP3**: mejora del modelo | Ajuste fino con LoRA, comparación con la línea base y análisis de errores | [Sección 5](#5-mejora-del-modelo-ajuste-fino-con-lora-cp3) · [Experimentos](docs/experiments.md) · [Diapositivas](docs/presentations/cp3/cp3-mejora-del-modelo.pdf) |
| **Artículo base**: CLIP | Idea, método, resultados, análisis crítico, relación con PlatoSeguro y primer ajuste | [Diapositivas](docs/presentations/base-paper.pdf) · [Sección 2](#2-artículo-científico-base-cp1) |

## 1. Problema y cliente (CP1)

En un alimento envasado, la etiqueta debe avisar si contiene ingredientes que suelen causar alergia, como pescado, crustáceos, huevo, leche, maní o cereales con gluten (Codex Alimentarius, norma CXS 1-1985). En un plato servido en un restaurante no hay etiqueta. La cocina peruana usa con frecuencia varios de esos ingredientes, y muchos no se ven en la foto: la leche y la galleta de la papa a la huancaína, el pescado del ceviche o los mariscos del arroz con mariscos. Para un turista o para alguien que no conoce el plato, el primer obstáculo es saber **qué plato tiene delante**.

- **Cliente (ficticio):** una agencia de turismo gastronómico de Lima que organiza recorridos por restaurantes.
- **Usuarios:** turistas y comensales con alergias alimentarias, y los guías que los acompañan.
- **Entrada:** una foto del plato tomada con el celular.
- **Salida:** las tres opciones de plato más probables con su confianza y la lista de alérgenos que ese plato lleva habitualmente, con el aviso «confirme con el restaurante».
- **Fuera de alcance:** diagnóstico médico, garantizar que un plato no tenga alérgenos, la receta exacta de cada restaurante y el cálculo de calorías.

**Métricas de éxito**

| Métrica | Qué mide | Por qué importa |
|---|---|---|
| Acierto top-1 | El primer plato propuesto es el correcto | Es la respuesta principal |
| Acierto top-3 | El plato correcto está entre las tres opciones | El usuario ve tres opciones y puede elegir |
| F1 macro | Rendimiento promedio, con el mismo peso para los 40 platos | Evita que unos pocos platos fáciles oculten a los difíciles |
| Errores que ocultan pescado o mariscos | Casos en que el plato real los lleva y el propuesto no | Es el error más peligroso para una persona alérgica |

**PEAS del agente/aplicación**

| Desempeño | Entorno | Actuadores | Sensores |
|---|---|---|---|
| Acierto top-1 y top-3, F1 macro, errores que ocultan alérgenos | Mesas de restaurantes y casas; luz, ángulo y vajilla variables; platos servidos en táper u olla | Tres opciones de plato con confianza, lista de alérgenos habituales y aviso de confirmación | Cámara del celular (foto del plato) |

## 2. Artículo científico base (CP1)

- **Artículo:** Radford, A. et al. *Learning Transferable Visual Models From Natural Language Supervision*. Proceedings of the 38th International Conference on Machine Learning (ICML), PMLR 139: 8748–8763, 2021. <https://arxiv.org/abs/2103.00020>
- **Idea central:** CLIP aprendió con 400 millones de pares de imagen y texto de internet a relacionar fotos con descripciones. Así puede clasificar sin entrenamiento previo (*zero-shot*): compara la foto con una frase por clase, por ejemplo «a photo of ceviche, a type of food.», y elige la más parecida. En Food-101, un conjunto de 101 platos internacionales, acierta 84,4 % con ViT-B/32 y 89,2 % con ViT-B/16 sin entrenar; con un clasificador simple entrenado sobre sus características llega a 88,8 % y 92,8 % (tablas 10 y 11 del artículo).
- **Qué adapto:** la clasificación *zero-shot* con plantillas de texto como línea base, la plantilla que el artículo recomienda para comida y la comparación de dos tamaños de modelo (ViT-B/32 y ViT-B/16).
- **Diferencias con el artículo:** uso platos peruanos, en su mayoría ausentes de Food-101, y una partición agrupada por sesión de fotos (sección 3).
- **Fuente de los datos:** Arzola Gutiérrez, M. F., Canchari Muñoz, E. A. y Escobedo Cárdenas, E. J. *PeruFoodNet: A unique dataset of traditional Peruvian food for image recognition systems and allergenic ingredient inference*. Data in Brief 60, 111604, 2025. <https://doi.org/10.1016/j.dib.2025.111604>

**Viabilidad técnica**

| Recurso | Elección | Motivo |
|---|---|---|
| Modelo | CLIP ViT-B/16 y ViT-B/32 (`openai/clip-vit-base-patch16`, `-patch32`), licencia MIT | Unos 150 millones de parámetros; caben en mi GPU en media precisión |
| Datos | PeruFoodNet, 4 000 fotos de 40 platos, CC BY 4.0 | Público, peruano y con licencia que permite modificarlo |
| Cómputo | GPU NVIDIA RTX 3050 de 4 GB | Evaluar validación y prueba con los dos modelos tarda unos 6 minutos |

## 3. Datos (CP2)

**Fuente:** [PeruFoodNet](https://data.mendeley.com/datasets/hxhbbm497d/3) (Universidad de Lima, versión 3, Mendeley Data, DOI 10.17632/hxhbbm497d.3), licencia **CC BY 4.0**. Contiene 4 000 fotos JPG en color de 40 platos típicos, 100 por plato. El repositorio no incluye las fotos; [`data/README.md`](data/README.md) explica cómo descargarlas.

**Revisión de las fotos:** todas abren bien y están en color. No hay copias exactas (comparé su huella SHA-256). Cuatro fotos miden menos de 224 píxeles de lado; las conservé porque CLIP redimensiona cada foto a 224 píxeles.

**Hallazgo: muchas fotos son el mismo plato.** Los archivos están numerados por sesiones: por ejemplo, del ceviche 16 al 33 es el mismo plato fotografiado desde distintos ángulos. Si las fotos se reparten al azar, una puede quedar en entrenamiento y su «gemela» en prueba, y el resultado sale mejor de lo real.

**Cómo lo resolví:** calculé con CLIP ViT-B/32 cuánto se parecen dos fotos (similitud coseno, de 0 a 1) y agrupé dentro de cada plato:
1. fotos con números consecutivos y similitud de 0,88 o más (misma sesión);
2. cualquier par de fotos con similitud de 0,93 o más (mismo plato fotografiado de nuevo).

Elegí los dos valores revisando a ojo pares de fotos: con 0,95 todavía quedaban en prueba fotos del mismo plato que estaba en entrenamiento. Resultaron 1 244 grupos; cada grupo va completo a una sola partición (70 / 15 / 15 por plato, semilla 42).

| Partición | Fotos | Por plato (mín.–máx.) | Uso |
|---|---|---|---|
| Entrenamiento | 2 931 | 68–89 | Entrenar el método clásico de referencia y el primer ajuste |
| Validación | 549 | 6–19 | Elegir modelo, plantilla y regularización del ajuste |
| Prueba | 520 | 2–15 | Medición final, una vez por configuración |

**Comprobación de fuga:** proporción de fotos de prueba que tienen una foto muy parecida del mismo plato en entrenamiento.

| Similitud con la foto más parecida de entrenamiento | Partición al azar | Mi partición por grupos |
|---|---|---|
| 0,95 o más (casi idéntica) | 23,5 % | **0 %** |
| 0,93 o más | 51,8 % | **0 %** |
| 0,90 o más | 83,7 % | 36,5 % |

La partición completa está en [`eval/split_manifest.csv`](eval/split_manifest.csv) y el resumen en [`eval/data_report.json`](eval/data_report.json).

**Riesgos y límites de los datos**
- Las fotos vienen de pocos hogares y sesiones: se repiten vajillas, mesas y manteles, y un modelo puede aprender el fondo en lugar del plato.
- El agrupamiento automático no es perfecto: en una revisión a ojo de los 8 pares de prueba y entrenamiento más parecidos, 3 seguían siendo el mismo plato.
- Algunos platos tienen pocas fotos de prueba (Tallarín saltado, 2; Patasca y Tallarines rojos, 6), porque casi todas sus fotos son de una misma sesión. Su acierto individual es muy inestable.
- Cada plato tiene una sola preparación por foto; no hay fotos con varios platos ni fotos de cartas o menús.
- Algunas fotos muestran manos o personas de fondo. No publico las fotos en el repositorio.

## 4. Línea base (CP2)

**Tarea:** dada una foto, elegir uno de los 40 platos.
**Línea base:** CLIP sin entrenamiento (*zero-shot*). Para cada plato escribo una frase en inglés con su nombre sin tildes, la convierto en un vector y elijo el plato cuya frase se parece más a la foto. Comparé dos modelos y dos plantillas en validación y elegí la de mayor acierto top-1; luego medí la prueba una sola vez por configuración.

Plantillas: «a photo of {plato}, a type of food.» (la del artículo) y «a photo of {plato}, a type of Peruvian food.».

### Validación (549 fotos): elección de la configuración

| Modelo | Plantilla | Top-1 [IC 95 %] | Top-3 | Top-5 | F1 macro |
|---|---|---|---|---|---|
| Azar | — | 2,5 % | 7,5 % | 12,5 % | — |
| CLIP ViT-B/32 | food | 42,3 % [38,1; 46,4] | 60,3 % | 65,8 % | 0,35 |
| CLIP ViT-B/32 | Peruvian food | 43,0 % [39,0; 47,0] | 61,7 % | 67,6 % | 0,35 |
| CLIP ViT-B/16 | food | 42,1 % [38,1; 46,3] | 57,6 % | 64,7 % | 0,33 |
| **CLIP ViT-B/16** | **Peruvian food** | **44,3 % [40,3; 48,6]** | 57,2 % | 63,6 % | 0,34 |
| Histograma de color + regresión logística | — | 46,1 % | — | — | — |

### Prueba (520 fotos): línea base oficial

| Modelo | Plantilla | Top-1 [IC 95 %] | Top-3 | Top-5 | F1 macro |
|---|---|---|---|---|---|
| CLIP ViT-B/32 | food | 37,9 % [33,8; 42,1] | 54,4 % | 61,7 % | 0,31 |
| CLIP ViT-B/32 | Peruvian food | 37,5 % [33,3; 41,7] | 56,2 % | 63,7 % | 0,30 |
| CLIP ViT-B/16 | food | 41,9 % [37,7; 46,2] | 54,0 % | 63,3 % | 0,33 |
| **CLIP ViT-B/16** | **Peruvian food** | **44,0 % [40,0; 48,3]** | **57,3 %** | **64,0 %** | **0,35** |
| Histograma de color + regresión logística | — | 46,0 % [41,7; 50,4] | — | — | 0,43 |

**Lectura**
- CLIP reconoce platos peruanos mucho peor que comida internacional: 44 % frente al 89 % que el artículo reporta en Food-101 con el mismo modelo.
- Las diferencias entre modelos y plantillas son pequeñas y sus intervalos se superponen.
- El método clásico, que solo mira colores pero sí se entrenó con 2 931 fotos, empata con CLIP: diferencia pareada CLIP − clásico de −1,9 puntos, IC 95 % [−8,3; 4,4]. Fallan en fotos distintas: 145 fotos solo las acierta CLIP y 155 solo el clásico; ambos fallan en el 26 %.
- **La partición al azar engaña:** con ella, el mismo método clásico sube de 46,0 % a 69,5 % (+23,5 puntos), solo por las fotos gemelas.
- CLIP nunca acierta 15 de los 40 platos en prueba, entre ellos ocopa, olluquito, chanfainita, causa limeña, papa a la huancaína y humitas. En cambio, el ají de gallina funciona como «imán»: muchos platos amarillos terminan clasificados como ají de gallina.
- Cuando CLIP acierta, su confianza media es 0,51; cuando falla, 0,30. Una confianza baja es una buena señal para pedir al usuario que confirme el plato.

### Análisis de errores (12 errores de validación, [`eval/error_analysis.csv`](eval/error_analysis.csv))

Elegí 12 errores al azar (semilla 7) entre los 306 de validación y los revisé a ojo.

| Tipo | Casos | Ejemplo |
|---|---|---|
| Plato parecido | 6 | Aguadito → Caldo de gallina: ambas son sopas de pollo con verduras |
| Nombre poco conocido para el modelo | 2 | Ocopa → Ají de gallina: ninguna de las tres opciones es correcta |
| Presentación poco común | 2 | Carapulcra servida en táper → Escabeche |
| Sin causa visible | 2 | Ceviche con camote y choclo bien visibles → Papa a la huancaína |

En **3 de los 12 errores**, el plato propuesto no lleva habitualmente pescado ni mariscos, aunque el plato real sí: pulpo al olivo → choclo con queso, arroz con mariscos → arroz chaufa y ceviche → papa a la huancaína. Las confusiones más frecuentes en prueba son humitas → tamales (13) y pulpo al olivo → choclo con queso (13).

### Primer ajuste: clasificador lineal sobre CLIP

El artículo base muestra que entrenar un clasificador simple sobre las características de CLIP mejora su resultado (sección 3.2). Apliqué esa idea: CLIP ViT-B/16 queda congelado, convierte cada foto en 512 números y una regresión logística aprende a cuál de los 40 platos corresponden.

- **Entrenamiento:** 2 931 fotos; 20 520 parámetros entrenados; semilla 42.
- **Hiperparámetro:** probé nueve valores de C y elegí C = 300 por acierto en validación (92,3 %). Entre C = 10 y C = 300 la validación casi no cambia (91,8 % a 92,3 %).
- **Prueba:** las mismas 520 fotos y métricas de la línea base.

| Modelo | Top-1 [IC 95 %] | Top-3 | Top-5 | F1 macro |
|---|---|---|---|---|
| Línea base: CLIP ViT-B/16 sin entrenar | 44,0 % [40,0; 48,3] | 57,3 % | 64,0 % | 0,35 |
| Primer ajuste: CLIP ViT-B/16 + clasificador lineal | **93,5 % [91,3; 95,6]** | **97,7 %** | **99,0 %** | **0,92** |
| Diferencia | +49,4 puntos [44,8; 53,8] | +40,4 | +35,0 | +0,57 |

**Lectura**
- El ajuste corrige 267 fotos, empeora 10 y en 24 fallan los dos modelos.
- No basta con tener fotos de entrenamiento: el histograma de color, entrenado con las mismas fotos, se queda en 46,0 %.
- **Errores que ocultan pescado o mariscos:** de 68 fotos de cinco platos marinos (ceviche, arroz con mariscos, chicharrón de mariscos, choritos a la chalaca y pulpo al olivo), la línea base propone un plato no marino en 23 y el ajuste en 2, ambas de arroz con mariscos confundido con arroz chaufa.
- **Corregidos:** pulpo al olivo (antes, choclo con queso) y ocopa (antes, rocoto relleno). **Persistentes:** ocopa → papa a la huancaína y sopa a la minuta → caldo de gallina, platos muy parecidos a la vista.
- El acierto en entrenamiento es 100 % y en validación 92,3 %: hay una brecha de sobreajuste moderada.

**Prueba más exigente** ([`eval/adjustment/linear_probe_check.json`](eval/adjustment/linear_probe_check.json)). Como las fotos vienen de pocos hogares, comprobé si el resultado depende de que la prueba se parezca al entrenamiento:

| Comprobación | Fotos | Sin entrenar | Primer ajuste |
|---|---|---|---|
| Cinco bloques de fotos consecutivas por plato, cada uno evaluado sin haberlo visto | 4 000 | 41,5 % | 90,3 % |
| Prueba oficial, similitud con entrenamiento de 0,90 o más | 313 | 47,0 % | 99,7 % |
| Prueba oficial, similitud de 0,85 a 0,90 | 162 | 41,4 % | 92,0 % |
| Prueba oficial, similitud menor de 0,85 | 45 | 33,3 % | 55,6 % |

La mejora se mantiene con bloques completos, pero el ajuste falla casi la mitad de las veces en las fotos menos parecidas a las de entrenamiento. Con fotos de otros restaurantes, vajillas o cámaras el acierto puede ser menor que 93,5 %.

Registro completo de experimentos en [`docs/experiments.md`](docs/experiments.md) y decisiones en [`docs/decisions.md`](docs/decisions.md).

## 5. Mejora del modelo: ajuste fino con LoRA (CP3)

El primer ajuste deja CLIP congelado y falla casi la mitad de las veces en las fotos menos parecidas a las de entrenamiento. En esta mejora también se ajusta la parte de CLIP que mira la foto.

- **Método:** LoRA. Los pesos originales de CLIP ViT-B/16 no cambian; junto a las capas de atención (consulta y valor, 12 bloques) se entrena una corrección pequeña. Código en [`src/project/lora.py`](src/project/lora.py) y [`scripts/train_lora.py`](scripts/train_lora.py).
- **Punto de partida:** los vectores de los 40 platos empiezan siendo las frases de la línea base, así que el modelo arranca con el mismo acierto de CLIP sin entrenar.
- **Fotos variadas:** en cada vuelta cada foto se recorta, se refleja y cambia de luz y color al azar.
- **Parámetros entrenados:** 315 392 (cerca del 0,2 % de CLIP).
- **Hiperparámetros:** rango 8, alfa 16, AdamW, tasa de aprendizaje 0,0002, decaimiento 0,05, lote de 32, 8 vueltas, semilla 42.

**Elección en validación (549 fotos).** Las tres mejores configuraciones quedan a dos fotos de distancia o menos, por lo que elegí la de menor pérdida.

| Configuración | Top-1 | Pérdida |
|---|---|---|
| Sin variar las fotos, tasa 0,0002 | 94,0 % | 0,203 |
| **Fotos variadas, tasa 0,0002** | **94,2 %** | **0,199** |
| Fotos variadas, tasa 0,0005 | 94,4 % | 0,237 |
| Fotos variadas, tasa 0,001 | 92,5 % | 0,386 |

**Curva de la configuración elegida** ([`eval/finetuning/final.json`](eval/finetuning/final.json))

| Vuelta | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Acierto en entrenamiento | — | 78,9 % | 98,8 % | 99,7 % | 99,8 % | 99,9 % | 99,9 % | 99,8 % | 99,8 % |
| Acierto en validación | 44,4 % | 89,3 % | 91,6 % | 91,4 % | 93,3 % | 93,6 % | 93,6 % | 94,4 % | 94,2 % |
| Pérdida en validación | 2,316 | 0,393 | 0,306 | 0,273 | 0,244 | 0,231 | 0,210 | 0,195 | 0,199 |

### Comparación con la línea base (las mismas 520 fotos de prueba)

| Modelo | Top-1 [IC 95 %] | Top-3 | Top-5 | F1 macro |
|---|---|---|---|---|
| Línea base: CLIP sin entrenar | 44,0 % [40,0; 48,3] | 57,3 % | 64,0 % | 0,35 |
| Primer ajuste: clasificador lineal | 93,5 % [91,3; 95,6] | 97,7 % | 99,0 % | 0,92 |
| **Mejora: LoRA** | **93,8 % [91,7; 95,8]** | **98,8 %** | **99,2 %** | **0,92** |

| Comprobación exigente | Fotos | Sin entrenar | Clasificador lineal | LoRA |
|---|---|---|---|---|
| Cinco bloques de fotos consecutivas, cada uno evaluado sin haberlo visto | 4 000 | 41,5 % | 90,4 % | **92,4 %** |
| Prueba, similitud con entrenamiento de 0,90 o más | 313 | 47,0 % | 99,7 % | 99,0 % |
| Prueba, similitud de 0,85 a 0,90 | 162 | 41,4 % | 92,0 % | 93,2 % |
| Prueba, similitud menor de 0,85 | 45 | 33,3 % | 55,6 % | 60,0 % |

**Lectura**
- Frente a la línea base, LoRA sube 49,8 puntos, IC 95 % [45,4; 54,2]: corrige 267 fotos y empeora 8.
- Frente al clasificador lineal, en la prueba oficial **empata**: +0,4 puntos [−1,5; 2,3]; corrige 14 fotos y empeora 12.
- En los cinco bloques, con las 4 000 fotos, la ventaja es de **+2,0 puntos** [1,3; 2,7] y aparece en los cinco. El intervalo trata cada foto como independiente, aunque muchas son del mismo plato.
- En las 45 fotos menos parecidas la diferencia son 2 aciertos: no alcanza para afirmar una mejora.

### Análisis de errores

- **Corregidos:** ocopa pasa de 57 % a 100 %, tacu tacu de 73 % a 93 % y cau cau de 60 % a 80 %.
- **Empeoran:** carapulcra baja de 5 a 2 aciertos de 8, y sopa a la minuta de 7 a 5 de 10 (en 4 casos responde caldo de gallina).
- **Persisten:** carapulcra → lentejitas y sopa a la minuta → caldo de gallina, platos parecidos a la vista.
- **Errores que ocultan pescado o mariscos** (68 fotos de cinco platos marinos): 23 en la línea base, 2 en el clasificador lineal y 1 en LoRA (arroz con mariscos → arroz chaufa).
- **Confianza:** media de 0,98 cuando acierta y 0,69 cuando falla. Algunos errores tienen confianza alta, como ceviche → chicharrón de mariscos (0,99), así que el aviso de confirmar con el restaurante sigue siendo necesario.

### Recursos usados

| Recurso | Previsto en el CP1 | Medido |
|---|---|---|
| Tarjeta gráfica | RTX 3050 de 4 GB, media precisión | La misma; máximo de 2,8 GB de memoria |
| Tiempo | Unos 6 minutos para evaluar; no estimé el entrenamiento | 5 minutos por entrenamiento; unos 45 minutos en total (4 configuraciones, modelo final y 5 bloques) |
| Tamaño del ajuste | No estimado | 1,3 MB |

Los pesos no se incluyen en el repositorio; se generan con `python scripts/train_lora.py --run final --test --save`.

## 6. Cómo ejecutar

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py          # descarga PeruFoodNet (758 MB) y verifica su huella
python scripts/prepare_data.py           # revisa las fotos, agrupa por sesión y crea la partición
python scripts/run_baseline.py --split validation
python scripts/run_baseline.py --split test
python scripts/classic_baseline.py       # referencia clásica, con partición agrupada y al azar
python scripts/compare_baselines.py      # comparación pareada en prueba
python scripts/train_linear_probe.py     # primer ajuste: clasificador lineal sobre CLIP
python scripts/check_linear_probe.py     # prueba exigente del ajuste
python scripts/train_lora.py --run final --test --save   # mejora del CP3 (requiere GPU)
for b in 1 2 3 4 5; do python scripts/train_lora.py --run block$b --block $b; done
python scripts/compare_finetuning.py final   # comparación de los tres modelos
python app/app.py                        # demostración local en http://127.0.0.1:7860
python -m pytest -q                      # pruebas rápidas (no requieren GPU ni datos)
```

**Demostración:** `app/app.py` abre una página en el navegador donde se elige una foto y se muestran los tres platos más probables, su confianza y los alérgenos habituales de cada uno ([`src/project/allergens.py`](src/project/allergens.py)). Si la confianza es menor de 60 %, avisa que no está seguro y reúne los alérgenos de las tres opciones. Otra pestaña compara en vivo, con fotos de prueba al azar o con una foto propia, el histograma de color, CLIP sin entrenar y CLIP con el ajuste; la tercera muestra los 40 platos con su acierto. Funciona en la computadora local y no guarda ni envía las fotos. La lista de alérgenos se basa en la receta habitual y no garantiza que un plato sea seguro.

La línea base completa (validación y prueba, cuatro configuraciones) tarda unos 6 minutos en una RTX 3050 de 4 GB.

## 7. Créditos y licencias

- **Datos:** PeruFoodNet, Arzola Gutiérrez, Canchari Muñoz y Escobedo Cárdenas (Universidad de Lima), CC BY 4.0. No modifiqué las fotos; solo creé la partición y las agrupaciones.
- **Modelos:** CLIP ViT-B/32 y ViT-B/16 de OpenAI (licencia MIT), descargados desde Hugging Face.
- **Bibliotecas:** PyTorch, Transformers, scikit-learn, NumPy y Pillow.
- **Plantilla:** estructura del repositorio y flujo de trabajo del curso (Dr. Marcondes Ricarte).
- **Desarrollo propio:** agrupamiento por sesión y partición sin fuga, comprobación de fuga, evaluación de la línea base, referencia clásica, comparación pareada, primer ajuste con su prueba exigente, ajuste fino con LoRA y análisis de errores.
- **Código:** licencia MIT (ver [`LICENSE`](LICENSE)).
