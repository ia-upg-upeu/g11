# gXX – Nombre del proyecto

> **Plantilla del proyecto aplicado – Inteligencia Artificial (Especialización en Ciencia de Datos, UPeU).**
> Reemplacen todo lo que está entre `< >` y borren los bloques de instrucciones (las líneas que empiezan con `>`) a medida que completen cada sección.

| | |
|---|---|
| **Grupo** | gXX |
| **Integrantes** | <Nombre 1 (@usuario1)>, <Nombre 2 (@usuario2)> |
| **Cliente** | <real o ficticio; si usan una propuesta de caso del profesor, indíquenlo> |
| **Modalidad** | <texto / imagen / multimodal> |
| **Estado** | CP1 ☐ · CP2 ☐ · Artículo ☐ · CP3 ☐ · CP4 ☐ · Final ☐ |

## 1. Problema y cliente (CP1)
> ¿Qué problema real resuelven? ¿Quién es el cliente o usuario? ¿Por qué importa? ¿Cómo sabremos que la solución funciona (métricas de éxito)?

<texto>

**PEAS del agente/aplicación**

| Desempeño | Entorno | Actuadores | Sensores |
|---|---|---|---|
| <métricas> | <dónde opera> | <qué produce> | <qué entradas recibe> |

## 2. Artículo científico base (CP1 · validado por el profesor)
> Referencia completa, enlace (DOI/arXiv) y, en 3–5 líneas, qué propone el artículo y qué parte se usará en el proyecto.

- **Referencia:** <Autor, A. et al. Título. Venue, año. https://...>
- **Idea central:** <...>
- **Qué reproducimos o adaptamos:** <...>

## 3. Datos (CP2)
> Fuente, licencia, tamaño, partición (entrenamiento/validación/prueba), preprocesamiento y riesgos (privacidad, sesgos).
> **Los datos completos no van al repositorio**: dejen aquí el enlace y las instrucciones de descarga (ver `data/README.md`).

## 4. Línea base (CP2)
> Modelo preentrenado elegido (enlace en Hugging Face u otro), cómo se evaluó sin ajuste y resultados.

| Modelo | Métrica 1 | Métrica 2 | Observaciones |
|---|---|---|---|
| <modelo base> | | | |

## 5. Mejora sobre la línea base (CP3)
> Contribución de ajuste o mejora **acordada con el profesor**. No tiene que ser LoRA: puede ser ajuste fino (completo o eficiente), ingeniería de prompts, RAG, aumento o curaduría de datos, destilación, cambio de arquitectura u otra propuesta justificada. Describan qué hicieron, los parámetros principales y la comparación con la línea base. Detalles en `docs/experiments.md`.

- **Mejora acordada:** <descripción y fecha del acuerdo con el profesor>

| Modelo / versión | Métrica 1 | Métrica 2 | Δ vs. línea base |
|---|---|---|---|
| Línea base | | | |
| Con la mejora | | | |

## 6. Aplicación con LLM/VLM: RAG y/o agentes (CP4)
> Arquitectura (diagrama), componentes, herramientas del agente, fuente de documentos del RAG y ejemplos de uso.

```
usuario → app/ → recuperador (RAG) → LLM/VLM → respuesta
                   └→ herramientas del agente
```

## 7. Resultados, riesgos y limitaciones (Final)
> Resultados finales, análisis de errores, riesgos éticos y de seguridad (privacidad, alucinaciones, sesgos) y limitaciones.

## 8. Cómo ejecutar
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # completar las variables (nunca subir .env)
python -m pytest             # pruebas rápidas
python app/app.py            # interfaz de demostración
```

## 9. Informe final (Final)
- Proyecto en Overleaf (enlace de lectura): <https://www.overleaf.com/read/...>
- PDF: `docs/report/final-report.pdf`

## 10. Créditos y licencias
> Modelos, bibliotecas, código de terceros y datos usados, con su licencia. Indiquen claramente qué desarrolló el grupo.

## 11. Bitácora de entregas
| Entrega | PR | Tag | Fecha |
|---|---|---|---|
| CP1 | #<n> | `cp1` | |
| CP2 | | `cp2` | |
| CP3 | | `cp3` | |
| CP4 | | `cp4` | |
| Final | | `final` | |
