# Flujo de trabajo del grupo

Todo cambio entra en `main` **solo por Pull Request (PR) aprobado por el profesor**.

## Ciclo de cada entrega (CP1, CP2, CP3, CP4 y Final)

```bash
git checkout main && git pull            # empiecen siempre desde main actualizada
git checkout -b deliverable-cp1              # luego: deliverable-cp2, deliverable-cp3, deliverable-cp4, deliverable-final
# ... trabajar ...
git add <archivos>
git commit -m "Add problem statement and PEAS table"
git push -u origin deliverable-cp1
```

1. En GitHub, abran el PR **base: `main` ← compare: `deliverable-cp1`**.
2. Usen la plantilla de la etapa agregando `?template=CP1.md` al enlace de comparación:
   `https://github.com/ia-upg-upeu/gXX-proyecto/compare/main...deliverable-cp1?template=CP1.md`
3. Título: `CP1 – Problema, cliente y artículo base (gXX)`.
4. Fecha límite del PR: **viernes a las 23:59** (CP3 y CP4 admiten entrega anticipada durante la semana).
5. El profesor revisa; si pide cambios, respondan con nuevos commits en la misma rama.
6. Después del merge, marquen la entrega:
   ```bash
   git checkout main && git pull
   git tag cp1 && git push origin cp1
   ```

## Buenas prácticas (forman parte de la evaluación)
- Commits pequeños y frecuentes, con mensajes claros en inglés y en imperativo (ej.: `Add baseline evaluation`).
- Ambos integrantes deben tener commits propios.
- Nada de archivos grandes (> 50 MB), datos completos ni pesos de modelos: usen enlaces (Google Drive, Hugging Face).
- Nunca suban claves ni credenciales: usen `.env` (ignorado) y documenten las variables en `.env.example`.
- Registren decisiones en `docs/decisions.md` y experimentos en `docs/experiments.md`.
- **Idioma:** el código (nombres de archivos, funciones, variables, clases, ramas y mensajes de commit) va en **inglés**. README, documentación en `docs/`, descripciones de PR y comentarios en el código pueden ir en español.
