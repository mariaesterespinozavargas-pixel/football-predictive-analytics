# Datos para la app publicada

Esta rama solo guarda archivos grandes que la app publicada en Render descarga al construirse:

- `futbol.db.gz`: la base SQLite comprimida (partidos, equipos, alias). `scripts/preparar_render.py` la copia a Supabase.
- `modelos.pkl`: los modelos entrenados con `scripts/train_models.py`.

El código está en la rama principal. Para actualizar: regenerar los dos archivos, subirlos aquí y cambiar sus huellas SHA-256 en `scripts/preparar_render.py`.
