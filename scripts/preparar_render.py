"""Prepara la API publicada en Render. Se corre en el paso de "build".

1. Descarga los modelos (models/modelos.pkl) y la base de datos comprimida
   desde la rama `datos-render` del repositorio, y comprueba su huella
   SHA-256 (si no coincide, se detiene: nunca se carga un archivo cambiado).
2. Si DATABASE_URL apunta a PostgreSQL (Supabase), copia las tablas de la
   base SQLite a PostgreSQL. Solo lo hace cuando los datos cambiaron: la
   huella de la base copiada queda guardada en la tabla app_meta.
   Los análisis guardados (tabla analyses) no se borran.

Uso:
    python scripts/preparar_render.py            # lo que hace Render
    python scripts/preparar_render.py --forzar   # copia aunque la huella sea igual

Para publicar datos o modelos nuevos: subirlos a la rama datos-render y
cambiar las huellas de ARCHIVOS (ver docs/DESPLIEGUE.md).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import os
import shutil
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATOS_URL = os.environ.get(
    "DATOS_URL",
    "https://raw.githubusercontent.com/mariaesterespinozavargas-pixel/football-predictive-analytics/datos-render",
)
ARCHIVOS = {
    "modelos.pkl": "2f1aac6c5fa5c505d030437d86098f859f41def0d3748cce120a57692482c69d",
    "futbol.db.gz": "20460a8446b5d64441f9873d4feee62c610414d3b51f9fb68c6f5a8c34db5d69",
}
MODELOS = ROOT / "models" / "modelos.pkl"
BASE_SQLITE = ROOT / "data" / "futbol.db"
TABLAS_QUE_SE_CONSERVAN = {"analyses"}
LOTE = 20_000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def descargar(nombre: str, destino: Path, intentos: int = 3) -> None:
    """Descarga un archivo y comprueba su huella. Si ya está y coincide, no hace nada."""
    esperado = ARCHIVOS[nombre]
    if destino.exists() and sha256(destino) == esperado:
        print(f"{nombre}: ya estaba")
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(destino.suffix + ".parcial")
    for i in range(1, intentos + 1):
        try:
            with urllib.request.urlopen(f"{DATOS_URL}/{nombre}", timeout=120) as r, open(tmp, "wb") as fh:
                shutil.copyfileobj(r, fh)
            break
        except OSError as e:
            if i == intentos:
                raise
            print(f"{nombre}: falló la descarga ({e}), reintento {i}")
            time.sleep(5 * i)
    real = sha256(tmp)
    if real != esperado:
        tmp.unlink()
        raise SystemExit(f"{nombre}: la huella no coincide ({real}). No se usa el archivo.")
    tmp.replace(destino)
    print(f"{nombre}: descargado ({destino.stat().st_size / 1e6:.1f} MB)")


def preparar_sqlite() -> str:
    """Deja data/futbol.db descomprimida y devuelve la huella del archivo comprimido."""
    gz = ROOT / "data" / "futbol.db.gz"
    descargar("futbol.db.gz", gz)
    with gzip.open(gz, "rb") as src, open(BASE_SQLITE, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return ARCHIVOS["futbol.db.gz"]


def copiar_a_postgres(url: str, huella: str, forzar: bool = False) -> None:
    from sqlalchemy import text

    from src import database as db

    engine = db.get_engine(url)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE IF NOT EXISTS app_meta (clave VARCHAR(40) PRIMARY KEY, valor TEXT)"))
        actual = conn.execute(text("SELECT valor FROM app_meta WHERE clave = 'huella_datos'")).scalar()
    if actual == huella and not forzar:
        print("PostgreSQL ya tiene estos datos: no se copia nada")
        return

    origen = sqlite3.connect(BASE_SQLITE)
    tablas = [t for t in db.metadata.sorted_tables if t.name not in TABLAS_QUE_SE_CONSERVAN]
    inicio = time.time()
    raw = engine.raw_connection()  # COPY necesita la conexión de psycopg2
    try:
        cur = raw.cursor()
        for t in reversed(tablas):
            cur.execute(f'DROP TABLE IF EXISTS "{t.name}" CASCADE')
        raw.commit()
        db.init_db(engine)  # crea las tablas que faltan (analyses se queda como estaba)
        for t in tablas:
            columnas = [c.name for c in t.columns]
            lista = ", ".join(f'"{c}"' for c in columnas)
            leer = origen.execute(f'SELECT {lista} FROM "{t.name}"')
            filas = 0
            while True:
                lote = leer.fetchmany(LOTE)
                if not lote:
                    break
                buf = io.StringIO()
                csv.writer(buf).writerows(lote)  # None se escribe vacío = NULL
                buf.seek(0)
                cur.copy_expert(f'COPY "{t.name}" ({lista}) FROM STDIN WITH (FORMAT csv)', buf)
                filas += len(lote)
            if "id" in columnas:
                cur.execute(f"SELECT setval(pg_get_serial_sequence('\"{t.name}\"', 'id'), "
                            f'COALESCE((SELECT MAX(id) FROM "{t.name}"), 0) + 1, false)')
            print(f"  {t.name}: {filas} filas")
        cur.execute("CREATE INDEX IF NOT EXISTS ix_matches_date ON matches (date)")
        cur.execute("INSERT INTO app_meta (clave, valor) VALUES ('huella_datos', %s) "
                    "ON CONFLICT (clave) DO UPDATE SET valor = EXCLUDED.valor", (huella,))
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()
        origen.close()
    print(f"Copia a PostgreSQL lista en {time.time() - inicio:.0f} s")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--forzar", action="store_true", help="copiar a PostgreSQL aunque los datos no cambiaran")
    args = p.parse_args()

    descargar("modelos.pkl", MODELOS)
    huella = preparar_sqlite()
    url = os.environ.get("DATABASE_URL", "")
    if url.startswith(("postgres://", "postgresql://")):
        copiar_a_postgres(url, huella, args.forzar)
        BASE_SQLITE.unlink()  # en Render la app usa PostgreSQL; la copia local ya no hace falta
    else:
        print("Sin DATABASE_URL de PostgreSQL: la app usará data/futbol.db")
    (ROOT / "data" / "futbol.db.gz").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
