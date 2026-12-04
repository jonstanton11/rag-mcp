"""
Base de datos vectorial LOCAL: SQLite (persistencia) + numpy (búsqueda).

- Todo en un único fichero (`indice_local.db`), sin servidores ni cuentas.
- Búsqueda exacta por similitud coseno. Con libros (miles o decenas de miles de
  fragmentos) tarda milisegundos; a partir de ~1 millón conviene FAISS o Chroma.
- Guarda qué modelo de embeddings se usó, para avisar si se mezclan modelos
  (los vectores de modelos distintos no son comparables).
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

DEFAULT_DB = Path(__file__).resolve().parent / "indice_local.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id         TEXT PRIMARY KEY,
    fuente     TEXT NOT NULL,
    pagina     TEXT,
    texto      TEXT NOT NULL,
    metadata   TEXT NOT NULL,
    embedding  BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_fuente ON chunks (fuente);

CREATE TABLE IF NOT EXISTS archivos (
    fuente     TEXT PRIMARY KEY,
    huella     TEXT NOT NULL,
    chunks     INTEGER NOT NULL,
    indexado   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS info (
    clave TEXT PRIMARY KEY,
    valor TEXT NOT NULL
);
"""


class AlmacenLocal:
    def __init__(self, ruta: str | os.PathLike | None = None):
        self.ruta = str(ruta or os.getenv("INDICE_LOCAL") or DEFAULT_DB)
        Path(self.ruta).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.ruta, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self._cache: tuple[list[str], list[str], np.ndarray] | None = None  # ids, fuentes, matriz

    # ---------- información del índice ----------

    def info(self) -> dict[str, str]:
        with self._lock:
            return dict(self._conn.execute("SELECT clave, valor FROM info").fetchall())

    def comprobar_modelo(self, modelo: str, dimension: int) -> None:
        """Registra el modelo de embeddings la primera vez; después exige que coincida."""
        actual = self.info()
        if not actual.get("modelo_embeddings"):
            with self._lock:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO info (clave, valor) VALUES (?, ?)",
                    [("modelo_embeddings", modelo), ("dimension", str(dimension))],
                )
                self._conn.commit()
            return
        if actual["modelo_embeddings"] != modelo or int(actual["dimension"]) != dimension:
            raise RuntimeError(
                f"El índice local se creó con '{actual['modelo_embeddings']}' ({actual['dimension']} dim.) "
                f"y ahora se usa '{modelo}' ({dimension} dim.). Usa el mismo modelo o crea un índice nuevo "
                "(otro INDICE_LOCAL, o borra el fichero y vuelve a indexar)."
            )

    def total(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def fuentes(self) -> list[dict[str, Any]]:
        with self._lock:
            filas = self._conn.execute(
                "SELECT c.fuente, COUNT(*), a.indexado FROM chunks c "
                "LEFT JOIN archivos a ON a.fuente = c.fuente GROUP BY c.fuente ORDER BY c.fuente"
            ).fetchall()
        return [{"fuente": f, "chunks": n, "indexado": fecha} for f, n, fecha in filas]

    # ---------- escritura ----------

    def huella(self, fuente: str) -> str | None:
        with self._lock:
            fila = self._conn.execute("SELECT huella FROM archivos WHERE fuente = ?", (fuente,)).fetchone()
        return fila[0] if fila else None

    def añadir(self, items: Iterable[dict[str, Any]]) -> int:
        """items: dicts con id, embedding y metadata (que incluye 'text' y 'source')."""
        filas = []
        for it in items:
            meta = dict(it["metadata"])
            texto = meta.get("text", meta.get("texto", ""))
            fuente = os.path.basename(str(meta.get("source", ""))) or "desconocida"
            pagina = meta.get("page_label", meta.get("page"))
            vec = np.asarray(it["embedding"], dtype=np.float32)
            filas.append((str(it["id"]), fuente, None if pagina is None else str(pagina), texto,
                          json.dumps(meta, ensure_ascii=False, default=str), vec.tobytes()))
        if not filas:
            return 0
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO chunks (id, fuente, pagina, texto, metadata, embedding) VALUES (?, ?, ?, ?, ?, ?)",
                filas,
            )
            self._conn.commit()
            self._cache = None
        return len(filas)

    def registrar_archivo(self, fuente: str, huella: str, n_chunks: int) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO archivos (fuente, huella, chunks, indexado) VALUES (?, ?, ?, ?)",
                (fuente, huella, n_chunks, datetime.now(timezone.utc).isoformat(timespec="seconds")),
            )
            self._conn.commit()

    def borrar_fuente(self, fuente: str) -> int:
        with self._lock:
            n = self._conn.execute("DELETE FROM chunks WHERE fuente = ?", (fuente,)).rowcount
            self._conn.execute("DELETE FROM archivos WHERE fuente = ?", (fuente,))
            self._conn.commit()
            self._cache = None
        return n

    # ---------- búsqueda ----------

    def _matriz(self) -> tuple[list[str], list[str], np.ndarray]:
        if self._cache is None:
            with self._lock:
                filas = self._conn.execute("SELECT id, fuente, embedding FROM chunks").fetchall()
            if not filas:
                self._cache = ([], [], np.zeros((0, 0), dtype=np.float32))
            else:
                m = np.stack([np.frombuffer(e, dtype=np.float32) for _, _, e in filas])
                m /= np.linalg.norm(m, axis=1, keepdims=True).clip(min=1e-12)  # para coseno = producto escalar
                self._cache = ([f[0] for f in filas], [f[1] for f in filas], m)
        return self._cache

    def buscar(self, vector: list[float], top_k: int = 5, fuente: str | None = None) -> list[dict[str, Any]]:
        ids, fuentes, m = self._matriz()
        if not ids:
            return []
        q = np.asarray(vector, dtype=np.float32)
        if q.shape[0] != m.shape[1]:
            raise RuntimeError(f"La consulta tiene {q.shape[0]} dimensiones y el índice {m.shape[1]}: "
                               "se está usando un modelo de embeddings distinto al de la indexación.")
        q /= max(float(np.linalg.norm(q)), 1e-12)
        scores = m @ q

        if fuente:  # coincidencia parcial y sin mayúsculas: "wind_and_truth" encuentra el PDF
            f = os.path.basename(fuente).lower()
            mascara = np.array([f in x.lower() for x in fuentes])
            scores = np.where(mascara, scores, -np.inf)

        k = min(top_k, len(ids))
        mejores = np.argpartition(-scores, k - 1)[:k]
        mejores = mejores[np.argsort(-scores[mejores])]
        mejores = [i for i in mejores if np.isfinite(scores[i])]
        if not mejores:
            return []

        with self._lock:
            marcas = ",".join("?" * len(mejores))
            datos = {r[0]: r for r in self._conn.execute(
                f"SELECT id, metadata FROM chunks WHERE id IN ({marcas})", [ids[i] for i in mejores])}
        return [{"id": ids[i], "score": float(scores[i]), "metadata": json.loads(datos[ids[i]][1])}
                for i in mejores if ids[i] in datos]
