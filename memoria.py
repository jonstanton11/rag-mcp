"""
Memoria persistente en SQLite (un único fichero, sin servidores).

Dos tipos de memoria:

1. Historial de conversación (memoria a corto plazo), separado por "sesión".
   Permite preguntas de seguimiento ("¿y qué pasa después?") en consultar_rag.

2. Memorias a largo plazo: hechos, preferencias o conclusiones que el modelo
   (o el usuario) decide guardar. Se guardan con su embedding para poder
   recuperarlas por significado, no solo por palabras exactas.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

DEFAULT_DB = Path(__file__).resolve().parent / "memoria_rag.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS mensajes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    sesion      TEXT NOT NULL,
    rol         TEXT NOT NULL CHECK (rol IN ('user', 'assistant')),
    contenido   TEXT NOT NULL,
    fuentes     TEXT,
    creado      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mensajes_sesion ON mensajes (sesion, id);

CREATE TABLE IF NOT EXISTS memorias (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    contenido   TEXT NOT NULL,
    etiquetas   TEXT NOT NULL DEFAULT '',
    sesion      TEXT,
    embedding   TEXT,
    creado      TEXT NOT NULL
);
"""


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _coseno(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class Memoria:
    def __init__(self, ruta: str | os.PathLike | None = None,
                 embedder: Callable[[str], list[float]] | None = None):
        self.ruta = str(ruta or os.getenv("RAG_MEMORIA_DB") or DEFAULT_DB)
        Path(self.ruta).parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.ruta, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ---------- historial de conversación ----------

    def añadir_mensaje(self, sesion: str, rol: str, contenido: str,
                       fuentes: list[dict] | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO mensajes (sesion, rol, contenido, fuentes, creado) VALUES (?, ?, ?, ?, ?)",
                (sesion, rol, contenido, json.dumps(fuentes, ensure_ascii=False) if fuentes else None, _ahora()),
            )
            self._conn.commit()

    def historial(self, sesion: str, limite: int = 10) -> list[dict[str, Any]]:
        """Últimos `limite` mensajes de la sesión, en orden cronológico."""
        with self._lock:
            filas = self._conn.execute(
                "SELECT rol, contenido, fuentes, creado FROM mensajes WHERE sesion = ? ORDER BY id DESC LIMIT ?",
                (sesion, limite),
            ).fetchall()
        return [
            {
                "rol": f["rol"],
                "contenido": f["contenido"],
                "fuentes": json.loads(f["fuentes"]) if f["fuentes"] else None,
                "creado": f["creado"],
            }
            for f in reversed(filas)
        ]

    def borrar_historial(self, sesion: str) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM mensajes WHERE sesion = ?", (sesion,))
            self._conn.commit()
            return cur.rowcount

    def sesiones(self) -> list[dict[str, Any]]:
        with self._lock:
            filas = self._conn.execute(
                "SELECT sesion, COUNT(*) AS n, MAX(creado) AS ultimo FROM mensajes GROUP BY sesion ORDER BY ultimo DESC"
            ).fetchall()
        return [{"sesion": f["sesion"], "mensajes": f["n"], "ultimo_mensaje": f["ultimo"]} for f in filas]

    # ---------- memorias a largo plazo ----------

    def _embed(self, texto: str) -> list[float] | None:
        if not self.embedder:
            return None
        try:
            return self.embedder(texto)
        except Exception:
            # Sin embeddings (p. ej. sin clave de OpenAI) se sigue pudiendo guardar
            # y buscar por palabras.
            return None

    def guardar(self, contenido: str, etiquetas: list[str] | None = None,
                sesion: str | None = None) -> dict[str, Any]:
        emb = self._embed(contenido)
        etiquetas_txt = ",".join(sorted({e.strip().lower() for e in (etiquetas or []) if e.strip()}))
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO memorias (contenido, etiquetas, sesion, embedding, creado) VALUES (?, ?, ?, ?, ?)",
                (contenido, etiquetas_txt, sesion, json.dumps(emb) if emb else None, _ahora()),
            )
            self._conn.commit()
            return {"id": cur.lastrowid, "contenido": contenido, "etiquetas": etiquetas_txt.split(",") if etiquetas_txt else [],
                    "busqueda_semantica": emb is not None}

    def _fila_a_dict(self, f: sqlite3.Row, score: float | None = None) -> dict[str, Any]:
        d = {
            "id": f["id"],
            "contenido": f["contenido"],
            "etiquetas": f["etiquetas"].split(",") if f["etiquetas"] else [],
            "sesion": f["sesion"],
            "creado": f["creado"],
        }
        if score is not None:
            d["relevancia"] = round(score, 4)
        return d

    def buscar(self, consulta: str, limite: int = 5, umbral: float = 0.3,
               etiqueta: str | None = None) -> list[dict[str, Any]]:
        """Búsqueda semántica (si hay embeddings) con respaldo por palabras clave."""
        with self._lock:
            filas = self._conn.execute("SELECT * FROM memorias").fetchall()
        if etiqueta:
            et = etiqueta.strip().lower()
            filas = [f for f in filas if et in (f["etiquetas"] or "").split(",")]
        if not filas:
            return []

        q_emb = self._embed(consulta)
        puntuadas: list[tuple[float, sqlite3.Row]] = []
        palabras = {p for p in consulta.lower().split() if len(p) > 2}
        for f in filas:
            emb = json.loads(f["embedding"]) if f["embedding"] else None
            if q_emb and emb and len(emb) == len(q_emb):  # mismo modelo de embeddings
                score = _coseno(q_emb, emb)
            else:
                texto = (f["contenido"] + " " + (f["etiquetas"] or "")).lower()
                score = (sum(1 for p in palabras if p in texto) / len(palabras)) if palabras else 0.0
            if score >= umbral:
                puntuadas.append((score, f))

        puntuadas.sort(key=lambda t: t[0], reverse=True)
        return [self._fila_a_dict(f, s) for s, f in puntuadas[:limite]]

    def listar(self, limite: int = 20, etiqueta: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            filas = self._conn.execute("SELECT * FROM memorias ORDER BY id DESC").fetchall()
        if etiqueta:
            et = etiqueta.strip().lower()
            filas = [f for f in filas if et in (f["etiquetas"] or "").split(",")]
        return [self._fila_a_dict(f) for f in filas[:limite]]

    def borrar(self, memoria_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM memorias WHERE id = ?", (memoria_id,))
            self._conn.commit()
            return cur.rowcount > 0
