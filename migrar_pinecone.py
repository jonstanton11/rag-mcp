"""
Copia los vectores de tu índice de Pinecone al índice local, SIN volver a calcular
(ni pagar) los embeddings. Después ya no necesitas Pinecone.

    python migrar_pinecone.py

Requisitos:
- PINECONE_API_KEY y PINECONE_INDEX (y PINECONE_NAMESPACE si usaste uno).
- EMBEDDING_PROVIDER=openai y EMBEDDING_MODEL=text-embedding-3-small (el modelo con el que
  se crearon los vectores), para que las preguntas se codifiquen igual que los documentos.
- Índice serverless de Pinecone (los de tipo "pod" no permiten listar ids: en ese caso
  indexa los PDF en local con indexar.py).
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path
from typing import Callable


def migrar(lote: int = 100, progreso: Callable[[str], None] | None = print) -> dict:
    import rag

    if rag.CONFIG.embedding_provider != "openai":
        raise RuntimeError("Los vectores de Pinecone se crearon con OpenAI: usa EMBEDDING_PROVIDER=openai.")

    index = rag.get_index()
    almacen = rag.get_almacen()
    ns = {"namespace": rag.CONFIG.namespace} if rag.CONFIG.namespace else {}

    try:
        paginas_ids = index.list(**ns)
    except Exception as e:
        raise RuntimeError(
            f"No se pueden listar los ids del índice ({e}). Solo funciona con índices serverless; "
            "si el tuyo es de tipo 'pod', indexa los PDF en local con indexar.py."
        ) from e

    total, por_fuente, comprobado = 0, Counter(), False
    for ids in paginas_ids:
        ids = list(ids)
        for i in range(0, len(ids), lote):
            respuesta = index.fetch(ids=ids[i:i + lote], **ns)
            vectores = rag._get(respuesta, "vectors", {}) or {}
            items = []
            for vid, v in vectores.items():
                valores = list(rag._get(v, "values", []) or [])
                metadata = dict(rag._get(v, "metadata", {}) or {})
                if not valores:
                    continue
                if not comprobado:
                    almacen.comprobar_modelo(rag.CONFIG.modelo_id, len(valores))
                    comprobado = True
                items.append({"id": vid, "embedding": valores, "metadata": metadata})
                por_fuente[os.path.basename(str(metadata.get("source", ""))) or "desconocida"] += 1
            total += almacen.añadir(items)
        if progreso:
            progreso(f"  {total} vectores copiados…")

    for fuente, n in por_fuente.items():
        almacen.registrar_archivo(fuente, "migrado-de-pinecone", n)
    if progreso:
        progreso(f"Listo: {total} vectores de {len(por_fuente)} documentos en {almacen.ruta}")
    return {"vectores": total, "documentos": dict(por_fuente), "fichero": almacen.ruta}


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    migrar()
