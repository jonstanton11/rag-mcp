"""
Lógica RAG (portada del notebook "Realizar consultas con RAG").

- Embeddings con OpenAI (text-embedding-3-small) o con un modelo local (sentence-transformers)
- Búsqueda semántica en un índice LOCAL (SQLite + numpy) o en Pinecone
- Generación de la respuesta con un modelo de chat de OpenAI

Los clientes se crean de forma perezosa: el servidor MCP arranca aunque falten
las claves, y el error aparece (claro) solo al usar una herramienta que las necesita.
"""

from __future__ import annotations

import os
from typing import Any

EMBEDDING_POR_DEFECTO = {
    "openai": "text-embedding-3-small",
    # Multilingüe: preguntas en español sobre libros en inglés (384 dimensiones, ~120 MB)
    "local": "paraphrase-multilingual-MiniLM-L12-v2",
}


# ============ CONFIGURACIÓN ============

class Config:
    def __init__(self) -> None:
        # "local" = índice en un fichero SQLite junto al servidor; "pinecone" = índice en la nube
        self.backend = os.getenv("VECTOR_BACKEND", "local").strip().lower()
        self.index_name = os.getenv("PINECONE_INDEX", "rag-libros")
        self.namespace = os.getenv("PINECONE_NAMESPACE", "")
        # "openai" o "local" (sentence-transformers, sin coste y sin conexión)
        self.embedding_provider = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()
        self.embedding_model = os.getenv("EMBEDDING_MODEL") or EMBEDDING_POR_DEFECTO[self.embedding_provider]
        self.chat_model = os.getenv("CHAT_MODEL", "gpt-4o-mini")
        self.temperature = float(os.getenv("CHAT_TEMPERATURE", "0.7"))
        # Máximo de caracteres de cada chunk que se devuelve al modelo cliente
        self.max_chars_chunk = int(os.getenv("MAX_CHARS_CHUNK", "2500"))
        if self.backend not in ("local", "pinecone"):
            raise ValueError("VECTOR_BACKEND debe ser 'local' o 'pinecone'.")

    @property
    def modelo_id(self) -> str:
        return f"{self.embedding_provider}:{self.embedding_model}"


CONFIG = Config()

_openai_client = None
_pinecone_index = None
_modelo_local = None
_almacen = None


def limpiar_clave(valor: str | None) -> str:
    """Quita espacios, saltos de línea y comillas que se cuelan al copiar y pegar una clave."""
    return (valor or "").strip().strip("\"'").strip()


def _clave(nombre: str) -> str:
    clave = limpiar_clave(os.getenv(nombre))
    if not clave:
        raise RuntimeError(f"Falta la variable de entorno {nombre}.")
    raros = sorted({repr(c) for c in clave if not c.isascii() or not c.isprintable() or c.isspace()})
    if raros:
        raise RuntimeError(
            f"La clave {nombre} contiene caracteres no válidos ({', '.join(raros)}). "
            "Vuelve a copiarla desde la consola del proveedor, sin comillas ni espacios."
        )
    os.environ[nombre] = clave  # deja la versión limpia para los procesos hijos
    return clave


def get_openai():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI

        _openai_client = OpenAI(api_key=_clave("OPENAI_API_KEY"))
    return _openai_client


def get_index():
    global _pinecone_index
    if _pinecone_index is None:
        from pinecone import Pinecone

        pc = Pinecone(api_key=_clave("PINECONE_API_KEY"))
        _pinecone_index = pc.Index(CONFIG.index_name)
    return _pinecone_index


def get_almacen():
    global _almacen
    if _almacen is None:
        from almacen_local import AlmacenLocal

        _almacen = AlmacenLocal()
    return _almacen


def set_clients(openai_client=None, pinecone_index=None, almacen=None) -> None:
    """Permite inyectar clientes (útil para tests)."""
    global _openai_client, _pinecone_index, _almacen
    if openai_client is not None:
        _openai_client = openai_client
    if pinecone_index is not None:
        _pinecone_index = pinecone_index
    if almacen is not None:
        _almacen = almacen


# ============ EMBEDDINGS ============

def get_embeddings(textos: list[str]) -> list[list[float]]:
    """Convierte una lista de textos en embeddings (en lote, más rápido y barato)."""
    if not textos:
        return []
    if CONFIG.embedding_provider == "local":
        global _modelo_local
        if _modelo_local is None:
            from sentence_transformers import SentenceTransformer

            _modelo_local = SentenceTransformer(CONFIG.embedding_model)
        return _modelo_local.encode(textos, normalize_embeddings=True, show_progress_bar=False).tolist()

    response = get_openai().embeddings.create(model=CONFIG.embedding_model, input=textos)
    return [d.embedding for d in sorted(response.data, key=lambda d: d.index)]


def get_embedding(text: str) -> list[float]:
    """Convertir texto a embedding."""
    return get_embeddings([text])[0]


# ============ GENERACIÓN ============

def chat(messages: list[dict[str, str]], temperature: float | None = None) -> str:
    response = get_openai().chat.completions.create(
        model=CONFIG.chat_model,
        messages=messages,
        temperature=CONFIG.temperature if temperature is None else temperature,
    )
    return response.choices[0].message.content or ""


# ============ BÚSQUEDA ============

def _texto_de(metadata: dict[str, Any]) -> str:
    return metadata.get("texto", metadata.get("text", "Sin texto"))


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Pinecone devuelve objetos o dicts según la versión: acepta ambos."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return obj[key]
    except (KeyError, TypeError):
        return getattr(obj, key, default)


def _consultar_pinecone(vector: list[float], top_k: int, fuente: str | None) -> list:
    kwargs: dict[str, Any] = {"vector": vector, "top_k": top_k, "include_metadata": True}
    if CONFIG.namespace:
        kwargs["namespace"] = CONFIG.namespace
    if fuente:
        kwargs["filter"] = {"source": {"$eq": fuente}}  # Pinecone exige la ruta exacta
    return _get(get_index().query(**kwargs), "matches", []) or []


def _consultar_local(vector: list[float], top_k: int, fuente: str | None) -> list:
    almacen = get_almacen()
    modelo_indice = almacen.info().get("modelo_embeddings")
    if modelo_indice and modelo_indice != CONFIG.modelo_id:
        raise RuntimeError(
            f"El índice local se creó con '{modelo_indice}' pero ahora se usa '{CONFIG.modelo_id}'. "
            "Configura EMBEDDING_PROVIDER/EMBEDDING_MODEL como al indexar, o vuelve a indexar."
        )
    return almacen.buscar(vector, top_k, fuente)


def buscar(pregunta: str, top_k: int = 5, fuente: str | None = None) -> list[dict[str, Any]]:
    """Busca los chunks más parecidos a la pregunta en el índice configurado."""
    vector = get_embedding(pregunta)
    consultar = _consultar_local if CONFIG.backend == "local" else _consultar_pinecone
    documentos = []
    for match in consultar(vector, top_k, fuente):
        metadata = dict(_get(match, "metadata", {}) or {})
        documentos.append(
            {
                "id": _get(match, "id"),
                "score": round(float(_get(match, "score", 0.0)), 4),
                "fuente": os.path.basename(str(metadata.get("source", ""))) or None,
                "pagina": metadata.get("page_label", metadata.get("page")),
                "autor": metadata.get("author"),
                "texto": _texto_de(metadata),
            }
        )
    return documentos


def construir_contexto(documentos: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[Documento {i + 1}] (fuente: {d.get('fuente') or 'desconocida'}, página: {d.get('pagina') or '?'})\n{d['texto']}"
        for i, d in enumerate(documentos)
    )


def listar_fuentes() -> list[dict[str, Any]]:
    if CONFIG.backend != "local":
        raise RuntimeError("listar_fuentes solo está disponible con el índice local (VECTOR_BACKEND=local).")
    return get_almacen().fuentes()


def estado_indice() -> dict[str, Any]:
    if CONFIG.backend == "local":
        almacen = get_almacen()
        info = almacen.info()
        return {
            "backend": "local",
            "fichero": almacen.ruta,
            "total_vectores": almacen.total(),
            "documentos": len(almacen.fuentes()),
            "dimension": int(info["dimension"]) if info.get("dimension") else None,
            "modelo_embeddings_indice": info.get("modelo_embeddings"),
            "modelo_embeddings_actual": CONFIG.modelo_id,
            "modelo_chat": CONFIG.chat_model,
        }

    stats = get_index().describe_index_stats()
    return {
        "backend": "pinecone",
        "indice": CONFIG.index_name,
        "namespace": CONFIG.namespace or "(por defecto)",
        "total_vectores": _get(stats, "total_vector_count"),
        "dimension": _get(stats, "dimension"),
        "modelo_embeddings_actual": CONFIG.modelo_id,
        "modelo_chat": CONFIG.chat_model,
    }
