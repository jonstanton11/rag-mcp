"""
Servidor MCP: RAG (índice local o Pinecone) + memoria persistente.

Arranque:
    python server.py                      # stdio (Claude Desktop, Claude Code, Cursor...)
    python server.py --http --port 8000   # Streamable HTTP en http://127.0.0.1:8000/mcp

Variables de entorno (o fichero .env junto a este script):
    OPENAI_API_KEY                               (obligatoria para generar respuestas)
    VECTOR_BACKEND=local|pinecone                (por defecto: local, en ./indice_local.db)
    EMBEDDING_PROVIDER=openai|local, EMBEDDING_MODEL, CHAT_MODEL=gpt-4o-mini
    INDICE_LOCAL=./indice_local.db, RAG_MEMORIA_DB=./memoria_rag.db
    PINECONE_API_KEY, PINECONE_INDEX=rag-libros, PINECONE_NAMESPACE   (solo con VECTOR_BACKEND=pinecone)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

# Cargar .env (opcional) ANTES de importar la configuración
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

import anyio

# El SDK de MCP 2.x llama MCPServer a lo que en 1.x era FastMCP
try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer
    from mcp.server.fastmcp.exceptions import ToolError

import rag
from memoria import Memoria

# En stdio, stdout es el canal del protocolo: los logs van SIEMPRE a stderr.
logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s [rag-mcp] %(message)s")
log = logging.getLogger("rag-mcp")

memoria = Memoria(embedder=rag.get_embedding)

INSTRUCCIONES = """\
Servidor RAG con memoria sobre una biblioteca de libros indexada en una base vectorial.

Cómo usarlo:
- listar_fuentes: qué libros/documentos hay indexados (útil para filtrar búsquedas por libro).
- buscar_documentos: recupera fragmentos literales de los libros. Úsalo cuando quieras razonar tú
  mismo sobre las fuentes y citarlas (página y libro vienen en cada fragmento).
- consultar_rag: pregunta completa (recuperación + respuesta generada). Recuerda la conversación
  por `sesion`, así que admite preguntas de seguimiento ("¿y después qué pasó?").
- Memoria a largo plazo: al empezar, llama a buscar_memoria con el tema de la conversación para
  recuperar lo que ya sabes del usuario. Cuando el usuario te cuente una preferencia, un dato
  estable o una conclusión que merezca recordarse, guárdala con guardar_memoria.
"""

mcp = MCPServer("rag-memoria", instructions=INSTRUCCIONES)


async def _en_hilo(fn, *args, **kwargs):
    """Las búsquedas y las llamadas a OpenAI son bloqueantes: se ejecutan en un hilo para no congelar el servidor.

    Los fallos (falta una clave, error de la API...) se devuelven al modelo con un mensaje legible.
    """
    try:
        return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))
    except Exception as e:
        log.warning("Fallo en %s: %s", getattr(fn, "__name__", fn), e)
        raise ToolError(f"{type(e).__name__}: {e}") from e


def _recortar(texto: str, n: int) -> str:
    return texto if len(texto) <= n else texto[:n].rstrip() + " […]"


# ====================== RAG ======================

@mcp.tool()
async def buscar_documentos(consulta: str, top_k: int = 5, fuente: str | None = None) -> dict[str, Any]:
    """Busca en la base vectorial los fragmentos de libro más relevantes para la consulta.

    Devuelve el texto de cada fragmento con su libro, página y puntuación de similitud,
    sin generar respuesta. Ideal para que el modelo razone y cite las fuentes.

    Args:
        consulta: Qué buscar (mejor una pregunta o frase descriptiva que palabras sueltas).
        top_k: Número de fragmentos a devolver (1-20).
        fuente: Opcional, para buscar solo en un libro. Con el índice local basta una parte
            del nombre del fichero (p. ej. "Wind_and_Truth"; ver listar_fuentes). Con Pinecone
            hay que dar la ruta exacta del metadato 'source'.
    """
    top_k = max(1, min(int(top_k), 20))
    docs = await _en_hilo(rag.buscar, consulta, top_k, fuente)
    for d in docs:
        d["texto"] = _recortar(d["texto"], rag.CONFIG.max_chars_chunk)
    return {"consulta": consulta, "resultados": docs}


@mcp.tool()
async def consultar_rag(pregunta: str, sesion: str = "default", top_k: int = 5,
                        usar_memoria: bool = True) -> dict[str, Any]:
    """Responde una pregunta usando los libros indexados (RAG) y la memoria de la conversación.

    1. Si hay historial en la sesión, reformula la pregunta para que se entienda sola.
    2. Recupera los fragmentos más parecidos del índice.
    3. Añade las memorias a largo plazo relevantes.
    4. Genera la respuesta en español y la guarda en el historial de la sesión.

    Args:
        pregunta: La pregunta del usuario.
        sesion: Identificador de la conversación. Usa el mismo para preguntas de seguimiento
            y uno distinto para empezar de cero.
        top_k: Número de fragmentos a recuperar (1-20).
        usar_memoria: Si es False, ignora historial y memorias (consulta "en frío").
    """
    top_k = max(1, min(int(top_k), 20))
    historial = memoria.historial(sesion, limite=10) if usar_memoria else []

    def _flujo() -> dict[str, Any]:
        # 1. Reformular pregunta de seguimiento
        pregunta_busqueda = pregunta
        if historial:
            conversacion = "\n".join(
                f"{'Usuario' if m['rol'] == 'user' else 'Asistente'}: {_recortar(m['contenido'], 600)}"
                for m in historial[-6:]
            )
            pregunta_busqueda = rag.chat(
                [
                    {"role": "system", "content": (
                        "Reescribe la última pregunta del usuario para que se entienda sin la conversación previa "
                        "(resuelve pronombres y referencias). Devuelve SOLO la pregunta reescrita, en español."
                    )},
                    {"role": "user", "content": f"Conversación:\n{conversacion}\n\nÚltima pregunta: {pregunta}"},
                ],
                temperature=0,
            ).strip() or pregunta

        # 2. Recuperar documentos
        docs = rag.buscar(pregunta_busqueda, top_k)
        contexto = rag.construir_contexto(docs)

        # 3. Memorias a largo plazo relevantes
        recuerdos = memoria.buscar(pregunta_busqueda, limite=3, umbral=0.35) if usar_memoria else []
        bloque_memoria = ""
        if recuerdos:
            bloque_memoria = "\n\nLo que recuerdas del usuario y de conversaciones anteriores:\n" + "\n".join(
                f"- {r['contenido']}" for r in recuerdos
            )

        # 4. Generar respuesta (mismo prompt que el notebook + historial y memoria)
        mensajes = [{"role": "system", "content": (
            "Usa el contexto proporcionado para responder la pregunta de manera precisa. "
            "Si la respuesta no está en el contexto, indícalo claramente. Responde siempre en español."
            + bloque_memoria
        )}]
        mensajes += [{"role": m["rol"], "content": m["contenido"]} for m in historial]
        mensajes.append({"role": "user", "content": f"Contexto:\n{contexto}\n\nPregunta: {pregunta}\n\nRespuesta:"})
        respuesta = rag.chat(mensajes)

        return {"respuesta": respuesta, "pregunta_busqueda": pregunta_busqueda,
                "documentos": docs, "memorias_usadas": recuerdos}

    r = await _en_hilo(_flujo)

    fuentes = [{"id": d["id"], "score": d["score"], "fuente": d["fuente"], "pagina": d["pagina"]} for d in r["documentos"]]
    memoria.añadir_mensaje(sesion, "user", pregunta)
    memoria.añadir_mensaje(sesion, "assistant", r["respuesta"], fuentes=fuentes)

    return {
        "respuesta": r["respuesta"],
        "sesion": sesion,
        "pregunta_usada_para_buscar": r["pregunta_busqueda"],
        "documentos_usados": [
            {**f, "fragmento": _recortar(d["texto"], 300)} for f, d in zip(fuentes, r["documentos"])
        ],
        "memorias_usadas": [m["contenido"] for m in r["memorias_usadas"]],
    }


@mcp.tool()
async def estado_indice() -> dict[str, Any]:
    """Devuelve el tipo de índice (local o Pinecone), nº de vectores y modelos en uso."""
    return await _en_hilo(rag.estado_indice)


@mcp.tool()
async def listar_fuentes() -> list[dict[str, Any]]:
    """Lista los libros/documentos del índice local con su número de fragmentos."""
    return await _en_hilo(rag.listar_fuentes)


@mcp.tool()
async def indexar_documentos(ruta: str, forzar: bool = False) -> dict[str, Any]:
    """Añade al índice local un PDF/TXT/MD o todos los de una carpeta (en el equipo del servidor).

    Es incremental: los ficheros que no han cambiado se saltan. Puede tardar varios minutos
    con libros largos.

    Args:
        ruta: Ruta absoluta de un fichero o carpeta en el equipo donde corre el servidor.
        forzar: Reindexar aunque el fichero no haya cambiado.
    """
    if rag.CONFIG.backend != "local":
        raise ToolError("indexar_documentos solo funciona con el índice local (VECTOR_BACKEND=local).")
    import indexar

    resultados = await _en_hilo(indexar.indexar, ruta, None, 1000, 200, forzar, None)
    return {"resultados": resultados, "fragmentos_nuevos": sum(r["chunks"] for r in resultados)}


# ====================== MEMORIA A LARGO PLAZO ======================

@mcp.tool()
async def guardar_memoria(contenido: str, etiquetas: list[str] | None = None,
                          sesion: str | None = None) -> dict[str, Any]:
    """Guarda un recuerdo duradero (preferencia del usuario, dato importante, conclusión).

    Escríbelo como una frase autocontenida, p. ej. "El usuario está leyendo Amanecer Rojo
    y no quiere spoilers del libro 3".

    Args:
        contenido: El recuerdo, en una frase clara.
        etiquetas: Palabras clave para agrupar (p. ej. ["preferencias", "red rising"]).
        sesion: Opcional, sesión de la que proviene.
    """
    return await _en_hilo(memoria.guardar, contenido, etiquetas, sesion)


@mcp.tool()
async def buscar_memoria(consulta: str, limite: int = 5, etiqueta: str | None = None) -> list[dict[str, Any]]:
    """Busca recuerdos guardados por significado (no hace falta la palabra exacta).

    Args:
        consulta: Tema o pregunta sobre lo que quieres recordar.
        limite: Máximo de recuerdos a devolver.
        etiqueta: Opcional, filtra por una etiqueta.
    """
    return await _en_hilo(memoria.buscar, consulta, limite, 0.25, etiqueta)


@mcp.tool()
async def listar_memorias(limite: int = 20, etiqueta: str | None = None) -> list[dict[str, Any]]:
    """Lista los recuerdos guardados, del más reciente al más antiguo."""
    return memoria.listar(limite, etiqueta)


@mcp.tool()
async def borrar_memoria(memoria_id: int) -> dict[str, Any]:
    """Borra un recuerdo por su id (obtenlo con listar_memorias o buscar_memoria)."""
    return {"borrado": memoria.borrar(memoria_id), "id": memoria_id}


# ====================== HISTORIAL DE CONVERSACIÓN ======================

@mcp.tool()
async def ver_historial(sesion: str = "default", limite: int = 20) -> list[dict[str, Any]]:
    """Muestra los últimos mensajes guardados de una sesión de consultar_rag."""
    return memoria.historial(sesion, limite)


@mcp.tool()
async def listar_sesiones() -> list[dict[str, Any]]:
    """Lista las sesiones de conversación guardadas con su número de mensajes."""
    return memoria.sesiones()


@mcp.tool()
async def borrar_historial(sesion: str) -> dict[str, Any]:
    """Borra el historial de una sesión (las memorias a largo plazo no se tocan)."""
    return {"sesion": sesion, "mensajes_borrados": memoria.borrar_historial(sesion)}


# ====================== RECURSOS ======================

@mcp.resource("memoria://recuerdos", name="recuerdos", mime_type="application/json",
              description="Todos los recuerdos a largo plazo guardados")
def recurso_recuerdos() -> list[dict[str, Any]]:
    return memoria.listar(limite=1000)


@mcp.resource("memoria://historial/{sesion}", name="historial", mime_type="application/json",
              description="Historial de una sesión de conversación")
def recurso_historial(sesion: str) -> list[dict[str, Any]]:
    return memoria.historial(sesion, limite=200)


# ====================== ARRANQUE ======================

def main() -> None:
    parser = argparse.ArgumentParser(description="Servidor MCP RAG + memoria")
    parser.add_argument("--http", action="store_true", help="Usar Streamable HTTP en lugar de stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    indice = rag.get_almacen().ruta if rag.CONFIG.backend == "local" else f"Pinecone/{rag.CONFIG.index_name}"
    log.info("Índice: %s | Embeddings: %s | Memoria: %s", indice, rag.CONFIG.modelo_id, memoria.ruta)
    if not args.http:
        mcp.run()
        return

    log.info("Escuchando en http://%s:%d/mcp", args.host, args.port)
    try:
        mcp.run("streamable-http", host=args.host, port=args.port)
    except TypeError:  # mcp 1.x: host/port van en settings
        mcp.settings.host, mcp.settings.port = args.host, args.port
        mcp.run("streamable-http")


if __name__ == "__main__":
    main()
