"""
Prueba de punta a punta SIN claves ni red: sustituye OpenAI (y Pinecone) por
simuladores, indexa documentos de prueba en el índice local y llama a las
herramientas a través de un cliente MCP real.

    python test_local.py
"""

import asyncio
import hashlib
import json
import math
import os
import re
import tempfile
import textwrap
from pathlib import Path
from types import SimpleNamespace as NS

TMP = Path(tempfile.mkdtemp())
os.environ.update({
    "RAG_MEMORIA_DB": str(TMP / "memoria.db"),
    "INDICE_LOCAL": str(TMP / "indice.db"),
    "VECTOR_BACKEND": "local",
    "EMBEDDING_PROVIDER": "openai",
})
os.environ.pop("EMBEDDING_MODEL", None)

import rag  # noqa: E402


def emb(texto: str, dim: int = 512) -> list[float]:
    v = [0.0] * dim
    for w in re.findall(r"\w+", texto.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1
    n = math.sqrt(sum(x * x for x in v)) or 1
    return [x / n for x in v]


class FakeOpenAI:
    def __init__(self):
        self.prompts = []
        self.embeddings = NS(create=self._emb)
        self.chat = NS(completions=NS(create=self._chat))

    def _emb(self, model, input):
        textos = [input] if isinstance(input, str) else input
        return NS(data=[NS(embedding=emb(t), index=i) for i, t in enumerate(textos)])

    def _chat(self, model, messages, temperature):
        self.prompts.append(messages)
        if "Reescribe" in messages[0]["content"]:
            return NS(choices=[NS(message=NS(content="¿Qué le pasó a Eo, la esposa de Darrow?"))])
        return NS(choices=[NS(message=NS(content=f"Respuesta simulada ({len(messages)} mensajes)"))])


LIBROS = {
    "Wind_and_Truth": [
        "Kaladin swore the words and the Wind named him Herald of the Wind. " * 3,
        "Syl laughed and zipped around Kaladin as a ribbon of light above the Shattered Plains. " * 3,
    ],
    "Red_Rising": [
        "Darrow watched Eo hang; the Society executed her for singing the forbidden song. " * 3,
        "Mustang and Darrow argued in the halls of the Institute about the war. " * 3,
    ],
}


def crear_documentos(carpeta: Path) -> str:
    """Crea PDFs de prueba (o .txt si no está reportlab)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    try:
        from reportlab.pdfgen import canvas
    except ImportError:
        for nombre, paginas in LIBROS.items():
            (carpeta / f"{nombre}.txt").write_text("\f".join(paginas), encoding="utf-8")
        return "txt"
    for nombre, paginas in LIBROS.items():
        c = canvas.Canvas(str(carpeta / f"{nombre}.pdf"))
        c.setAuthor("Autor de prueba")
        for texto in paginas:
            y = 800
            for linea in textwrap.wrap(texto, 90):
                c.drawString(40, y, linea)
                y -= 14
            c.showPage()
        c.save()
    return "pdf"


fake_openai = FakeOpenAI()
rag.set_clients(fake_openai)

import indexar  # noqa: E402
import server  # noqa: E402
from mcp import Client  # noqa: E402


async def main():
    # ---------- Indexación local ----------
    docs = TMP / "libros"
    tipo = crear_documentos(docs)
    res = indexar.indexar(docs, progreso=None)
    assert all(r["estado"] == "indexado" for r in res), res
    print(f"Indexación ({tipo}) OK ->", [(r["fuente"], r["chunks"]) for r in res])
    res = indexar.indexar(docs, progreso=None)
    assert all("omitido" in r["estado"] for r in res), res
    print("Indexación incremental OK (sin cambios -> omitidos)")

    assert indexar.trocear("a " * 2000, 500, 100) and all(len(t) <= 500 for t in indexar.trocear("palabra " * 500, 500, 100))
    print("Troceado OK")

    async with Client(server.mcp) as c:
        tools = sorted(t.name for t in (await c.list_tools()).tools)
        print("Herramientas:", tools)

        async def call(name, **args):
            r = await c.call_tool(name, args)
            assert not r.is_error, r
            return r.structured_content.get("result", r.structured_content) if r.structured_content else json.loads(r.content[0].text)

        est = await call("estado_indice")
        assert est["backend"] == "local" and est["total_vectores"] >= 4 and est["documentos"] == 2, est
        print("estado_indice:", est)

        fuentes = await call("listar_fuentes")
        assert {f["fuente"].split(".")[0] for f in fuentes} == set(LIBROS), fuentes
        print("listar_fuentes OK ->", fuentes)

        r = await call("buscar_documentos", consulta="Kaladin Herald Wind", top_k=2)
        assert r["resultados"][0]["fuente"].startswith("Wind_and_Truth"), r
        print("buscar_documentos OK ->", [(d["fuente"], d["pagina"], d["score"]) for d in r["resultados"]])

        r = await call("buscar_documentos", consulta="Kaladin", fuente="red_rising")
        assert r["resultados"] and all(d["fuente"].startswith("Red_Rising") for d in r["resultados"]), r
        print("filtro por fuente (parcial, sin mayúsculas) OK")

        g = await call("guardar_memoria", contenido="Al usuario le encanta Darrow y la saga Red Rising", etiquetas=["Preferencias"])
        assert g["busqueda_semantica"] is True

        r1 = await call("consultar_rag", pregunta="¿Quién mató a Eo y qué supone para Darrow en Red Rising?", sesion="s1")
        assert r1["memorias_usadas"], "debería usar la memoria sobre Darrow"
        assert r1["documentos_usados"][0]["fuente"].startswith("Red_Rising"), r1
        print("consultar_rag #1 OK ->", r1["respuesta"], "| fuente top:", r1["documentos_usados"][0]["fuente"])

        r2 = await call("consultar_rag", pregunta="¿Y cómo reacciona él?", sesion="s1")
        assert r2["pregunta_usada_para_buscar"] == "¿Qué le pasó a Eo, la esposa de Darrow?"
        assert [m["role"] for m in fake_openai.prompts[-1]] == ["system", "user", "assistant", "user"]
        print("consultar_rag #2 (seguimiento) OK")

        h = await call("ver_historial", sesion="s1")
        assert len(h) == 4 and h[-1]["fuentes"]
        res = await c.read_resource("memoria://historial/s1")
        assert len(json.loads(res.contents[0].text)) == 4
        print("historial y recurso OK")

        # indexar_documentos vía MCP: un libro nuevo
        nuevo = TMP / "nuevo.txt"
        nuevo.write_text("Sevro howled like a goblin while the Howlers stormed the castle. " * 5)
        r = await call("indexar_documentos", ruta=str(nuevo))
        assert r["fragmentos_nuevos"] >= 1, r
        assert len(await call("listar_fuentes")) == 3
        print("indexar_documentos (MCP) OK ->", r)

        r = await c.call_tool("indexar_documentos", {"ruta": str(TMP / "no_existe")})
        assert r.is_error and "No existe" in r.content[0].text
        print("error de ruta inexistente OK")

        await call("borrar_historial", sesion="s1")
        await call("borrar_memoria", memoria_id=g["id"])

    # ---------- Protección contra mezclar modelos de embeddings ----------
    os.environ["EMBEDDING_MODEL"] = "otro-modelo"
    rag.CONFIG = rag.Config()
    try:
        rag.buscar("Kaladin")
        raise AssertionError("debería fallar al mezclar modelos")
    except RuntimeError as e:
        assert "otro-modelo" in str(e)
    os.environ.pop("EMBEDDING_MODEL")
    rag.CONFIG = rag.Config()
    print("Protección contra mezcla de modelos OK")

    # ---------- Migración desde Pinecone (simulado) ----------
    from almacen_local import AlmacenLocal
    import migrar_pinecone

    class FakePinecone:
        vecs = {f"{n}-{i}": {"values": emb(t), "metadata": {"text": t, "source": f"/{n}.pdf", "page_label": str(i)}}
                for n, ps in LIBROS.items() for i, t in enumerate(ps)}

        def list(self, **kw):
            ids = list(self.vecs)
            yield ids[:3]
            yield ids[3:]

        def fetch(self, ids, **kw):
            return NS(vectors={i: NS(values=self.vecs[i]["values"], metadata=self.vecs[i]["metadata"]) for i in ids})

    destino = AlmacenLocal(TMP / "migrado.db")
    rag.set_clients(pinecone_index=FakePinecone(), almacen=destino)
    r = migrar_pinecone.migrar(progreso=None)
    assert r["vectores"] == 4 and destino.total() == 4, r
    assert rag.buscar("Darrow Eo")[0]["fuente"] == "Red_Rising.pdf"
    print("Migración desde Pinecone OK ->", r["documentos"])

    # ---------- Backend Pinecone sigue funcionando ----------
    class FakeQuery:
        def query(self, vector, top_k, include_metadata, filter=None, namespace=None):
            return {"matches": [{"id": "x", "score": 0.9, "metadata": {"text": "hola", "source": "/a.pdf", "page_label": "3"}}]}

    os.environ["VECTOR_BACKEND"] = "pinecone"
    rag.CONFIG = rag.Config()
    rag._pinecone_index = FakeQuery()
    assert rag.buscar("hola")[0]["pagina"] == "3"
    print("Backend Pinecone OK")

    from memoria import Memoria
    assert Memoria().historial("s1") == []  # se borró
    print("\nTODAS LAS PRUEBAS PASARON ✔")


if __name__ == "__main__":
    asyncio.run(main())
