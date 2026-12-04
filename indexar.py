"""
Indexación LOCAL: PDF / TXT / MD → fragmentos → embeddings → indice_local.db

    python indexar.py ./mis_libros                 # una carpeta (recursiva) o un fichero
    python indexar.py ./mis_libros --forzar        # reindexa aunque no hayan cambiado
    python indexar.py libro.pdf --tam 1200 --solape 200

Es incremental: guarda una huella (hash) de cada fichero y se salta los que no han
cambiado. Si un fichero cambia, se borran sus fragmentos antiguos y se vuelve a indexar.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable

EXTENSIONES = {".pdf", ".txt", ".md"}


def huella_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def leer_documento(ruta: Path) -> tuple[list[tuple[int, str, str]], dict[str, Any]]:
    """Devuelve [(nº página, etiqueta de página, texto)] y metadatos del documento."""
    if ruta.suffix.lower() != ".pdf":
        # En texto plano, el salto de página (\f, como en la salida de pdftotext) separa páginas
        texto = ruta.read_text(encoding="utf-8", errors="ignore")
        return [(i, str(i + 1), t) for i, t in enumerate(texto.split("\f"))], {}

    from pypdf import PdfReader

    lector = PdfReader(str(ruta))
    try:
        etiquetas = list(lector.page_labels)
    except Exception:
        etiquetas = []
    paginas = []
    for i, pagina in enumerate(lector.pages):
        try:
            texto = pagina.extract_text() or ""
        except Exception:
            texto = ""
        etiqueta = etiquetas[i] if i < len(etiquetas) else str(i + 1)
        paginas.append((i, etiqueta, texto))

    meta = {"total_pages": len(lector.pages)}
    info = lector.metadata or {}
    for clave_pdf, clave in (("/Author", "author"), ("/Title", "title")):
        if info.get(clave_pdf):
            meta[clave] = str(info[clave_pdf])
    return paginas, meta


def trocear(texto: str, tam: int = 1000, solape: int = 200) -> list[str]:
    """Parte el texto en trozos de ~`tam` caracteres que se solapan `solape` caracteres.

    Intenta cortar en un salto de párrafo, de línea, un punto o un espacio, por ese orden,
    para no partir frases por la mitad.
    """
    texto = re.sub(r"[ \t]+", " ", texto).strip()
    if len(texto) <= tam:
        return [texto] if texto else []

    trozos, inicio = [], 0
    while inicio < len(texto):
        fin = min(inicio + tam, len(texto))
        if fin < len(texto):
            ventana = texto[inicio:fin]
            for sep in ("\n\n", "\n", ". ", " "):
                corte = ventana.rfind(sep)
                if corte > tam // 2:
                    fin = inicio + corte + len(sep)
                    break
        trozo = texto[inicio:fin].strip()
        if trozo:
            trozos.append(trozo)
        if fin >= len(texto):
            break
        inicio = max(fin - solape, inicio + 1)
    return trozos


def _id_seguro(texto: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", texto)[:80]


def indexar_archivo(ruta: Path, almacen, tam: int = 1000, solape: int = 200,
                    forzar: bool = False, lote: int = 100) -> dict[str, Any]:
    import rag

    fuente = ruta.name
    huella = huella_archivo(ruta)
    if not forzar and almacen.huella(fuente) == huella:
        return {"fuente": fuente, "estado": "sin cambios (omitido)", "chunks": 0}

    paginas, meta_doc = leer_documento(ruta)
    fragmentos = []
    for n_pag, etiqueta, texto in paginas:
        for j, trozo in enumerate(trocear(texto, tam, solape)):
            fragmentos.append({
                "id": f"{_id_seguro(ruta.stem)}-p{n_pag}-c{j}",
                "metadata": {**meta_doc, "source": str(ruta), "page": n_pag, "page_label": etiqueta, "text": trozo},
            })
    if not fragmentos:
        return {"fuente": fuente, "estado": "sin texto (¿PDF escaneado? necesita OCR)", "chunks": 0}

    almacen.borrar_fuente(fuente)  # si el fichero cambió, fuera los fragmentos viejos
    for i in range(0, len(fragmentos), lote):
        bloque = fragmentos[i:i + lote]
        vectores = rag.get_embeddings([f["metadata"]["text"] for f in bloque])
        if i == 0:
            almacen.comprobar_modelo(rag.CONFIG.modelo_id, len(vectores[0]))
        almacen.añadir({**f, "embedding": v} for f, v in zip(bloque, vectores))
    almacen.registrar_archivo(fuente, huella, len(fragmentos))
    return {"fuente": fuente, "estado": "indexado", "chunks": len(fragmentos), "paginas": len(paginas)}


def indexar(ruta: str | os.PathLike, almacen=None, tam: int = 1000, solape: int = 200,
            forzar: bool = False, progreso: Callable[[str], None] | None = print) -> list[dict[str, Any]]:
    """Indexa un fichero o todos los PDF/TXT/MD de una carpeta (recursivamente)."""
    import rag

    almacen = almacen or rag.get_almacen()
    ruta = Path(ruta).expanduser()
    if not ruta.exists():
        raise FileNotFoundError(f"No existe: {ruta}")
    archivos = [ruta] if ruta.is_file() else sorted(
        p for p in ruta.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONES)
    if not archivos:
        raise FileNotFoundError(f"No hay ficheros {', '.join(sorted(EXTENSIONES))} en {ruta}")

    resultados = []
    for n, archivo in enumerate(archivos, 1):
        try:
            r = indexar_archivo(archivo, almacen, tam, solape, forzar)
        except Exception as e:
            r = {"fuente": archivo.name, "estado": f"error: {type(e).__name__}: {e}", "chunks": 0}
        resultados.append(r)
        if progreso:
            progreso(f"[{n}/{len(archivos)}] {r['fuente']}: {r['estado']} ({r['chunks']} fragmentos)")
    return resultados


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass

    p = argparse.ArgumentParser(description="Indexa documentos en el índice local")
    p.add_argument("ruta", help="Fichero o carpeta con PDF/TXT/MD")
    p.add_argument("--tam", type=int, default=int(os.getenv("CHUNK_SIZE", "1000")), help="Caracteres por fragmento")
    p.add_argument("--solape", type=int, default=int(os.getenv("CHUNK_OVERLAP", "200")), help="Solape entre fragmentos")
    p.add_argument("--forzar", action="store_true", help="Reindexar aunque no hayan cambiado")
    a = p.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import rag

    resultados = indexar(a.ruta, tam=a.tam, solape=a.solape, forzar=a.forzar)
    print(f"\nListo: {sum(r['chunks'] for r in resultados)} fragmentos nuevos. Índice: {rag.get_almacen().ruta}")


if __name__ == "__main__":
    main()
