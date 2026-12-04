"""
Mide el índice local (SQLite + numpy) con vectores aleatorios, sin claves ni red.

    python bench_indice.py                     # 20.000 fragmentos de 1536 dimensiones
    python bench_indice.py --n 100000 --dim 384
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time

import numpy as np

from almacen_local import AlmacenLocal


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark del índice local")
    p.add_argument("--n", type=int, default=20_000, help="Número de fragmentos")
    p.add_argument("--dim", type=int, default=1536, help="Dimensión de los embeddings")
    p.add_argument("--chars", type=int, default=1000, help="Caracteres de texto por fragmento")
    p.add_argument("--consultas", type=int, default=50)
    a = p.parse_args()

    ruta = os.path.join(tempfile.mkdtemp(), "bench.db")
    almacen = AlmacenLocal(ruta)
    rng = np.random.default_rng(0)
    almacen.añadir(
        {
            "id": f"c{i}",
            "metadata": {"source": f"libro{i % 40}.pdf", "page_label": str(i), "text": "x" * a.chars},
            "embedding": rng.standard_normal(a.dim).astype(np.float32),
        }
        for i in range(a.n)
    )
    print(f"Fragmentos: {a.n}  dimensión: {a.dim}  fichero: {os.path.getsize(ruta) / 1e6:.1f} MB")

    t = time.perf_counter()
    almacen.buscar(rng.standard_normal(a.dim).tolist(), 5)
    print(f"Primera consulta (carga la matriz en memoria): {(time.perf_counter() - t) * 1e3:.0f} ms")

    tiempos = []
    for _ in range(a.consultas):
        q = rng.standard_normal(a.dim).tolist()
        t = time.perf_counter()
        almacen.buscar(q, 5)
        tiempos.append((time.perf_counter() - t) * 1e3)
    print(f"Consultas siguientes: mediana {np.median(tiempos):.1f} ms, p95 {np.percentile(tiempos, 95):.1f} ms")


if __name__ == "__main__":
    main()
