# rag-mcp: tu RAG como servidor MCP, con índice local y memoria

Convierte el notebook *Realizar consultas con RAG* en un servidor **MCP** que cualquier
modelo compatible (Claude Desktop, Claude Code, Cursor, VS Code, agentes con el SDK de MCP…)
puede usar como herramienta. Añade **memoria persistente** y un **índice vectorial local**
(sin Pinecone), aunque Pinecone sigue disponible como opción.

```
rag-mcp/
├── server.py            # Servidor MCP (herramientas y recursos)
├── rag.py               # Lógica RAG: embeddings, búsqueda (local o Pinecone) y generación
├── almacen_local.py     # Base vectorial local: SQLite + numpy, un único fichero
├── indexar.py           # PDF/TXT/MD → fragmentos → embeddings → índice local
├── migrar_pinecone.py   # Copia tus vectores de Pinecone al índice local (sin re-pagar embeddings)
├── memoria.py           # Memoria persistente (historial + recuerdos a largo plazo)
├── test_local.py        # Prueba completa sin claves (simula OpenAI y Pinecone)
├── bench_indice.py      # Mide tamaño y latencia del índice local con vectores aleatorios
├── requirements.txt
└── .env.example
```

## 1. Instalación

```bash
cd rag-mcp
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # y pon tus claves dentro
python test_local.py               # opcional: comprueba que todo funciona
```

## 2. Crear el índice local

Por defecto (`VECTOR_BACKEND=local`) el servidor busca en `indice_local.db`, junto a `server.py`.
Hay dos formas de llenarlo:

**A. Copiar lo que ya tienes en Pinecone.** Es lo más rápido: no se vuelven a calcular (ni pagar)
los embeddings. Necesita `PINECONE_API_KEY` y un índice *serverless*.
```bash
python migrar_pinecone.py
```

**B. Indexar tus PDF.** Funciona sin Pinecone y es incremental: los ficheros que no han cambiado se saltan.
```bash
python indexar.py /ruta/a/mis_libros            # carpeta (recursiva) o un único fichero
python indexar.py /ruta/a/mis_libros --forzar   # reindexar todo
```

También se puede indexar desde el propio modelo con la herramienta `indexar_documentos`.

### ¿Embeddings de OpenAI o locales?

| `EMBEDDING_PROVIDER` | Modelo por defecto | Ventajas | A tener en cuenta |
|---|---|---|---|
| `openai` (por defecto) | `text-embedding-3-small` | Buena calidad; compatible con tus vectores de Pinecone (permite migrar) | Cuesta céntimos por libro y necesita conexión |
| `local` | `paraphrase-multilingual-MiniLM-L12-v2` | Gratis y sin conexión; multilingüe (preguntas en español sobre libros en inglés) | `pip install sentence-transformers`; hay que reindexar los PDF (opción B) |

El índice recuerda con qué modelo se creó y avisa si se intenta consultar con otro, porque los
vectores de modelos distintos no son comparables. Para cambiar de modelo, usa otro fichero
(`INDICE_LOCAL=...`) o borra `indice_local.db` y vuelve a indexar.

Las **respuestas** se siguen generando con `gpt-4o-mini`, así que `OPENAI_API_KEY` sigue haciendo falta.

### Por qué SQLite + numpy

El índice es un único fichero que se copia, se respalda o se borra como cualquier otro, y no
necesita servidor ni dependencias pesadas. La búsqueda es exacta (similitud coseno) y rápida.
`python bench_indice.py --n <fragmentos>` (vectores de 1536 dimensiones, como los de
`text-embedding-3-small`, y 1000 caracteres de texto por fragmento) da en un PC de sobremesa con Windows:

| Fragmentos | `indice_local.db` | Primera consulta (carga la matriz) | Consultas siguientes, mediana | p95 |
|---:|---:|---:|---:|---:|
| 5.000 | 44 MB | 75 ms | 2,4 ms | 3,3 ms |
| 10.000 | 87 MB | 148 ms | 4,4 ms | 4,9 ms |
| 20.000 | 175 MB | 318 ms | 6,5 ms | 7,7 ms |
| 40.000 | 350 MB | 629 ms | 12,8 ms | 13,9 ms |
| 80.000 | 700 MB | 1261 ms | 24,2 ms | 25,1 ms |

El coste crece en línea con el número de fragmentos. A partir de ~1 millón conviene un índice
aproximado (FAISS, Chroma, Qdrant).

## 3. Conectarlo a un modelo

### Claude Desktop
Edita `claude_desktop_config.json` (Ajustes → Desarrollador → Editar configuración) y usa
**rutas absolutas**:

```json
{
  "mcpServers": {
    "rag-memoria": {
      "command": "/ruta/a/rag-mcp/.venv/bin/python",
      "args": ["/ruta/a/rag-mcp/server.py"]
    }
  }
}
```

En Windows el ejecutable es `C:\\ruta\\a\\rag-mcp\\.venv\\Scripts\\python.exe`.
La configuración se lee del `.env` que está junto a `server.py`; si lo prefieres, puedes pasarla
en un bloque `"env": { "OPENAI_API_KEY": "...", "VECTOR_BACKEND": "local" }`.

### Claude Code
```bash
claude mcp add rag-memoria -- /ruta/a/rag-mcp/.venv/bin/python /ruta/a/rag-mcp/server.py
```

### Por HTTP (agentes propios, varios clientes, otra máquina)
```bash
python server.py --http --port 8000     # → http://127.0.0.1:8000/mcp
```

Desde Python:
```python
from mcp import Client

async with Client("http://127.0.0.1:8000/mcp") as c:
    r = await c.call_tool("consultar_rag", {"pregunta": "¿Cómo se convierte Kaladin en Heraldo?"})
```

## 4. Herramientas

| Herramienta | Qué hace |
|---|---|
| `buscar_documentos(consulta, top_k, fuente)` | Devuelve los fragmentos más parecidos (texto, libro, página, score) **sin generar respuesta**. El modelo razona y cita por sí mismo. Con el índice local, `fuente` acepta una parte del nombre del libro. |
| `consultar_rag(pregunta, sesion, top_k, usar_memoria)` | El flujo del notebook completo, con memoria: reformula preguntas de seguimiento, busca en el índice, añade recuerdos relevantes, genera con `gpt-4o-mini` y guarda el turno. |
| `listar_fuentes()` | Libros/documentos del índice local con su número de fragmentos. |
| `indexar_documentos(ruta, forzar)` | Añade un fichero o carpeta al índice local. |
| `estado_indice()` | Tipo de índice, nº de vectores, dimensión y modelos en uso. |
| `guardar_memoria(contenido, etiquetas)` | Guarda un recuerdo duradero (con embedding, para buscarlo por significado). |
| `buscar_memoria(consulta, limite, etiqueta)` | Búsqueda semántica en los recuerdos. |
| `listar_memorias` / `borrar_memoria` | Gestión de recuerdos. |
| `ver_historial` / `listar_sesiones` / `borrar_historial` | Gestión del historial de conversación. |

Recursos MCP: `memoria://recuerdos` y `memoria://historial/{sesion}`.

## 5. Cómo funciona la memoria

Hay dos capas, ambas en `memoria_rag.db` (junto a `server.py`, o donde diga `RAG_MEMORIA_DB`):

1. **Historial por sesión (corto plazo).** Cada llamada a `consultar_rag` guarda la pregunta y la
   respuesta (con sus fuentes) bajo un id de `sesion`. En la siguiente pregunta de esa sesión:
   - Se **reescribe la pregunta** para que se entienda sola antes de buscar en el índice.
     Sin este paso, "¿y cómo reacciona él?" recuperaría fragmentos al azar.
   - Se pasan los últimos 10 mensajes al LLM como conversación.

2. **Recuerdos (largo plazo).** Frases que el modelo guarda con `guardar_memoria`
   ("El usuario va por el libro 2 de Red Rising, sin spoilers"). Se guardan con su embedding y
   `consultar_rag` inyecta automáticamente los 3 más relevantes en cada respuesta. Si no hay
   embeddings disponibles (o se cambia de modelo), se buscan por palabras clave.

El servidor envía instrucciones al cliente para que el modelo consulte la memoria al empezar y
guarde lo que merezca recordarse.

## 6. ¿`buscar_documentos` o `consultar_rag`?

- Con un modelo potente como cliente (Claude, GPT-4o…), **`buscar_documentos`** suele dar mejores
  respuestas: el propio modelo lee las fuentes, combina varias búsquedas y cita páginas.
  La memoria a largo plazo sigue disponible con `buscar_memoria` / `guardar_memoria`.
- **`consultar_rag`** es útil con modelos pequeños, para reproducir exactamente el comportamiento
  del notebook o cuando quieres que la respuesta la genere siempre `gpt-4o-mini`.

## Cambios respecto al notebook

- Índice local por defecto (`VECTOR_BACKEND=local`); Pinecone sigue disponible con `VECTOR_BACKEND=pinecone`.
- Las claves se leen de variables de entorno o `.env` (en MCP no se puede usar `getpass`) y se limpian
  de espacios, saltos de línea y comillas.
- Los logs van a *stderr* (en stdio, *stdout* es el canal del protocolo).
- Las búsquedas y llamadas a OpenAI se hacen en un hilo para no bloquear el servidor.
- Los errores (clave ausente, fallo de la API) se devuelven al modelo con un mensaje claro.
- Usa el SDK `mcp` 2.x (`MCPServer`); `server.py` también arranca con 1.x (`FastMCP`), aunque `test_local.py` necesita 2.x.

## Licencia

MIT. Ver [LICENSE](LICENSE).
