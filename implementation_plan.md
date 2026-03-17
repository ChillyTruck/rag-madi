# MADI-RAG: Plan de Implementación

Sistema RAG local para consultar los documentos del Máster en Análisis de Datos e IA (MADI) en lenguaje natural.

---

## 1. Análisis de tu Base de Conocimiento

He analizado tu carpeta `MADI/` al completo. Esto es lo que tienes:

| Asignatura | Archivos aprox. | Tipos principales |
|---|---|---|
| **CloudComputing** | ~35 | `.pdf`, `.docx`, `.txt`, `.tex`, `.csv`, `.dbc`, `.mkv` |
| **DataScience** | ~50 | `.pdf`, `.pptx`, `.R`, `.docx`, `.csv`, `.txt`, `.html` |
| **DeepLearning** | ~94 | `.pdf`, `.pptx`, `.ipynb`, `.h5`, `.pkl`, `.py`, `.jpg/.png` |
| **MachineLearning** | ~91 | `.pdf`, `.pptx`, `.ipynb`, `.py`, `.R`, `.csv`, `.RData` |
| **ProcLenguajeNatural** | ~43 | `.pptx`, `.ipynb`, `.py`, `.odp`, `.wav`, `.json`, `.txt` |
| **ReinforcementLearning** | ~29 | `.pdf`, `.ipynb`, `.zip`, `.mp4` |
| **Colab Notebooks** | ~5 | `.ipynb` |
| **Otros documentos** | ~10 | `.pdf`, `.txt`, `.png` |

### Tipos de archivo a soportar (por prioridad)

| Prioridad | Extensión | Cantidad estimada | Complejidad |
|---|---|---|---|
| 🔴 Alta | `.pdf` | ~40 | Media (texto + tablas + posible OCR) |
| 🔴 Alta | `.ipynb` | ~35 | Media (markdown + código mixto) |
| 🔴 Alta | `.pptx` | ~15 | Media (texto por diapositiva) |
| 🟡 Media | `.py` | ~15 | Baja (texto plano con estructura) |
| 🟡 Media | `.docx` | ~12 | Baja-Media |
| 🟡 Media | `.R` | ~10 | Baja (texto plano) |
| 🟡 Media | `.txt` | ~10 | Trivial |
| 🟢 Baja | `.tex` | ~3 | Baja (texto con markup) |
| 🟢 Baja | `.csv` | ~8 | Baja (metadatos/estructura) |
| 🟢 Baja | `.html`, `.odp` | ~2-3 | Media |
| ⚪ Ignorar | `.zip`, `.h5`, `.pkl`, `.RData`, `.mp4`, `.mkv`, `.wav`, `.jpg/.png`, `.dbc` | Varios | N/A (binarios/multimedia) |

> [!IMPORTANT]
> Tu base de conocimiento tiene **más variedad de formatos de lo esperado**. La propuesta de ChatGPT solo contemplaba 4 loaders (`.pdf`, `.pptx`, `.ipynb`, `.py`). Necesitas al menos **7-8 loaders** para cubrir el grueso del material.

---

## 2. Análisis de Stacks Tecnológicos (State of the Art 2025-2026)

### 2.1. Frameworks RAG

| Framework | Enfoque | Pros | Contras | ¿Para ti? |
|---|---|---|---|---|
| **LlamaIndex** | Indexación y retrieval de documentos | Optimizado para RAG, 35% más precisión en retrieval, query engines integrados, routers, 150+ conectores de datos | Menos flexible para agentes complejos | ✅ **Ideal** |
| **LangChain** | Orquestación de workflows LLM | Ecosistema masivo (700+ integraciones), muy flexible, LangGraph para workflows | Demasiado genérico para RAG puro, curva de aprendizaje alta, rendimiento retrieval depende mucho de la config | ⚠️ Sobredimensionado |
| **Haystack** | RAG en producción (enterprise) | Arquitectura pipeline limpia, monitoreo integrado | Más orientado a producción/empresa | ❌ Excesivo |
| **Sin framework** | RAG manual con librerías sueltas | Control total, entiendes cada pieza, más didáctico | Más código manual | ✅ **Muy recomendable para aprender** |

> [!TIP]
> **Mi recomendación**: Empieza **sin framework**, usando las librerías directamente (`sentence-transformers`, `chromadb`, `ollama`). Así entiendes cada pieza del pipeline. En una fase posterior puedes migrar a LlamaIndex si necesitas más sofisticación. Esto es especialmente valioso dado que vienes de un máster en IA y este proyecto es también educativo.

### 2.2. Vector Stores

| Vector Store | Tipo | Pros | Contras | ¿Para ti? |
|---|---|---|---|---|
| **ChromaDB** | Base de datos vectorial completa | Persistencia integrada, almacena texto+metadata, filtrado por metadata, API sencilla, zero-config local | Rendimiento inferior con millones de vectores | ✅ **Ideal** |
| **FAISS** | Librería de búsqueda vectorial | Velocidad excepcional, GPU support, control fino de indexación | No almacena metadata, no persiste por defecto, más código manual | ⚠️ Más trabajo sin beneficio real a tu escala |

**Decisión clara: ChromaDB**. Con ~350 documentos y unos pocos miles de chunks, ChromaDB es perfecto. FAISS solo tiene sentido con millones de vectores.

### 2.3. Modelos de Embeddings

| Modelo | Dimensiones | Tamaño | Multilingüe | Pros | Contras |
|---|---|---|---|---|---|
| **`all-MiniLM-L6-v2`** | 384 | ~80 MB | ❌ (inglés) | Rápido, ligero, corre en CPU | Solo inglés |
| **`BGE-M3` (BAAI)** | 1024 | ~2.2 GB | ✅ | Dense+sparse+hybrid, estado del arte, excelente en español | Más pesado |
| **`nomic-embed-text-v2`** | 768 | ~550 MB | ✅ | MoE, open-source total, buen rendimiento | Relativamente nuevo |
| **`multilingual-e5-large`** | 1024 | ~2.2 GB | ✅ | Top en benchmarks multilingüe | Pesado |
| **`gte-multilingual-base`** | 768 | ~300 MB | ✅ | Buen balance tamaño/rendimiento | Menos conocido |

> [!IMPORTANT]
> Tus documentos mezclan **español e inglés** (slides en inglés, código con comentarios mixtos, documentos en español). Necesitas un modelo **multilingüe**. `all-MiniLM-L6-v2` queda descartado.

**Mi recomendación: `BGE-M3`** como primera opción:
- El mejor en retrieval multilingüe según benchmarks MTEB
- Soporte dense + sparse (híbrido), crucial para términos técnicos
- Excelente con español e inglés
- Se puede usar con `sentence-transformers` directamente

**Alternativa más ligera: `gte-multilingual-base`** (~300 MB, buen rendimiento, menos RAM)

### 2.4. LLMs para Generación (via Ollama)

| Modelo | Parámetros | VRAM / RAM | Context Window | Pros | Contras |
|---|---|---|---|---|---|
| **Gemma 3 4B** | 4B | ~3 GB | 128K | Excelente calidad/tamaño, multimodal, Google | Más nuevo, menos comunidad |
| **Llama 3.1 8B** | 8B | ~5 GB | 128K | Muy probado, documentación extensa, razonamiento sólido | Más pesado |
| **Mistral 7B** | 7B | ~4 GB | 128K | Rápido, sigue instrucciones muy bien, funciona en CPU | Inglés-centric |
| **Gemma 3 12B** | 12B | ~8 GB | 128K | Excelente calidad, baja alucinación | Requiere GPU decente |
| **Qwen 2.5 7B** | 7B | ~5 GB | 128K | Multilingüe top, buen razonamiento | Menos probado en RAG |

**Mi recomendación por orden:**

1. **🥇 Gemma 3 4B** — Mejor ratio calidad/recursos. 128K de contexto. Excelente en español. Corre hasta en CPU con 8 GB de RAM.
2. **🥈 Llama 3.1 8B** — La opción "segura". Probadísimo, muy documentado.
3. **🥉 Mistral 7B** — Si priorizas velocidad de inferencia.

**¿Qué GPU/RAM tienes?** Esto podría cambiar la recomendación. Si tienes ≥ 16 GB de RAM, puedes ir con modelos más grandes como Gemma 3 12B.

---

## 3. Stack Recomendado (Completo)

```
┌─────────────────────────────────────────────────┐
│              MADI-RAG Tech Stack                │
├─────────────────────────────────────────────────┤
│  LLM:        Gemma 3 4B (via Ollama)            │
│  Embeddings: BGE-M3 (via sentence-transformers) │
│  Vector DB:  ChromaDB (persistente, local)      │
│  Loaders:    PyMuPDF, python-pptx, python-docx, │
│              nbformat, BeautifulSoup            │
│  Chunking:   Manual (RecursiveCharacterSplitter)│
│  Framework:  Ninguno (librerías directas)       │
│  Runtime:    Python 3.11+                       │
│  LLM Server: Ollama                             │
└─────────────────────────────────────────────────┘
```

---

## 4. Estructura de Carpetas Optimizada

He revisado la propuesta de ChatGPT y propongo varias **optimizaciones**:

### Cambios respecto a la propuesta original:

1. **Añadir más loaders**: `.docx`, `.txt`, `.R`, `.tex` (faltaban en la propuesta original)
2. **Eliminar `data/embeddings/`**: ChromaDB almacena embeddings internamente → carpeta redundante
3. **Añadir `src/loaders/base_loader.py`**: Clase abstracta para que todos los loaders sigan la misma interfaz
4. **Añadir `.gitignore`**: Fundamental para no subir artefactos ni modelos
5. **Añadir `.env.example`**: No commitear `.env` pero sí tener una plantilla
6. **Renombrar `data/` → `artifacts/`**: Más descriptivo (evita confusión con datasets)
7. **Añadir `src/pipeline.py`**: Orquestador central del pipeline completo
8. **Añadir `scripts/scan.py`**: Script para solo escanear y reportar qué archivos tiene MADI sin procesarlos

### Estructura final propuesta:

```
madi-rag/
├── .env.example                    # Plantilla de variables de entorno
├── .gitignore                      # Ignorar artifacts/, logs/, .env, etc.
├── README.md                       # Documentación del proyecto
├── requirements.txt                # Dependencias Python
│
├── config/
│   └── settings.yaml               # Configuración centralizada
│
├── artifacts/                      # Todo lo generado por el RAG
│   ├── extracted/                  # Texto extraído (estructura espejo de MADI/)
│   ├── chunks/                     # Chunks con metadatos (JSONL)
│   └── index/                      # Base vectorial ChromaDB
│
├── logs/                           # Logs de ejecución
│
├── scripts/                        # Puntos de entrada CLI
│   ├── scan.py                     # Escanea MADI/ y reporta archivos encontrados
│   ├── ingest.py                   # Extrae texto de documentos
│   ├── build_index.py              # Construye el índice vectorial
│   ├── query.py                    # Interfaz de consulta por terminal
│   └── rebuild.py                  # Reconstruye todo el pipeline
│
├── src/
│   ├── __init__.py
│   │
│   ├── loaders/                    # Un loader por tipo de archivo
│   │   ├── __init__.py
│   │   ├── base_loader.py          # Clase abstracta BaseLoader
│   │   ├── pdf_loader.py           # PyMuPDF → texto por página
│   │   ├── pptx_loader.py          # python-pptx → texto por slide
│   │   ├── docx_loader.py          # python-docx → texto por sección
│   │   ├── ipynb_loader.py         # nbformat → markdown + código por celda
│   │   ├── code_loader.py          # .py, .R → código con funciones/clases
│   │   ├── text_loader.py          # .txt, .tex → texto plano
│   │   └── html_loader.py          # BeautifulSoup → texto limpio
│   │
│   ├── processing/                 # Limpieza y fragmentación
│   │   ├── __init__.py
│   │   ├── cleaner.py              # Normalización de texto
│   │   ├── chunker.py              # Estrategias de chunking
│   │   └── metadata.py             # Generación de metadatos por chunk
│   │
│   ├── retrieval/                  # Búsqueda vectorial
│   │   ├── __init__.py
│   │   ├── embedder.py             # Genera embeddings (BGE-M3)
│   │   ├── vector_store.py         # ChromaDB wrapper
│   │   └── retriever.py            # Búsqueda semántica + filtros
│   │
│   ├── generation/                 # Generación de respuestas
│   │   ├── __init__.py
│   │   ├── llm_client.py           # Cliente Ollama
│   │   └── prompt_builder.py       # Construcción de prompts con contexto
│   │
│   ├── pipeline.py                 # Orquestador del pipeline completo
│   │
│   └── utils/
│       ├── __init__.py
│       ├── paths.py                # Gestión de rutas
│       ├── hashing.py              # Hash de archivos (detectar cambios)
│       └── logging_utils.py        # Configuración de logging
│
└── tests/
    ├── __init__.py
    ├── test_loaders.py
    ├── test_chunker.py
    └── test_retriever.py
```

---

## 5. Configuración (`settings.yaml`)

```yaml
# Rutas
data_root: "../MADI"

# Tipos de archivo soportados (por prioridad)
supported_extensions:
  high_priority:
    - ".pdf"
    - ".ipynb"
    - ".pptx"
  medium_priority:
    - ".py"
    - ".docx"
    - ".R"
    - ".txt"
  low_priority:
    - ".tex"
    - ".html"
    - ".odp"
  ignored:
    - ".zip"
    - ".h5"
    - ".pkl"
    - ".RData"
    - ".mp4"
    - ".mkv"
    - ".wav"
    - ".jpg"
    - ".png"
    - ".dbc"
    - ".csv"          # Se podría soportar más adelante
    - ".tar.gz"

# Chunking
chunk_size: 800
chunk_overlap: 120
min_chunk_size: 50    # Descartar chunks muy pequeños

# Embeddings
embedding_model: "BAAI/bge-m3"
embedding_device: "cpu"           # "cuda" si tienes GPU

# Vector store
vector_store_path: "artifacts/index"
collection_name: "madi_docs"

# Retrieval
top_k: 5
score_threshold: 0.3              # Umbral mínimo de similitud

# LLM
llm_model: "gemma3:4b"            # Nombre del modelo en Ollama
llm_base_url: "http://localhost:11434"
temperature: 0.1                  # Baja para respuestas factuales
max_tokens: 1024

# Logging
log_level: "INFO"
log_file: "logs/madi_rag.log"
```

---

## 6. Orden de Construcción (Roadmap)

```mermaid
graph TD
    A["Fase 1: Estructura"] --> B["Fase 2: Loaders"]
    B --> C["Fase 3: Chunking + Metadata"]
    C --> D["Fase 4: Embeddings + Index"]
    D --> E["Fase 5: Retrieval + Query"]
    E --> F["Fase 6: Generación LLM"]
    F --> G["Fase 7: CLI interactivo"]

    style A fill:#4CAF50,color:#fff
    style B fill:#FF9800,color:#fff
    style C fill:#FF9800,color:#fff
    style D fill:#2196F3,color:#fff
    style E fill:#2196F3,color:#fff
    style F fill:#9C27B0,color:#fff
    style G fill:#9C27B0,color:#fff
```

| Fase | Descripción | Resultado |
|---|---|---|
| **1** | Crear estructura de carpetas + configuración | Proyecto navegable |
| **2** | Implementar loaders (PDF, IPYNB, PPTX primero) | `python scripts/scan.py` funciona |
| **3** | Chunking + metadatos por chunk | `python scripts/ingest.py` genera JSONL |
| **4** | Embeddings con BGE-M3 + índice ChromaDB | `python scripts/build_index.py` crea índice |
| **5** | Retriever + búsqueda semántica | Búsqueda vectorial funcional |
| **6** | Cliente Ollama + prompt builder | `python scripts/query.py` responde preguntas |
| **7** | CLI interactivo con historial | Experiencia de usuario completa |

---

## 7. Decisiones Pendientes (Requieren tu Input)

> [!WARNING]
> Necesito tu respuesta a estas preguntas antes de pasar a la implementación:

1. **¿Cuánta RAM y qué GPU tienes?** — Esto define qué modelo de embeddings y LLM recomendar.
2. **¿Prefieres empezar sin framework (entender cada pieza) o usar LlamaIndex desde el principio?**
3. **¿El renombramiento de `data/` → `artifacts/` te parece bien?** — Solo es nomenclatura, pero creo que es más claro.
4. **¿Quieres que cree ahora solo la estructura de carpetas + stubs, o también el código funcional de la Fase 2 (loaders)?**

---

## Verification Plan

### Verificación de la estructura
```bash
# Verificar que toda la estructura de carpetas existe
python -c "import os; [print(f'OK: {p}') for p in ['madi-rag/config', 'madi-rag/artifacts/extracted', 'madi-rag/artifacts/chunks', 'madi-rag/artifacts/index', 'madi-rag/logs', 'madi-rag/scripts', 'madi-rag/src/loaders', 'madi-rag/src/processing', 'madi-rag/src/retrieval', 'madi-rag/src/generation', 'madi-rag/src/utils', 'madi-rag/tests'] if os.path.isdir(p)]"
```

### Manual Verification
- Navegar la estructura de carpetas y verificar que coincide con el diagrama propuesto
- Verificar que `settings.yaml` contiene todas las opciones de configuración necesarias
- Verificar que `requirements.txt` incluye las dependencias del stack seleccionado
