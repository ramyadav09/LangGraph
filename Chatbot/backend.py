import asyncio
import json
import math
import os
import re
import shutil
import tempfile
import uuid
from typing import Annotated, TypedDict

import requests
from ddgs import DDGS
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()


@tool
def web_search(query: str) -> str:
    """Search the web for recent news, general knowledge, or current facts."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        if not results:
            return "No good DuckDuckGo Search Result was found."
        snippets = [
            f"{r.get('title', '').strip()}: {r.get('body', '').strip()}"
            if r.get("title")
            else r.get("body", "").strip()
            for r in results
            if r.get("body")
        ]
        return "\n\n".join(snippets) if snippets else "No good DuckDuckGo Search Result was found."
    except Exception as exc:
        return f"Error running web search: {exc}"


@tool
def get_stock_price(ticker: str = "AAPL") -> dict | str:
    """Fetch the latest stock quote for a ticker symbol (e.g., 'AAPL', 'MSFT')."""
    api_key = os.getenv("API_NINJAS_KEY")
    if not api_key:
        return "Error: API_NINJAS_KEY is not configured in environment variables."

    symbol = ticker.strip().upper()
    api_url = f"https://api.api-ninjas.com/v1/stockprice?ticker={symbol}"
    try:
        response = requests.get(
            api_url,
            headers={"X-Api-Key": api_key},
            timeout=10,
        )
        if response.status_code == requests.codes.ok:
            return response.json()
        return f"Error fetching stock price for {symbol}: HTTP {response.status_code} - {response.text}"
    except requests.RequestException as exc:
        return f"Error fetching stock price for {symbol}: {exc}"


_TEXT_FUNCTION_CALL_RE = re.compile(r"^\s*function_call\s*(\{.*\})\s*$", re.DOTALL)
_MAX_PDF_BYTES = 25 * 1024 * 1024
_RAG_CACHE_DIR = os.path.join(tempfile.gettempdir(), "langgraph_chatbot_rag")
_TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)
THREAD_STORES: dict[str, dict] = {}
_EMBED_BATCH_SIZE = 50


def _normalize_nvidia_base_url(url: str | None) -> str:
    cleaned = (url or "https://integrate.api.nvidia.com/v1").strip().rstrip("/")
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


class _NvidiaEmbeddingsClient:
    """Lightweight HTTP client for NVIDIA NIM embeddings without heavy SDK dependencies."""

    def __init__(
        self,
        api_key: str,
        model: str = "nvidia/nemotron-3.5-embed-1b",
        truncate: str = "END",
        base_url: str | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.truncate = truncate
        self.endpoint = f"{_normalize_nvidia_base_url(base_url)}/embeddings"

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        response = requests.post(
            self.endpoint,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            json={
                "input": texts,
                "model": self.model,
                "encoding_format": "float",
                "input_type": input_type,
                "truncate": self.truncate,
            },
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data", [])
        if not isinstance(data, list):
            raise ValueError(f"Unexpected embeddings response: {payload}")
        sorted_items = sorted(data, key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in sorted_items]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[i : i + _EMBED_BATCH_SIZE]
            vectors.extend(self._embed(batch, input_type="passage"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], input_type="query")[0]


def _vector_norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


class _LightweightVectorStore:
    """Pure-Python cosine-similarity vector store backed by JSON persistence."""

    def __init__(self, entries: list[dict] | None = None) -> None:
        self.entries: list[dict] = entries or []

    def add_documents(
        self, docs: list[Document], embeddings: _NvidiaEmbeddingsClient
    ) -> None:
        texts = [doc.page_content for doc in docs]
        vectors = embeddings.embed_documents(texts)
        for doc, vec in zip(docs, vectors):
            self.entries.append(
                {
                    "content": doc.page_content,
                    "source": doc.metadata.get("source"),
                    "page": doc.metadata.get("page_label", doc.metadata.get("page")),
                    "embedding": vec,
                    "norm": _vector_norm(vec),
                }
            )

    def similarity_search(
        self, query: str, embeddings: _NvidiaEmbeddingsClient, k: int = 4
    ) -> list[dict]:
        if not self.entries:
            return []
        q_vec = embeddings.embed_query(query)
        q_norm = _vector_norm(q_vec)
        if q_norm == 0.0:
            return [
                {
                    "content": entry["content"],
                    "source": entry.get("source"),
                    "page": entry.get("page"),
                }
                for entry in self.entries[:k]
            ]

        scored: list[tuple[float, dict]] = []
        for entry in self.entries:
            e_norm = entry.get("norm") or _vector_norm(entry["embedding"])
            if e_norm == 0.0:
                score = 0.0
            else:
                dot = sum(a * b for a, b in zip(q_vec, entry["embedding"]))
                score = dot / (q_norm * e_norm)
            scored.append((score, entry))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "content": entry["content"],
                "source": entry.get("source"),
                "page": entry.get("page"),
            }
            for _, entry in scored[:k]
        ]

    def save_local(self, cache_dir: str) -> None:
        os.makedirs(cache_dir, exist_ok=True)
        with open(os.path.join(cache_dir, "store.json"), "w", encoding="utf-8") as f:
            json.dump(self.entries, f)

    @classmethod
    def load_local(cls, cache_dir: str) -> "_LightweightVectorStore":
        with open(os.path.join(cache_dir, "store.json"), "r", encoding="utf-8") as f:
            entries = json.load(f)
        return cls(entries=entries)


def get_embeddings() -> _NvidiaEmbeddingsClient:
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError("NVIDIA_API_KEY is not configured in environment variables.")
    return _NvidiaEmbeddingsClient(
        api_key=api_key,
        model="nvidia/nemotron-3.5-embed-1b",
        truncate="END",
        base_url=os.getenv("NVIDIA_BASE_URL"),
    )


def _safe_thread_key(thread_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", str(thread_id or "1"))


def _thread_cache_dir(thread_id: str) -> str:
    return os.path.join(_RAG_CACHE_DIR, _safe_thread_key(thread_id))


def _save_thread_store(thread_id: str, store: dict) -> None:
    try:
        cache_dir = _thread_cache_dir(thread_id)
        os.makedirs(cache_dir, exist_ok=True)
        store["vector_store"].save_local(cache_dir)
        with open(os.path.join(cache_dir, "documents.json"), "w", encoding="utf-8") as f:
            json.dump(store["documents"], f)
    except Exception as exc:
        print(f"Warning: Failed to cache RAG store for thread {thread_id}: {exc}")


def _get_thread_store(thread_id: str) -> dict | None:
    tid = str(thread_id)
    if tid in THREAD_STORES:
        return THREAD_STORES[tid]

    cache_dir = _thread_cache_dir(tid)
    meta_path = os.path.join(cache_dir, "documents.json")
    store_path = os.path.join(cache_dir, "store.json")
    if os.path.exists(meta_path) and os.path.exists(store_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                documents = json.load(f)
            vector_store = _LightweightVectorStore.load_local(cache_dir)
            THREAD_STORES[tid] = {"vector_store": vector_store, "documents": documents}
            return THREAD_STORES[tid]
        except Exception as exc:
            print(f"Warning: Failed to load cached RAG store for thread {tid}: {exc}")
    return None


def _clear_thread_store(thread_id: str) -> None:
    tid = str(thread_id)
    THREAD_STORES.pop(tid, None)
    cache_dir = _thread_cache_dir(tid)
    if os.path.isdir(cache_dir):
        shutil.rmtree(cache_dir, ignore_errors=True)


def _load_pdf_documents(pdf_path: str, filename: str) -> list[Document]:
    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    page_labels = getattr(reader, "page_labels", None) or []
    docs: list[Document] = []
    for idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        page_label = (
            page_labels[idx] if idx < len(page_labels) else str(idx + 1)
        )
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "page": idx,
                    "page_label": page_label,
                    "total_pages": total_pages,
                },
            )
        )
    return docs


def _index_pdf_sync(file_bytes: bytes, filename: str, thread_id: str) -> tuple[dict, list[dict]]:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        docs = _load_pdf_documents(tmp_path, filename)
        chunks = _TEXT_SPLITTER.split_documents(docs)
        if not chunks:
            raise ValueError(
                "No extractable text was found in this PDF. It may be scanned or image-only."
            )

        for chunk in chunks:
            chunk.metadata["source"] = filename

        embeddings = get_embeddings()
        existing = _get_thread_store(thread_id)
        if existing:
            existing["vector_store"].add_documents(chunks, embeddings)
            store = existing
        else:
            vector_store = _LightweightVectorStore()
            vector_store.add_documents(chunks, embeddings)
            store = {"vector_store": vector_store, "documents": []}

        doc_info = {
            "filename": filename,
            "pages": len(docs),
            "chunks": len(chunks),
        }
        store["documents"].append(doc_info)
        THREAD_STORES[str(thread_id)] = store
        _save_thread_store(thread_id, store)
        return doc_info, list(store["documents"])
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _retrieve_pdf_context(store: dict, query: str, k: int = 4) -> list[dict]:
    """Retrieve the top-k matching chunks from a thread's vector store."""
    return store["vector_store"].similarity_search(query, get_embeddings(), k=k)


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict | str:
    """Search and retrieve relevant excerpts from the PDF documents uploaded in this conversation.

    USE THIS TOOL WHEN:
    - A PDF has been uploaded and the user asks about its contents, details, procedures, numbers, or policies.
    - You need to verify facts against uploaded source documents before answering.

    DO NOT USE THIS TOOL WHEN:
    - No PDF is uploaded in this conversation.
    - The question is casual chat or general knowledge unrelated to uploaded documents.

    Pass a clear, keyword-rich search query or standalone question.
    """
    thread_id = str((config or {}).get("configurable", {}).get("thread_id", "1"))
    store = _get_thread_store(thread_id)
    if not store:
        return "No PDF has been uploaded in this conversation yet. Ask the user to upload a PDF first."

    return {
        "query": query,
        "results": _retrieve_pdf_context(store, query, k=4),
    }


TOOLS = [rag_tool, web_search, get_stock_price]

SYSTEM_PROMPT = (
    "You are a helpful, accurate AI assistant with access to tools (like ChatGPT).\n"
    "Guidelines:\n"
    "- Use `rag_tool` whenever PDF document(s) are uploaded in this conversation and the user asks about their contents, details, or facts from them.\n"
    "- Use `get_stock_price` for live stock prices and `web_search` for current events or web facts.\n"
    "- Never guess or invent tool outputs. If a tool returns an error or no uploaded PDF exists, report it clearly instead of fabricating results.\n"
    "- Keep responses clear, concise, and well-structured."
)


def _normalize_gemini_base_url(url: str | None) -> str | None:
    if not url:
        return None
    cleaned = url.strip().rstrip("/")
    for suffix in ("/v1beta/openai", "/v1/openai", "/openai"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
            break
    return cleaned or None


def get_llm():
    api_key = (
        os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "dummy-api-key"
    )
    base_url = _normalize_gemini_base_url(
        os.getenv("GOOGLE_BASE_URL") or os.getenv("GEMINI_BASE_URL")
    )
    model_name = os.getenv("GEMINI_MODEL") or "gemini-3.6-flash"

    llm_kwargs = {
        "model": model_name,
        "google_api_key": api_key,
        "streaming": True,
    }
    if base_url:
        llm_kwargs["base_url"] = base_url

    return ChatGoogleGenerativeAI(**llm_kwargs)


XML_TAGS = re.compile(
    r"<ElicitationsGroup\b[^>]*>[\s\S]*?</ElicitationsGroup>|"
    r"<Steps\b[^>]*>[\s\S]*?</Steps>|"
    r"</?(?:ElicitationsGroup|Elicitation|Steps|Step|thought)\b[^>]*?/?>",
    re.IGNORECASE | re.DOTALL,
)


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content) if content is not None else ""


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _parse_text_function_call(text: str) -> dict | None:
    match = _TEXT_FUNCTION_CALL_RE.match(text or "")
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    name = payload.get("name")
    args = payload.get("args")
    if isinstance(name, str) and isinstance(args, dict):
        return {
            "name": name,
            "args": args,
            "id": f"call_{uuid.uuid4().hex[:8]}",
        }
    return None


async def _invoke_llm_streamed(llm_with_tools, messages: list[BaseMessage], config: RunnableConfig) -> AIMessage:
    """Stream LLM chunks and close as soon as finish_reason arrives to avoid proxy idle hangs."""
    accumulated = None
    stream = llm_with_tools.astream(messages, config=config)
    try:
        async for chunk in stream:
            accumulated = chunk if accumulated is None else accumulated + chunk
            meta = getattr(chunk, "response_metadata", None) or {}
            if meta.get("finish_reason"):
                break
    finally:
        await stream.aclose()

    if accumulated is None:
        return AIMessage(content="")
    return AIMessage(
        content=accumulated.content,
        additional_kwargs=getattr(accumulated, "additional_kwargs", {}),
        response_metadata=getattr(accumulated, "response_metadata", {}),
        tool_calls=getattr(accumulated, "tool_calls", []),
        usage_metadata=getattr(accumulated, "usage_metadata", None),
        id=getattr(accumulated, "id", None),
    )


async def chat_node(state: ChatState, config: RunnableConfig):
    llm_with_tools = get_llm().bind_tools(TOOLS)
    thread_id = str((config or {}).get("configurable", {}).get("thread_id", "1"))
    store = _get_thread_store(thread_id)
    if store and store.get("documents"):
        doc_summary = ", ".join(
            f"{d['filename']} ({d['pages']} pages, {d['chunks']} chunks)"
            for d in store["documents"]
        )
        system_content = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Uploaded PDFs in this conversation: {doc_summary}"
        )
        last_human_query = next(
            (
                _extract_text(m.content)
                for m in reversed(state["messages"])
                if isinstance(m, HumanMessage)
            ),
            "",
        ).strip()
        if last_human_query and not isinstance(state["messages"][-1], ToolMessage):
            try:
                hits = await asyncio.to_thread(
                    _retrieve_pdf_context, store, last_human_query, 4
                )
                if hits:
                    excerpts = "\n\n".join(
                        f"[{idx}] {hit.get('source', 'PDF')} (page {hit.get('page', '?')}):\n{hit['content']}"
                        for idx, hit in enumerate(hits, start=1)
                    )
                    system_content += (
                        "\n\nRelevant excerpts retrieved from the uploaded PDF(s) "
                        "for the user's latest question (cite source/page when answering):\n\n"
                        f"{excerpts}"
                    )
            except Exception as exc:
                print(f"Warning: Failed automatic PDF retrieval for thread {thread_id}: {exc}")
    else:
        system_content = (
            f"{SYSTEM_PROMPT}\n\n"
            "No PDF is currently uploaded in this conversation."
        )
    messages = [SystemMessage(content=system_content), *state["messages"]]
    response = await _invoke_llm_streamed(llm_with_tools, messages, config)
    if not getattr(response, "tool_calls", None):
        parsed_call = _parse_text_function_call(_extract_text(response.content))
        if parsed_call:
            return {"messages": [AIMessage(content="", tool_calls=[parsed_call])]}
    return {"messages": [response]}


tool_node = ToolNode(tools=TOOLS)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

checkpointer: AsyncPostgresSaver = None
chatbot = None
pool: AsyncConnectionPool = None


async def ensure_initialized():
    global checkpointer, chatbot, pool
    if chatbot is not None:
        return
    db_url = os.getenv("NEON_DATABASE_URL")
    if db_url:
        try:
            pool = AsyncConnectionPool(conninfo=db_url, max_size=5, open=False)
            await pool.open()
            checkpointer = AsyncPostgresSaver(pool)
            await checkpointer.setup()
            chatbot = graph.compile(checkpointer=checkpointer)
            return
        except Exception as e:
            print(f"Warning: Failed to connect to Postgres checkpointer: {e}")
            pool = None
            checkpointer = None
    chatbot = graph.compile()


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    try:
        await ensure_initialized()
    except Exception as e:
        print(f"Startup initialization error: {e}")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "has_google_key": bool(
            os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        ),
        "has_nvidia_key": bool(os.getenv("NVIDIA_API_KEY")),
        "has_db_url": bool(os.getenv("NEON_DATABASE_URL")),
    }


@app.post("/documents/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    thread_id: str = Form("1"),
):
    filename = os.path.basename(file.filename or "").strip()
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
    if len(file_bytes) > _MAX_PDF_BYTES:
        raise HTTPException(status_code=400, detail="PDF file exceeds 25 MB limit.")
    if not file_bytes.lstrip().startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file content.")

    try:
        doc_info, documents = await asyncio.to_thread(
            _index_pdf_sync, file_bytes, filename, str(thread_id)
        )
        return {
            "status": "ok",
            "thread_id": str(thread_id),
            "document": doc_info,
            "documents": documents,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        print(f"Error indexing PDF {filename} for thread {thread_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"Failed to index PDF: {exc}") from exc


@app.get("/documents/{thread_id}")
def list_documents(thread_id: str):
    store = _get_thread_store(str(thread_id))
    return {
        "thread_id": str(thread_id),
        "documents": list(store["documents"]) if store else [],
    }


@app.delete("/documents/{thread_id}")
def delete_documents(thread_id: str):
    _clear_thread_store(str(thread_id))
    return {"status": "ok", "thread_id": str(thread_id), "documents": []}


class ChatRequest(BaseModel):
    message: str
    thread_id: str = "1"


async def get_history(thread_id: str) -> list:
    await ensure_initialized()
    if not chatbot:
        return []
    config = {"configurable": {"thread_id": str(thread_id)}}
    try:
        state = await chatbot.aget_state(config)
        return state.values.get("messages", []) if state.values else []
    except Exception as e:
        print(f"Error in get_history for thread {thread_id}: {e}")
        return []


dist_path = os.path.join(os.path.dirname(__file__), "dist")
dist_assets = os.path.join(dist_path, "assets")
if os.path.isdir(dist_assets):
    app.mount("/assets", StaticFiles(directory=dist_assets), name="assets")


@app.get("/")
def index():
    dist_index = os.path.join(dist_path, "index.html")
    if os.path.exists(dist_index):
        return FileResponse(dist_index)
    return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"))


_STREAM_WORDS_RE = re.compile(r"\S+\s*|\s+")


def _split_stream_chunks(text: str, target_chars: int = 16) -> list[str]:
    """Split large coalesced upstream chunks into token-sized SSE pieces."""
    if len(text) <= target_chars:
        return [text]
    pieces: list[str] = []
    current = ""
    for part in _STREAM_WORDS_RE.findall(text):
        if current and len(current) + len(part) > target_chars:
            pieces.append(current)
            current = part
        else:
            current += part
    if current:
        pieces.append(current)
    return pieces or [text]


async def _emit_sse_text(text: str):
    pieces = _split_stream_chunks(text)
    delay = 0.012 if len(pieces) > 1 else 0.0
    for idx, piece in enumerate(pieces):
        yield f"data: {json.dumps({'token': piece})}\n\n"
        if delay and idx + 1 < len(pieces):
            await asyncio.sleep(delay)


@app.post("/chat")
async def chat(req: ChatRequest):
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:

        async def err_stream():
            yield f"data: {json.dumps({'token': '⚠️ Error: Neither GOOGLE_API_KEY nor GEMINI_API_KEY is configured in Vercel environment variables.'})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"

        return StreamingResponse(err_stream(), media_type="text/event-stream")

    await ensure_initialized()
    config = {
        "configurable": {"thread_id": str(req.thread_id)},
        "run_name": f"chat-thread-{req.thread_id}",
        "metadata": {
            "thread_id": str(req.thread_id),
            "user_message": req.message[:100],
        },
    }

    async def stream():
        pending_prefix = ""
        suppress_text_tool_call = False
        active_node = None
        try:
            async for msg_chunk, metadata in chatbot.astream(
                {"messages": [HumanMessage(content=req.message)]},
                config=config,
                stream_mode="messages",
            ):
                node = metadata.get("langgraph_node")
                if isinstance(msg_chunk, ToolMessage) or node != "chat_node":
                    if isinstance(msg_chunk, ToolMessage):
                        pending_prefix = ""
                        suppress_text_tool_call = False
                        active_node = None
                    continue
                if not isinstance(msg_chunk, (AIMessage, AIMessageChunk)):
                    continue

                if node != active_node:
                    if pending_prefix and not suppress_text_tool_call:
                        async for event in _emit_sse_text(pending_prefix):
                            yield event
                    active_node = node
                    pending_prefix = ""
                    suppress_text_tool_call = False

                token = _extract_text(msg_chunk.content)
                if not token:
                    continue

                if suppress_text_tool_call:
                    continue
                if pending_prefix is not None:
                    pending_prefix += token
                    stripped = pending_prefix.lstrip()
                    if not stripped:
                        continue
                    if "function_call".startswith(stripped):
                        continue
                    if stripped.startswith("function_call"):
                        suppress_text_tool_call = True
                        pending_prefix = ""
                        continue
                    to_send = pending_prefix
                    pending_prefix = None
                    async for event in _emit_sse_text(to_send):
                        yield event
                    continue

                async for event in _emit_sse_text(token):
                    yield event

            if pending_prefix and not suppress_text_tool_call:
                async for event in _emit_sse_text(pending_prefix):
                    yield event
        except Exception as e:
            print(f"Error streaming LLM tokens: {e}")
            yield f"data: {json.dumps({'token': f'\n\n⚠️ Error: {str(e)}'})}\n\n"

        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


def _visible_messages(msgs: list[BaseMessage]) -> list[dict]:
    visible = []
    for m in msgs:
        if isinstance(m, HumanMessage):
            visible.append({"role": "user", "content": _extract_text(m.content)})
        elif isinstance(m, AIMessage):
            text = XML_TAGS.sub("", _extract_text(m.content)).strip()
            if text:
                visible.append({"role": "assistant", "content": text})
    return visible


@app.get("/conversation")
async def list_conversations():
    try:
        await ensure_initialized()
        if not pool:
            return {"conversations": []}
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT DISTINCT thread_id FROM checkpoints")
                rows = await cur.fetchall()
                thread_ids = [row[0] for row in rows]
    except Exception as e:
        print(f"Error listing threads from db: {e}")
        return {"conversations": []}

    result = []
    for tid in thread_ids:
        try:
            tid_str = str(tid)
            msgs = _visible_messages(await get_history(tid_str))
            if not msgs:
                continue
            first_user = next(
                (m["content"] for m in msgs if m["role"] == "user"),
                tid_str,
            )
            last_msg = msgs[-1]["content"] if msgs else ""
            result.append(
                {
                    "thread_id": tid_str,
                    "title": str(first_user)[:50],
                    "message_count": len(msgs),
                    "preview": str(last_msg)[:80],
                }
            )
        except Exception as e:
            print(f"Error processing thread {tid}: {e}")
            continue

    return {"conversations": result}


@app.get("/conversation/{thread_id}")
async def get_conversation(thread_id: str):
    await ensure_initialized()
    msgs = _visible_messages(await get_history(str(thread_id)))
    if not msgs:
        raise HTTPException(status_code=404, detail="Thread not found")
    return {
        "thread_id": str(thread_id),
        "messages": msgs,
    }


@app.delete("/conversation/{thread_id}")
async def delete_conversation(thread_id: str):
    await ensure_initialized()
    _clear_thread_store(str(thread_id))
    if not pool:
        return {"status": "ok", "deleted": str(thread_id)}
    try:
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM checkpoints WHERE thread_id = %s", (str(thread_id),)
                )
                for table in ("checkpoint_blobs", "checkpoint_writes"):
                    try:
                        await cur.execute(
                            f"DELETE FROM {table} WHERE thread_id = %s",
                            (str(thread_id),),
                        )
                    except Exception:
                        pass
        return {"status": "ok", "deleted": str(thread_id)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
