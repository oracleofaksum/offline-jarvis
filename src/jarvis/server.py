"""FastAPI server for the offline JARVIS chat and document library UI.

Launch from the project folder:
    PYTHONPATH=src uvicorn jarvis.server:app --host 127.0.0.1 --port 8000

Every request is logged on jarvis.server and every auditable action is
appended to the JSONL audit trail (see jarvis.audit).
"""
from contextlib import asynccontextmanager
from email import policy as email_policy
from email.parser import BytesParser
import logging
from pathlib import Path
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import config
from .audit import AuditLogger, configure_logging
from .chat import ChatService
from .ingest import DocumentStore, IngestionError, IngestionPipeline
from .llm import LLMUnavailableError, OllamaClient, ram_available_mb
from .rag import HybridRetriever, LanceVectorStore, RetrievalEncoder, summarize_document
from .security import (
    InjectionDetector,
    PIIRedactor,
    Permission,
    PermissionDeniedError,
    PermissionPolicy,
    check_permission,
    sanitize_filename,
)

log = logging.getLogger("jarvis.server")

AUDIT_LIMIT_MIN = 1
AUDIT_LIMIT_MAX = 500
AUDIT_LIMIT_DEFAULT = 50


class ChatRequest(BaseModel):
    message: str
    language: str = "eng"
    session_id: str = "default"
    use_rag: str = "auto"


class SecurityScanRequest(BaseModel):
    text: str
    source: str = "user"


def _extract_uploaded_file(content_type: str, headers: dict, body: bytes) -> tuple[str, bytes]:
    """Parse a multipart/form-data file upload using Python stdlib, or raw body + X-Filename."""
    ct_lower = (content_type or "").lower()
    if ct_lower.startswith("multipart/form-data"):
        header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        msg = BytesParser(policy=email_policy.default).parsebytes(header_block + body)
        for part in msg.iter_parts():
            filename = part.get_filename()
            if filename is not None:
                payload = part.get_payload(decode=True)
                try:
                    safe = sanitize_filename(filename)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                return safe, payload if payload is not None else b""
        raise HTTPException(status_code=400, detail="No file field found in multipart upload")

    header_filename = headers.get("x-filename")
    if header_filename:
        try:
            safe = sanitize_filename(header_filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return safe, body

    raise HTTPException(
        status_code=400,
        detail="Upload must be multipart/form-data with a file field or raw bytes with X-Filename header",
    )


def _elapsed_ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _detail_text(detail) -> str:
    return detail if isinstance(detail, str) else str(detail)


def create_app(
    chat_service: ChatService | None = None,
    document_store: DocumentStore | None = None,
    ingestion_pipeline: IngestionPipeline | None = None,
    audit_logger: AuditLogger | None = None,
    vector_store: LanceVectorStore | None = None,
    rag_retriever: HybridRetriever | None = None,
    permission_policy: PermissionPolicy | None = None,
) -> FastAPI:
    config.enforce_offline_env()
    configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        audit = audit_log()
        try:
            store = doc_store()
            indexed = store.count_documents()
            if indexed > 0:
                vec_store().sync_from_store(store)
        except Exception as exc:  # registry problems must not stop the server
            indexed = None
            log.warning("could not initialize document index at startup: %s", exc)
        log.info(
            "server startup db=%s lancedb=%s audit_log=%s indexed_documents=%s security_active=True",
            getattr(doc_store(), "db_path", config.DB_PATH) if indexed is not None else config.DB_PATH,
            vec_store().db_dir if indexed is not None else config.LANCEDB_DIR,
            audit.path,
            indexed,
        )
        audit.record(
            "server.startup",
            status="ok",
            indexed_documents=indexed,
            audit_log_path=str(audit.path),
            model=config.DEFAULT_MODEL,
            security_active=True,
        )
        yield
        log.info("server shutdown")

    app = FastAPI(title="Offline JARVIS", version="0.1.0", lifespan=lifespan)
    app.state.chat_service = chat_service
    app.state.document_store = document_store
    app.state.ingestion_pipeline = ingestion_pipeline
    app.state.audit_logger = audit_logger
    app.state.vector_store = vector_store
    app.state.rag_retriever = rag_retriever
    app.state.permission_policy = permission_policy or PermissionPolicy()
    app.state.injection_detector = InjectionDetector()
    app.state.pii_redactor = PIIRedactor()

    def policy() -> PermissionPolicy:
        return app.state.permission_policy

    def require_permission(perm: Permission) -> None:
        try:
            check_permission(policy(), perm, actor="local_user", audit_logger=audit_log())
        except PermissionDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    def doc_store() -> DocumentStore:
        if app.state.document_store is None:
            app.state.document_store = DocumentStore(config.DB_PATH)
        return app.state.document_store

    def vec_store() -> LanceVectorStore:
        if app.state.vector_store is None:
            injected = app.state.document_store
            if injected is not None and Path(injected.db_path).resolve() != Path(config.DB_PATH).resolve():
                lance_dir = Path(injected.db_path).parent / "lancedb"
            else:
                lance_dir = config.LANCEDB_DIR
            app.state.vector_store = LanceVectorStore(
                db_dir=lance_dir,
                table_name=config.LANCEDB_TABLE,
                encoder=RetrievalEncoder(dim=config.ENCODER_DIM),
            )
        return app.state.vector_store

    def audit_log() -> AuditLogger:
        if app.state.audit_logger is None:
            injected = app.state.document_store
            if injected is not None and Path(injected.db_path).resolve() != Path(config.DB_PATH).resolve():
                app.state.audit_logger = AuditLogger(Path(injected.db_path).parent / "audit.jsonl")
            else:
                app.state.audit_logger = AuditLogger()
        return app.state.audit_logger

    def retriever() -> HybridRetriever:
        if app.state.rag_retriever is None:
            app.state.rag_retriever = HybridRetriever(
                document_store=doc_store(),
                vector_store=vec_store(),
                audit_logger=audit_log(),
            )
        return app.state.rag_retriever

    def service() -> ChatService:
        # Build the real service lazily so tests can inject fakes.
        if app.state.chat_service is None:
            app.state.chat_service = ChatService(
                rag_retriever=retriever(),
                audit_logger=audit_log(),
                injection_detector=app.state.injection_detector,
                pii_redactor=app.state.pii_redactor,
                security_policy=policy(),
            )
        return app.state.chat_service

    def pipeline() -> IngestionPipeline:
        if app.state.ingestion_pipeline is None:
            app.state.ingestion_pipeline = IngestionPipeline(
                store=doc_store(),
                vector_store=vec_store(),
            )
        return app.state.ingestion_pipeline

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        t0 = time.perf_counter()
        method = request.method
        path = request.url.path
        try:
            response = await call_next(request)
        except Exception as exc:
            log.error("%s %s status=500 elapsed_ms=%.2f error=%s", method, path, _elapsed_ms(t0), exc)
            raise
        code = response.status_code
        level = logging.ERROR if code >= 500 else logging.WARNING if code >= 400 else logging.INFO
        log.log(level, "%s %s status=%d elapsed_ms=%.2f", method, path, code, _elapsed_ms(t0))
        return response

    @app.get("/")
    def index():
        return FileResponse(config.STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "offline": True,
            "security_active": True,
            "languages": list(config.SUPPORTED_LANGUAGES),
            "language_labels": dict(config.LANGUAGE_LABELS),
            "model": config.DEFAULT_MODEL,
            "ollama_ok": OllamaClient().is_available(),
            "ram_available_mb": ram_available_mb(),
            "indexed_documents": doc_store().count_documents(),
        }

    @app.get("/api/security/status")
    def security_status():
        require_permission(Permission.VIEW_SECURITY)
        return policy().to_dict()

    @app.post("/api/security/scan")
    def security_scan(req: SecurityScanRequest):
        require_permission(Permission.VIEW_SECURITY)
        t0 = time.perf_counter()
        inj = app.state.injection_detector.scan(
            req.text,
            source=req.source,
            block=policy().block_injection,
            audit_logger=None,
        )
        pii = app.state.pii_redactor.redact(
            req.text,
            audit_logger=None,
            source="security_scan",
        )
        audit_log().record(
            "security.scan",
            status="ok",
            source=req.source,
            injection_detected=inj.detected,
            matched_rules=inj.matched_rules,
            pii_redacted=pii.redacted,
            pii_categories=pii.categories,
            elapsed_ms=_elapsed_ms(t0),
            status_code=200,
        )
        return {"injection": inj.to_dict(), "pii": pii.to_dict()}

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        require_permission(Permission.CHAT)
        t0 = time.perf_counter()
        message_chars = len(req.message) if isinstance(req.message, str) else 0
        session_id = req.session_id or "default"
        if message_chars > policy().max_message_chars:
            err = f"message exceeds maximum length of {policy().max_message_chars} characters"
            audit_log().record(
                "chat.message", status="error", session_id=session_id, language=req.language,
                use_rag=req.use_rag, message_chars=message_chars, elapsed_ms=_elapsed_ms(t0),
                status_code=400, error=err,
            )
            raise HTTPException(status_code=400, detail=err)
        try:
            reply = service().ask(
                req.message,
                language=req.language,
                session_id=req.session_id,
                use_rag=req.use_rag,
            )
        except ValueError as exc:
            audit_log().record(
                "chat.message", status="error", session_id=session_id, language=req.language,
                use_rag=req.use_rag, message_chars=message_chars, elapsed_ms=_elapsed_ms(t0),
                status_code=400, error=str(exc),
            )
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMUnavailableError as exc:
            audit_log().record(
                "chat.message", status="error", session_id=session_id, language=req.language,
                use_rag=req.use_rag, message_chars=message_chars, elapsed_ms=_elapsed_ms(t0),
                status_code=503, error=str(exc),
            )
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        data = reply.to_dict()
        sec = reply.security or {}
        audit_log().record(
            "chat.message",
            status="blocked" if sec.get("blocked") else "ok",
            session_id=session_id,
            language=req.language,
            use_rag=req.use_rag,
            message_chars=message_chars,
            reply_chars=len(reply.reply or ""),
            citation_count=len(reply.citations),
            pii_redacted=bool(sec.get("pii_redacted", False)),
            injection_blocked=bool(sec.get("blocked", False)),
            sanitized_chunks=int(sec.get("sanitized_chunks", 0)),
            elapsed_ms=_elapsed_ms(t0),
            status_code=200,
        )
        return data

    @app.delete("/api/sessions/{session_id}")
    def clear_session(session_id: str):
        require_permission(Permission.CHAT)
        cleared = service().clear_session(session_id)
        audit_log().record("session.clear", status="ok", session_id=session_id, cleared=bool(cleared))
        return {"session_id": session_id, "cleared": cleared}

    @app.get("/api/documents")
    def list_documents():
        require_permission(Permission.READ_DOCUMENTS)
        store = doc_store()
        docs = [d.to_dict() for d in store.list_documents()]
        total_chunks = store.count_chunks()
        audit_log().record(
            "document.list", status="ok", total_documents=len(docs), total_chunks=total_chunks,
        )
        return {
            "documents": docs,
            "total_documents": len(docs),
            "total_chunks": total_chunks,
        }

    @app.post("/api/documents/upload")
    async def upload_document(request: Request):
        require_permission(Permission.WRITE_DOCUMENTS)
        t0 = time.perf_counter()
        body = await request.body()
        if len(body) > policy().max_upload_bytes:
            err = f"Upload exceeds maximum allowed size of {policy().max_upload_bytes} bytes"
            audit_log().record(
                "document.upload", status="error", size_bytes=len(body),
                elapsed_ms=_elapsed_ms(t0), status_code=413, error=err,
            )
            raise HTTPException(status_code=413, detail=err)
        try:
            filename, data = _extract_uploaded_file(
                request.headers.get("content-type", ""),
                {k.lower(): v for k, v in request.headers.items()},
                body,
            )
        except HTTPException as exc:
            audit_log().record(
                "document.upload", status="error", size_bytes=len(body),
                elapsed_ms=_elapsed_ms(t0), status_code=exc.status_code, error=_detail_text(exc.detail),
            )
            raise
        if len(data) > policy().max_upload_bytes:
            err = f"Upload exceeds maximum allowed size of {policy().max_upload_bytes} bytes"
            audit_log().record(
                "document.upload", status="error", filename=filename, size_bytes=len(data),
                elapsed_ms=_elapsed_ms(t0), status_code=413, error=err,
            )
            raise HTTPException(status_code=413, detail=err)
        try:
            result = pipeline().ingest_bytes(filename, data)
        except IngestionError as exc:
            audit_log().record(
                "document.upload", status="error", filename=filename, size_bytes=len(data),
                elapsed_ms=_elapsed_ms(t0), status_code=400, error=str(exc),
            )
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        status_code = 200 if result.status == "duplicate" else 201
        doc = result.document
        audit_log().record(
            "document.upload",
            status="duplicate" if result.status == "duplicate" else "ok",
            filename=result.filename,
            doc_id=doc.doc_id if doc else None,
            size_bytes=len(data),
            page_count=doc.page_count if doc else None,
            chunk_count=doc.chunk_count if doc else None,
            ocr_used=doc.ocr_used if doc else None,
            elapsed_ms=_elapsed_ms(t0),
            status_code=status_code,
        )
        return JSONResponse(status_code=status_code, content=result.to_dict())

    @app.get("/api/documents/{doc_id}")
    def get_document(doc_id: str):
        require_permission(Permission.READ_DOCUMENTS)
        store = doc_store()
        doc = store.get_document(doc_id)
        if doc is None:
            audit_log().record("document.get", status="not_found", doc_id=doc_id, status_code=404)
            raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
        chunks = [c.to_dict() for c in store.get_chunks(doc_id)]
        audit_log().record(
            "document.get", status="ok", doc_id=doc_id, filename=doc.filename,
            chunk_count=len(chunks), status_code=200,
        )
        return {"document": doc.to_dict(), "chunks": chunks}

    @app.post("/api/documents/{doc_id}/summarize")
    def summarize_doc(doc_id: str):
        require_permission(Permission.SUMMARIZE)
        store = doc_store()
        try:
            result = summarize_document(
                doc_id,
                store=store,
                llm=service().llm,
                audit_logger=audit_log(),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}") from exc
        except LLMUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return result.to_dict()

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str):
        require_permission(Permission.DELETE_DOCUMENTS)
        deleted = doc_store().delete_document(doc_id)
        if not deleted:
            audit_log().record("document.delete", status="not_found", doc_id=doc_id, status_code=404)
            raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
        try:
            vec_store().delete_document(doc_id)
        except Exception as exc:
            log.warning("lancedb delete failed for doc_id=%s: %s", doc_id, exc)
        audit_log().record("document.delete", status="ok", doc_id=doc_id, deleted=True, status_code=200)
        return {"doc_id": doc_id, "deleted": True}

    @app.get("/api/audit")
    def get_audit(limit: int = AUDIT_LIMIT_DEFAULT):
        require_permission(Permission.VIEW_AUDIT)
        clamped = max(AUDIT_LIMIT_MIN, min(AUDIT_LIMIT_MAX, int(limit)))
        audit = audit_log()
        events = audit.recent(limit=clamped)
        log.info("audit trail read limit=%d returned=%d path=%s", clamped, len(events), audit.path)
        return {"events": events, "count": len(events), "audit_log_path": str(audit.path)}

    return app


app = create_app()


def main() -> None:
    import uvicorn

    configure_logging()
    uvicorn.run(app, host=config.SERVER_HOST, port=config.SERVER_PORT)


if __name__ == "__main__":
    main()
