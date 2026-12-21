"""FastAPI server for the offline JARVIS chat UI.

Launch from the project folder:
    PYTHONPATH=src uvicorn jarvis.server:app --host 127.0.0.1 --port 8000
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import config
from .chat import ChatService
from .llm import LLMUnavailableError, OllamaClient, ram_available_mb


class ChatRequest(BaseModel):
    message: str
    language: str = "eng"
    session_id: str = "default"


def create_app(chat_service: ChatService | None = None) -> FastAPI:
    config.enforce_offline_env()
    app = FastAPI(title="Offline JARVIS", version="0.1.0")
    app.state.chat_service = chat_service

    def service() -> ChatService:
        # Build the real service lazily so tests can inject fakes.
        if app.state.chat_service is None:
            app.state.chat_service = ChatService()
        return app.state.chat_service

    @app.get("/")
    def index():
        return FileResponse(config.STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "offline": True,
            "languages": list(config.SUPPORTED_LANGUAGES),
            "language_labels": dict(config.LANGUAGE_LABELS),
            "model": config.DEFAULT_MODEL,
            "ollama_ok": OllamaClient().is_available(),
            "ram_available_mb": ram_available_mb(),
        }

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        try:
            reply = service().ask(req.message, language=req.language, session_id=req.session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return reply.to_dict()

    @app.delete("/api/sessions/{session_id}")
    def clear_session(session_id: str):
        return {"session_id": session_id, "cleared": service().clear_session(session_id)}

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=config.SERVER_HOST, port=config.SERVER_PORT)


if __name__ == "__main__":
    main()
