"""Local search and answer API."""

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager, nullcontext
from typing import TypedDict

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .answers import AnswerService
from .config import DatabaseSettings
from .contracts import AnswerRequest, AnswerResponse, SearchRequest, SearchResponse
from .embeddings import EmbeddingService
from .llm import GenerationUnavailable, InvalidGeneration, LLMProvider
from .openai_provider import openai_provider_from_env
from .repository import PostgresVectorRepository
from .search import (
    QueryEncoder,
    RepositoryUnavailable,
    SearchService,
    VectorRepository,
)


class AppState(TypedDict):
    search_service: SearchService
    answer_service: AnswerService | None


def create_app(
    *,
    load_encoder: Callable[[], QueryEncoder] = EmbeddingService.load,
    repository: VectorRepository | None = None,
    llm_provider: LLMProvider | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[AppState, None]:
        index = repository
        if index is None:
            index = PostgresVectorRepository(DatabaseSettings.from_env())
        retrieval = SearchService(load_encoder(), index)
        # Injected providers remain caller-owned, even when a key is configured.
        generation = (
            nullcontext(llm_provider)
            if llm_provider is not None
            else openai_provider_from_env()
        )
        with generation as provider:
            yield {
                "search_service": retrieval,
                "answer_service": (
                    AnswerService(retrieval, provider) if provider is not None else None
                ),
            }

    app = FastAPI(title="ContextLedger", lifespan=lifespan)

    @app.exception_handler(RepositoryUnavailable)
    async def index_unavailable(_: Request, exc: RepositoryUnavailable) -> JSONResponse:
        return JSONResponse(
            status_code=503, content={"detail": "Search index unavailable."}
        )

    @app.post("/api/v1/search")
    def search(body: SearchRequest, request: Request) -> SearchResponse:
        service: SearchService = request.state.search_service
        hits = service.search(body.query, body.k)
        return SearchResponse(query=body.query, k=body.k, hits=hits)

    @app.post(
        "/api/v1/answer",
        responses={
            502: {"description": "Invalid generated answer"},
            503: {"description": "Search or answer generation unavailable"},
        },
    )
    def answer(body: AnswerRequest, request: Request) -> AnswerResponse:
        """Answer from retrieved passages when a generation provider is configured."""
        service: AnswerService | None = request.state.answer_service
        if service is None:
            raise HTTPException(503, "Answer generation is not configured.")
        try:
            return service.answer(body.query, body.k)
        except GenerationUnavailable:
            raise HTTPException(503, "Answer generation unavailable.") from None
        except InvalidGeneration:
            raise HTTPException(502, "Invalid answer from provider.") from None

    return app


app = create_app()
