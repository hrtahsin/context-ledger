"""Step 6A local search API."""

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .config import DatabaseSettings
from .embeddings import EmbeddingService
from .repository import PostgresVectorRepository
from .search import (
    QueryEncoder,
    RepositoryUnavailable,
    SearchHit,
    SearchService,
    VectorRepository,
)


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1)
    k: int = Field(default=5, strict=True, ge=1, le=20)


class SearchResponse(BaseModel):
    query: str
    k: int
    hits: list[SearchHit]


def create_app(
    *,
    load_encoder: Callable[[], QueryEncoder] = EmbeddingService.load,
    repository: VectorRepository | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[dict[str, SearchService], None]:
        index = repository
        if index is None:
            index = PostgresVectorRepository(DatabaseSettings.from_env())
        yield {"search_service": SearchService(load_encoder(), index)}

    app = FastAPI(title="ContextLedger", lifespan=lifespan)

    @app.post("/api/v1/search")
    def search(body: SearchRequest, request: Request) -> SearchResponse:
        service: SearchService = request.state.search_service
        try:
            hits = service.search(body.query, body.k)
        except RepositoryUnavailable:
            raise HTTPException(
                status_code=503, detail="Search index unavailable."
            ) from None
        return SearchResponse(query=body.query, k=body.k, hits=hits)

    return app


app = create_app()
