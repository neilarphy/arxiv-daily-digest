import threading
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from digest import monitoring, service
from digest.arxiv import Client, fetch_ids
from digest.config import Settings, get_settings, make_embedder
from digest.db import Digest, Impression, Paper, User, make_engine, make_sessions
from digest.model import Embedder

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = Path(__file__).with_name("dashboard.html")
FavoritesFetcher = Callable[[Sequence[str]], list[dict]]
ArxivId = Annotated[str, StringConstraints(pattern=r"^\d{4}\.\d{4,5}$")]


class UserIn(BaseModel):
    id: int
    description: str = ""
    keywords: list[str] = []
    favorites: list[ArxivId] = Field(default=[], max_length=10)


class UserPatch(BaseModel):
    description: str | None = None
    keywords: list[str] | None = None
    favorites: list[ArxivId] | None = Field(default=None, max_length=10)
    status: Literal["active", "paused"] | None = None


class UserOut(BaseModel):
    id: int
    status: str
    description: str
    keywords: list[str]
    favorites: list[str]


class ItemOut(BaseModel):
    impression_id: int
    paper_id: str
    position: int
    slot: str
    score: float
    title: str
    authors: list[str]
    abstract: str
    url: str
    arxiv_url: str
    reaction: str | None = None
    summary: str | None = None
    summary_status: str | None = None
    summary_sections: dict[str, str] | None = None
    figure_url: str | None = None
    figure_caption: str | None = None
    reason: dict | None = None


class DigestOut(BaseModel):
    user_id: int
    batch: date
    variant: str
    threshold: float | None
    config_version: str
    papers: int = 0
    empty: bool
    items: list[ItemOut]


class ReactionIn(BaseModel):
    impression_id: int
    action: Literal["save", "skip"]


class ReactionOut(BaseModel):
    impression_id: int
    action: str


class HealthOut(BaseModel):
    status: str
    batch: date | None
    papers: int
    model: str
    config_version: str


class BatchCache:
    def __init__(self, keep: int = 3) -> None:
        self._lock = threading.Lock()
        self._items: dict[date, service.Batch] = {}
        self._keep = keep

    def get(self, session: Session, batch: date) -> service.Batch:
        cached = self._items.get(batch)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._items.get(batch)
            if cached is None:
                cached = service.load_batch(session, batch)
                recent = sorted({**self._items, batch: cached}.items())[-self._keep :]
                self._items = dict(recent)
            return cached

    def clear(self) -> None:
        with self._lock:
            self._items = {}


def user_out(user: User) -> UserOut:
    return UserOut(
        id=user.id,
        status=user.status,
        description=user.description,
        keywords=user.keywords,
        favorites=[f.get("id") or f["title"] for f in user.favorites],
    )


def item_out(impression: Impression, public_url: str) -> ItemOut:
    paper = impression.paper
    ok_summary = paper.summary if paper.summary and paper.summary.status == "ok" else None
    return ItemOut(
        impression_id=impression.id,
        paper_id=paper.id,
        position=impression.position,
        slot=impression.slot,
        score=impression.score,
        title=paper.title,
        authors=paper.authors,
        abstract=paper.abstract,
        url=f"{public_url.rstrip('/')}/r/{impression.id}",
        arxiv_url=f"https://arxiv.org/abs/{paper.id}",
        reaction=impression.reaction.action if impression.reaction else None,
        summary=paper.summary.text if paper.summary and paper.summary.status == "ok" else None,
        summary_status=paper.summary.status if paper.summary else None,
        summary_sections=ok_summary.sections if ok_summary else None,
        figure_url=(ok_summary.figure_url or None) if ok_summary else None,
        figure_caption=(ok_summary.figure_caption or None) if ok_summary else None,
        reason=impression.reason,
    )


def digest_out(digest: Digest, public_url: str, papers: int = 0) -> DigestOut:
    return DigestOut(
        user_id=digest.user_id,
        batch=digest.batch,
        variant=digest.variant,
        threshold=digest.threshold,
        config_version=digest.config_version,
        papers=papers,
        empty=not digest.impressions,
        items=[item_out(i, public_url) for i in digest.impressions],
    )


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    sessions: sessionmaker | None = None,
    fetch_favorites: FavoritesFetcher | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    embedder = embedder or make_embedder(settings)
    sessions = sessions or make_sessions(make_engine(settings.database_url))
    cache = BatchCache()
    if fetch_favorites is None:
        client = Client()

        def fetch_favorites(ids: Sequence[str]) -> list[dict]:
            return fetch_ids(client, ids)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        embedder.embed(["warmup"])
        yield

    app = FastAPI(title="arxiv-daily-digest", version=settings.config_version, lifespan=lifespan)

    def admin(x_admin_token: Annotated[str, Header()] = "") -> None:
        if settings.admin_token and x_admin_token != settings.admin_token:
            raise HTTPException(403, "нужен X-Admin-Token")

    def favorites_of(ids: Sequence[str]) -> list[dict]:
        found = fetch_favorites(ids) if ids else []
        if len(found) < len(ids):
            missing = sorted(set(ids) - {f["id"] for f in found})
            raise HTTPException(422, f"статьи не найдены на arXiv: {', '.join(missing)}")
        return found

    @app.exception_handler(service.NotFound)
    async def not_found(request: Request, exc: service.NotFound) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"не найдено: {exc}"})

    @app.get("/health", response_model=HealthOut)
    def health() -> HealthOut:
        with sessions() as session:
            session.execute(text("select 1"))
            batch = service.latest_batch(session)
            papers = session.scalar(select(func.count(Paper.id)).where(Paper.batch == batch))
            return HealthOut(
                status="ok",
                batch=batch,
                papers=papers or 0,
                model=settings.embedding_model,
                config_version=settings.config_version,
            )

    @app.post("/users", response_model=UserOut, status_code=201)
    def create_user(body: UserIn) -> UserOut:
        favorites = favorites_of(body.favorites)
        with sessions() as session:
            try:
                user = service.onboard(
                    session, embedder, settings, body.id, body.description, body.keywords, favorites
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return user_out(user)

    @app.get("/users/{user_id}", response_model=UserOut)
    def read_user(user_id: int) -> UserOut:
        with sessions() as session:
            return user_out(service.get_user(session, user_id))

    @app.patch("/users/{user_id}", response_model=UserOut)
    def update_user(user_id: int, body: UserPatch) -> UserOut:
        with sessions() as session:
            user = service.get_user(session, user_id)
            if (
                body.description is not None
                or body.keywords is not None
                or body.favorites is not None
            ):
                favorites = (
                    user.favorites if body.favorites is None else favorites_of(body.favorites)
                )
                try:
                    user = service.onboard(
                        session,
                        embedder,
                        settings,
                        user_id,
                        user.description if body.description is None else body.description,
                        user.keywords if body.keywords is None else body.keywords,
                        favorites,
                    )
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
            if body.status is not None:
                user = service.set_status(session, user_id, body.status)
            return user_out(user)

    @app.delete("/users/{user_id}", status_code=204)
    def delete_user(user_id: int) -> None:
        with sessions() as session:
            service.delete_user(session, user_id)

    @app.get("/users/{user_id}/digest", response_model=DigestOut)
    def read_digest(user_id: int, batch: date | None = None) -> DigestOut:
        with sessions() as session:
            user = service.get_user(session, user_id)
            batch = batch or service.latest_batch(session)
            if batch is None:
                raise service.NotFound("ни одного пакета статей")
            digest = service.find_digest(session, user_id, batch)
            if digest is None:
                digest = service.build_digest(session, cache.get(session, batch), user, settings)
            papers = session.scalar(select(func.count(Paper.id)).where(Paper.batch == batch))
            return digest_out(digest, settings.public_url, papers or 0)

    @app.post("/reactions", response_model=ReactionOut)
    def create_reaction(body: ReactionIn) -> ReactionOut:
        with sessions() as session:
            reaction = service.react(session, embedder, settings, body.impression_id, body.action)
            return ReactionOut(impression_id=body.impression_id, action=reaction.action)

    @app.get("/users/{user_id}/saved", response_model=list[ItemOut])
    def read_saved(user_id: int) -> list[ItemOut]:
        with sessions() as session:
            return [item_out(i, settings.public_url) for i in service.saved(session, user_id)]

    @app.get("/r/{impression_id}")
    def redirect(impression_id: int) -> RedirectResponse:
        with sessions() as session:
            return RedirectResponse(service.click(session, impression_id), status_code=302)

    @app.get("/admin/metrics", dependencies=[Depends(admin)])
    def metrics(days: Annotated[int, Query(ge=1, le=365)] = 30) -> dict:
        with sessions() as session:
            return monitoring.overview(session, settings, days, ROOT)

    @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> str:
        return DASHBOARD.read_text(encoding="utf-8")

    @app.post("/admin/reload", dependencies=[Depends(admin)])
    def reload() -> dict[str, str]:
        cache.clear()
        return {"status": "ok"}

    return app
