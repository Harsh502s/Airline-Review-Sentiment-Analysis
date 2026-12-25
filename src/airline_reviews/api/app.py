"""FastAPI app: /health /predict /search /ask /trends /forecast, plus the dashboard at /."""
import logging
import os
import threading
import time
from collections import deque
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints
from typing_extensions import Annotated

from airline_reviews.api.services import Services, Unavailable
from airline_reviews.llm import LLMError, LLMQuotaError

log = logging.getLogger(__name__)
Cabin = Literal["economy", "premium-economy", "business", "first"]


def _text(low: int, high: int):
    return Annotated[str, StringConstraints(strip_whitespace=True, min_length=low, max_length=high)]


class Review(BaseModel):
    """One review to score."""

    text: _text(3, 5000)
    title: _text(0, 200) = ""


class PredictRequest(BaseModel):
    """A small batch of reviews."""

    reviews: list[Review] = Field(min_length=1, max_length=16)


class AskRequest(BaseModel):
    """A question for the agent."""

    question: _text(3, 300)


class Limiter:
    """Sliding-window counter in memory (one worker, so no shared store is needed)."""

    def __init__(self, clock=time.monotonic):
        """`clock` is replaceable in tests."""
        self.clock, self.hits, self.lock = clock, {}, threading.Lock()

    def check(self, *rules: tuple[str, int, float]) -> None:
        """Each rule is (key, limit, window seconds). Count one hit, or raise 429."""
        with self.lock:
            now = self.clock()
            queues = []
            for key, limit, window in rules:
                queue = self.hits.setdefault(key, deque())
                while queue and queue[0] <= now - window:
                    queue.popleft()
                if len(queue) >= limit:
                    wait = int(queue[0] + window - now) + 1 if queue else int(window)
                    raise HTTPException(429, "Rate limit reached, retry later.",
                                        {"Retry-After": str(wait)})
                queues.append(queue)
            for queue in queues:
                queue.append(now)
            if len(self.hits) > 10_000:  # forget idle clients
                self.hits = {k: q for k, q in self.hits.items() if q and q[-1] > now - 86400}


def create_app(services: Services | None = None, limiter: Limiter | None = None) -> FastAPI:
    """Build the app; tests pass their own services."""
    services = services or Services()
    limiter = limiter or Limiter()
    per_minute = int(os.getenv("RATE_LIMIT_PER_MINUTE") or 60)
    ask_per_minute = int(os.getenv("ASK_LIMIT_PER_MINUTE") or 5)
    ask_per_day = int(os.getenv("ASK_LIMIT_PER_DAY") or 100)
    app = FastAPI(title="Airline Review Intelligence")

    def ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def limit(request: Request) -> None:
        limiter.check((f"all:{ip(request)}", per_minute, 60))

    def limit_ask(request: Request) -> None:
        # The global daily cap protects the free LLM quota even if client addresses are spoofed.
        limiter.check((f"ask:{ip(request)}", ask_per_minute, 60), ("ask:day", ask_per_day, 86400))

    @app.exception_handler(Unavailable)
    def unavailable(_, error):
        return JSONResponse({"detail": str(error)}, 503)

    @app.exception_handler(LLMError)
    def llm_failed(_, error):
        log.warning("LLM failure: %s", error)  # LLMError messages carry no request details
        if isinstance(error, LLMQuotaError):
            return JSONResponse({"detail": "Free LLM quota is used up. Retry later."}, 429)
        return JSONResponse({"detail": "The language model is unavailable. Retry later."}, 503)

    @app.get("/health")
    def health():
        ready = services.ready()
        return {"status": "ok" if all(ready.values()) else "degraded", "ready": ready}

    @app.post("/predict", dependencies=[Depends(limit)])
    def predict(body: PredictRequest):
        return {"predictions": services.predict([r.model_dump() for r in body.reviews])}

    @app.get("/search", dependencies=[Depends(limit)])
    def search(q: str = Query(min_length=2, max_length=300),
               airline: str | None = Query(None, max_length=80), cabin: Cabin | None = None,
               date_from: date | None = None, date_to: date | None = None,
               k: int = Query(8, ge=1, le=20)):
        if date_from and date_to and date_from > date_to:
            raise HTTPException(422, "date_from is after date_to")
        return {"results": services.search(
            q, airline=airline, cabin=cabin, k=k,
            date_from=date_from and date_from.isoformat(), date_to=date_to and date_to.isoformat())}

    @app.post("/ask", dependencies=[Depends(limit_ask)])
    def ask(body: AskRequest):
        state = services.agent.invoke({"question": body.question})
        return {"route": state.get("route"), "answer": state["answer"], "sql": state.get("sql"),
                "sources": services.cited(state.get("citations") or [])}

    @app.get("/trends", dependencies=[Depends(limit)])
    def trends(airline: str | None = Query(None, max_length=80)):
        stats = services.stats
        if airline is None:
            return {"data_through": stats["data_through"], "airlines": stats["airlines"]}
        if airline not in stats["airlines"]:
            raise HTTPException(404, "Unknown airline or too few reviews")
        return {"airline": airline, **stats["airlines"][airline],
                "monthly": stats["monthly"].get(airline, []),
                "yearly_aspects": stats["yearly_aspects"].get(airline, [])}

    @app.get("/forecast", dependencies=[Depends(limit)])
    def forecast(airline: str | None = Query(None, max_length=80)):
        report = services.forecasts
        best = report["best_model"]
        summary = {"target": report["target"], "model": best, "mae": report["mae"][best],
                   "naive_mae": report["mae"]["naive"], "airlines": sorted(report["forecasts"])}
        if airline is None:
            return summary
        if airline not in report["forecasts"]:
            raise HTTPException(404, "No forecast: this airline has too little history")
        return {**summary, "airline": airline, "forecast": report["forecasts"][airline],
                "airline_mae": report["mae_by_airline"][airline][best]}

    ui = Path(os.getenv("UI_DIR") or "ui")
    if ui.is_dir():
        app.mount("/ui", StaticFiles(directory=ui), name="ui")
        app.get("/", include_in_schema=False)(lambda: FileResponse(ui / "index.html"))
    return app
