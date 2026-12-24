"""FastAPI entrypoint for SPEND IT RIGHT."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import settings
from schemas import (
    CampaignBacktestRequest,
    CampaignBacktestResponse,
    CampaignPlanRequest,
    CampaignPlanResponse,
    CampaignRevisionRequest,
    CampaignRevisionResponse,
    CreatorsResponse,
    HealthResponse,
    ModelReportResponse,
)
from services.orchestrator import (
    CampaignOrchestrator,
    InfeasibleBudgetError,
    PipelineNotReadyError,
)

logger = logging.getLogger("spend_it_right")

orchestrator = CampaignOrchestrator(settings=settings)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    h = orchestrator.health()
    if h.dataset_ready and h.model_ready:
        logger.info("Startup readiness verified: dataset and strict CatBoost models ready.")
    else:
        logger.warning("Startup readiness incomplete; missing artifacts: %s", h.missing_artifacts)
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="AI-native creator campaign planning and budget optimization platform (INR).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled backend error: %s", type(exc).__name__)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": {
                "code": "INTERNAL_ERROR",
                "message": "An unexpected internal server error occurred.",
            }
        },
    )


@app.get("/api/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    return orchestrator.health()


@app.get("/api/model/report", response_model=ModelReportResponse)
def get_model_report() -> ModelReportResponse:
    return orchestrator.get_model_report()


@app.get("/api/creators", response_model=CreatorsResponse)
def get_creators(
    response: Response,
    limit: int = Query(default=100, ge=1, le=500),
    include_insufficient: bool = False,
) -> CreatorsResponse:
    payload, cache_hit = orchestrator.get_creators(
        limit=limit, include_insufficient=include_insufficient
    )
    response.headers["X-Cache"] = "HIT" if cache_hit else "MISS"
    return payload


@app.post("/api/campaign/plan", response_model=CampaignPlanResponse)
def create_campaign_plan(request: CampaignPlanRequest) -> CampaignPlanResponse:
    try:
        return orchestrator.plan_campaign(request)
    except PipelineNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "MODEL_NOT_READY",
                "message": str(exc),
                "missing_artifacts": exc.missing_artifacts,
            },
        ) from exc
    except InfeasibleBudgetError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "INFEASIBLE_BUDGET",
                "message": str(exc),
            },
        ) from exc


@app.post("/api/campaign/revise", response_model=CampaignRevisionResponse)
def revise_campaign_plan(request: CampaignRevisionRequest) -> CampaignRevisionResponse:
    try:
        return orchestrator.revise_campaign(request)
    except PipelineNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "MODEL_NOT_READY",
                "message": str(exc),
                "missing_artifacts": exc.missing_artifacts,
            },
        ) from exc
    except InfeasibleBudgetError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "INFEASIBLE_BUDGET",
                "message": str(exc),
            },
        ) from exc


@app.post("/api/campaign/backtest", response_model=CampaignBacktestResponse)
def run_campaign_backtest(request: CampaignBacktestRequest) -> CampaignBacktestResponse:
    try:
        return orchestrator.run_backtest(request)
    except PipelineNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "MODEL_NOT_READY",
                "message": str(exc),
                "missing_artifacts": exc.missing_artifacts,
            },
        ) from exc
