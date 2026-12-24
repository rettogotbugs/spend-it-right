from pathlib import Path

from fastapi.testclient import TestClient

from config import Settings
from main import app
from services.orchestrator import CampaignOrchestrator

client = TestClient(app)


def test_health_endpoint_reports_valid_status() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "SPEND IT RIGHT API"
    assert isinstance(data["dataset_ready"], bool)
    assert isinstance(data["model_ready"], bool)


def test_missing_artifacts_never_fabricates_metrics_or_creators(tmp_path: Path) -> None:
    isolated = CampaignOrchestrator(
        Settings(
            data_dir=tmp_path / "data",
            model_artifacts_dir=tmp_path / "artifacts",
            reports_dir=tmp_path / "artifacts",
        )
    )
    health = isolated.health()
    assert health.dataset_ready is False
    assert health.model_ready is False
    assert "model_p50.cbm" in health.missing_artifacts

    report = isolated.get_model_report()
    assert report.available is False
    assert report.status == "not_trained"
    assert report.model_comparisons == []
    assert report.calibration is None

    creators, cache_hit = isolated.get_creators()
    assert cache_hit is False
    assert creators.available is False
    assert creators.total_count == 0
    assert creators.creators == []


def test_model_report_returns_real_evaluation_when_trained() -> None:
    response = client.get("/api/model/report")
    assert response.status_code == 200
    data = response.json()
    if data["available"]:
        assert data["status"] == "trained"
        assert data["train_size"] == 5630
        assert data["validation_size"] == 1206
        assert data["test_size"] == 1207
        assert len(data["model_comparisons"]) >= 4
        assert data["calibration"] is not None
    else:
        assert data["status"] == "not_trained"


def test_campaign_plan_validates_short_brief() -> None:
    response = client.post(
        "/api/campaign/plan",
        json={"brief": "short"},
    )
    assert response.status_code == 422


def test_campaign_plan_missing_models_returns_503(tmp_path: Path, monkeypatch) -> None:
    import main as main_module

    isolated = CampaignOrchestrator(
        Settings(
            data_dir=tmp_path / "data",
            model_artifacts_dir=tmp_path / "artifacts",
            reports_dir=tmp_path / "artifacts",
        )
    )
    monkeypatch.setattr(main_module, "orchestrator", isolated)
    response = client.post(
        "/api/campaign/plan",
        json={
            "brief": "Launch an engineering SaaS tool with $15,000 budget focusing on reliable tech creators.",
            "budget_usd": 15000,
        },
    )
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "MODEL_NOT_READY"
    assert "model_p50.cbm" in detail["missing_artifacts"]
