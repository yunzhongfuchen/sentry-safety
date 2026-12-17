import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.integrations.router import router as integrations_router
from backend.integrations.xilu.service import XiluApiService

app = FastAPI()
app.include_router(integrations_router)
client = TestClient(app)

def test_xilu_service():
    model_data = XiluApiService.get_model_page()
    assert "records" in model_data
    assert len(model_data["records"]) > 0

    number_data = XiluApiService.get_warning_number()
    assert "todayWarningNumber" in number_data

def test_xilu_endpoints_via_integrations_router():
    res = client.post("/cvApi/open/api/cv/findModelPage", data={"size": 10})
    assert res.status_code == 200
    assert res.json()["code"] == 0

    res2 = client.post("/cvApi/open/api/cv/findCvWarningPage", data={"size": 5})
    assert res2.status_code == 200
    assert res2.json()["code"] == 0

    res3 = client.post("/cvApi/open/api/cv/findCvWarningNumber", data={})
    assert res3.status_code == 200
    assert res3.json()["code"] == 0


def test_xilu_model_statistic_counts_records(monkeypatch):
    records = [
        {"detection_type": "fire", "small_model": {"boxes": [{}, {}, {}]}},
        {"detection_type": "fire"},
        {"detection_type": "smoke"},
        {"detection_type": "not_exposed"},
    ]
    monkeypatch.setattr("backend.integrations.xilu.service.storage.load_records", lambda: records)

    statistics = XiluApiService.get_model_statistic()
    models = XiluApiService.get_model_page(size=-1)["records"]

    assert [item["modelId"] for item in statistics] == [item["modelId"] for item in models]
    by_id = {item["modelId"]: item for item in statistics}
    assert by_id["fire"]["warningCount"] == 2
    assert by_id["smoke"]["warningCount"] == 1
    assert by_id["helmet"]["warningCount"] == 0
    assert "not_exposed" not in by_id
    for item in statistics:
        assert {
            "version",
            "createTime",
            "updateTime",
            "modelId",
            "modelName",
            "modelDes",
            "modelType",
            "warningCount",
        }.issubset(item)


@pytest.mark.parametrize(
    "path",
    [
        "/video-ai/v1/cv/findModelStatistic",
        "/cvApi/open/api/cv/findModelStatistic",
        "/open/api/cv/findModelStatistic",
    ],
)
def test_xilu_model_statistic_endpoints(path, monkeypatch):
    monkeypatch.setattr(
        "backend.integrations.xilu.service.storage.load_records",
        lambda: [{"detection_type": "fire"}],
    )

    response = client.post(path)

    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] == 0
    assert payload["success"] is True
    assert isinstance(payload["data"], list)
    fire = next(item for item in payload["data"] if item["modelId"] == "fire")
    assert fire["warningCount"] == 1
