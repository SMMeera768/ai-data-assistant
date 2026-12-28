"""Step 1: the read-only endpoints."""


def test_health_reports_latest_hour(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["latest_observed_at"].startswith("2026-12-27T13:30:00")  # 19:00 IST in UTC


def test_stations_filter_by_city_any_case(client):
    body = client.get("/stations", params={"city": "coimbatore"}).json()
    assert body["total"] == 2
    assert {s["station_id"] for s in body["items"]} == {1, 2}


def test_stations_pagination(client):
    first = client.get("/stations", params={"limit": 2, "offset": 0}).json()
    second = client.get("/stations", params={"limit": 2, "offset": 2}).json()
    assert first["total"] == second["total"] == 3
    assert len(first["items"]) == 2 and len(second["items"]) == 1
    ids = [s["station_id"] for s in first["items"] + second["items"]]
    assert len(set(ids)) == 3  # no station on two pages


def test_limit_above_200_is_rejected(client):
    assert client.get("/stations", params={"limit": 500}).status_code == 422


def test_latest_keeps_na_as_null(client):
    body = client.get("/stations/2/latest").json()
    no2 = next(r for r in body["readings"] if r["pollutant"] == "NO2")
    assert no2["avg_value"] is None
    assert "unverified" in body["unit_note"]


def test_unknown_station_is_404(client):
    response = client.get("/stations/999/latest")
    assert response.status_code == 404
    assert "999" in response.json()["detail"]


def test_city_trend_hours_in_order(client):
    body = client.get("/cities/Coimbatore/trend", params={"pollutant": "no2", "hours": 24}).json()
    assert body["pollutant"] == "NO2"
    hours = body["hours"]
    assert len(hours) == 3
    assert hours == sorted(hours, key=lambda h: h["observed_at"])
    last = hours[-1]
    assert last["readings"] == 2 and last["readings_with_value"] == 1


def test_trend_hours_window(client):
    body = client.get("/cities/Coimbatore/trend", params={"hours": 1}).json()
    assert len(body["hours"]) == 1


def test_bad_pollutant_and_unknown_city(client):
    assert client.get("/cities/Coimbatore/trend", params={"pollutant": "XYZ"}).status_code == 422
    assert client.get("/cities/Atlantis/trend").status_code == 404


def test_sql_injection_in_filter_is_just_text(client):
    body = client.get("/stations", params={"city": "x' OR '1'='1"}).json()
    assert body["total"] == 0


def test_openapi_docs_list_every_endpoint(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/stations", "/stations/{station_id}/latest", "/cities/{city}/trend"} <= set(paths)
