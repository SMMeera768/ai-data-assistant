"""Step 2: API keys and rate limiting."""

import psycopg
import pytest

from app.auth import KEY_PREFIX, RateLimiter, hash_key, new_key
from scripts.manage_keys import create_key, list_keys, revoke_key


def test_health_needs_no_key(app_client):
    assert app_client.get("/health").status_code == 200


@pytest.mark.parametrize("path", ["/stations", "/stations/1/latest", "/cities/Coimbatore/trend"])
def test_data_routes_need_a_key(app_client, path):
    response = app_client.get(path)
    assert response.status_code == 401
    assert response.json()["detail"] == "Missing or invalid API key."


def test_wrong_key_gets_the_same_answer_as_no_key(app_client):
    for bad in ["aqa_not-a-real-key", "hello", "aqa_" + "x" * 200]:
        response = app_client.get("/stations", headers={"X-API-Key": bad})
        assert response.status_code == 401
        assert response.json()["detail"] == "Missing or invalid API key."


def test_valid_key_works(client):
    assert client.get("/stations").status_code == 200


def test_revoked_key_stops_working(app_client, test_db):
    key = create_key(test_db["owner"], "to-revoke")
    assert app_client.get("/stations", headers={"X-API-Key": key}).status_code == 200
    assert revoke_key(test_db["owner"], "to-revoke") is True
    assert app_client.get("/stations", headers={"X-API-Key": key}).status_code == 401
    assert revoke_key(test_db["owner"], "to-revoke") is False  # already revoked


def test_only_the_hash_is_stored(test_db):
    key = create_key(test_db["owner"], "hash-check")
    with psycopg.connect(test_db["owner"]) as conn:
        query = "SELECT key_hash FROM assistant.api_key WHERE name = 'hash-check'"
        stored = conn.execute(query).fetchone()[0]
        everything = conn.execute("SELECT string_agg(t::text, ' ') FROM assistant.api_key t").fetchone()[0]
    assert stored == hash_key(key)
    assert key not in everything


def test_rate_limit_returns_429_with_retry_after(app_client, test_db):
    key = create_key(test_db["owner"], "slow", rpm=3)
    headers = {"X-API-Key": key}
    codes = [app_client.get("/stations", headers=headers).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    blocked = app_client.get("/stations", headers=headers)
    assert blocked.status_code == 429
    assert 1 <= int(blocked.headers["Retry-After"]) <= 60
    assert "3 requests a minute" in blocked.json()["detail"]


def test_one_key_at_its_limit_does_not_block_another(app_client, test_db):
    busy = create_key(test_db["owner"], "busy", rpm=1)
    other = create_key(test_db["owner"], "other", rpm=1)
    app_client.get("/stations", headers={"X-API-Key": busy})
    assert app_client.get("/stations", headers={"X-API-Key": busy}).status_code == 429
    assert app_client.get("/stations", headers={"X-API-Key": other}).status_code == 200


def test_reader_cannot_add_keys(test_db):
    with psycopg.connect(test_db["reader"]) as conn:
        conn.execute("SET default_transaction_read_only = off")
        conn.commit()  # the SET ran inside a transaction that had already started read-only
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "INSERT INTO assistant.api_key (name, key_hash) VALUES ('evil', %s)", (hash_key("x"),)
            )


def test_list_keys_shows_no_secrets(test_db):
    rows = list_keys(test_db["owner"])
    assert rows and all(set(r) == {"name", "requests_per_minute", "created_at", "revoked_at"} for r in rows)


def test_new_keys_are_unique_and_long():
    keys = {new_key() for _ in range(1000)}
    assert len(keys) == 1000
    assert all(k.startswith(KEY_PREFIX) and len(k) >= 40 for k in keys)


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_window_slides_instead_of_resetting():
    clock = FakeClock()
    limiter = RateLimiter(clock)
    assert limiter.check(1, 2) == 0          # t=0
    clock.now += 30
    assert limiter.check(1, 2) == 0          # t=30
    assert limiter.check(1, 2) == pytest.approx(30)  # full: the first hit expires at t=60
    clock.now += 30.5
    assert limiter.check(1, 2) == 0          # t=60.5: the first hit has left the window
    assert limiter.check(1, 2) > 0           # the t=30 hit is still inside


def test_blocked_requests_do_not_use_up_the_limit():
    clock = FakeClock()
    limiter = RateLimiter(clock)
    limiter.check(1, 1)
    for _ in range(50):
        assert limiter.check(1, 1) > 0
    clock.now += 60.01
    assert limiter.check(1, 1) == 0
