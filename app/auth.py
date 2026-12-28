"""Step 2: who may call the API (API keys) and how often (rate limiting)."""

import hashlib
import math
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass

KEY_PREFIX = "aqa_"


def new_key() -> str:
    # 32 random bytes from the operating system's secure generator: about 43 characters.
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    # A fast hash is fine here: the key is long and random, so it cannot be guessed.
    # (Passwords chosen by people need a slow hash such as bcrypt instead.)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Caller:
    key_id: int
    name: str
    requests_per_minute: int


def find_caller(conn, key: str | None) -> Caller | None:
    """The active key's owner, or None for a missing, unknown or revoked key."""
    if not key or not key.startswith(KEY_PREFIX) or len(key) > 100:
        return None
    digest = hash_key(key)
    row = conn.execute(
        "SELECT key_id, name, requests_per_minute FROM assistant.api_key "
        "WHERE key_hash = %s AND revoked_at IS NULL",
        (digest,),
    ).fetchone()
    # Looking up by hash also avoids timing attacks: the database compares hashes, and
    # an attacker cannot steer the hash of their guess towards a real key's hash.
    if row is None:
        return None
    return Caller(row["key_id"], row["name"], row["requests_per_minute"])


class RateLimiter:
    """Sliding window: at most `limit` requests in any 60 seconds, per key.

    Kept in memory, so it resets when the server restarts and is per server process.
    """

    WINDOW = 60.0

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._hits: dict[int, deque[float]] = {}
        self._lock = threading.Lock()  # FastAPI runs plain endpoints on several threads

    def check(self, key_id: int, limit: int) -> float:
        """Record a request. Returns 0 if allowed, else seconds until the next one is allowed."""
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(key_id, deque())
            while hits and hits[0] <= now - self.WINDOW:
                hits.popleft()
            if len(hits) >= limit:
                return max(hits[0] + self.WINDOW - now, 0.001)
            hits.append(now)
            return 0.0


def retry_after_header(wait: float) -> str:
    return str(math.ceil(wait))
