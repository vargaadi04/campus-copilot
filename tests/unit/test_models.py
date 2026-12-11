from datetime import UTC, datetime, timedelta
from secrets import token_urlsafe
from uuid import UUID, uuid4

import jwt
import pytest
from pydantic import SecretStr, ValidationError

from campus_copilot.application.auth import Auth, admin
from campus_copilot.application.chat import cache_key
from campus_copilot.core.config import Settings
from campus_copilot.domain.models import Forbidden, SearchFilters, Unauthorized
from campus_copilot.domain.operations import Principal


@pytest.mark.parametrize(
    "options",
    [
        {"jwt_secret": SecretStr("weak")},
        {"chunk_overlap": 80},
        {"top_k": 8, "candidates": 4},
        {"ollama_url": "https://example.com"},
        {"llm_model": "cloud-model:cloud"},
        {"llm_provider": "openai"},
    ],
)
def test_rejects_invalid_or_unconsented_settings(options: dict) -> None:
    defaults = {
        "db_url": "postgresql+psycopg://user@example.com/campus",
        "jwt_secret": token_urlsafe(48),
    }
    with pytest.raises(ValidationError):
        Settings(**(defaults | options))


def test_cache_key_isolates_user_history_corpus_and_configuration() -> None:
    user = uuid4()
    key = cache_key(user, "A question", (), "1", {"model": "a"}, SearchFilters(), "en")
    assert key == cache_key(user, " A  question ", (), "1", {"model": "a"}, SearchFilters(), "en")
    assert key != cache_key(uuid4(), "A question", (), "1", {"model": "a"}, SearchFilters(), "en")
    assert key != cache_key(user, "A question", (), "2", {"model": "a"}, SearchFilters(), "en")
    assert key != cache_key(
        user, "A question", ("context",), "1", {"model": "a"}, SearchFilters(), "en"
    )
    assert key != cache_key(user, "A question", (), "1", {"model": "b"}, SearchFilters(), "en")
    assert key != cache_key(
        user, "A question", (), "1", {"model": "a"}, SearchFilters("course"), "en"
    )


class Accounts:
    def __init__(self) -> None:
        self.principal = Principal(uuid4(), "test@example.com", "student")
        self.password_hash = ""

    def authenticate_data(self, email: str) -> tuple | None:
        return (self.principal, self.password_hash) if self.principal.email == email else None

    def get(self, user_id: UUID) -> Principal | None:
        return self.principal if self.principal.id == user_id else None

    def create(self, email: str, password_hash: str, role: str) -> Principal:
        self.password_hash = password_hash
        return self.principal


def test_authentication_and_expired_token() -> None:
    accounts = Accounts()
    secret = token_urlsafe(48)
    password = token_urlsafe(20)
    auth = Auth(accounts, secret, 5)
    account = auth.register("TEST@example.com", password)
    assert accounts.password_hash.startswith("$argon2id$")
    token = auth.login(account.email, password)
    assert auth.principal(token) == account
    with pytest.raises(Unauthorized):
        auth.login(account.email, "incorrect")
    with pytest.raises(Unauthorized):
        auth.principal("invalid")
    now = datetime.now(UTC)
    expired = jwt.encode(
        {
            "sub": str(account.id),
            "iss": "campus-copilot",
            "aud": "campus-api",
            "iat": now - timedelta(minutes=5),
            "nbf": now - timedelta(minutes=5),
            "exp": now - timedelta(seconds=1),
        },
        secret,
        algorithm="HS256",
    )
    with pytest.raises(Unauthorized):
        auth.principal(expired)
    with pytest.raises(Forbidden):
        admin(account)
