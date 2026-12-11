from datetime import UTC, datetime, timedelta
from secrets import token_urlsafe
from typing import Protocol
from uuid import UUID

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from campus_copilot.domain.models import Forbidden, Unauthorized
from campus_copilot.domain.operations import Principal


class AccountStore(Protocol):
    def authenticate_data(self, email: str) -> tuple[Principal, str] | None: ...
    def get(self, user_id: UUID) -> Principal | None: ...
    def create(self, email: str, password_hash: str, role: str) -> Principal: ...


def admin(principal: Principal) -> None:
    if principal.role != "admin":
        raise Forbidden("Administrator privileges are required")


class Auth:
    def __init__(self, accounts: AccountStore, secret: str, minutes: int):
        self.accounts = accounts
        self.secret = secret
        self.minutes = minutes
        self.hasher = PasswordHasher(time_cost=3, memory_cost=32768, parallelism=2)
        self.dummy = self.hasher.hash(token_urlsafe(32))

    def register(self, email: str, password: str, *, role: str = "student") -> Principal:
        return self.accounts.create(email.casefold(), self.hasher.hash(password), role)

    def login(self, email: str, password: str) -> str:
        data = self.accounts.authenticate_data(email.casefold())
        valid: bool
        try:
            valid = self.hasher.verify(data[1] if data else self.dummy, password)
        except (VerificationError, InvalidHashError):
            valid = False
        if not valid or data is None:
            raise Unauthorized("Invalid email or password")
        now = datetime.now(UTC)
        return jwt.encode(
            {
                "sub": str(data[0].id),
                "iss": "campus-copilot",
                "aud": "campus-api",
                "iat": now,
                "nbf": now,
                "exp": now + timedelta(minutes=self.minutes),
            },
            self.secret,
            algorithm="HS256",
        )

    def principal(self, token: str) -> Principal:
        try:
            claims = jwt.decode(
                token,
                self.secret,
                algorithms=["HS256"],
                issuer="campus-copilot",
                audience="campus-api",
                options={"require": ["sub", "exp", "iat", "nbf", "iss", "aud"]},
            )
            user = self.accounts.get(UUID(claims["sub"]))
        except (jwt.InvalidTokenError, ValueError, TypeError) as exc:
            raise Unauthorized("Invalid or expired access token") from exc
        if user is None:
            raise Unauthorized("Invalid or expired access token")
        return user
