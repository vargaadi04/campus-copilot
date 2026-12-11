from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from campus_copilot.domain.models import Conflict
from campus_copilot.domain.operations import Principal
from campus_copilot.infrastructure.schema import User


class Accounts:
    def __init__(self, sessions: sessionmaker[Session]):
        self.sessions = sessions

    def authenticate_data(self, email: str) -> tuple[Principal, str] | None:
        with self.sessions() as session:
            user = session.scalar(select(User).where(User.email == email))
            return (Principal(user.id, user.email, user.role), user.password_hash) if user else None

    def get(self, user_id: UUID) -> Principal | None:
        with self.sessions() as session:
            user = session.get(User, user_id)
            return Principal(user.id, user.email, user.role) if user else None

    def create(self, email: str, password_hash: str, role: str) -> Principal:
        try:
            with self.sessions.begin() as session:
                user = User(email=email, password_hash=password_hash, role=role)
                session.add(user)
                session.flush()
                return Principal(user.id, user.email, user.role)
        except IntegrityError as exc:
            raise Conflict("An account already uses this email") from exc
