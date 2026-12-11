from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker


class Database:
    def __init__(self, url: str):
        self.engine: Engine = create_engine(
            url,
            pool_pre_ping=True,
            pool_size=8,
            max_overflow=4,
            pool_timeout=5,
            connect_args={
                "connect_timeout": 4,
                "options": "-c timezone=UTC -c statement_timeout=15000",
            },
            hide_parameters=True,
        )
        self.sessions: sessionmaker[Session] = sessionmaker(self.engine, expire_on_commit=False)

    def ready(self) -> bool:
        with self.sessions() as session:
            return session.scalar(text("SELECT revision FROM corpus_state WHERE id=1")) is not None

    def close(self) -> None:
        self.engine.dispose()
