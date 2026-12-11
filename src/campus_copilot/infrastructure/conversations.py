from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from campus_copilot.domain.models import Answer, Conflict, Missing
from campus_copilot.infrastructure.schema import (
    CitationRow,
    Conversation,
    CorpusState,
    Feedback,
    Message,
    utcnow,
)


class Conversations:
    def __init__(self, sessions: sessionmaker[Session]):
        self.sessions = sessions

    @staticmethod
    def _owned(
        session: Session, user: UUID, conversation: UUID, *, lock: bool = False
    ) -> Conversation:
        query = select(Conversation).where(
            Conversation.id == conversation, Conversation.owner_id == user
        )
        row = session.scalar(query.with_for_update() if lock else query)
        if row is None:
            raise Missing("Conversation not found")
        return row

    def context(
        self, user: UUID, conversation: UUID | None, limit: int
    ) -> tuple[int, tuple[str, ...]]:
        if not conversation:
            return 0, ()
        with self.sessions() as session, session.begin():
            row = self._owned(session, user, conversation)
            texts = session.scalars(
                select(Message.text)
                .where(Message.conversation_id == row.id, Message.role == "user")
                .order_by(Message.created.desc(), Message.id.desc())
                .limit(limit)
            )
            return row.turn, tuple(reversed(list(texts)))

    def append(
        self,
        user: UUID,
        conversation: UUID | None,
        expected_turn: int,
        revision: str,
        question: str,
        result: Answer,
    ) -> tuple[UUID, UUID] | None:
        with self.sessions.begin() as session:
            state = session.scalars(
                select(CorpusState).where(CorpusState.id == 1).with_for_update(read=True)
            ).one()
            if str(state.revision) != revision:
                return None
            if conversation:
                row = self._owned(session, user, conversation, lock=True)
                if row.turn != expected_turn:
                    raise Conflict(
                        "The conversation changed while answering. Send your question again."
                    )
            else:
                row = Conversation(owner_id=user, title=question[:100])
                session.add(row)
                session.flush()
            session.add(Message(conversation_id=row.id, role="user", text=question))
            replied = Message(
                conversation_id=row.id,
                role="assistant",
                text=result.answer,
                answer=result.model_dump(mode="json"),
            )
            session.add(replied)
            session.flush()
            session.add_all(
                [
                    CitationRow(
                        message_id=replied.id,
                        chunk_id=cite.chunk_id,
                        snapshot=cite.model_dump(mode="json"),
                    )
                    for cite in result.citations
                ]
            )
            row.updated, row.turn = utcnow(), row.turn + 1
            return row.id, replied.id

    def list(self, user: UUID, limit: int, offset: int) -> list[dict]:
        with self.sessions() as session:
            rows = session.scalars(
                select(Conversation)
                .where(Conversation.owner_id == user)
                .order_by(Conversation.updated.desc(), Conversation.id)
                .offset(offset)
                .limit(limit)
            )
            return [self._view(row) for row in rows]

    def detail(self, user: UUID, conversation: UUID, limit: int, offset: int) -> dict:
        with self.sessions() as session:
            row = self._owned(session, user, conversation)
            messages = session.scalars(
                select(Message)
                .where(Message.conversation_id == row.id)
                .order_by(Message.created.desc(), Message.id.desc())
                .offset(offset)
                .limit(limit)
            )
            return {
                **self._view(row),
                "messages": [
                    {
                        "id": message.id,
                        "role": message.role,
                        "text": message.text,
                        "created": message.created,
                        "result": message.answer,
                    }
                    for message in reversed(list(messages))
                ],
            }

    @staticmethod
    def _view(row: Conversation) -> dict:
        return {"id": row.id, "title": row.title, "created": row.created, "updated": row.updated}

    def feedback(self, user: UUID, message: UUID, rating: int, comment: str | None) -> UUID:
        with self.sessions.begin() as session:
            visible = session.scalar(
                select(Message.id)
                .join(Conversation)
                .where(
                    Message.id == message,
                    Message.role == "assistant",
                    Conversation.owner_id == user,
                )
            )
            if visible is None:
                raise Missing("Message not found")
            query = insert(Feedback).values(
                user_id=user, message_id=message, rating=rating, comment=comment
            )
            return session.scalars(
                query.on_conflict_do_update(
                    index_elements=[Feedback.user_id, Feedback.message_id],
                    set_={"rating": rating, "comment": comment, "updated": utcnow()},
                ).returning(Feedback.id)
            ).one()
