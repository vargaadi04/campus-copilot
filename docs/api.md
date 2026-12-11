# API guide

All application routes are under `/api/v1`. The service publishes OpenAPI at `/docs` and `/openapi.json`. Errors use `{"error":{"code":"…","message":"…","request_id":"…"}}`. Authentication failures return 401, missing ownership returns 404, missing administrator privileges return 403, validation returns 422, and rate limits return 429 with `Retry-After`.

Use `/health` for liveness and `/ready` for PostgreSQL, Redis, Qdrant, and configured generator readiness. Each HTTP response includes an `X-Request-ID`.

## Account and chat

Set the password in your shell without leaving it in history.

```bash
API=http://127.0.0.1:8000/api/v1
ACCOUNT=student@example.com
read -r -s STUDENT_PASSWORD
export STUDENT_PASSWORD ACCOUNT
BODY=$(python3 -c 'import json, os; print(json.dumps({"email":os.environ["ACCOUNT"],"password":os.environ["STUDENT_PASSWORD"]}))')
printf '%s' "$BODY" | curl -fsS "$API/auth/register" -H 'Content-Type: application/json' --data-binary @-
TOKEN=$(printf '%s' "$BODY" | curl -fsS "$API/auth/login" -H 'Content-Type: application/json' --data-binary @- |
  python3 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])')
unset STUDENT_PASSWORD BODY

curl -fsS "$API/chat" -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  --data '{"question":"Mikor zárul a tárgyfelvételi időszak?","language":"hu","category":"regulation"}'

curl -fsSN "$API/chat/stream" -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  --data '{"question":"What must I pass before enrolling in CS210 Data Structures?","language":"en"}'
```

Chat returns a conversation ID, assistant message ID, result, cache status, and elapsed time. The result gives status, answer, language, citations, attempts, stage timings, fallback, and available token counts. Use `conversation_id` on a follow-up. Supply `language` to choose the reply language or omit it for inference. `document_language` filters evidence language independently. Output statuses are `answered`, `insufficient_evidence`, `clarification_required`, and `generation_failed`.

The SSE channel emits `progress`, then one `answer` or `error` event, with heartbeat comments during long operations. Validated responses may arrive as a single event. Disconnects cancel the coroutine and its HTTP request to the model. Local model and database operations already running in worker threads may finish after disconnection. A committed turn remains in conversation history.

| Route | Behavior |
| --- | --- |
| `GET /auth/me` | Current role and identity from PostgreSQL |
| `GET /conversations?limit=25&offset=0` | List the caller's conversations |
| `GET /conversations/{id}?limit=50&offset=0` | Paginate messages newest-first and display each page chronologically |
| `POST /feedback` | Upsert the caller's rating on an owned assistant message using `message_id`, `rating` of -1 or 1, and optional `comment` |

## Documents and evaluation

Obtain `ADMIN_TOKEN` through the same login endpoint after creating an administrator via the CLI.

```bash
curl -fsS "$API/documents" -H "Authorization: Bearer $ADMIN_TOKEN" \
  -F file=@data/samples/academic-hu.txt -F 'title=Tanulmányi szabályzat' \
  -F source=sample:academic-hu -F category=regulation -F language=hu

curl -fsS "$API/evaluations" -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H 'Content-Type: application/json' --data '{"profile":"smoke"}'
```

| Route | Behavior |
| --- | --- |
| `POST /documents` | Queue an upload. Include `file`, `title`, `source`, `category`, optional `language`, `published`, and `effective`. Dates are ISO YYYY-MM-DD. |
| `GET /documents` | Paginated metadata, active version, and newest job state |
| `GET /documents/{id}` | Document with paginated version history |
| `GET /documents/{id}/versions/{version_id}` | Version and worker state, including processing errors |
| `PUT /documents/{id}` | Stage a replacement. Keep the existing source identifier. |
| `POST /documents/{id}/reindex` | Reprocess the active version's stored bytes into a new version |
| `DELETE /documents/{id}` | Retire the document and its active versions from retrieval |
| `POST /evaluations` | Queue an isolated `smoke` or `full` benchmark |
| `GET /evaluations/{id}` | Read the requesting administrator's run, summary, errors, and paginated case results |

All document and evaluation routes require an administrator. A repeated upload that matches an active or pending source returns its existing version and job with `duplicate: true`. The `source` field is a citation label and can refer to an official URL or an original source identifier. The ingestion worker reads the uploaded bytes.
