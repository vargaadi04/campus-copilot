import asyncio
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from campus_copilot.application.auth import admin
from campus_copilot.core.runtime import Runtime
from campus_copilot.domain.models import Unauthorized
from campus_copilot.domain.operations import Principal

bearer = HTTPBearer(auto_error=False)


def runtime(request: Request) -> Runtime:
    return request.app.state.runtime


RuntimeDep = Annotated[Runtime, Depends(runtime)]


async def auth_limit(request: Request, services: RuntimeDep) -> None:
    client = request.client.host if request.client else "unknown"
    await services.redis.limit(
        "auth", client, services.settings.auth_per_window, services.settings.rate_window
    )


async def user(
    services: RuntimeDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> Principal:
    if credentials is None or len(credentials.credentials) > 2048:
        raise Unauthorized("A valid bearer token is required")
    principal = await asyncio.to_thread(services.auth.principal, credentials.credentials)
    await services.redis.limit(
        "user",
        str(principal.id),
        services.settings.requests_per_window,
        services.settings.rate_window,
    )
    return principal


UserDep = Annotated[Principal, Depends(user)]


def administrator(principal: UserDep) -> Principal:
    admin(principal)
    return principal


AdminDep = Annotated[Principal, Depends(administrator)]
