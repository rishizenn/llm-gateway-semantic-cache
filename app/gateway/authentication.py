"""Checks who is calling. Routes use these through FastAPI's Depends."""
import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..cache.keys import digest
from ..config import DEMO_KEY
from ..database.models import APIKey


bearer = HTTPBearer(auto_error=False)


def credential(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> str:
    token = credentials.credentials if credentials else ""
    if not token or len(token) > 512 or not token.isascii():
        raise HTTPException(401, "invalid_api_key", headers={"WWW-Authenticate": "Bearer"})
    return token


def require_admin(request: Request, token: Annotated[str, Depends(credential)]):
    expected = request.app.state.settings.admin_token
    if not expected or not secrets.compare_digest(token, expected):
        raise HTTPException(403, "admin_required")


def gateway_identity(request: Request, token: Annotated[str, Depends(credential)]) -> str | None:
    """The client's ID, or None for the shared public demo key."""
    if request.app.state.settings.demo and secrets.compare_digest(token, DEMO_KEY):
        return None
    with Session(request.app.state.engine) as session:
        key = session.scalar(select(APIKey).where(APIKey.digest == digest(token), APIKey.revoked_at.is_(None)))
        if key is None:
            raise HTTPException(401, "invalid_api_key", headers={"WWW-Authenticate": "Bearer"})
        return key.id


def private_identity(owner: Annotated[str | None, Depends(gateway_identity)]) -> str:
    if owner is None:
        raise HTTPException(403, "private_key_required")
    return owner


GatewayIdentity = Annotated[str | None, Depends(gateway_identity)]
PrivateIdentity = Annotated[str, Depends(private_identity)]
