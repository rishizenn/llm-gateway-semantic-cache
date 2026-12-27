import secrets
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..cache.keys import digest
from ..database.models import APIKey, utc_now
from ..gateway.authentication import require_admin
from ..schemas import KeyRequest
from ..services.analytics_service import key_details


router = APIRouter(prefix="/v1/keys", tags=["keys (admin)"], dependencies=[Depends(require_admin)])


@router.post("", status_code=201)
def create_key(body: KeyRequest, request: Request):
    """The full key is returned once. Only its hash is stored."""
    secret = f"llmg_{secrets.token_urlsafe(32)}"
    key = APIKey(id=str(uuid4()), name=body.name, prefix=secret[:12], digest=digest(secret))
    with Session(request.app.state.engine, expire_on_commit=False) as session:
        session.add(key)
        session.commit()
        return {"api_key": secret, **key_details(key)}


@router.get("")
def list_keys(request: Request):
    with Session(request.app.state.engine) as session:
        keys = session.scalars(select(APIKey).order_by(APIKey.created_at.desc())).all()
        return {"keys": [key_details(key) for key in keys]}


@router.delete("/{key_id}", status_code=204)
def revoke_key(key_id: str, request: Request):
    with Session(request.app.state.engine) as session:
        key = session.get(APIKey, key_id)
        if key is None:
            raise HTTPException(404, "key_not_found")
        if key.revoked_at is None:
            key.revoked_at = utc_now()
            session.commit()
    return Response(status_code=204)
