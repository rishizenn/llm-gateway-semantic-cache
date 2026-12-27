from datetime import timedelta
from typing import Annotated

from fastapi import APIRouter, Query, Request

from ..database.models import utc_now
from ..gateway.authentication import GatewayIdentity
from ..services.analytics_service import report, scope


router = APIRouter(prefix="/v1", tags=["usage"])
Hours = Annotated[int, Query(ge=1, le=720)]


@router.get("/usage")
def usage(request: Request, owner: GatewayIdentity, hours: Hours = 24,
          limit: Annotated[int, Query(ge=1, le=100)] = 25):
    state = request.app.state
    return report(state.engine, scope(owner, state.settings.mode, utc_now() - timedelta(hours=hours)), limit)
