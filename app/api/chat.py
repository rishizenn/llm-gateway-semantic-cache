from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from ..gateway.authentication import GatewayIdentity
from ..schemas import Completion, CompletionError, CompletionRequest
from ..services.streaming import EventStream


router = APIRouter(prefix="/v1", tags=["chat"])


@router.get("/models")
def models(request: Request, _: GatewayIdentity):
    settings = request.app.state.settings
    return {"mode": settings.mode, "models": [
        {"id": model.alias, "provider": model.provider, "upstream_model": model.name,
         "input_usd_per_million": model.input_price, "output_usd_per_million": model.output_price}
        for model in settings.models.values()
    ]}


@router.post(
    "/chat/completions",
    response_model=Completion,
    description="With `stream: true`, the answer arrives as server-sent events in OpenAI's format.",
    responses={
        429: {"model": CompletionError, "description": "Gateway rate limit reached"},
        502: {"model": CompletionError, "description": "Provider configuration or response error"},
        503: {"model": CompletionError, "description": "Provider unavailable or out of quota"},
        504: {"model": CompletionError, "description": "Provider timed out"},
    },
)
async def chat(body: CompletionRequest, request: Request, owner: GatewayIdentity):
    settings = request.app.state.settings
    model = settings.models.get(body.model)
    if model is None:
        raise HTTPException(404, "model_not_found")
    if body.simulate and settings.mode != "mock":
        raise HTTPException(422, "simulation_requires_mock_mode")
    reply = await request.app.state.chat.handle(body, model, owner)
    if reply.events:
        return EventStream(reply.events, reply.close, reply.headers)
    return JSONResponse(reply.body, reply.status_code, reply.headers)
