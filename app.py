"""FastAPI endpoints for sentiment inference."""
import logging
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Annotated
from uuid import uuid4

import anyio
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StringConstraints, Field

from sentiment import SentimentModel

MAX_BODY = 80 * 1024
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
logger = logging.getLogger("uvicorn.error")


class SingleInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: Text


class BatchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texts: Annotated[list[Text], Field(min_length=1, max_length=12)]


@asynccontextmanager
async def lifespan(app):
    app.state.model = SentimentModel()
    app.state.inference_slots = anyio.CapacityLimiter(4)
    yield


app = FastAPI(title="ONNX Sentiment API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request, _error):
    return JSONResponse({"detail": "Send text or 1–12 texts, each a nonblank string up to 1000 characters."},
                        status_code=422)


class RequestControls:
    """Bound the request body and emit metadata without logging submitted text."""

    def __init__(self, application):
        self.application = application

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.application(scope, receive, send)
            return
        start = perf_counter()
        request_id = uuid4().hex

        async def respond(message):
            if message["type"] == "http.response.start":
                message["headers"].append((b"x-request-id", request_id.encode()))
                logger.info("request_id=%s method=%s status=%s duration_ms=%.2f model=%s",
                            request_id, scope["method"], message["status"],
                            (perf_counter() - start) * 1000, app.state.model.version)
            await send(message)

        receive_body = receive
        if scope["method"] == "POST" and scope["path"] == "/predict":
            data = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                if len(data) + len(chunk) > MAX_BODY:
                    error = JSONResponse({"detail": "Request body exceeds 80 KiB."},
                                         status_code=413)
                    await error(scope, receive, respond)
                    return
                data.extend(chunk)
                if not message.get("more_body", False):
                    break

            async def receive_body():
                return {"type": "http.request", "body": bytes(data), "more_body": False}

        await self.application(scope, receive_body, respond)


app.add_middleware(RequestControls)


@app.get("/health")
async def health():
    return {"status": "ready", "model_version": app.state.model.version}


@app.post("/predict")
async def predict(payload: SingleInput | BatchInput):
    model = app.state.model
    texts = [payload.text] if isinstance(payload, SingleInput) else payload.texts
    results = await anyio.to_thread.run_sync(model.predict, texts,
                                             limiter=app.state.inference_slots)
    if isinstance(payload, SingleInput):
        return {"positive": results[0]["label"] == "positive",
                "model_version": model.version, **results[0]}
    return {"model_version": model.version, "predictions": results}
