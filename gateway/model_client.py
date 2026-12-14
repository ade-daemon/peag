"""HTTP client for calling the model pods."""
import asyncio
import os
from contextlib import asynccontextmanager

import httpx

from state import update_last_request

# How long a model may stay silent before the request fails. A reply that isn't
# streamed arrives in one piece, so this has to cover writing all of it on a CPU.
REPLY_TIMEOUT_SECONDS = int(os.getenv("PEAG_REPLY_TIMEOUT_SECONDS", "1800"))
CONNECT_TIMEOUT_SECONDS = 10
KEEP_ALIVE_SECONDS = 10  # must stay well below the shortest idleTTLSeconds (30)


async def _keep_in_use(model_name: str) -> None:
    while True:
        update_last_request(model_name)
        await asyncio.sleep(KEEP_ALIVE_SECONDS)


@asynccontextmanager
async def model_client(model_name: str | None):
    """
    An httpx client for requests to a model. While it is open the model counts as
    in use, so the idle watcher doesn't stop it in the middle of a long reply.
    Pass None for the plain Ollama server, which is never scaled down.
    """
    keep_in_use = asyncio.create_task(_keep_in_use(model_name)) if model_name else None
    try:
        timeout = httpx.Timeout(REPLY_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
        async with httpx.AsyncClient(timeout=timeout) as http:
            yield http
    finally:
        if keep_in_use:
            keep_in_use.cancel()
            update_last_request(model_name)  # idle time counts from the end of the reply
