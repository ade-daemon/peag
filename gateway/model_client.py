"""HTTP client for calling the model pods."""
import asyncio
import logging
import os
from contextlib import asynccontextmanager

import httpx

from scheduler import restart_if_stopped, using, was_stopped
from state import update_last_request

logger = logging.getLogger(__name__)

# How long a model may stay silent before the request fails. A reply that isn't
# streamed arrives in one piece, so this has to cover writing all of it on a CPU.
REPLY_TIMEOUT_SECONDS = int(os.getenv("PEAG_REPLY_TIMEOUT_SECONDS", "1800"))
CONNECT_TIMEOUT_SECONDS = 10  # includes the DNS lookup, where one lost packet costs 5 seconds
KEEP_ALIVE_SECONDS = 10  # must stay well below the shortest idleTTLSeconds (30)


async def _keep_in_use(model_name: str) -> None:
    while True:
        update_last_request(model_name)
        await asyncio.sleep(KEEP_ALIVE_SECONDS)


class _ModelTransport(httpx.AsyncHTTPTransport):
    """
    Starts the model again and retries once if it can't be connected to, or if it
    was stopped before it replied.
    """

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            return await super().handle_async_request(request)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            # Nothing was sent yet, so it is safe to send the request again
            logger.warning(f"Can't connect to {self.model_name} ({e!r}) — checking that it is running")
        except (httpx.RemoteProtocolError, httpx.ReadError) as e:
            # The model hung up before it replied. If its pod was being removed (a request
            # that arrived as the idle watcher stopped it, or `peag set-model`), its work
            # was lost with it: ask again. A model that broke would only break again.
            if not await was_stopped(self.model_name):
                raise
            logger.warning(f"{self.model_name} was stopped before it replied ({e!r}) — starting it again")
        await restart_if_stopped(self.model_name)
        return await super().handle_async_request(request)


@asynccontextmanager
async def model_client(model_name: str | None):
    """
    An httpx client for requests to a model. While it is open the model counts as
    in use, so neither the idle watcher nor an escalation (make_room_for) stops it
    in the middle of a long reply.
    If the model turns out not to be running, it is started again.
    Pass None for the plain Ollama server, which is never scaled down.
    """
    keep_in_use = asyncio.create_task(_keep_in_use(model_name)) if model_name else None
    try:
        timeout = httpx.Timeout(REPLY_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
        transport = _ModelTransport(model_name) if model_name else None
        with using(model_name):
            async with httpx.AsyncClient(timeout=timeout, transport=transport) as http:
                yield http
    finally:
        if keep_in_use:
            keep_in_use.cancel()
            update_last_request(model_name)  # idle time counts from the end of the reply
