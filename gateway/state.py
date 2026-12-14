import logging
import threading
import time
from enum import Enum

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

logger = logging.getLogger(__name__)

# ── Model lifecycle states ────────────────────────────────────────────────────
class ModelState(str, Enum):
    COLD    = "cold"      # not running, needs to be spun up
    WARMING = "warming"   # spin-up triggered, not ready yet
    WARM    = "warm"      # running and ready to serve requests

# ── Redis connection ──────────────────────────────────────────────────────────
# redis.ai.svc.cluster.local is the DNS name of our Redis service inside the cluster
class _Redis(redis.Redis):
    """
    Commands run on the event loop, so waiting for Redis would freeze the whole
    gateway: after a reboot, for instance, the gateway is often up first. While Redis
    can't be reached, commands fail at once and a thread keeps trying to reach it.
    """

    def __init__(self, host: str, port: int):
        super().__init__(
            host=host, port=port,
            decode_responses=True,  # return strings not bytes
            socket_connect_timeout=2, socket_timeout=2, retry=Retry(NoBackoff(), 0),
        )
        self._reachable = threading.Event()
        self._connecting = threading.Lock()

    def execute_command(self, *args, **options):
        if not self._reachable.is_set():
            self.connect()
            raise redis.ConnectionError("Redis can't be reached at the moment")
        try:
            return super().execute_command(*args, **options)
        except (redis.ConnectionError, redis.TimeoutError):
            self._reachable.clear()
            self.connect()
            raise

    def connect(self, wait: float = 0) -> None:
        """Reach Redis in the background, unless that is happening already. Can wait for it."""
        if self._connecting.acquire(blocking=False):
            threading.Thread(target=self._keep_trying, daemon=True).start()
        if wait:
            self._reachable.wait(wait)

    def _keep_trying(self) -> None:
        try:
            while True:
                try:
                    super().execute_command("PING")
                    break
                except Exception as e:
                    logger.warning(f"Can't reach Redis, trying again: {e}")
                    time.sleep(1)
            self._reachable.set()
            logger.info("Connected to Redis")
        finally:
            self._connecting.release()


redis_client = _Redis("redis.ai.svc.cluster.local", 6379)

# Redis only caches what Kubernetes knows: the idle watcher (watcher.py) compares
# each model's state with its deployment every 30 seconds and corrects it. States
# therefore don't expire; a model that is in use must not turn "cold" by itself.


def get_state(model_name: str) -> ModelState:
    """Return the current state of a model. Defaults to COLD if not in Redis."""
    try:
        value = redis_client.get(f"model:state:{model_name}")
        if value is None:
            return ModelState.COLD
        return ModelState(value)
    except Exception as e:
        logger.error(f"Redis get_state error for {model_name}: {e}")
        return ModelState.COLD  # safe default — treat unknown as cold


def set_state(model_name: str, state: ModelState) -> None:
    """Write a model's state to Redis."""
    try:
        redis_client.set(f"model:state:{model_name}", state.value)
        logger.info(f"Model {model_name} state → {state.value}")
    except Exception as e:
        logger.error(f"Redis set_state error for {model_name}: {e}")


def update_last_request(model_name: str) -> None:
    """Record the time of the last request — used by the idle watcher."""
    try:
        redis_client.set(f"model:last_request:{model_name}", str(time.time()))
    except Exception as e:
        logger.error(f"Redis update_last_request error for {model_name}: {e}")


def get_last_request(model_name: str) -> float | None:
    """Return the timestamp of the last request, or None if never requested."""
    try:
        value = redis_client.get(f"model:last_request:{model_name}")
        return float(value) if value else None
    except Exception as e:
        logger.error(f"Redis get_last_request error for {model_name}: {e}")
        return None


def increment_pending(model_name: str) -> int:
    """Increment the pending request counter. Used by KEDA for scaling decisions."""
    try:
        count = redis_client.incr(f"model:pending:{model_name}")
        redis_client.expire(f"model:pending:{model_name}", 60)  # auto-clear after 60s
        return count
    except Exception as e:
        logger.error(f"Redis increment_pending error for {model_name}: {e}")
        return 0


def decrement_pending(model_name: str) -> None:
    """Decrement the pending request counter once a request is handled."""
    try:
        redis_client.decr(f"model:pending:{model_name}")
    except Exception as e:
        logger.error(f"Redis decrement_pending error for {model_name}: {e}")


def get_pending(model_name: str) -> int:
    """Return the current number of pending requests for a model."""
    try:
        value = redis_client.get(f"model:pending:{model_name}")
        return int(value) if value else 0
    except Exception as e:
        logger.error(f"Redis get_pending error for {model_name}: {e}")
        return 0
