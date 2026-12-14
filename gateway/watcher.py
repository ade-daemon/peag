import asyncio
import logging
import time
from kubernetes import client, config
from kubernetes.client.rest import ApiException
from state import ModelState, get_state, get_last_request, set_state, update_last_request
from scheduler import UNSCHEDULABLE_GRACE_SECONDS, scale_to_zero, stop_if_unschedulable

logger = logging.getLogger(__name__)

NAMESPACE = "ai"
CHECK_INTERVAL_SECONDS = 30  # how often the watcher runs


def _load_kube_config():
    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()


def _get_all_model_configs() -> list[dict]:
    """Fetch all ModelConfig CRDs from the cluster."""
    try:
        _load_kube_config()
        custom = client.CustomObjectsApi()
        result = custom.list_namespaced_custom_object(
            group="peag.io",
            version="v1alpha1",
            namespace=NAMESPACE,
            plural="modelconfigs",
        )
        return result.get("items", [])
    except ApiException as e:
        logger.error(f"Failed to list ModelConfigs: {e}")
        return []


def _deployment_status_sync(model_name: str) -> str | None:
    """Return "ready", "not_ready" or "missing" for a model's deployment,
    or None if the cluster could not be queried (unknown — don't act on it).
    Synchronous — call via asyncio.to_thread to avoid blocking the event loop.
    """
    try:
        _load_kube_config()
        apps_v1 = client.AppsV1Api()
        dep = apps_v1.read_namespaced_deployment(
            name=f"peag-{model_name}", namespace=NAMESPACE
        )
        if dep.metadata.deletion_timestamp:
            return "missing"  # scaled to zero, its pod is still shutting down
        return "ready" if (dep.status.ready_replicas or 0) >= 1 else "not_ready"
    except ApiException as e:
        if e.status == 404:
            return "missing"
        logger.error(f"Error checking deployment for {model_name}: {e}")
        return None


async def _deployment_status(model_name: str) -> str | None:
    """Async wrapper — runs the blocking Kubernetes call in a thread pool."""
    return await asyncio.to_thread(_deployment_status_sync, model_name)


async def _check_model(model_name: str, idle_ttl: int) -> None:
    """Reconcile a model's Redis state with its deployment, then scale it
    down if it has been idle past its TTL."""
    state = get_state(model_name)

    status = await _deployment_status(model_name)
    if status is None:
        return

    # Redis forgets everything when it restarts (e.g. the machine rebooted), but
    # the model's pod comes back. Track it again, or it would never be scaled down
    # and would keep its memory from the other models.
    if state == ModelState.COLD:
        if status == "missing":
            return
        logger.info(f"{model_name} is running but was recorded as cold — tracking it again")
        if get_last_request(model_name) is None:
            update_last_request(model_name)  # unknown, so count its idle time from now
        set_state(model_name, ModelState.WARM if status == "ready" else ModelState.WARMING)
        return

    # Only wait_until_warm() promotes warming → warm, and it runs inside a
    # request. If that request times out (e.g. a slow first model download),
    # the model would sit in "warming" forever and never be scaled down —
    # so reconcile it here once the pod is actually ready.
    if state == ModelState.WARMING:
        if status == "ready":
            logger.info(f"{model_name} finished warming outside a request — marking warm")
            set_state(model_name, ModelState.WARM)
        elif status == "missing":
            logger.warning(f"{model_name} state is warming but no deployment found — correcting to cold")
            set_state(model_name, ModelState.COLD)
        else:
            # Normally the waiting request notices first and reports why. This
            # catches pods nobody is waiting for any more, hence the extra time.
            await stop_if_unschedulable(model_name, UNSCHEDULABLE_GRACE_SECONDS + 30)
        return

    # If Redis says warm but the pod is gone, correct the stale state
    if state == ModelState.WARM and status != "ready":
        logger.warning(f"{model_name} state is warm but deployment is {status} — correcting to cold")
        set_state(model_name, ModelState.COLD)
        return

    if state != ModelState.WARM:
        return

    last_request = get_last_request(model_name)

    if last_request is None:
        # Unknown, perhaps because Redis just went away: the model may be in use
        logger.info(f"{model_name} has no request history — counting its idle time from now")
        update_last_request(model_name)
        return

    idle_seconds = time.time() - last_request

    if idle_seconds >= idle_ttl:
        logger.info(
            f"{model_name} has been idle for {idle_seconds:.0f}s "
            f"(TTL: {idle_ttl}s) — scaling to zero"
        )
        await scale_to_zero(model_name)
    else:
        remaining = idle_ttl - idle_seconds
        logger.debug(f"{model_name} is active — {remaining:.0f}s until idle TTL")


async def run_watcher() -> None:
    """Main watcher loop — runs forever, checking all models every 30 seconds."""
    logger.info("PEAG idle watcher started")

    while True:
        try:
            configs = await asyncio.to_thread(_get_all_model_configs)

            if not configs:
                logger.debug("No ModelConfigs found — nothing to watch")
            else:
                for mc in configs:
                    model_name = mc["metadata"]["name"]
                    idle_ttl = mc.get("spec", {}).get("idleTTLSeconds", 300)
                    await _check_model(model_name, idle_ttl)

        except Exception as e:
            # Never let the watcher crash — log and keep going
            logger.error(f"Watcher loop error: {e}")

        await asyncio.sleep(CHECK_INTERVAL_SECONDS)