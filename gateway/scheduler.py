import logging
import asyncio
import os
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from kubernetes import client, config
from kubernetes.client.rest import ApiException
from state import ModelState, get_state, set_state
from tiers import backend_model, ladder, stand_in

logger = logging.getLogger(__name__)

NAMESPACE = "ai"
# Pinned so model pods match the image install.sh downloads models with.
OLLAMA_IMAGE = os.getenv("PEAG_OLLAMA_IMAGE", "ollama/ollama:0.40.22")
# How long a pod may stay unschedulable before its request fails. Covers a previous
# pod still shutting down. Raise it (e.g. 300) if a cluster autoscaler adds nodes.
UNSCHEDULABLE_GRACE_SECONDS = int(os.getenv("PEAG_UNSCHEDULABLE_GRACE_SECONDS", "10"))


class ModelUnavailable(RuntimeError):
    """The model can't serve requests. The message is written for the end user."""


class ModelDoesntFit(ModelUnavailable):
    """There isn't enough free memory or CPU for the model at the moment."""


# model name → (time, reason) of its last failed start, so that every request
# waiting on it reports the reason, not only the one that removed the pod
_last_failure: dict[str, tuple[float, ModelUnavailable]] = {}

# The requests using each tier at the moment, or waiting for it to start. Counted in
# this process, which is enough because the gateway runs as one replica.
_in_use: Counter = Counter()
# tier → when stopping the tiers below it didn't make room for it after all
_room_in_vain: dict[str, float] = {}
ROOM_IN_VAIN_SECONDS = 600


@contextmanager
def using(model_name: str | None):
    """Count the model as in use for as long as this lasts, so it isn't stopped to make room."""
    if model_name:
        _in_use[model_name] += 1
    try:
        yield
    finally:
        if model_name:
            _in_use[model_name] -= 1
            if _in_use[model_name] <= 0:
                del _in_use[model_name]


def in_use(model_name: str) -> bool:
    return _in_use[model_name] > 0


def _load_kube_config():
    """Load kubeconfig — tries in-cluster first, falls back to local kubeconfig."""
    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()


def _get_model_config(model_name: str) -> dict | None:
    """Read the ModelConfig CRD for a given model from Kubernetes."""
    try:
        _load_kube_config()
        custom = client.CustomObjectsApi()
        obj = custom.get_namespaced_custom_object(
            group="peag.io",
            version="v1alpha1",
            namespace=NAMESPACE,
            plural="modelconfigs",
            name=model_name,
        )
        return obj.get("spec", {})
    except ApiException as e:
        if e.status == 404:
            logger.warning(f"No ModelConfig found for {model_name}")
        else:
            logger.error(f"Error reading ModelConfig for {model_name}: {e}")
        return None


def list_model_configs() -> list[dict]:
    """All ModelConfigs in the cluster. Raises ModelUnavailable if they can't be read."""
    try:
        _load_kube_config()
        return client.CustomObjectsApi().list_namespaced_custom_object(
            group="peag.io",
            version="v1alpha1",
            namespace=NAMESPACE,
            plural="modelconfigs",
        ).get("items", [])
    except Exception as e:
        logger.error(f"Failed to list ModelConfigs: {e}")
        raise ModelUnavailable("PEAG couldn't look up its models. Try again shortly.")


def find_model(name: str) -> tuple[str, str] | None:
    """
    Find a model by ModelConfig name ("fast") or by the model it runs ("qwen2.5:1.5b").
    Returns both, or None. As in Ollama, "llama3" and "llama3:latest" are the same.
    """
    name = name.removesuffix(":latest")
    configs = list_model_configs()
    for mc in configs:
        if mc["metadata"]["name"] == name:
            return name, backend_model(mc)
    for mc in configs:
        if backend_model(mc).removesuffix(":latest") == name:
            return mc["metadata"]["name"], backend_model(mc)
    return None


def _models_pvc(model_name: str, spec: dict) -> str:
    """
    The volume a model's weights live on: the one its ModelConfig names (`peag add-tier`
    gives each tier its own), else the installer's tiers' own. Any other ModelConfig
    shares the volume of the installer's tier that usually runs on the same hardware.
    `peag download` (install.sh) makes the same choice.
    """
    if spec.get("volume"):
        return spec["volume"]
    if model_name in ("fast", "smart"):
        return f"ollama-models-{model_name}"
    return "ollama-models-smart" if spec.get("hardware") == "gpu" else "ollama-models-fast"


# Start the Ollama server, make sure it has the model ($0), then keep running.
# `ollama pull` needs the internet even when the model is already on the volume,
# so only pull a model that isn't there. The trap passes on Kubernetes' stop signal;
# without it the pod lingers (and keeps its memory) for another 30 seconds.
_START_OLLAMA = """
ollama serve &
trap "kill $!; wait" TERM
until ollama list >/dev/null 2>&1; do sleep 1; done
ollama show "$0" >/dev/null 2>&1 || ollama pull "$0" || exit 1
wait
"""


def _build_deployment(model_name: str, spec: dict) -> client.V1Deployment:
    """Build a Kubernetes Deployment object for a model pod."""
    hardware = spec.get("hardware", "cpu")
    pvc_name = _models_pvc(model_name, spec)
    backend  = spec.get("backend", "ollama")
    resources = spec.get("resources", {})
    model_id = spec.get("modelName", model_name)

    req = resources.get("requests", {"cpu": "500m", "memory": "2Gi"})
    lim = resources.get("limits",   {"cpu": "2",    "memory": "8Gi"})

    if hardware == "gpu":
        lim["nvidia.com/gpu"] = resources.get("limits", {}).get("nvidia.com/gpu", "1")

    image = OLLAMA_IMAGE if backend == "ollama" else "vllm/vllm-openai:latest"

    container = client.V1Container(
        name=model_name,
        image=image,
        image_pull_policy="IfNotPresent",
        command=["sh", "-c", _START_OLLAMA, model_id],
        ports=[client.V1ContainerPort(container_port=11434, name="api")],
        env=[
            client.V1EnvVar(name="OLLAMA_MODEL", value=model_id),
        ],
        volume_mounts=[
            client.V1VolumeMount(
                name=pvc_name,
                mount_path="/root/.ollama",
            )
        ],
        resources=client.V1ResourceRequirements(requests=req, limits=lim),
        readiness_probe=client.V1Probe(
            _exec=client.V1ExecAction(
                command=["sh", "-c", f"ollama list | grep -q {model_id}"],
            ),
            initial_delay_seconds=10,
            period_seconds=10,
            failure_threshold=30,
        ),
    )

    affinity = client.V1Affinity(
        node_affinity=client.V1NodeAffinity(
            preferred_during_scheduling_ignored_during_execution=[
                client.V1PreferredSchedulingTerm(
                    weight=100,
                    preference=client.V1NodeSelectorTerm(
                        match_expressions=[
                            client.V1NodeSelectorRequirement(
                                key="node-type",
                                operator="In",
                                values=[hardware],
                            )
                        ]
                    ),
                )
            ]
        )
    )

    return client.V1Deployment(
        metadata=client.V1ObjectMeta(
            name=f"peag-{model_name}",
            namespace=NAMESPACE,
            labels={
                "app": f"peag-{model_name}",
                "managed-by": "peag",
                "model": model_name,
            },
        ),
        spec=client.V1DeploymentSpec(
            replicas=1,
            selector=client.V1LabelSelector(
                match_labels={"app": f"peag-{model_name}"}
            ),
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(
                    labels={"app": f"peag-{model_name}", "model": model_name}
                ),
                spec=client.V1PodSpec(
                    containers=[container],
                    affinity=affinity,
                    # On k3s a container only sees the GPU if it runs with NVIDIA's runtime
                    runtime_class_name=spec.get("runtimeClassName") if hardware == "gpu" else None,
                    volumes=[
                        client.V1Volume(
                            name=pvc_name,
                            persistent_volume_claim=client.V1PersistentVolumeClaimVolumeSource(
                                claim_name=pvc_name
                            ),
                        )
                    ],
                ),
            ),
        ),
    )


def _build_service(model_name: str) -> client.V1Service:
    """Build a ClusterIP Service so the gateway can route to this model."""
    return client.V1Service(
        metadata=client.V1ObjectMeta(
            name=f"peag-{model_name}",
            namespace=NAMESPACE,
            labels={
                "app": f"peag-{model_name}",
                "managed-by": "peag",
                "model": model_name,
            },
        ),
        spec=client.V1ServiceSpec(
            selector={"app": f"peag-{model_name}"},
            ports=[client.V1ServicePort(port=11434, target_port=11434, name="api")],
            type="ClusterIP",
        ),
    )


async def _wait_until_deleted(model_name: str, deployment, timeout: int = 60):
    """
    If the deployment is being deleted (the model was idle and its pod is still
    shutting down), wait until it is gone. Returns the deployment if one remains.
    """
    apps_v1 = client.AppsV1Api()
    start = time.monotonic()
    while deployment.metadata.deletion_timestamp:
        if time.monotonic() - start > timeout:
            raise ModelUnavailable(f"Model '{model_name}' is still shutting down. Try again shortly.")
        await asyncio.sleep(1)
        try:
            deployment = await asyncio.to_thread(
                apps_v1.read_namespaced_deployment,
                name=f"peag-{model_name}", namespace=NAMESPACE
            )
        except ApiException as e:
            if e.status != 404:
                raise
            return None
    return deployment


async def spin_up(model_name: str) -> bool:
    """
    Spin up a model deployment and service.
    Returns True if the model is starting, False if it has no ModelConfig or on an error.
    """
    spec = _get_model_config(model_name)
    if not spec:
        logger.error(f"Cannot spin up {model_name} — no ModelConfig found")
        return False

    try:
        _load_kube_config()
        apps_v1 = client.AppsV1Api()
        v1 = client.CoreV1Api()

        # Check if deployment already exists
        try:
            existing = await asyncio.to_thread(
                apps_v1.read_namespaced_deployment,
                name=f"peag-{model_name}", namespace=NAMESPACE
            )
            if existing.metadata.deletion_timestamp:
                logger.info(f"{model_name} is still shutting down — starting it again after that")
                existing = await _wait_until_deleted(model_name, existing)
            if existing:
                logger.info(f"Deployment for {model_name} already exists — ensuring state is WARMING")
                set_state(model_name, ModelState.WARMING)
                return True
        except ApiException as e:
            if e.status != 404:
                raise

        # Create deployment
        deployment = _build_deployment(model_name, spec)
        try:
            await asyncio.to_thread(
                apps_v1.create_namespaced_deployment, namespace=NAMESPACE, body=deployment
            )
            logger.info(f"Deployment created for {model_name} — state: warming")
        except ApiException as e:
            if e.status != 409:  # 409 = another request just created it, fine
                raise

        # Create service so gateway can route to this model
        service = _build_service(model_name)
        try:
            await asyncio.to_thread(
                v1.create_namespaced_service, namespace=NAMESPACE, body=service
            )
            logger.info(f"Service created for {model_name}")
        except ApiException as e:
            if e.status != 409:  # 409 = already exists, fine
                logger.warning(f"Service creation failed for {model_name}: {e}")

        set_state(model_name, ModelState.WARMING)
        return True

    except ModelUnavailable:
        raise
    except Exception as e:
        logger.error(f"spin_up failed for {model_name}: {e}")
        set_state(model_name, ModelState.COLD)
        return False


async def scale_to_zero(model_name: str) -> None:
    """
    Delete the model deployment — scales to absolute zero.

    The service stays. A new one would get a new IP address, and cluster DNS keeps
    returning the old one for up to 30 seconds, so a model that is started again
    soon after it stopped would be unreachable.
    """
    try:
        _load_kube_config()
        apps_v1 = client.AppsV1Api()

        # Delete deployment
        await asyncio.to_thread(
            apps_v1.delete_namespaced_deployment,
            name=f"peag-{model_name}",
            namespace=NAMESPACE,
            body=client.V1DeleteOptions(propagation_policy="Foreground"),
        )
        logger.info(f"Deployment deleted for {model_name} — state: cold")

        set_state(model_name, ModelState.COLD)

    except ApiException as e:
        if e.status == 404:
            logger.info(f"Deployment for {model_name} already gone")
            set_state(model_name, ModelState.COLD)
        else:
            logger.error(f"scale_to_zero failed for {model_name}: {e}")


def _quantity(requests: dict, limits: dict, resource: str) -> str:
    return str(requests.get(resource) or limits.get(resource) or "?")


def _explain_unschedulable(model_name: str, pod, message: str) -> ModelUnavailable:
    """Turn the Kubernetes scheduler's message into something a user can act on."""
    resources = pod.spec.containers[0].resources
    req = (resources.requests if resources else None) or {}
    lim = (resources.limits if resources else None) or {}

    reasons = []
    if "Insufficient memory" in message:
        reasons.append(
            f"not enough free memory (it asks for {_quantity(req, lim, 'memory')}). "
            "Free some memory, or use a smaller model and lower the memory request "
            "in its ModelConfig"
        )
    if "Insufficient nvidia.com/gpu" in message:
        reasons.append(
            "no free GPU that Kubernetes can use. Check the NVIDIA device plugin, "
            "or change its ModelConfig to run on the CPU"
        )
    if "Insufficient cpu" in message:
        reasons.append(
            f"not enough free CPU (it asks for {_quantity(req, lim, 'cpu')}). "
            "Free some CPU, or lower the CPU request in its ModelConfig"
        )
    if not reasons:
        # e.g. taints, node affinity, volume problems: pass on what Kubernetes said
        reasons.append(message.split(" preemption:")[0].strip().rstrip(".") or "no node accepts it")

    # A missing GPU isn't a matter of waiting for room, so that stays an error of its own
    full = "Insufficient memory" in message or "Insufficient cpu" in message
    error = ModelDoesntFit if full and "nvidia.com/gpu" not in message else ModelUnavailable
    return error(f"Model '{model_name}' can't start: {'; '.join(reasons)}.")


def _unschedulable_reason(model_name: str, grace: int) -> ModelUnavailable | None:
    """
    Why Kubernetes can't place the model's pod on any node, or None if it can
    (or if it has been trying for less than `grace` seconds).
    Synchronous — call via asyncio.to_thread.
    """
    _load_kube_config()
    pods = client.CoreV1Api().list_namespaced_pod(
        namespace=NAMESPACE, label_selector=f"app=peag-{model_name}"
    ).items

    reason = None
    for pod in pods:
        if pod.metadata.deletion_timestamp:
            continue
        stuck = next(
            (
                c for c in (pod.status.conditions or [])
                if c.type == "PodScheduled" and c.status == "False" and c.reason == "Unschedulable"
            ),
            None,
        )
        if stuck is None:
            return None  # this pod has a node, so the model is on its way
        age = (datetime.now(timezone.utc) - stuck.last_transition_time).total_seconds()
        if age < grace:
            return None
        reason = _explain_unschedulable(model_name, pod, stuck.message or "")
    return reason


async def stop_if_unschedulable(
    model_name: str, grace: int = UNSCHEDULABLE_GRACE_SECONDS
) -> ModelUnavailable | None:
    """
    If the model's pod can't be placed on any node, remove it and return the reason.

    Removing it matters: a pod left Pending would grab memory later, when nobody
    is waiting for it, and would keep the resource requests it was created with
    even after the ModelConfig is fixed. The next request starts a fresh one.
    """
    reason = await asyncio.to_thread(_unschedulable_reason, model_name, grace)
    if reason:
        logger.warning(reason)
        _last_failure[model_name] = (time.monotonic(), reason)
        await scale_to_zero(model_name)
    return reason


def didnt_fit_recently(model_name: str, seconds: int = 300) -> bool:
    """Whether there was no room for the model when it was last started, not long ago."""
    failed_at, reason = _last_failure.get(model_name, (0.0, None))
    return isinstance(reason, ModelDoesntFit) and time.monotonic() - failed_at < seconds


async def check_startup(model_name: str) -> bool:
    """
    Check once on a model that is starting. Returns True (and marks it warm) when
    it is ready, False while it is still starting.
    Raises ModelUnavailable if it is not going to start.
    """
    def _ready() -> bool:
        _load_kube_config()
        dep = client.AppsV1Api().read_namespaced_deployment(
            name=f"peag-{model_name}", namespace=NAMESPACE
        )
        return (dep.status.ready_replicas or 0) >= 1

    try:
        if await asyncio.to_thread(_ready):
            set_state(model_name, ModelState.WARM)
            logger.info(f"{model_name} is warm and ready")
            return True
        reason = await stop_if_unschedulable(model_name)
    except ApiException as e:
        if e.status == 404:
            set_state(model_name, ModelState.COLD)
            failed_at, reason = _last_failure.get(model_name, (0.0, None))
            if reason and time.monotonic() - failed_at < 15:
                raise reason  # another request just found out why
            # Otherwise it was removed by `peag set-model` or by hand
            raise ModelUnavailable(
                f"Model '{model_name}' was stopped while it was starting. Try again."
            )
        logger.warning(f"Could not check on {model_name}, will retry: {e.status} {e.reason}")
        return False
    except Exception as e:  # e.g. the API server is briefly unreachable
        logger.warning(f"Could not check on {model_name}, will retry: {e}")
        return False

    if reason:
        raise reason
    return False


async def wait_until_warm(model_name: str, timeout: int = 900) -> bool:
    """
    Poll until the model deployment is Ready, or timeout.
    Returns True if warm, False if timed out.
    Raises ModelUnavailable as soon as it is clear the model can't start.
    """
    for _ in range(timeout // 5):
        await asyncio.sleep(5)
        if await check_startup(model_name):
            return True

    logger.warning(f"{model_name} did not become ready within {timeout}s")
    return False


def running_instead(tier: str) -> str | None:
    """
    A tier that is running or starting and can answer instead of this one: the nearest
    above it, or else the nearest below. Reads the ModelConfigs, so call it in a thread.
    """
    try:
        return stand_in(tier, ladder(list_model_configs()))
    except ModelUnavailable:
        return None


async def ensure_warm_or_running(tier: str) -> str:
    """
    For a model that PEAG picked itself: start it and wait for it, like ensure_warm().
    If there is no room for it while another tier is running, that one is used
    instead. Returns the tier to use. Raises ModelUnavailable on failure.
    """
    if get_state(tier) == ModelState.COLD and didnt_fit_recently(tier):
        other = await asyncio.to_thread(running_instead, tier)
        if other:
            logger.info(f"No room for {tier} → {other}")
            tier = other
    try:
        await ensure_warm(tier)
        return tier
    except ModelDoesntFit:
        other = await asyncio.to_thread(running_instead, tier)
        if not other:
            raise
        logger.info(f"No room for {tier} → {other}")
        await ensure_warm(other)
        return other


async def was_stopped(model_name: str) -> bool:
    """
    Whether the model's deployment is gone or being deleted: the model was stopped
    (by the idle watcher or `peag set-model`), not broken. False if it can't be told.
    """
    def _read():
        _load_kube_config()
        return client.AppsV1Api().read_namespaced_deployment(
            name=f"peag-{model_name}", namespace=NAMESPACE
        )

    try:
        deployment = await asyncio.to_thread(_read)
    except ApiException as e:
        return e.status == 404
    except Exception as e:
        logger.warning(f"Could not check whether {model_name} was stopped: {e}")
        return False
    return bool(deployment.metadata.deletion_timestamp)


async def restart_if_stopped(model_name: str) -> None:
    """
    Make sure a model that couldn't be reached is really running, whatever its
    recorded state says: `peag set-model` removes the pod without telling the
    gateway, and the idle watcher only notices on its next round.
    Raises ModelUnavailable on failure.
    """
    set_state(model_name, ModelState.COLD)
    await ensure_warm(model_name)


async def ensure_warm(model_name: str) -> None:
    """Start the model if needed and wait for it. Raises ModelUnavailable on failure."""
    state = get_state(model_name)
    if state == ModelState.WARM:
        return
    with using(model_name):
        if state == ModelState.COLD and not await spin_up(model_name):
            raise ModelUnavailable(f"Model '{model_name}' could not be started. See the gateway logs.")
        if not await wait_until_warm(model_name):
            raise ModelUnavailable(f"Model '{model_name}' did not become ready in time. Try again shortly.")


async def make_room_for(tier: str, only_below: bool = True) -> bool:
    """
    Stop the running tiers below this one (or, with only_below False, all the others)
    that no request is using, and wait until they are gone, so that this one has the
    memory to start. For a request that was moved up because a smaller model's answer
    was wrong, and for calibrating a tier. Returns True if any stopped.
    """
    failed_at = _room_in_vain.get(tier)
    if failed_at and time.monotonic() - failed_at < ROOM_IN_VAIN_SECONDS:
        return False
    try:
        tiers = await asyncio.to_thread(lambda: ladder(list_model_configs()))
    except ModelUnavailable:
        return False
    me = next((t for t in tiers if t.name == tier), None)
    if not me:
        return False
    idle = [
        t.name for t in tiers
        if (t.level < me.level or not only_below) and t.name != tier
        and get_state(t.name) != ModelState.COLD and not in_use(t.name)
    ]
    for name in idle:
        logger.info(f"Stopping {name}, which no request is using, to make room for {tier}")
        await scale_to_zero(name)
    for name in idle:
        await _wait_until_gone(name)
    if idle:
        _last_failure.pop(tier, None)
    return bool(idle)


def room_in_vain(tier: str) -> None:
    """Note that the tier didn't fit even after the tiers below it were stopped."""
    logger.warning(f"There is no room for {tier} even with the smaller models stopped")
    _room_in_vain[tier] = time.monotonic()


async def _wait_until_gone(model_name: str, timeout: int = 60) -> None:
    """Wait until the model's deployment, and so its pod, is gone."""
    apps_v1 = client.AppsV1Api()
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            await asyncio.to_thread(
                apps_v1.read_namespaced_deployment, name=f"peag-{model_name}", namespace=NAMESPACE
            )
        except ApiException as e:
            if e.status == 404:
                return
        except Exception as e:
            logger.warning(f"Could not check whether {model_name} has stopped: {e}")
        await asyncio.sleep(1)
    logger.warning(f"{model_name} is still stopping after {timeout}s")
