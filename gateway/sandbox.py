"""
Sandboxed Python execution for the code_runner tool.

Each run is a throwaway pod in the `peag-sandbox` namespace
(k8s/sandbox/sandbox.yaml), never a process inside the gateway:

  - no secrets, no environment from the gateway, no service-account token
  - non-root, read-only root filesystem, all capabilities dropped, seccomp on
  - CPU/memory limits, a 64Mi scratch /tmp, a 10s execution limit
  - a NetworkPolicy denying all ingress and egress (enforced on k3s; the
    CNI must support NetworkPolicy)
  - the namespace enforces the Pod Security "restricted" profile and a
    ResourceQuota caps how many sandboxes run at once
"""

import asyncio
import logging
import os
import time

from kubernetes import client, config as kube_config
from kubernetes.client.rest import ApiException

logger = logging.getLogger(__name__)

SANDBOX_NAMESPACE = os.getenv("PEAG_SANDBOX_NAMESPACE", "peag-sandbox")
SANDBOX_IMAGE = os.getenv("PEAG_SANDBOX_IMAGE", "python:3.12-slim")
EXEC_TIMEOUT_S = 10          # wall-clock limit for the user's code
START_TIMEOUT_S = 120        # scheduling + image pull before code starts
MAX_OUTPUT_BYTES = 10_000


def _core_api() -> client.CoreV1Api:
    try:
        kube_config.load_incluster_config()
    except Exception:
        kube_config.load_kube_config()
    return client.CoreV1Api()


def _pod_manifest(code: str) -> client.V1Pod:
    return client.V1Pod(
        metadata=client.V1ObjectMeta(
            generate_name="code-run-",
            labels={"app": "peag-sandbox"},
        ),
        spec=client.V1PodSpec(
            restart_policy="Never",
            automount_service_account_token=False,
            enable_service_links=False,      # no service env vars
            active_deadline_seconds=START_TIMEOUT_S + EXEC_TIMEOUT_S + 30,
            security_context=client.V1PodSecurityContext(
                run_as_non_root=True,
                run_as_user=65534,
                run_as_group=65534,
                seccomp_profile=client.V1SeccompProfile(type="RuntimeDefault"),
            ),
            containers=[
                client.V1Container(
                    name="python",
                    image=SANDBOX_IMAGE,
                    image_pull_policy="IfNotPresent",
                    # timeout(1) exits 124 when it has to kill the program.
                    command=["timeout", str(EXEC_TIMEOUT_S), "python3", "-I", "-c", code],
                    env=[client.V1EnvVar(name="HOME", value="/tmp")],
                    resources=client.V1ResourceRequirements(
                        requests={"cpu": "50m", "memory": "64Mi"},
                        limits={"cpu": "500m", "memory": "256Mi", "ephemeral-storage": "100Mi"},
                    ),
                    security_context=client.V1SecurityContext(
                        allow_privilege_escalation=False,
                        read_only_root_filesystem=True,
                        capabilities=client.V1Capabilities(drop=["ALL"]),
                    ),
                    volume_mounts=[client.V1VolumeMount(name="tmp", mount_path="/tmp")],
                )
            ],
            volumes=[
                client.V1Volume(
                    name="tmp",
                    empty_dir=client.V1EmptyDirVolumeSource(size_limit="64Mi"),
                )
            ],
        ),
    )


def _run_blocking(code: str) -> str:
    api = _core_api()
    try:
        pod = api.create_namespaced_pod(SANDBOX_NAMESPACE, _pod_manifest(code))
    except ApiException as e:
        if e.status == 403 and "exceeded quota" in (e.body or ""):
            return "Code execution unavailable: too many sandboxes running. Try again shortly."
        logger.error(f"Sandbox pod creation failed: {e.status} {e.reason}")
        return f"Code execution failed: could not start sandbox ({e.reason})."

    name = pod.metadata.name
    try:
        deadline = time.monotonic() + START_TIMEOUT_S + EXEC_TIMEOUT_S
        status = None
        while time.monotonic() < deadline:
            status = api.read_namespaced_pod_status(name, SANDBOX_NAMESPACE).status
            if status.phase in ("Succeeded", "Failed"):
                break
            time.sleep(0.5)
        else:
            reason = _waiting_reason(status)
            return f"Code execution failed: sandbox did not finish in time{reason}."

        exit_code = _exit_code(status)
        try:
            # Read the raw body: the client's own decoding returns str(bytes),
            # i.e. "b'...'", for this endpoint.
            resp = api.read_namespaced_pod_log(
                name, SANDBOX_NAMESPACE, limit_bytes=MAX_OUTPUT_BYTES,
                _preload_content=False,
            )
            logs = resp.data.decode("utf-8", errors="replace")
        except ApiException:
            logs = ""

        if exit_code == 124:
            return f"Code execution timed out ({EXEC_TIMEOUT_S} second limit)." + (
                f"\nPartial output:\n{logs}" if logs else ""
            )
        if exit_code == 137:
            return "Code execution was killed (memory limit of 256Mi exceeded)."
        if exit_code not in (0, None):
            return f"Code exited with status {exit_code}.\nOutput:\n{logs}"
        return f"Output:\n{logs}" if logs else "Code ran successfully with no output."
    finally:
        try:
            api.delete_namespaced_pod(name, SANDBOX_NAMESPACE, grace_period_seconds=0)
        except ApiException as e:
            if e.status != 404:
                logger.warning(f"Could not delete sandbox pod {name}: {e.reason}")


def _exit_code(status) -> int | None:
    for cs in (status.container_statuses or []):
        if cs.state and cs.state.terminated:
            return cs.state.terminated.exit_code
    return None


def _waiting_reason(status) -> str:
    for cs in ((status.container_statuses if status else None) or []):
        if cs.state and cs.state.waiting and cs.state.waiting.reason:
            return f" ({cs.state.waiting.reason})"
    return ""


async def run_python(code: str) -> str:
    """Run Python code in an isolated pod and return its combined output."""
    if not code:
        return "No code provided."
    try:
        return await asyncio.to_thread(_run_blocking, code)
    except Exception as e:
        logger.error(f"Sandbox error: {e}")
        return f"Code execution failed: {e}"
