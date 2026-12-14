#!/usr/bin/env bash
# Build the gateway image and test it: first its code, then that it starts. What is
# tested is what gets published. Needs only Docker: no cluster, no models.
#
#   tests/run.sh             all tests
#   tests/run.sh -k watcher  any pytest arguments
set -euo pipefail
cd "$(dirname "$0")/.."

docker build -q -t peag-gateway:test gateway >/dev/null
docker run --rm -v "$PWD:/repo:ro" -w /repo/tests \
  -e PYTHONPATH=/app -e PYTHONDONTWRITEBYTECODE=1 peag-gateway:test \
  sh -c 'pip install -q --user --disable-pip-version-check --no-warn-script-location \
           -r requirements.txt && exec python -m pytest -p no:cacheprovider --timeout=30 "$@"' pytest "$@"

echo "Starting the image..."
container=$(docker run -d peag-gateway:test)
trap 'docker rm -f "$container" >/dev/null' EXIT
for _ in $(seq 30); do
  if docker exec "$container" python -c \
      'import urllib.request; urllib.request.urlopen("http://localhost:8000/health", timeout=2)' 2>/dev/null; then
    echo "It answers on /health"
    exit 0
  fi
  sleep 1
done
docker logs "$container" 2>&1 | tail -30
echo "It didn't answer on /health within 30 tries" >&2
exit 1
