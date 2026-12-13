#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p .hydradb/store
if [ ! -f .hydradb/auth-token ]; then
  printf '%s\n' 'local-development-token-32-bytes' > .hydradb/auth-token
  chmod 600 .hydradb/auth-token
fi

if [ "$(uname -s)" = "Linux" ]; then
  chown -R 10001:10001 .hydradb/store .hydradb/auth-token 2>/dev/null || sudo chown -R 10001:10001 .hydradb/store .hydradb/auth-token
fi

if docker ps --format '{{.Names}}' | grep -qx hydradb; then
  echo "HydraDB container already running."
else
  docker rm -f hydradb >/dev/null 2>&1 || true
  docker run -d --name hydradb \
    -p 127.0.0.1:7687:7687 -p 127.0.0.1:8443:8443 -p 127.0.0.1:9090:9090 \
    -v "$PWD/.hydradb/store:/data" \
    -v "$PWD/.hydradb/auth-token:/run/secrets/auth-token:ro" \
    -e CLOUD_PROVIDER=local -e LOCAL_PATH=/data \
    -e GRAPH_NAMESPACE=default -e GRAPH_ID=default \
    -e GRAPH_CELL_ID=cell-0 -e GRAPH_CELLS=cell-0 -e GRAPH_NODE_ID=node-0 \
    -e GRAPH_ADVERTISED_BOLT_ADDR=127.0.0.1:7687 \
    -e GRAPH_BOLT_NODE_ADDRESSES=node-0=127.0.0.1:7687 \
    -e GRAPH_AUTH_TOKEN_FILE=/run/secrets/auth-token -e GRAPH_ALLOW_PLAINTEXT=true \
    ghcr.io/hydra-db/hydradb:latest
fi

for i in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:9090/readyz >/dev/null 2>&1; then
    echo "HydraDB READY on bolt://127.0.0.1:7687"
    exit 0
  fi
  sleep 1
done

echo "HydraDB failed to become ready" >&2
docker logs --tail 30 hydradb >&2
exit 1
