#!/usr/bin/env bash
# Wdrożenie API: helm upgrade -> rollout status -> smoke test, przy błędzie rollout undo
# Użycie: deploy/scripts/deploy.sh <tag-obrazu>
set -euo pipefail

IMAGE_TAG="${1:?usage: deploy.sh <image-tag>}"
RELEASE="${RELEASE:-ids-api}"
NAMESPACE="${NAMESPACE:-mlops}"
CHART="${CHART:-deploy/helm/ids-api}"
IMAGE_REPO="${IMAGE_REPO:-ghcr.io/mduliniec/projekt_mlops-api}"
PULL_POLICY="${PULL_POLICY:-IfNotPresent}"
SAMPLE_FILE="${SAMPLE_FILE:-api/tests/sample_flow.json}"
TIMEOUT="${TIMEOUT:-120s}"
LOCAL_PORT="${LOCAL_PORT:-18080}"

PF_PID=""

cleanup() {
  if [[ -n "$PF_PID" ]]; then
    kill "$PF_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

rollback() {
  echo "::error::Deployment of tag '$IMAGE_TAG' failed: $1. Rolling back."
  kubectl -n "$NAMESPACE" rollout undo "deployment/$RELEASE"
  kubectl -n "$NAMESPACE" rollout status "deployment/$RELEASE" --timeout="$TIMEOUT"
  echo "Rollback finished. Current revision:"
  kubectl -n "$NAMESPACE" rollout history "deployment/$RELEASE" | tail -n 2
  exit 1
}

smoke_test() {
  # Port-forward działa wszędzie, gdzie jest kubectl (lokalnie i w CI), bez zależności od ingressu
  kubectl -n "$NAMESPACE" port-forward "service/$RELEASE" "$LOCAL_PORT:80" >/dev/null 2>&1 &
  PF_PID=$!

  local base="http://127.0.0.1:$LOCAL_PORT"
  for _ in $(seq 1 15); do
    curl -fsS "$base/health" >/dev/null 2>&1 && break
    sleep 2
  done

  local response

  echo "GET /health"
  response=$(curl -fsS "$base/health") || return 1
  echo "  $response"
  [[ "$response" == *'"ok"'* ]] || return 1

  echo "POST /predict"
  response=$(curl -fsS -X POST -H "Content-Type: application/json" \
    -d @"$SAMPLE_FILE" "$base/predict") || return 1
  echo "  $response"
  [[ "$response" == *'"label"'* ]] || return 1
}

echo "Deploying $IMAGE_REPO:$IMAGE_TAG to $NAMESPACE/$RELEASE"
helm upgrade --install "$RELEASE" "$CHART" -n "$NAMESPACE" --create-namespace \
  --set image.repository="$IMAGE_REPO" \
  --set image.tag="$IMAGE_TAG" \
  --set image.pullPolicy="$PULL_POLICY"

echo "Waiting for rollout (timeout $TIMEOUT)"
kubectl -n "$NAMESPACE" rollout status "deployment/$RELEASE" --timeout="$TIMEOUT" \
  || rollback "rollout did not finish"

echo "Running smoke test"
smoke_test || rollback "smoke test failed"

echo "Deployment of tag '$IMAGE_TAG' succeeded."
