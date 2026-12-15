#!/usr/bin/env bash
# Deploy the API to Azure Container Apps (Chapter 20).

set -euo pipefail
RG=rag-prod
ENVNAME=rag-env
IMAGE=$1                                   # e.g. acmerag.azurecr.io/rag-api:sha

az containerapp create \
  --name rag-api --resource-group "$RG" --environment "$ENVNAME" \
  --image "$IMAGE" --target-port 8000 --ingress external \
  --cpu 1.0 --memory 2.0Gi --min-replicas 2 --max-replicas 20 \
  --scale-rule-name http --scale-rule-type http --scale-rule-http-concurrency 40 \
  --system-assigned \
  --env-vars RAGLAB_ENV=prod RAGLAB_INDEX_VERSION=v7 RAGLAB_DB__URL=secretref:database-url

# later releases: create a new revision and shift traffic gradually
az containerapp update --name rag-api --resource-group "$RG" --image "$IMAGE"
