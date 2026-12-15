#!/usr/bin/env bash
# Deploy the API to Google Cloud Run (Chapter 20).

set -euo pipefail
IMAGE=$1                                   # e.g. us-docker.pkg.dev/acme/rag/rag-api:sha
REGION=us-central1

gcloud run deploy rag-api \
  --image "$IMAGE" --region "$REGION" \
  --cpu 2 --memory 2Gi --concurrency 40 \
  --min-instances 2 --max-instances 50 \
  --service-account rag-api@acme-rag.iam.gserviceaccount.com \
  --set-env-vars RAGLAB_ENV=prod,RAGLAB_INDEX_VERSION=v7 \
  --set-secrets RAGLAB_DB__URL=database-url:latest \
  --no-allow-unauthenticated \
  --no-traffic --tag canary

# send 10 percent of traffic to the new revision, keep the rest on the current one
gcloud run services update-traffic rag-api --region "$REGION" --to-tags canary=10
