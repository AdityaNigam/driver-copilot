#!/usr/bin/env bash
# Build from source and deploy to Cloud Run. Usage:  PROJECT_ID=... MODEL=... ./scripts/deploy.sh
set -euo pipefail
: "${PROJECT_ID:?}" ; : "${MODEL:?}"
REGION="${REGION:-europe-west2}"
gcloud run deploy driver-copilot --source . --region "$REGION" \
  --service-account "copilot-run@${PROJECT_ID}.iam.gserviceaccount.com" \
  --set-env-vars "PROJECT_ID=${PROJECT_ID},MODEL=${MODEL}" \
  --memory 1Gi --allow-unauthenticated
