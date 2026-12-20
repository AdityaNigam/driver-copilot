#!/usr/bin/env bash
# One-time Google Cloud setup. Usage:  PROJECT_ID=my-project ./scripts/setup.sh
set -euo pipefail
: "${PROJECT_ID:?Set PROJECT_ID}"
gcloud config set project "$PROJECT_ID"

gcloud services enable bigquery.googleapis.com aiplatform.googleapis.com \
  run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com

# BigQuery dataset in the US, next to the public NYC data (BigQuery can't join across locations).
bq --location=US mk -d --description "Driver copilot" "${PROJECT_ID}:copilot" || echo "dataset exists"

# Least-privilege service account for Cloud Run: read BigQuery, run queries, call Vertex AI. Nothing else.
SA="copilot-run@${PROJECT_ID}.iam.gserviceaccount.com"
gcloud iam service-accounts create copilot-run --display-name "Driver copilot (Cloud Run)" || echo "SA exists"
for ROLE in roles/bigquery.dataViewer roles/bigquery.jobUser roles/aiplatform.user; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:${SA}" --role "$ROLE" --condition=None >/dev/null
done
echo "Done. Service account: ${SA}"
