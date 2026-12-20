# One-time Google Cloud setup (Windows PowerShell).
# Usage:  $env:PROJECT_ID = "my-project"; .\scripts\setup.ps1
$ErrorActionPreference = "Stop"
if (-not $env:PROJECT_ID) { throw "Set `$env:PROJECT_ID first" }
gcloud config set project $env:PROJECT_ID

gcloud services enable bigquery.googleapis.com aiplatform.googleapis.com run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com

# BigQuery dataset in the US, next to the public NYC data (BigQuery can't join across locations).
bq --location=US mk -d --description "Driver copilot" "$($env:PROJECT_ID):copilot"

# Least-privilege service account for Cloud Run: read BigQuery, run queries, call Vertex AI. Nothing else.
$SA = "copilot-run@$($env:PROJECT_ID).iam.gserviceaccount.com"
gcloud iam service-accounts create copilot-run --display-name "Driver copilot (Cloud Run)"
foreach ($ROLE in "roles/bigquery.dataViewer", "roles/bigquery.jobUser", "roles/aiplatform.user") {
  gcloud projects add-iam-policy-binding $env:PROJECT_ID --member "serviceAccount:$SA" --role $ROLE --condition=None | Out-Null
}
Write-Host "Done. Service account: $SA"
