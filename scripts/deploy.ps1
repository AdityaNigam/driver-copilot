# Build from source and deploy to Cloud Run (Windows PowerShell).
# Usage:  $env:PROJECT_ID = "..."; $env:MODEL = "..."; .\scripts\deploy.ps1
$ErrorActionPreference = "Stop"
$REGION = if ($env:REGION) { $env:REGION } else { "europe-west2" }
gcloud run deploy driver-copilot --source . --region $REGION `
  --service-account "copilot-run@$($env:PROJECT_ID).iam.gserviceaccount.com" `
  --set-env-vars "PROJECT_ID=$($env:PROJECT_ID),MODEL=$($env:MODEL)" `
  --memory 1Gi --allow-unauthenticated
