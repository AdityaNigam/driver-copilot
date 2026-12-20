# Run one SQL file in BigQuery (PowerShell has no "<" redirection).
# Usage:  .\scripts\run_sql.ps1 sql\01_tables.sql
param([Parameter(Mandatory = $true)][string]$File)
Get-Content $File -Raw | bq query --use_legacy_sql=false --location=US
