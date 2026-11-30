$ErrorActionPreference = 'Stop'

# Resolve the MandiMitra v2 project root from this script's location.
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$IngestionManifest = Join-Path $ProjectRoot 'data\staging\current_price_sync\ingestion_manifest.csv'

if (-not (Test-Path $Python)) {
    throw "Virtual-environment Python was not found: $Python"
}
if (-not (Test-Path (Join-Path $ProjectRoot 'src\ingestion\sync_current_prices.py'))) {
    throw 'Could not find src\ingestion\sync_current_prices.py. Place this script in the project\scripts folder.'
}

Set-Location $ProjectRoot

Write-Host ''
Write-Host '============================================================' -ForegroundColor Cyan
Write-Host 'MANDIMITRA 2.0 - DAILY DATA UPDATE' -ForegroundColor Cyan
Write-Host '============================================================' -ForegroundColor Cyan
Write-Host "Project: $ProjectRoot"
Write-Host ''

# Stage 1: retrieve missing/recently updated dates.
Write-Host '[1/2] Running daily API ingestion...' -ForegroundColor Cyan
& $Python -m src.ingestion.sync_current_prices
if ($LASTEXITCODE -ne 0) {
    throw "Daily ingestion failed with exit code $LASTEXITCODE. Processing was not started."
}

if (-not (Test-Path $IngestionManifest)) {
    throw "Ingestion manifest was not created: $IngestionManifest"
}

# Find the newest successful ingestion batch. The downloader writes the same
# Source_Run_ID for all dates retrieved during one sync execution.
$SuccessStatuses = @(
    'VALIDATED',
    'VALIDATED_NO_PROJECT_ROWS',
    'NO_RECORDS_CONFIRMED',
    'ZERO_RESPONSE_PREVIOUS_SNAPSHOT_RETAINED',
    'NO_PROJECT_ROWS_PREVIOUS_SNAPSHOT_RETAINED'
)

$ManifestRows = Import-Csv -Path $IngestionManifest
$NewestSuccessfulRow = $ManifestRows |
    Where-Object { $_.Status -in $SuccessStatuses -and $_.Source_Run_ID -and $_.Retrieved_At_UTC } |
    Sort-Object Retrieved_At_UTC |
    Select-Object -Last 1

if ($null -eq $NewestSuccessfulRow) {
    throw 'No successful ingestion batch was found in the ingestion manifest.'
}

$IngestionRunId = $NewestSuccessfulRow.Source_Run_ID
$BatchRows = @($ManifestRows | Where-Object { $_.Source_Run_ID -eq $IngestionRunId })
$BatchSuccessfulRows = @($BatchRows | Where-Object { $_.Status -in $SuccessStatuses })

if ($BatchSuccessfulRows.Count -eq 0) {
    throw "The latest ingestion batch $IngestionRunId has no successful dates."
}

Write-Host "Latest ingestion batch: $IngestionRunId"
Write-Host "Successfully retrieved dates in this batch: $($BatchSuccessfulRows.Count)"
Write-Host ''

# Stage 2: process only dates from this exact ingestion batch.
# This prevents older dates from being rebuilt on every daily run.
Write-Host '[2/2] Building incremental conflict-aware modelling data...' -ForegroundColor Cyan
& $Python -m src.processing.build_incremental_modeling_data --ingestion-run-id $IngestionRunId
if ($LASTEXITCODE -ne 0) {
    throw "Incremental modelling build failed with exit code $LASTEXITCODE."
}

Write-Host ''
Write-Host '============================================================' -ForegroundColor Green
Write-Host 'MANDIMITRA DAILY UPDATE COMPLETED' -ForegroundColor Green
Write-Host '============================================================' -ForegroundColor Green
Write-Host 'The active_daily_market_prices view was rebuilt and validated by the processing module.'
