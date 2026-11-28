<#
.SYNOPSIS
    Helper Windows 11 pour envoyer tes images sources vers lora-factory (amazonia-vm / GCS)
    et rapatrier la planche audit_report.html ainsi que les filtres .safetensors + samples.

.EXAMPLE
    .\win_sync.ps1 push -Filter mon_filtre
    .\win_sync.ps1 audit -Filter mon_filtre
    .\win_sync.ps1 pull -Filter mon_filtre
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("push", "audit", "pull")]
    [string]$Action,

    [Parameter(Mandatory = $true)]
    [string]$Filter,

    [string]$SourceDir = "C:\Users\antoi\Pictures\Projet Jeu\Lora",
    [string]$OutputBaseDir = "C:\Users\antoi\Pictures\Projet Jeu\Lora_Outputs",
    [string]$VmHost = "antoine_acquaviva@34.155.70.161",
    [string]$RemoteRepo = "~/dev/lora-factory",
    [string]$GcsBucket = "amazonia-sim-runs",
    [string]$JobId = "",
    [switch]$ViaGcs
)

$ErrorActionPreference = "Stop"

function Assert-Tool($Name) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Outil '$Name' introuvable dans le PATH Windows."
    }
}

if ($Action -eq "push") {
    if (-not (Test-Path -LiteralPath $SourceDir)) {
        throw "Dossier source introuvable : $SourceDir"
    }

    if ($ViaGcs) {
        Assert-Tool "gcloud"
        $gcsDest = "gs://$GcsBucket/lora-factory/inbox/$Filter"
        Write-Host "Synchronisation vers $gcsDest ..." -ForegroundColor Cyan
        & gcloud storage rsync --recursive "$SourceDir" "$gcsDest"
        Write-Host "OK ! Dans specs/$Filter.yaml, mets : raw_images_dir: `"$gcsDest`"" -ForegroundColor Green
    }
    else {
        Assert-Tool "ssh"
        Assert-Tool "scp"
        $remoteDir = "$RemoteRepo/data/raw/$Filter"
        Write-Host "Creation du dossier distant $remoteDir ..." -ForegroundColor Cyan
        & ssh $VmHost "mkdir -p $remoteDir"
        Write-Host "Envoi des images de '$SourceDir' vers ${VmHost}:$remoteDir ..." -ForegroundColor Cyan
        $files = Get-ChildItem -LiteralPath $SourceDir -File | Where-Object {
            $_.Extension.ToLower() -in @(".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
        }
        if ($files.Count -eq 0) {
            throw "Aucune image (.png/.jpg/.webp/...) trouvee dans '$SourceDir'."
        }
        $paths = $files | ForEach-Object { $_.FullName }
        & scp @paths "${VmHost}:${remoteDir}/"
        Write-Host "OK ! $($files.Count) image(s) envoyee(s) dans data/raw/$Filter/" -ForegroundColor Green
    }
}
elseif ($Action -eq "audit") {
    Assert-Tool "scp"
    $localOut = Join-Path $OutputBaseDir $Filter
    New-Item -ItemType Directory -Force -Path $localOut | Out-Null
    $localHtml = Join-Path $localOut "audit_report.html"
    Write-Host "Telechargement de audit_report.html ..." -ForegroundColor Cyan
    & scp "${VmHost}:${RemoteRepo}/runs/$Filter/audit_report.html" "$localHtml"
    Write-Host "Ouverture dans le navigateur : $localHtml" -ForegroundColor Green
    Start-Process $localHtml
}
elseif ($Action -eq "pull") {
    $localOut = Join-Path $OutputBaseDir $Filter
    New-Item -ItemType Directory -Force -Path $localOut | Out-Null

    if ($ViaGcs -or (Get-Command "gcloud" -ErrorAction SilentlyContinue)) {
        Assert-Tool "gcloud"
        $baseUri = "gs://$GcsBucket/lora-factory/$Filter/"
        if (-not $JobId) {
            Write-Host "Recherche du dernier job dans $baseUri ..." -ForegroundColor Cyan
            $dirs = (& gcloud storage ls $baseUri) | Where-Object { $_ -match "/$" } | Sort-Object
            if (-not $dirs) {
                throw "Aucun run trouve dans $baseUri"
            }
            $latestUri = $dirs[-1].TrimEnd("/")
        }
        else {
            $latestUri = "gs://$GcsBucket/lora-factory/$Filter/$JobId"
        }
        $gcsOut = "$latestUri/output"
        Write-Host "Telechargement des .safetensors et samples depuis $gcsOut ..." -ForegroundColor Cyan
        & gcloud storage rsync --recursive --exclude ".*optimizer\.pt$" "$gcsOut" "$localOut"
    }
    else {
        Assert-Tool "ssh"
        Assert-Tool "scp"
        Write-Host "Rapatriement sur la VM via lora-factory pull puis copie Windows ..." -ForegroundColor Cyan
        $jobArg = if ($JobId) { "--job-id $JobId" } else { "" }
        & ssh $VmHost "export PATH=`$HOME/.local/bin:`$PATH && cd $RemoteRepo && uv run lora-factory pull specs/$Filter.yaml $jobArg"
        & scp -r "${VmHost}:${RemoteRepo}/runs/$Filter/outputs/*" "$localOut\"
    }

    Write-Host "OK ! Filtres et images temoins disponibles dans : $localOut" -ForegroundColor Green
    Start-Process explorer.exe $localOut
}
