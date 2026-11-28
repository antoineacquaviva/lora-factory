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
    [string]$VmName = "amazonia-vm",
    [string]$Zone = "europe-west9-b",
    [string]$Project = "amazonia-sim",
    [string]$VmHost = "antoine_acquaviva@34.155.70.161",
    [string]$SshKey = "$env:USERPROFILE\.ssh\google_compute_engine",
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

function Invoke-VmSsh([string]$RemoteCmd) {
    if (Get-Command "gcloud" -ErrorAction SilentlyContinue) {
        & gcloud compute ssh $VmName --zone=$Zone --project=$Project --command="$RemoteCmd"
    }
    elseif (Test-Path -LiteralPath $SshKey) {
        & ssh -i "$SshKey" $VmHost "$RemoteCmd"
    }
    else {
        & ssh $VmHost "$RemoteCmd"
    }
}

function Invoke-VmScpUpload([string[]]$LocalPaths, [string]$RemoteTarget) {
    if (Get-Command "gcloud" -ErrorAction SilentlyContinue) {
        & gcloud compute scp --zone=$Zone --project=$Project @LocalPaths "${VmName}:${RemoteTarget}"
    }
    elseif (Test-Path -LiteralPath $SshKey) {
        & scp -i "$SshKey" @LocalPaths "${VmHost}:${RemoteTarget}"
    }
    else {
        & scp @LocalPaths "${VmHost}:${RemoteTarget}"
    }
}

function Invoke-VmScpDownload([string]$RemoteSource, [string]$LocalTarget, [switch]$Recurse) {
    if (Get-Command "gcloud" -ErrorAction SilentlyContinue) {
        $argsList = @("compute", "scp", "--zone=$Zone", "--project=$Project")
        if ($Recurse) { $argsList += "--recurse" }
        $argsList += @("${VmName}:${RemoteSource}", "$LocalTarget")
        & gcloud @argsList
    }
    elseif (Test-Path -LiteralPath $SshKey) {
        $argsList = @("-i", "$SshKey")
        if ($Recurse) { $argsList += "-r" }
        $argsList += @("${VmHost}:${RemoteSource}", "$LocalTarget")
        & scp @argsList
    }
    else {
        $argsList = @()
        if ($Recurse) { $argsList += "-r" }
        $argsList += @("${VmHost}:${RemoteSource}", "$LocalTarget")
        & scp @argsList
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
        $remoteDir = "$RemoteRepo/data/raw/$Filter"
        Write-Host "Creation du dossier distant $remoteDir ..." -ForegroundColor Cyan
        Invoke-VmSsh "mkdir -p $remoteDir"
        Write-Host "Envoi des images de '$SourceDir' vers ${VmName}:$remoteDir ..." -ForegroundColor Cyan
        $files = Get-ChildItem -LiteralPath $SourceDir -File | Where-Object {
            $_.Extension.ToLower() -in @(".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
        }
        if ($files.Count -eq 0) {
            throw "Aucune image (.png/.jpg/.webp/...) trouvee dans '$SourceDir'."
        }
        $paths = $files | ForEach-Object { $_.FullName }
        Invoke-VmScpUpload $paths "${remoteDir}/"
        Write-Host "OK ! $($files.Count) image(s) envoyee(s) dans data/raw/$Filter/" -ForegroundColor Green
    }
}
elseif ($Action -eq "audit") {
    $localOut = Join-Path $OutputBaseDir $Filter
    New-Item -ItemType Directory -Force -Path $localOut | Out-Null
    $localHtml = Join-Path $localOut "audit_report.html"
    Write-Host "Telechargement de audit_report.html ..." -ForegroundColor Cyan
    Invoke-VmScpDownload "$RemoteRepo/runs/$Filter/audit_report.html" "$localHtml"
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
        Write-Host "Rapatriement sur la VM via lora-factory pull puis copie Windows ..." -ForegroundColor Cyan
        $jobArg = if ($JobId) { "--job-id $JobId" } else { "" }
        Invoke-VmSsh "export PATH=`$HOME/.local/bin:`$PATH && cd $RemoteRepo && uv run lora-factory pull specs/$Filter.yaml $jobArg"
        Invoke-VmScpDownload "$RemoteRepo/runs/$Filter/outputs/*" "$localOut\" -Recurse
    }

    Write-Host "OK ! Filtres et images temoins disponibles dans : $localOut" -ForegroundColor Green
    Start-Process explorer.exe $localOut
}
