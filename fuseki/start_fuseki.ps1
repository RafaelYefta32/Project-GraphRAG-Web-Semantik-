<#
.SYNOPSIS
    Menjalankan server Apache Jena Fuseki lokal dengan penyimpanan persisten
    (TDB2 untuk Fuseki 4.x/5.x, atau otomatis TDB1 untuk Fuseki 2.x) dan fitur
    Federated Query (arq:serviceAllowed / arq:httpServiceAllowed).

.EXAMPLE
    .\fuseki\start_fuseki.ps1 -FusekiHome "D:\apache-jena\apache-jena-fuseki-5.3.0"
.EXAMPLE
    .\fuseki\start_fuseki.ps1 -FusekiHome "D:\apache-jena\apache-jena-fuseki-2.4.1"
#>

param(
    [string]$FusekiHome = $env:FUSEKI_HOME,
    [int]$Port = 3030,
    [string]$ConfigFile = ""
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DbDir = Join-Path $ProjectRoot "fuseki\databases"

# Pastikan direktori database persisten tersedia di Drive proyek
if (-not (Test-Path $DbDir)) {
    New-Item -ItemType Directory -Path $DbDir -Force | Out-Null
}

# Cari lokasi fuseki-server.jar (diprioritaskan agar path absolut tidak gagal di CWD proyek)
$ServerJar = $null
$ServerBat = $null
$ResolvedHome = $null

if ($FusekiHome) {
    if (-not (Test-Path $FusekiHome)) {
        Write-Error "Folder FusekiHome tidak ditemukan: $FusekiHome"
    }
    $ResolvedHome = (Resolve-Path $FusekiHome).Path
    $candJar = Join-Path $ResolvedHome "fuseki-server.jar"
    $candBat = Join-Path $ResolvedHome "fuseki-server.bat"
    if (Test-Path $candJar) { $ServerJar = $candJar }
    if (Test-Path $candBat) { $ServerBat = $candBat }
}

if (-not $ServerJar -and -not $ServerBat) {
    $cmd = Get-Command "fuseki-server.bat" -ErrorAction SilentlyContinue
    if ($cmd) {
        $ServerBat = $cmd.Source
        $ResolvedHome = Split-Path $ServerBat -Parent
        $candJar = Join-Path $ResolvedHome "fuseki-server.jar"
        if (Test-Path $candJar) { $ServerJar = $candJar }
    }
}

if (-not $ServerJar -and -not $ServerBat) {
    Write-Host ""
    Write-Host "[INFO] Apache Jena Fuseki belum ditemukan." -ForegroundColor Yellow
    Write-Host "1. Unduh dari: https://jena.apache.org/download/ (pilih apache-jena-fuseki-x.x.x.zip)"
    Write-Host "2. Ekstrak ke Drive D, misalnya: D:\apache-jena\apache-jena-fuseki-5.3.0"
    Write-Host "3. Jalankan kembali perintah ini:"
    Write-Host '   .\fuseki\start_fuseki.ps1 -FusekiHome "D:\apache-jena\apache-jena-fuseki-5.3.0"' -ForegroundColor Cyan
    exit 1
}

# Auto-detect Fuseki versi lama (2.x / 3.0-3.12) vs modern (4.x / 5.x)
$IsLegacyFuseki = $ResolvedHome -match 'fuseki-(2\.|3\.([0-9]|1[0-2])\b)'
if ($ConfigFile) {
    $ConfigPath = (Resolve-Path $ConfigFile).Path
    $EngineLabel = "Custom Config"
    $DbSubDir = "konservasi"
}
elseif ($IsLegacyFuseki) {
    $ConfigPath = Join-Path $ProjectRoot "fuseki\config_fuseki2.ttl"
    $EngineLabel = "TDB1 Persisten (Fuseki 2.x/3.x Legacy Mode)"
    $DbSubDir = "konservasi_tdb1"
}
else {
    $ConfigPath = Join-Path $ProjectRoot "fuseki\config.ttl"
    $EngineLabel = "TDB2 Persisten (Fuseki 4.x/5.x)"
    $DbSubDir = "konservasi"
}

if (-not (Test-Path $ConfigPath)) {
    Write-Error "File konfigurasi tidak ditemukan: $ConfigPath"
}

# Set FUSEKI_HOME (agar Web UI /webapp ditemukan) & FUSEKI_BASE (folder log/run di dalam proyek)
$env:FUSEKI_HOME = $ResolvedHome
$env:FUSEKI_BASE = Join-Path $ProjectRoot "fuseki\run"
if (-not (Test-Path $env:FUSEKI_BASE)) {
    New-Item -ItemType Directory -Path $env:FUSEKI_BASE -Force | Out-Null
}

# Pastikan folder TDB tersedia (diperlukan oleh Fuseki 2.x)
$FullDbPath = Join-Path $DbDir $DbSubDir
if (-not (Test-Path $FullDbPath)) {
    New-Item -ItemType Directory -Path $FullDbPath -Force | Out-Null
}

$UserAgent = "KonservasiGraphRAG-Fuseki/1.0"

Write-Host "=================================================================" -ForegroundColor Green
Write-Host " APACHE JENA FUSEKI - TAHAP 3 (PERSISTEN + FEDERATED QUERY)      " -ForegroundColor Green
Write-Host "=================================================================" -ForegroundColor Green
Write-Host "Fuseki Home  : $ResolvedHome"
Write-Host "Storage Mode : $EngineLabel"
Write-Host "Project Root : $ProjectRoot"
Write-Host "Config TTL   : $ConfigPath"
Write-Host "DB Folder    : $FullDbPath"
Write-Host "Web UI       : http://localhost:$Port/"
Write-Host "SPARQL URL   : http://localhost:$Port/konservasi/sparql"
Write-Host "Data GSP URL : http://localhost:$Port/konservasi/data?default"
if ($IsLegacyFuseki) {
    Write-Host "[CATATAN] Terdeteksi Fuseki versi lama (2.x/3.x), memakai config_fuseki2.ttl (TDB1)." -ForegroundColor Yellow
    Write-Host "          Jika nanti SERVICE <https://...> kena error SSL/TLS, disarankan upgrade ke Fuseki 4.10/5.x + Java 17." -ForegroundColor Yellow
}
Write-Host "Tekan Ctrl+C untuk menghentikan server."
Write-Host ""

Push-Location $ProjectRoot
try {
    if ($ServerJar) {
        & java -Xmx1G "-Dhttp.agent=$UserAgent" -jar $ServerJar --port=$Port --config="$ConfigPath"
    }
    else {
        # Fallback jika hanya ada fuseki-server.bat (jalankan dari direktori FusekiHome agar jar terbaca)
        Push-Location $ResolvedHome
        try {
            $env:JVM_ARGS = "-Xmx1G -Dhttp.agent=$UserAgent"
            & $ServerBat --port=$Port --config="$ConfigPath"
        }
        finally {
            Pop-Location
        }
    }
}
finally {
    Pop-Location
}
