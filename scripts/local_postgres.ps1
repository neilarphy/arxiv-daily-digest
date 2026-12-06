param(
    [ValidateSet("start", "stop", "status")]
    [string]$Action = "start",
    [string]$Version = "18.4",
    [int]$Port = 5433,
    [string]$Home_ = (Join-Path $env:LOCALAPPDATA "arxiv-daily-digest\pg")
)

$ErrorActionPreference = "Stop"
$Bin = Join-Path $Home_ "pgsql\bin"
$Data = Join-Path $Home_ "data"
$Log = Join-Path $Home_ "postgres.log"

if (-not (Test-Path (Join-Path $Bin "pg_ctl.exe"))) {
    New-Item -ItemType Directory -Force $Home_ | Out-Null
    $Zip = Join-Path $Home_ "pgsql.zip"
    $Url = "https://get.enterprisedb.com/postgresql/postgresql-$Version-1-windows-x64-binaries.zip"
    Write-Host "Downloading $Url"
    Invoke-WebRequest $Url -OutFile $Zip
    Expand-Archive $Zip -DestinationPath $Home_ -Force
    Remove-Item $Zip
}

if (-not (Test-Path (Join-Path $Data "PG_VERSION"))) {
    & (Join-Path $Bin "initdb.exe") -D $Data -U digest -A trust -E UTF8 --locale=C | Out-Null
}

switch ($Action) {
    "start" {
        $ctl = @("-D", "`"$Data`"", "-l", "`"$Log`"", "-o", "`"-p $Port -c max_connections=200`"", "-w", "start")
        $process = Start-Process (Join-Path $Bin "pg_ctl.exe") -ArgumentList $ctl -WindowStyle Hidden -PassThru
        $process.WaitForExit()
        $exists = & (Join-Path $Bin "psql.exe") -p $Port -U digest -d postgres -tAc "select 1 from pg_database where datname = 'digest'"
        if ($exists -ne "1") {
            & (Join-Path $Bin "createdb.exe") -p $Port -U digest digest
        }
        Write-Host "DATABASE_URL=postgresql+psycopg://digest@localhost:$Port/digest"
    }
    "stop" { & (Join-Path $Bin "pg_ctl.exe") -D $Data -m fast stop }
    "status" { & (Join-Path $Bin "pg_ctl.exe") -D $Data status }
}
