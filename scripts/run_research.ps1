param(
    [Parameter(Mandatory)]
    [ValidateSet('Api', 'Worker')]
    [string]$Role,
    [ValidateRange(1024, 65535)]
    [int]$Port = 8769,
    [string]$Python = 'python',
    [ValidateSet('zh-CN', 'en')]
    [string]$Language
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$previousPythonPath = $env:PYTHONPATH
$previousLanguage = $env:CKA_LANGUAGE
Push-Location -LiteralPath $project
try {
    $env:PYTHONPATH = Join-Path $project 'src'
    if ($Language) { $env:CKA_LANGUAGE = $Language }
    if ($Role -eq 'Api') {
        $dataDir = if ($env:CKA_DATA_DIR) { $env:CKA_DATA_DIR } else { 'data/rawdata' }
        & $Python -B -m cryptokolagent.interfaces.cli.research --data-dir $dataDir api --port $Port
    } else {
        & $Python -B -m cryptokolagent.interfaces.cli.research worker
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Research $Role exited with code $LASTEXITCODE"
    }
} finally {
    $env:PYTHONPATH = $previousPythonPath
    $env:CKA_LANGUAGE = $previousLanguage
    Pop-Location
}
