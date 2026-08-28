param(
    [string]$Python = "python",
    [int]$Port = 8501
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
& $Python -m raman_solver gui --port $Port
exit $LASTEXITCODE
