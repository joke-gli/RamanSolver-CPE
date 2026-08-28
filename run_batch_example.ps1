param(
    [string]$Python = "python",
    [int]$Workers = 2
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
& $Python -m raman_solver batch `
    --config configs\default.toml `
    --input examples\pumps_example.csv `
    --output outputs\example_dataset.csv `
    --backend cpu `
    --workers $Workers
exit $LASTEXITCODE
