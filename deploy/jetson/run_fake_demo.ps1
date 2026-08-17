param(
    [int]$Port = 5000
)

$ErrorActionPreference = "Stop"
$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Python = Join-Path $ProjectDir ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "프로젝트 .venv를 찾을 수 없습니다."
}
Set-Location -LiteralPath $ProjectDir
& $Python -B -X utf8 -m cosmetic.runtime.server --backend fake-normal --host 127.0.0.1 --port $Port
