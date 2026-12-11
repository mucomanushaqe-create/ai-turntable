# Run on the laptop: copies the player and pi folders to ~/turntable/ on the Raspberry Pi.
# Usage (from 04_script):  .\pi\deploy.ps1                  copy only
#                          .\pi\deploy.ps1 -Restart         copy, then restart the turntable
#                          .\pi\deploy.ps1 -Target pi@192.168.137.111
# Keep this file ASCII only (see hotspot-keepalive.ps1).
param(
    [string]$Target = "pi@turntable.local",
    [switch]$Restart
)
$ErrorActionPreference = "Stop"
function Assert-Ok([string]$step) { if ($LASTEXITCODE -ne 0) { throw "deploy: $step failed" } }

$archive = Join-Path $env:TEMP "turntable.tgz"
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    # Windows' own tar: a GNU tar earlier on PATH (Git Bash) reads "C:\..." as a remote host.
    & "$env:SystemRoot\System32\tar.exe" -czf $archive --exclude=.venv --exclude=.pytest_cache --exclude=__pycache__ --exclude=out --exclude=data player pi
    Assert-Ok "tar"
    scp -q $archive "${Target}:turntable.tgz"
    Assert-Ok "scp"
    ssh $Target "mkdir -p turntable/logs && tar -xzf turntable.tgz -C turntable && rm turntable.tgz && chmod +x turntable/pi/*.sh"
    Assert-Ok "unpack"
    if ($Restart) { ssh $Target "systemctl --user restart turntable.service"; Assert-Ok "restart" }
    "deployed to ${Target}:turntable/"
}
finally {
    Pop-Location
    Remove-Item $archive -ErrorAction SilentlyContinue
}
