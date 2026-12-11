# Run on the laptop: turns the Windows mobile hotspot back on whenever Windows turns it off.
# Ctrl+C stops it.
# Why: each time the laptop's own Wi-Fi (the university network) reconnects, Windows drops the hotspot.
# It only switches the hotspot on. It never changes its name or password, and never touches the
# laptop's own Wi-Fi connection.
# Usage:  powershell -ExecutionPolicy Bypass -File .\pi\hotspot-keepalive.ps1
#
# Each check runs in a fresh child process that is killed on timeout: while the Wi-Fi is
# reconnecting, the Windows hotspot API may never return, and that froze a long-lived process.
#
# Keep this file ASCII only. Windows PowerShell 5.1 reads a UTF-8 file without a BOM as ANSI,
# and non-ASCII comments then swallow the code lines after them.
param([int]$Seconds = 15, [int]$TimeoutSeconds = 30, [switch]$Once)

if ($Once) {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    [Windows.Networking.Connectivity.NetworkInformation, Windows.Networking.Connectivity, ContentType = WindowsRuntime] | Out-Null
    [Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager, Windows.Networking.NetworkOperators, ContentType = WindowsRuntime] | Out-Null
    $upstream = [Windows.Networking.Connectivity.NetworkInformation]::GetInternetConnectionProfile()
    if (-not $upstream) { return }       # the laptop itself is offline: no hotspot possible, try next round
    $hotspot = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager]::CreateFromConnectionProfile($upstream)
    if ($hotspot.TetheringOperationalState -ne 'Off') { return }
    $asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
            $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
            $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
    $type = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringOperationResult]
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($hotspot.StartTetheringAsync()))
    $task.Wait() | Out-Null
    "$(Get-Date -Format HH:mm:ss) hotspot was off, start: $($task.Result.Status)"
    return
}

"hotspot-keepalive: checking every $Seconds s"
while ($true) {
    # A separate process, not a job: a process stuck inside the Windows call can always be killed.
    $child = Start-Process powershell -NoNewWindow -PassThru -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"", '-Once')
    if (-not $child.WaitForExit($TimeoutSeconds * 1000)) {
        $child.Kill()
        "$(Get-Date -Format HH:mm:ss) no answer in $TimeoutSeconds s, will retry"
    }
    Start-Sleep -Seconds $Seconds
}
