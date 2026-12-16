# 启动编辑器、等窗口出现、抓取窗口自身图像（PrintWindow，被遮挡也能抓）、退出。
# 用法: powershell -ExecutionPolicy Bypass -File scripts\shoot.ps1 -Out shot.png [-Wait 6] [-WinW 1440] [-WinH 860]
param(
    [string]$Out = "shot.png",
    [int]$Wait = 6,
    [int]$WinW = 1440,
    [int]$WinH = 860,
    [int]$MouseX = -1,
    [int]$MouseY = -1
)

Add-Type -ReferencedAssemblies System.Drawing -Path (Join-Path $PSScriptRoot "cap32.cs")

$exe = Join-Path $PSScriptRoot "..\target\debug\fantasy-planet-editor.exe"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

$proc = Start-Process -FilePath $exe -RedirectStandardOutput "$root\run.out" -RedirectStandardError "$root\run.err" -PassThru
Start-Sleep -Seconds $Wait

$target = $null
for ($i = 0; $i -lt 20; $i++) {
    $live = Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
    if (-not $live) { break }
    $live.Refresh()
    if ($live.MainWindowHandle -ne [IntPtr]::Zero) { $target = $live; break }
    Start-Sleep -Milliseconds 250
}

if (-not $target) {
    "NO WINDOW (exited=$($proc.HasExited))"
    Get-Content "$root\run.err" -Encoding utf8 -ErrorAction SilentlyContinue | Select-Object -First 25
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    exit 1
}

[Cap32]::SendToBottom($target.MainWindowHandle)
[Cap32]::Shoot($target.MainWindowHandle, $WinW, $WinH, (Join-Path $root $Out), $MouseX, $MouseY)
Start-Sleep -Milliseconds 200
Stop-Process -Id $target.Id -Force
Get-Content "$root\run.out" -Encoding utf8 -ErrorAction SilentlyContinue |
    Where-Object { $_ -like "[[]drag[]]*" -or $_ -like "[[]middle[]]*" -or $_ -like "[[]input[]]*" -or $_ -like "[[]gpu[]]*" }
Get-Content "$root\run.err" -Encoding utf8 -ErrorAction SilentlyContinue | Select-Object -First 12
