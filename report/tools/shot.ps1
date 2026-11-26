# Runs a command in a fresh, visible console window and saves a real screenshot of that window.
# Usage: shot.ps1 -Command "<powershell to run>" -Out <png> [-Cols 120] [-Rows 40] [-Title "..."] [-TimeoutSec 3600]
param(
    [Parameter(Mandatory)] [string] $Command,
    [Parameter(Mandatory)] [string] $Out,
    [int] $Cols = 120,
    [int] $Rows = 40,
    [string] $Title = "Text Summarization using LLM",
    [string] $WorkDir = (Get-Location).Path,
    [int] $TimeoutSec = 3600
)

Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class Win {
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern IntPtr FindWindow(string cls, string title);
}
"@
[Win]::SetProcessDPIAware() | Out-Null

$marker = Join-Path $env:TEMP ("shot_done_" + [guid]::NewGuid().ToString("N"))
$uniqueTitle = "$Title"
$inner = @"
`$Host.UI.RawUI.WindowTitle = '$uniqueTitle'
try { `$Host.UI.RawUI.BufferSize = New-Object Management.Automation.Host.Size($Cols, 3000) } catch {}
try { `$Host.UI.RawUI.WindowSize = New-Object Management.Automation.Host.Size($Cols, $Rows) } catch {}
Set-Location '$WorkDir'
$Command
Write-Host ''
New-Item -ItemType File '$marker' | Out-Null
"@
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($inner))
$proc = Start-Process conhost.exe -ArgumentList "powershell.exe -NoLogo -NoExit -ExecutionPolicy Bypass -EncodedCommand $encoded" -PassThru

$deadline = (Get-Date).AddSeconds($TimeoutSec)
while (-not (Test-Path $marker)) {
    if ((Get-Date) -gt $deadline) { throw "timed out waiting for command" }
    Start-Sleep -Milliseconds 500
}
Start-Sleep -Milliseconds 800

$hwnd = [Win]::FindWindow("ConsoleWindowClass", $uniqueTitle)
if ($hwnd -eq [IntPtr]::Zero) { throw "console window not found" }
$r = New-Object Win+RECT
[Win]::GetWindowRect($hwnd, [ref]$r) | Out-Null
$w = $r.R - $r.L; $h = $r.B - $r.T
$bmp = New-Object Drawing.Bitmap $w, $h
$g = [Drawing.Graphics]::FromImage($bmp)
$hdc = $g.GetHdc()
[Win]::PrintWindow($hwnd, $hdc, 2) | Out-Null
$g.ReleaseHdc($hdc); $g.Dispose()
$bmp.Save($Out, [Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose()
Remove-Item $marker
Stop-Process -Id $proc.Id -ErrorAction SilentlyContinue
Get-Process powershell -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -eq $uniqueTitle } | Stop-Process -ErrorAction SilentlyContinue
"saved $Out ($w x $h)"
