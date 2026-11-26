# Captures an already-open console window (by exact title) to a PNG.
param([Parameter(Mandatory)] [string] $Title, [Parameter(Mandatory)] [string] $Out)
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class Win2 {
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern IntPtr FindWindow(string cls, string title);
}
"@
[Win2]::SetProcessDPIAware() | Out-Null
$hwnd = [Win2]::FindWindow("ConsoleWindowClass", $Title)
if ($hwnd -eq [IntPtr]::Zero) { throw "window '$Title' not found" }
$r = New-Object Win2+RECT
[Win2]::GetWindowRect($hwnd, [ref]$r) | Out-Null
$bmp = New-Object Drawing.Bitmap ($r.R - $r.L), ($r.B - $r.T)
$g = [Drawing.Graphics]::FromImage($bmp); $hdc = $g.GetHdc()
[Win2]::PrintWindow($hwnd, $hdc, 2) | Out-Null
$g.ReleaseHdc($hdc); $g.Dispose()
$bmp.Save($Out, [Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose()
"saved $Out"
