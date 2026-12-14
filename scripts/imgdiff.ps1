# 逐像素比较两张等尺寸 PNG，输出平均绝对差与差异较大的像素占比。
# 用法: powershell -ExecutionPolicy Bypass -File scripts\imgdiff.ps1 -A a.png -B b.png
param([Parameter(Mandatory=$true)][string]$A, [Parameter(Mandatory=$true)][string]$B)

Add-Type -AssemblyName System.Drawing

$ia = [System.Drawing.Image]::FromFile((Resolve-Path $A).Path)
$ib = [System.Drawing.Image]::FromFile((Resolve-Path $B).Path)
if ($ia.Width -ne $ib.Width -or $ia.Height -ne $ib.Height) {
    "尺寸不同: $($ia.Width)x$($ia.Height) vs $($ib.Width)x$($ib.Height)"
    exit 1
}

$ba = New-Object System.Drawing.Bitmap $ia
$bb = New-Object System.Drawing.Bitmap $ib
$sum = 0.0
$big = 0
$n = 0
for ($y = 0; $y -lt $ba.Height; $y += 2) {
    for ($x = 0; $x -lt $ba.Width; $x += 2) {
        $pa = $ba.GetPixel($x, $y)
        $pb = $bb.GetPixel($x, $y)
        $d = [math]::Abs($pa.R - $pb.R) + [math]::Abs($pa.G - $pb.G) + [math]::Abs($pa.B - $pb.B)
        $sum += $d
        if ($d -gt 30) { $big++ }
        $n++
    }
}
$ba.Dispose(); $bb.Dispose(); $ia.Dispose(); $ib.Dispose()
"mean_abs_diff_per_channel={0:N3}" -f ($sum / ($n * 3))
"pixels_over_10_per_channel={0:P2}" -f ($big / $n)
