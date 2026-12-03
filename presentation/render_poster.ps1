# Renders the editable A3 poster with Microsoft PowerPoint to a print PDF and a 300-DPI PNG.
#   powershell -ExecutionPolicy Bypass -File presentation\render_poster.ps1
$ErrorActionPreference = "Stop"
$dir = $PSScriptRoot
$pptx = Join-Path $dir "DefectScope_Project_Poster_Editable.pptx"
$pdf = Join-Path $dir "DefectScope_Project_Poster_A3.pdf"
$png = Join-Path $dir "DefectScope_Project_Poster_A3.png"
$app = New-Object -ComObject PowerPoint.Application
try {
    $pres = $app.Presentations.Open($pptx, -1, 0, 0)
    Write-Output ("Slides: {0}; size: {1:N1} x {2:N1} pt" -f $pres.Slides.Count, $pres.PageSetup.SlideWidth, $pres.PageSetup.SlideHeight)
    $pres.SaveAs($pdf, 32)                                  # ppSaveAsPDF
    $pres.Slides(1).Export($png, "PNG", 3508, 4961)         # 297 x 420 mm at 300 DPI
    $pres.Close()
} finally {
    $app.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null
}
Get-Item $pdf, $png | Select-Object Name, Length
