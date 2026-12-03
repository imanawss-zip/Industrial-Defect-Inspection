# Opens the deck in Microsoft PowerPoint (read-only, no window), reports the slide count and exports every
# slide to PNG for visual QA.   powershell -ExecutionPolicy Bypass -File presentation\render_slides.ps1
param(
    [string]$Deck = (Join-Path $PSScriptRoot "DefectScope_Final_Presentation.pptx"),
    [string]$OutDir = (Join-Path $PSScriptRoot "render")
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force $OutDir | Out-Null
Get-ChildItem $OutDir -Filter "slide-*.png" -ErrorAction SilentlyContinue | Remove-Item -Force
$app = New-Object -ComObject PowerPoint.Application
try {
    $pres = $app.Presentations.Open((Resolve-Path $Deck).Path, -1, 0, 0)   # ReadOnly, Untitled=false, WithWindow=false
    Write-Output ("Opened in PowerPoint: {0} slides" -f $pres.Slides.Count)
    foreach ($slide in $pres.Slides) {
        $file = Join-Path $OutDir ("slide-{0}.png" -f $slide.SlideIndex)
        $slide.Export($file, "PNG", 1920, 1080)
        Write-Output ("{0}: {1}" -f $slide.SlideIndex, $slide.Shapes.Title.TextFrame.TextRange.Text)
    }
    $pres.Close()
} finally {
    $app.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null
}
