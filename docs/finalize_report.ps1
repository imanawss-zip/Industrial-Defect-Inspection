# Finalises the generated report with Microsoft Word, in two separate PowerShell processes:
#   stage "update" - update the table of contents, list of figures and list of tables; save the .docx
#   stage "export" - reopen the saved .docx read-only, force a full layout, export the matching PDF
# Word works on a copy in a local (non-OneDrive) temp folder. Running both stages in one process (where COM
# references kept the first Word instance alive), saving inside the OneDrive folder, or exporting with PDF
# structure tags left Word blocked for tens of minutes on this machine.
#   powershell -ExecutionPolicy Bypass -File docs\finalize_report.ps1
param([string]$Stage = "all")
$ErrorActionPreference = "Stop"
$name = "DefectScope_Final_Project_Report"
$work = Join-Path $env:TEMP "defectscope_report_build"
$docx = Join-Path $work "$name.docx"
$pdf = Join-Path $work "$name.pdf"

function Invoke-Word([scriptblock]$body) {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    try { & $body $word } finally {
        $word.Quit()
        [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
    }
}

if ($Stage -eq "update") {
    Invoke-Word {
        param($word)
        $doc = $word.Documents.Open($docx)
        $doc.SpellingChecked = $true
        $doc.GrammarChecked = $true
        for ($pass = 0; $pass -lt 2; $pass++) {
            foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
            foreach ($tof in $doc.TablesOfFigures) { $tof.Update() }
            $doc.Repaginate()
        }
        Write-Output ("Pages: {0}; TOCs: {1}; tables of figures: {2}; pictures: {3}; tables: {4}" -f `
            $doc.ComputeStatistics(2), $doc.TablesOfContents.Count, $doc.TablesOfFigures.Count, $doc.InlineShapes.Count, $doc.Tables.Count)
        $doc.Save()
        $doc.Close()
    }
    exit 0
}
if ($Stage -eq "export") {
    Invoke-Word {
        param($word)
        $doc = $word.Documents.Open($docx, $false, $true)    # read-only
        # Mark proofing as done: Word's background spelling/grammar check on this long document blocked the
        # PDF exporter for many minutes; with these flags the export takes about 10 s.
        $doc.SpellingChecked = $true
        $doc.GrammarChecked = $true
        $null = $doc.ComputeStatistics(2)                    # force full layout before exporting
        # PDF, no auto-open, print quality, whole document, content, doc properties, keep IRM, heading bookmarks,
        # no structure tags, bitmap missing fonts, not PDF/A
        $doc.ExportAsFixedFormat($pdf, 17, $false, 0, 0, 1, 1, 0, $true, $true, 1, $false, $true, $false)
        $doc.Close($false)
    }
    exit 0
}

# Orchestrator: each stage runs in a fresh powershell.exe so all COM objects are released between them.
New-Item -ItemType Directory -Force $work | Out-Null
Get-ChildItem $work -Filter '~$*' -Force -ErrorAction SilentlyContinue | Remove-Item -Force
Copy-Item (Join-Path $PSScriptRoot "$name.docx") $docx -Force
Remove-Item $pdf -ErrorAction SilentlyContinue
$t0 = Get-Date
foreach ($s in "update", "export") {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath -Stage $s
    if ($LASTEXITCODE -ne 0) { throw "stage $s failed" }
    $deadline = (Get-Date).AddSeconds(30)
    while ((Get-Process WINWORD -ErrorAction SilentlyContinue) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 500 }
    Write-Output ("stage {0} done after {1:N0} s" -f $s, ((Get-Date) - $t0).TotalSeconds)
}
Copy-Item $docx (Join-Path $PSScriptRoot "$name.docx") -Force
Copy-Item $pdf (Join-Path $PSScriptRoot "$name.pdf") -Force
Get-Item (Join-Path $PSScriptRoot "$name.docx"), (Join-Path $PSScriptRoot "$name.pdf") | Select-Object Name, Length
