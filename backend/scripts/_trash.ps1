# Xóa vào Thùng rác: powershell -File scripts/_trash.ps1 <đường dẫn>...
Add-Type -AssemblyName Microsoft.VisualBasic
foreach ($p in $args) {
  $full = (Resolve-Path -LiteralPath $p -ErrorAction SilentlyContinue).Path
  if (-not $full) { Write-Host "không thấy: $p"; continue }
  if (Test-Path -LiteralPath $full -PathType Container) { [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory($full,'OnlyErrorDialogs','SendToRecycleBin') }
  else { [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile($full,'OnlyErrorDialogs','SendToRecycleBin') }
  Write-Host "thùng rác: $full"
}
