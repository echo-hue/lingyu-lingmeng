$log = 'd:\AI\DeepSeek\pagefile_result.txt'
"START $(Get-Date)" | Out-File $log
try {
  $cs = Get-CimInstance Win32_ComputerSystem
  Set-CimInstance -InputObject $cs -Property @{AutomaticManagedPagefile=$false}
  "Auto-managed pagefile: DISABLED" | Out-File $log -Append

  $pf = Get-CimInstance Win32_PageFileSetting -Filter "Name='C:\\pagefile.sys'"
  if ($pf) {
    Set-CimInstance -InputObject $pf -Property @{InitialSize=8192; MaximumSize=8192}
    "C:\pagefile.sys set to fixed 8192 MB (updated existing)" | Out-File $log -Append
  } else {
    New-CimInstance -ClassName Win32_PageFileSetting -Property @{Name='C:\pagefile.sys'; InitialSize=8192; MaximumSize=8192} | Out-Null
    "C:\pagefile.sys set to fixed 8192 MB (created new)" | Out-File $log -Append
  }

  $check = Get-CimInstance Win32_PageFileSetting -Filter "Name='C:\\pagefile.sys'"
  "Verify: InitialSize=$($check.InitialSize) MaximumSize=$($check.MaximumSize)" | Out-File $log -Append
  "SUCCESS - RESTART REQUIRED to take effect" | Out-File $log -Append
} catch {
  "ERROR: $($_.Exception.Message)" | Out-File $log -Append
}
