# scripts/test-env.ps1 - inject CONFIG_ENV_DATABASE__* for the current session (values never printed)
$root = if ($PSScriptRoot) { Split-Path -Parent $PSScriptRoot } elseif (Test-Path '.\deploy\.env') { (Get-Location).Path } elseif (Test-Path 'E:\AI\myrag\deploy\.env') { 'E:\AI\myrag' } else { throw 'repo root not found' }
$kv = @{}
foreach ($l in [IO.File]::ReadAllLines("$root\deploy\.env")) {
  $i = $l.IndexOf('=')
  if ($i -gt 0) { $kv[$l.Substring(0, $i).Trim()] = $l.Substring($i + 1).Trim().Trim('"') }
}
$hp = '5432'
$fmt = '{{.Names}}' + ' ' + '{{.Ports}}'
foreach ($p in (& docker ps --format $fmt)) {
  $mm = [regex]::Match($p, '127[.]0[.]0[.]1[:](\d+)->5432')
  if ($mm.Success) { $hp = $mm.Groups[1].Value }
}
$n = 0
foreach ($l in [IO.File]::ReadAllLines("$root\deploy\docker-compose.single.yml")) {
  $m = [regex]::Match($l, 'CONFIG_ENV_DATABASE__(URL|MIGRATION_URL)\s*[:=]\s*(.+?)\s*$')
  if (-not $m.Success) { continue }
  $dsn = $m.Groups[2].Value.Trim().Trim('"')
  $pm = [regex]::Match($dsn, '[$][{]([A-Za-z0-9_]+)(:[^}]*)?[}]')
  if (-not $pm.Success) { continue }
  $key = $pm.Groups[1].Value
  if (-not $kv.ContainsKey($key)) { continue }
  $dsn = $dsn.Replace($pm.Value, [uri]::EscapeDataString($kv[$key]))
  $dsn = [regex]::Replace($dsn, '[@][A-Za-z0-9_.-]+[:]', '@127.0.0.1:')
  $dsn = [regex]::Replace($dsn, '@127[.]0[.]0[.]1[:]\d+', '@127.0.0.1:' + $hp)
  [Environment]::SetEnvironmentVariable('CONFIG_ENV_DATABASE__' + $m.Groups[1].Value, $dsn, 'Process')
  $n++
}
"已设置 CONFIG_ENV_DATABASE__* 条数: $n（仅当前会话）"
