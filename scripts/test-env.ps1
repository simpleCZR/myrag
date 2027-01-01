# 从 deploy\.env 读口令，只为当前 PowerShell 会话设置 CONFIG_ENV_*（不写注册表、不进仓库、不打印口令）
$root = Split-Path $PSScriptRoot -Parent
$kv = @{}
foreach ($l in [IO.File]::ReadAllLines((Join-Path $root 'deploy\.env'))) { if ($l -match '^(?<k>[^=#]+)=(?<v>.*)$') { $kv[$Matches['k']] = $Matches['v'] } }
$env:CONFIG_ENV_DATABASE__MIGRATION_URL = 'postgresql+asyncpg://rag:' + $kv['POSTGRES_MIGRATION_PASSWORD'] + '@127.0.0.1:5432/ragdb'
$env:CONFIG_ENV_DATABASE__URL = 'postgresql+asyncpg://rag_app:' + $kv['POSTGRES_APP_PASSWORD'] + '@127.0.0.1:5432/ragdb'
$env:PYTHONIOENCODING = 'utf-8'
"已设置 CONFIG_ENV_DATABASE__*（仅当前会话）"
