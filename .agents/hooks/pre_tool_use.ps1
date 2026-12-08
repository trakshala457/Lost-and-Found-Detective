$ErrorActionPreference = 'SilentlyContinue'
$raw = [Console]::In.ReadToEnd()
if ([string]::IsNullOrWhiteSpace($raw)) {
    Write-Output '{"decision":"allow"}'
    exit 0
}

try {
    $payload = $raw | ConvertFrom-Json
} catch {
    Write-Output '{"decision":"allow"}'
    exit 0
}

$cmd = ''
if ($payload.toolCall -and $payload.toolCall.args) {
    if ($payload.toolCall.args.CommandLine) {
        $cmd = [string]$payload.toolCall.args.CommandLine
    } elseif ($payload.toolCall.args.commandLine) {
        $cmd = [string]$payload.toolCall.args.commandLine
    }
}

$blockedPatterns = @(
    @{ Name = 'git push'; Regex = '(?i)\bgit\s+push\b' },
    @{ Name = 'rm -rf'; Regex = '(?i)\brm\s+(?:.*\s)?(?:-[a-z]*r[a-z]*f|-[a-z]*f[a-z]*r|-r\s+-f|-f\s+-r)\b' },
    @{ Name = 'DROP TABLE'; Regex = '(?i)\bDROP\s+TABLE\b' }
)

foreach ($rule in $blockedPatterns) {
    if ($cmd -match $rule.Regex) {
        $resp = @{
            decision = 'deny'
            reason   = "Blocked by .agents/hooks.json PreToolUse safety-guard: '$($rule.Name)' is forbidden."
        } | ConvertTo-Json -Compress
        Write-Output $resp
        exit 0
    }
}

Write-Output '{"decision":"allow"}'
exit 0
