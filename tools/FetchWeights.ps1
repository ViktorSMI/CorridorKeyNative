param(
    [string]$FoundationSources = (Join-Path (Split-Path $PSScriptRoot -Parent) 'build\weight-sources'),
    [string]$Proxy,
    [switch]$FullBandwidth,
    [switch]$IncludeRvm,
    [ValidateSet('corridorkey_v2.safetensors', 'foundation_stats.safetensors', 'cradio.safetensors', 'moge.pt', 'rvm.npz')]
    [string[]]$Only
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
if (($FullBandwidth -or $IncludeRvm) -and !$Proxy) {
    throw 'FullBandwidth and IncludeRvm require an explicit proxy.'
}
$curlArguments = @('-q', '--fail', '--location', '--silent', '--show-error',
    '--connect-timeout', '25', '--speed-time', '90', '--speed-limit', '1024', '--proto', '=https', '--proto-redir', '=https')
if ($Proxy) { $curlArguments += @('--proxy', $Proxy, '--noproxy', '') }
if (!$FullBandwidth) { $curlArguments += @('--limit-rate', '120000') }

$root = Split-Path $PSScriptRoot -Parent
New-Item -ItemType Directory -Path (Join-Path $root 'models'),$FoundationSources -Force | Out-Null
$rvmUrl = if ($IncludeRvm) { 'https://storage.googleapis.com/representations4d/checkpoints/pretrain_rvm_small16_256_204031069.npz' }
$files = @(
    @{Name='corridorkey_v2.safetensors'; Folder=(Join-Path $root 'models'); Url='https://huggingface.co/nikopueringer/CorridorKey2.0/resolve/main/corridorkey_v2.safetensors?download=true'; Bytes=2661698720L; Sha256='c43596de98cc8866d577c8a9f9ea239acdf3f7a130ff24e25db4375a50590436'},
    @{Name='foundation_stats.safetensors'; Folder=$FoundationSources; Url='https://huggingface.co/nikopueringer/CorridorKey2.0/resolve/main/foundation_stats.safetensors'; Bytes=18864L; Sha256='924783ceddd293fd470126332ce328166faea6c4c8d2f36402d5b95187166af3'},
    @{Name='cradio.safetensors'; Folder=$FoundationSources; Url='https://huggingface.co/nvidia/C-RADIOv4-SO400M/resolve/c0457f5dc26ca145f954cd4fc5bb6114e5705ad8/model.safetensors'; Bytes=1724986512L; Sha256='23e0c117de49d4ce909150fe6658d470829e6639647c7a5b035ce82e0d5b763c'},
    @{Name='moge.pt'; Folder=$FoundationSources; Url='https://huggingface.co/Ruicheng/moge-2-vitb-normal/resolve/ca5f0e07ff01d3e5a364c1d954ed12ee1814b368/model.pt'; Bytes=419110160L; Sha256='16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6'},
    @{Name='rvm.npz'; Folder=$FoundationSources; Url=$rvmUrl; Bytes=270086372L; Sha256='8821ba9f5d983b9a3746bb5fe86b9c2ea834fe9985ab7b02438b917438bf2ede'}
)
function Assert-Weight($Item, [string]$Path) {
    if ((Get-Item -LiteralPath $Path).Length -ne $Item.Bytes) { throw "Weight size mismatch: $($Item.Name)" }
    $actual = Get-FileHash -LiteralPath $Path -Algorithm SHA256
    if ($actual.Hash -ne $Item.Sha256) { throw "Weight hash mismatch: $($Item.Name)" }
}

# One transfer at a time keeps the chosen rate limit on the whole job.
foreach ($item in $files) {
    if ($Only -and $item.Name -notin $Only) { continue }
    $file = Join-Path $item.Folder $item.Name
    if (Test-Path -LiteralPath $file) {
        Assert-Weight $item $file
        Write-Output "Verified existing weights: $($item.Name)"
        continue
    }
    if (!$item.Url) {
        Write-Warning "Add the local weights file before conversion: $file"
        continue
    }
    $partial = $file + '.partial'
    $offset = if (Test-Path -LiteralPath $partial) { (Get-Item -LiteralPath $partial).Length } else { 0 }
    $attemptsWithoutProgress = 0
    while ($offset -lt $item.Bytes) {
        Write-Output "Downloading $($item.Name) from byte $offset of $($item.Bytes)"
        & curl.exe @curlArguments --continue-at - --output $partial --write-out 'HTTP %{http_code}, peer %{remote_ip}:%{remote_port}, bytes %{size_download}, seconds %{time_total}\n' $item.Url
        $curlExit = $LASTEXITCODE
        $newOffset = if (Test-Path -LiteralPath $partial) { (Get-Item -LiteralPath $partial).Length } else { 0 }
        if ($newOffset -ge $item.Bytes) { break }
        if ($newOffset -le $offset) { $attemptsWithoutProgress++ } else { $attemptsWithoutProgress = 0 }
        if ($attemptsWithoutProgress -ge 4) { throw "Weight download stalled: $($item.Name) (curl exit $curlExit)" }
        $offset = $newOffset
        Start-Sleep -Seconds 2
    }
    Assert-Weight $item $partial
    Move-Item -LiteralPath $partial -Destination $file
    Write-Output "Verified weights: $($item.Name)"
}
