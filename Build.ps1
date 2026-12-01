param(
    [switch]$Checks,
    [switch]$CpuChecksOnly,
    [switch]$Tools,
    [switch]$Package,
    [switch]$VerifyImports,
    [string]$Version = '',
    [string]$Repo = $env:GITHUB_REPOSITORY,
    [string]$MSBuild = '',
    [string]$CudaSdk = ''
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

function Find-MSBuild {
    param([string]$Explicit)
    if ($Explicit) {
        if (!(Test-Path -LiteralPath $Explicit)) { throw "MSBuild not found: $Explicit" }
        return $Explicit
    }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $found = & $vswhere -latest -products * -requires Microsoft.Component.MSBuild -find 'MSBuild\**\Bin\amd64\MSBuild.exe' | Select-Object -First 1
        if ($found -and (Test-Path -LiteralPath $found)) { return $found }
    }
    foreach ($edition in @('Enterprise', 'Professional', 'Community', 'BuildTools')) {
        $cand = "C:\Program Files\Microsoft Visual Studio\2022\$edition\MSBuild\Current\Bin\amd64\MSBuild.exe"
        if (Test-Path -LiteralPath $cand) { return $cand }
    }
    throw 'MSBuild.exe (VS 2022) not found. Install Visual Studio 2022 C++ tools or pass -MSBuild.'
}

function Find-Dumpbin {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $vsDir = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
        if ($vsDir) {
            $cand = Get-ChildItem (Join-Path $vsDir 'VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe') -ErrorAction SilentlyContinue |
                Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
            if ($cand) { return $cand }
        }
    }
    $fallback = Get-ChildItem 'C:\Program Files*\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe' -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
    return $fallback
}

function Find-CudaSdk {
    param([string]$Explicit)
    if ($Explicit) {
        if (!(Test-Path -LiteralPath (Join-Path $Explicit 'bin\nvcc.exe'))) { throw "CUDA SDK invalid: $Explicit" }
        return $Explicit
    }
    if ($env:CUDA_PATH -and (Test-Path -LiteralPath (Join-Path $env:CUDA_PATH 'bin\nvcc.exe'))) {
        return $env:CUDA_PATH
    }
    $cudaRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
    if (Test-Path -LiteralPath $cudaRoot) {
        $dirs = Get-ChildItem -LiteralPath $cudaRoot -Directory |
            Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'bin\nvcc.exe') } |
            Sort-Object {
                if ($_.Name -match '^v(\d+)\.(\d+)') { [version]"$($Matches[1]).$($Matches[2])" } else { [version]'0.0' }
            } -Descending
        $best = $dirs | Select-Object -First 1
        if ($best) { return $best.FullName }
    }
    throw 'CUDA Toolkit (12.8+ for sm_120) not found. Set CUDA_PATH or pass -CudaSdk.'
}

function Resolve-VersionInfo {
    param([string]$ExplicitVersion)
    $baseVer = '0.3'
    $verFile = Join-Path $root 'VERSION'
    if (Test-Path -LiteralPath $verFile) {
        $baseVer = (Get-Content -LiteralPath $verFile -Raw).Trim()
    }
    $commitSha = 'local'
    $commitCount = 0
    if (Get-Command git -ErrorAction SilentlyContinue) {
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        $sha = (& git -C $root rev-parse --short=7 HEAD 2>$null)
        if ($LASTEXITCODE -eq 0 -and $sha) { $commitSha = $sha.Trim() }
        $cnt = (& git -C $root rev-list --count HEAD 2>$null)
        if ($LASTEXITCODE -eq 0 -and $cnt -match '^\d+$') { $commitCount = [int]$cnt.Trim() }
        $ErrorActionPreference = $prevPref
    }
    $verStr = if ($ExplicitVersion) { $ExplicitVersion.TrimStart('v', 'V') } else { "$baseVer.$commitCount" }
    if ($verStr -notmatch '^(\d+)\.(\d+)(?:\.(\d+))?') {
        throw "Invalid version string '$verStr' (expected MAJOR.MINOR.PATCH)"
    }
    $major = [int]$Matches[1]
    $minor = [int]$Matches[2]
    $patch = if ($Matches[3]) { [int]$Matches[3] } else { 0 }
    return [pscustomobject]@{
        Major = $major
        Minor = $minor
        Patch = $patch
        Version = $verStr
        Commit = $commitSha
    }
}

$msbuildPath = Find-MSBuild -Explicit $MSBuild
$cudaPath = Find-CudaSdk -Explicit $CudaSdk
$verInfo = Resolve-VersionInfo -ExplicitVersion $Version
$repoStr = if ($Repo) { $Repo.Trim() } else { '' }
if (-not $repoStr -and (Get-Command git -ErrorAction SilentlyContinue)) {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $originUrl = (& git -C $root remote get-url origin 2>$null)
    $ErrorActionPreference = $prevPref
    if ($LASTEXITCODE -eq 0 -and $originUrl -match 'github\.com[:/]([^/\s]+/[^/\s]+?)(?:\.git)?$') {
        $repoStr = $Matches[1]
    }
}

Write-Host "CorridorKey Native Build: v$($verInfo.Version) ($($verInfo.Commit))"
Write-Host "  MSBuild : $msbuildPath"
Write-Host "  CUDA SDK: $cudaPath"
if ($repoStr) { Write-Host "  Repo    : $repoStr" }

# Generate build\generated\BuildInfo.h only when content changes to preserve incremental builds.
$genDir = Join-Path $root 'build\generated'
New-Item -ItemType Directory -Path $genDir -Force | Out-Null
$buildInfoPath = Join-Path $genDir 'BuildInfo.h'
$buildInfoContent = @"
#pragma once
#define CKN_VERSION_MAJOR $($verInfo.Major)
#define CKN_VERSION_MINOR $($verInfo.Minor)
#define CKN_VERSION_PATCH $($verInfo.Patch)
#define CKN_VERSION_STR "$($verInfo.Version)"
#define CKN_COMMIT_SHA "$($verInfo.Commit)"
#define CKN_GITHUB_REPO "$repoStr"
"@
$existingInfo = if (Test-Path -LiteralPath $buildInfoPath) { Get-Content -LiteralPath $buildInfoPath -Raw } else { '' }
if ($existingInfo -ne $buildInfoContent) {
    [IO.File]::WriteAllText($buildInfoPath, $buildInfoContent, [Text.UTF8Encoding]::new($false))
}

$projects = @('CorridorKeyNative.vcxproj', 'CorridorKeyCore.vcxproj', 'CorridorKeySetup.vcxproj')
if ($Checks -or $CpuChecksOnly) { $projects += 'NativeChecks.vcxproj' }
if ($Checks) { $projects += 'GpuChecks.vcxproj' }
if ($Tools) { $projects += 'FoundationConverter.vcxproj', 'NativeProbe.vcxproj' }

foreach ($project in $projects) {
    $projPath = Join-Path $root $project
    & $msbuildPath $projPath /p:Configuration=Release /p:Platform=x64 "/p:CudaSdk=$cudaPath" /nologo /v:minimal
    if ($LASTEXITCODE -ne 0) { throw "Build failed: $project" }
}

if ($VerifyImports -or $Checks -or $CpuChecksOnly) {
    $dumpbin = Find-Dumpbin
    if (-not $dumpbin) { throw 'dumpbin.exe not found to verify static DLL imports' }
    foreach ($relBin in @(
        'ofx\CorridorKeyNative.ofx.bundle\Contents\Win64\CorridorKeyNative.ofx',
        'ofx\CorridorKeyNative.ofx.bundle\Contents\Win64\CorridorKeyCore.dll'
    )) {
        $binPath = Join-Path $root $relBin
        $imports = @(& $dumpbin /imports $binPath | Select-String '^\s+\S+\.dll\s*$' | ForEach-Object { $_.Line.Trim().ToUpperInvariant() } | Sort-Object -Unique)
        if ($imports.Count -ne 1 -or $imports[0] -ne 'KERNEL32.DLL') {
            throw "Unexpected static DLL imports in ${relBin}: $($imports -join ', ')"
        }
        Write-Host "PASS: static imports for $([IO.Path]::GetFileName($binPath)) = KERNEL32.dll only"
    }
}

if ($Checks -or $CpuChecksOnly) {
    $testScratch = Join-Path $root 'build\test-scratch'
    New-Item -ItemType Directory -Path $testScratch -Force | Out-Null
    try {
        & (Join-Path $root 'bin\NativeChecks.exe') $testScratch
        if ($LASTEXITCODE) { throw 'NativeChecks failed' }
    } finally {
        Remove-Item -LiteralPath $testScratch -Recurse -Force -ErrorAction SilentlyContinue
    }
}

if ($Checks) {
    & (Join-Path $root 'bin\GpuChecks.exe')
    if ($LASTEXITCODE) { throw 'GpuChecks failed' }
}

if ($Package) {
    $distDir = Join-Path $root 'dist'
    if (Test-Path -LiteralPath $distDir) { Remove-Item -LiteralPath $distDir -Recurse -Force }
    New-Item -ItemType Directory -Path $distDir -Force | Out-Null

    $win64 = Join-Path $root 'ofx\CorridorKeyNative.ofx.bundle\Contents\Win64'
    $shimPath = Join-Path $win64 'CorridorKeyNative.ofx'
    $corePath = Join-Path $win64 'CorridorKeyCore.dll'
    $setupPath = Join-Path $root 'bin\CorridorKeySetup.exe'
    $ver = $verInfo.Version

    # 1. Core-only auto-updater zip (~1.5 MiB)
    $coreZipName = "CorridorKeyCore-v$ver-win64.zip"
    $coreZipPath = Join-Path $distDir $coreZipName
    Compress-Archive -LiteralPath $corePath -DestinationPath $coreZipPath -CompressionLevel Optimal -Force

    # 2. Standalone online installer exe + eternal shim (for online bootstrap)
    $setupExeName = "CorridorKeySetup-v$ver-win64.exe"
    $setupExeOut = Join-Path $distDir $setupExeName
    Copy-Item -LiteralPath $setupPath -Destination $setupExeOut -Force
    $shimOut = Join-Path $distDir 'CorridorKeyNative.ofx'
    Copy-Item -LiteralPath $shimPath -Destination $shimOut -Force

    # 3. Bundled offline setup zip (CorridorKeySetup.exe + shim + core DLL)
    $setupZipName = "CorridorKeySetup-v$ver-win64.zip"
    $setupZipPath = Join-Path $distDir $setupZipName
    Compress-Archive -LiteralPath @($setupPath, $shimPath, $corePath) -DestinationPath $setupZipPath -CompressionLevel Optimal -Force

    # 4. Portable OFX bundle zip (without models)
    $portableZipName = "CorridorKeyPortable-v$ver-win64.zip"
    $portableZipPath = Join-Path $distDir $portableZipName
    $portableStage = Join-Path $root 'build\portable-stage\CorridorKeyNative.ofx.bundle\Contents\Win64'
    Remove-Item -LiteralPath (Join-Path $root 'build\portable-stage') -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Path $portableStage -Force | Out-Null
    Copy-Item -LiteralPath $shimPath -Destination (Join-Path $portableStage 'CorridorKeyNative.ofx') -Force
    Copy-Item -LiteralPath $corePath -Destination (Join-Path $portableStage 'CorridorKeyCore.dll') -Force
    Compress-Archive -Path (Join-Path $root 'build\portable-stage\CorridorKeyNative.ofx.bundle') -DestinationPath $portableZipPath -CompressionLevel Optimal -Force
    Remove-Item -LiteralPath (Join-Path $root 'build\portable-stage') -Recurse -Force -ErrorAction SilentlyContinue

    # 5. SHA256SUMS.txt
    $artifacts = @($coreZipPath, $setupExeOut, $setupZipPath, $portableZipPath, $shimOut)
    $hashes = @{}
    $sumLines = New-Object System.Collections.Generic.List[string]
    foreach ($art in $artifacts) {
        $h = (Get-FileHash -LiteralPath $art -Algorithm SHA256).Hash.ToLowerInvariant()
        $name = [IO.Path]::GetFileName($art)
        $hashes[$name] = $h
        $sumLines.Add("$h  $name")
    }
    [IO.File]::WriteAllText((Join-Path $distDir 'SHA256SUMS.txt'), ($sumLines -join "`n") + "`n", [Text.UTF8Encoding]::new($false))

    # 6. latest.json manifest for zero-rate-limit auto-updater
    $baseUrl = if ($repoStr) { "https://github.com/$repoStr/releases/download/v$ver" } else { '' }
    $manifest = [ordered]@{
        version = $ver
        tag = "v$ver"
        commit = $verInfo.Commit
        core_zip_url = if ($baseUrl) { "$baseUrl/$coreZipName" } else { $coreZipName }
        core_sha256 = $hashes[$coreZipName]
        shim_url = if ($baseUrl) { "$baseUrl/CorridorKeyNative.ofx" } else { 'CorridorKeyNative.ofx' }
        shim_sha256 = $hashes['CorridorKeyNative.ofx']
        setup_url = if ($baseUrl) { "$baseUrl/$setupExeName" } else { $setupExeName }
        setup_sha256 = $hashes[$setupExeName]
    }
    $manifestJson = ($manifest | ConvertTo-Json -Depth 4) + "`n"
    [IO.File]::WriteAllText((Join-Path $distDir 'latest.json'), $manifestJson, [Text.UTF8Encoding]::new($false))

    Write-Host "`nPackaged release v$ver into dist\:"
    Get-ChildItem -LiteralPath $distDir | Select-Object Name, Length | Format-Table -AutoSize
}
