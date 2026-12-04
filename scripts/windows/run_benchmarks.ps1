param(
    [switch]$EstimateOnly,
    [switch]$SkipFftw
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RepoRoot  = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$BuildDir  = Join-Path $RepoRoot 'build-bench'
$FftwCache = Join-Path $BuildDir '_fftw'
$FftwLib   = Join-Path $FftwCache 'lib'
$ResultsDir = Join-Path $RepoRoot 'benchmarks\results'
$OutMd     = Join-Path $ResultsDir 'windows-x64.md'

New-Item -ItemType Directory -Force -Path $BuildDir   | Out-Null
New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null

# ------------------------------------------------------------------------------
# 1. Fetch & build FFTW 3.3.10 (f64 + f32, SSE2 + AVX + AVX2 + combined threads)
# ------------------------------------------------------------------------------
if (-not $SkipFftw) {
    $FftwDll64 = Join-Path $FftwLib 'fftw3.dll'
    $FftwDll32 = Join-Path $FftwLib 'fftw3f.dll'

    if (-not ((Test-Path $FftwDll64) -and (Test-Path $FftwDll32))) {
        Write-Host '==> Preparing FFTW 3.3.10 (AVX2 + Threads)...' -ForegroundColor Cyan
        New-Item -ItemType Directory -Force -Path $FftwCache | Out-Null
        New-Item -ItemType Directory -Force -Path $FftwLib   | Out-Null

        $Tarball = Join-Path $FftwCache 'fftw-3.3.10.tar.gz'
        $ExpectedSha256 = '56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467'

        if (-not (Test-Path $Tarball)) {
            Write-Host '    Downloading https://www.fftw.org/fftw-3.3.10.tar.gz ...'
            Invoke-WebRequest -Uri 'https://www.fftw.org/fftw-3.3.10.tar.gz' -OutFile $Tarball -UseBasicParsing
        }

        $ActualSha256 = (Get-FileHash -Path $Tarball -Algorithm SHA256).Hash.ToLower()
        if ($ActualSha256 -ne $ExpectedSha256) {
            throw "FFTW 3.3.10 SHA-256 mismatch: expected $ExpectedSha256, got $ActualSha256"
        }

        $FftwSrc = Join-Path $FftwCache 'fftw-3.3.10'
        if (-not (Test-Path (Join-Path $FftwSrc 'CMakeLists.txt'))) {
            tar -xzf $Tarball -C $FftwCache
            if ($LASTEXITCODE -ne 0) { throw 'Failed to extract fftw-3.3.10.tar.gz' }
        }

        # Patch two upstream FFTW 3.3.10 CMakeLists.txt quirks on 64-bit MSVC:
        #   1) `/bigobj` passed via `target_compile_definitions` instead of `target_compile_options`
        #   2) `/arch:SSE2` rejected with D9002 on x64 MSVC (where SSE2 is baseline)
        $FftwCmakePath = Join-Path $FftwSrc 'CMakeLists.txt'
        $FftwCmake = [System.IO.File]::ReadAllText($FftwCmakePath)
        $FftwCmakePatched = $FftwCmake.Replace(
            'target_compile_definitions (${fftw3_lib} PRIVATE /bigobj)',
            'target_compile_options (${fftw3_lib} PRIVATE /bigobj)'
        ).Replace(
            'if (ENABLE_SSE2)',
            'if (ENABLE_SSE2 AND MSVC AND CMAKE_SIZEOF_VOID_P EQUAL 8)' + "`n" +
            '  set (HAVE_SSE2 TRUE)' + "`n" +
            'elseif (ENABLE_SSE2)'
        )
        if ($FftwCmakePatched -ne $FftwCmake) {
            [System.IO.File]::WriteAllText($FftwCmakePath, $FftwCmakePatched, (New-Object System.Text.UTF8Encoding($false)))
        }

        foreach ($prec in @(
            @{ Name = 'f64'; FloatFlag = 'OFF'; Dll = 'fftw3.dll'  },
            @{ Name = 'f32'; FloatFlag = 'ON';  Dll = 'fftw3f.dll' }
        )) {
            $BDir = Join-Path $FftwCache ("build-" + $prec.Name)
            if (Test-Path $BDir) { Remove-Item -Recurse -Force $BDir }
            Write-Host ("    Building FFTW 3.3.10 ({0})..." -f $prec.Name)
            $FloatArg = "-DENABLE_FLOAT=" + $prec.FloatFlag
            cmake -S $FftwSrc -B $BDir `
                "-DCMAKE_POLICY_VERSION_MINIMUM=3.5" `
                "-DCMAKE_BUILD_TYPE=Release" `
                "-DCMAKE_C_FLAGS=/MP" `
                "-DBUILD_SHARED_LIBS=ON" `
                "-DBUILD_TESTS=OFF" `
                "-DDISABLE_FORTRAN=ON" `
                $FloatArg `
                "-DENABLE_SSE2=ON" `
                "-DENABLE_AVX=ON" `
                "-DENABLE_AVX2=ON" `
                "-DENABLE_THREADS=ON" `
                "-DWITH_COMBINED_THREADS=ON"
            if ($LASTEXITCODE -ne 0) { throw "CMake configure failed for FFTW $($prec.Name)" }

            cmake --build $BDir --config Release -j
            if ($LASTEXITCODE -ne 0) { throw "CMake build failed for FFTW $($prec.Name)" }

            Get-ChildItem -Path $BDir -Recurse -Filter '*.dll' | ForEach-Object {
                Copy-Item -Force $_.FullName -Destination (Join-Path $FftwLib $_.Name)
            }
        }
    }
}

# ------------------------------------------------------------------------------
# 2. Configure & build keel::fft benchmarks (Release, AVX2)
# ------------------------------------------------------------------------------
Write-Host '==> Building keel::fft benchmarks (Release)...' -ForegroundColor Cyan
cmake -S $RepoRoot -B $BuildDir `
    "-DCMAKE_BUILD_TYPE=Release" `
    "-DKEEL_FFT_BUILD_BENCHMARKS=ON" `
    "-DKEEL_FFT_BUILD_TESTS=OFF"
if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed for keel_fft' }

cmake --build $BuildDir --config Release --target bench_fft bench_vs_fftw -j
if ($LASTEXITCODE -ne 0) { throw 'CMake build failed for keel_fft benchmarks' }

$BenchPocket = Join-Path $BuildDir 'Release\bench_fft.exe'
if (-not (Test-Path $BenchPocket)) { $BenchPocket = Join-Path $BuildDir 'bench_fft.exe' }

$BenchFftw = Join-Path $BuildDir 'Release\bench_vs_fftw.exe'
if (-not (Test-Path $BenchFftw)) { $BenchFftw = Join-Path $BuildDir 'bench_vs_fftw.exe' }

# ------------------------------------------------------------------------------
# 3. Collect hardware & build metadata
# ------------------------------------------------------------------------------
$CpuInfo = Get-CimInstance Win32_Processor | Select-Object -First 1
$CpuName = ($CpuInfo.Name -replace '\s+', ' ').Trim()
$PhysCores = $CpuInfo.NumberOfCores
$LogCores  = $CpuInfo.NumberOfLogicalProcessors
$OsInfo    = (Get-CimInstance Win32_OperatingSystem).Caption.Trim()
$GitSha    = (git -C $RepoRoot rev-parse --short HEAD 2>$null)
if (-not $GitSha) { $GitSha = 'unknown' }
$DateUtc   = (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd HH:mm UTC')

$CacheFile = Join-Path $BuildDir 'CMakeCache.txt'
$CompilerId = 'MSVC'
if (Test-Path $CacheFile) {
    $cxxLine = Select-String -Path $CacheFile -Pattern '^CMAKE_CXX_COMPILER:FILEPATH=(.+)$' | Select-Object -First 1
    if ($cxxLine) {
        $CompilerId = [System.IO.Path]::GetFileName($cxxLine.Matches[0].Groups[1].Value)
    }
}

# ------------------------------------------------------------------------------
# 4. Run benchmarks & write benchmarks/results/windows-x64.md
# ------------------------------------------------------------------------------
Write-Host '==> Running bench_fft (keel::fft vs PocketFFT)...' -ForegroundColor Cyan
$OutPocket = (& $BenchPocket) -join "`n"
if ($LASTEXITCODE -ne 0) { throw 'bench_fft failed' }

$ExtraArgs = @()
if ($EstimateOnly) { $ExtraArgs += '--estimate-only' }
if (-not $SkipFftw) { $ExtraArgs += @('--fftw-dir', $FftwLib) }

Write-Host '==> Running bench_vs_fftw (1 thread)...' -ForegroundColor Cyan
$OutFftw1T = (& $BenchFftw --threads 1 @ExtraArgs) -join "`n"
if ($LASTEXITCODE -ne 0) { throw 'bench_vs_fftw (1T) failed' }

Write-Host '==> Running bench_vs_fftw (multi-threaded, physical cores)...' -ForegroundColor Cyan
$OutFftwMT = (& $BenchFftw --threads 0 @ExtraArgs) -join "`n"
if ($LASTEXITCODE -ne 0) { throw 'bench_vs_fftw (MT) failed' }

$Fence = '```'
$Md = @"
# keel::fft Benchmark Report — Windows x64

- **Date:** $DateUtc
- **Commit:** ``$GitSha``
- **CPU:** $CpuName ($PhysCores physical / $LogCores logical cores)
- **OS:** $OsInfo
- **Compiler:** ``$CompilerId`` (``Release``, ``/O2 /arch:AVX2``)
- **Baselines:** PocketFFT (header-only C++ engine behind ``scipy.fft`` / ``numpy.fft``) and FFTW 3.3.10 (``SSE2 + AVX + AVX2 + Combined Threads``)
- **Reproduce:** ``scripts\windows\run_benchmarks.cmd``

---

## 1. ``keel::fft`` vs PocketFFT (Single-Threaded)

${Fence}text
$OutPocket
${Fence}

---

## 2. ``keel::fft`` vs FFTW 3.3.10 — Single-Threaded (``--threads 1``)

${Fence}text
$OutFftw1T
${Fence}

---

## 3. ``keel::fft`` vs FFTW 3.3.10 — Multi-Threaded (``--threads 0``, Physical Cores)

${Fence}text
$OutFftwMT
${Fence}
"@ + "`n"

$MdLf = $Md -replace "`r`n", "`n"
[System.IO.File]::WriteAllText($OutMd, $MdLf, (New-Object System.Text.UTF8Encoding($false)))
Write-Host ("==> Saved benchmark report to: {0}" -f $OutMd) -ForegroundColor Green
