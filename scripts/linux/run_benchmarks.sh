#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build-bench"
FFTW_CACHE="${BUILD_DIR}/_fftw"
FFTW_LIB="${FFTW_CACHE}/lib"
RESULTS_DIR="${REPO_ROOT}/benchmarks/results"

ARCH_RAW="$(uname -m)"
case "${ARCH_RAW}" in
    x86_64|amd64) ARCH_TAG="x64" ;;
    aarch64|arm64) ARCH_TAG="arm64" ;;
    *) ARCH_TAG="${ARCH_RAW}" ;;
esac
OUT_MD="${RESULTS_DIR}/linux-${ARCH_TAG}.md"

ESTIMATE_ONLY=0
SKIP_FFTW=0
for arg in "$@"; do
    case "${arg}" in
        --estimate-only) ESTIMATE_ONLY=1 ;;
        --skip-fftw)     SKIP_FFTW=1 ;;
    esac
done

mkdir -p "${BUILD_DIR}" "${RESULTS_DIR}"
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"

# ------------------------------------------------------------------------------
# 1. Fetch & build FFTW 3.3.10 (f64 + f32, SIMD + combined threads)
# ------------------------------------------------------------------------------
if [[ "${SKIP_FFTW}" -eq 0 ]]; then
    if [[ ! -f "${FFTW_LIB}/libfftw3.so" && ! -f "${FFTW_LIB}/libfftw3.dylib" ]]; then
        echo "==> Preparing FFTW 3.3.10..."
        mkdir -p "${FFTW_CACHE}" "${FFTW_LIB}"

        TARBALL="${FFTW_CACHE}/fftw-3.3.10.tar.gz"
        EXPECTED_SHA256="56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467"

        if [[ ! -f "${TARBALL}" ]]; then
            echo "    Downloading https://www.fftw.org/fftw-3.3.10.tar.gz ..."
            curl -fsSL "https://www.fftw.org/fftw-3.3.10.tar.gz" -o "${TARBALL}"
        fi

        if command -v sha256sum >/dev/null 2>&1; then
            ACTUAL_SHA256="$(sha256sum "${TARBALL}" | awk '{print $1}')"
        else
            ACTUAL_SHA256="$(shasum -a 256 "${TARBALL}" | awk '{print $1}')"
        fi
        if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]]; then
            echo "FFTW 3.3.10 SHA-256 mismatch: expected ${EXPECTED_SHA256}, got ${ACTUAL_SHA256}" >&2
            exit 1
        fi

        FFTW_SRC="${FFTW_CACHE}/fftw-3.3.10"
        if [[ ! -f "${FFTW_SRC}/CMakeLists.txt" ]]; then
            tar -xzf "${TARBALL}" -C "${FFTW_CACHE}"
        fi

        SIMD_FLAGS=()
        if [[ "${ARCH_TAG}" == "x64" ]]; then
            SIMD_FLAGS=(-DENABLE_SSE2=ON -DENABLE_AVX=ON -DENABLE_AVX2=ON)
        fi

        for prec in f64 f32; do
            FLOAT_FLAG="OFF"
            [[ "${prec}" == "f32" ]] && FLOAT_FLAG="ON"
            BDIR="${FFTW_CACHE}/build-${prec}"
            echo "    Building FFTW 3.3.10 (${prec})..."
            cmake -S "${FFTW_SRC}" -B "${BDIR}" \
                -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
                -DCMAKE_BUILD_TYPE=Release \
                -DBUILD_SHARED_LIBS=ON \
                -DBUILD_TESTS=OFF \
                -DDISABLE_FORTRAN=ON \
                -DENABLE_FLOAT="${FLOAT_FLAG}" \
                -DENABLE_THREADS=ON \
                -DWITH_COMBINED_THREADS=ON \
                "${SIMD_FLAGS[@]}"
            cmake --build "${BDIR}" -j "${JOBS}"
            find "${BDIR}" -maxdepth 2 \( -name "libfftw3*.so*" -o -name "libfftw3*.dylib" \) -exec cp -Pf {} "${FFTW_LIB}/" \;
        done
    fi
fi

# ------------------------------------------------------------------------------
# 2. Configure & build keel::fft benchmarks (Release, -O3 -march=native)
# ------------------------------------------------------------------------------
echo "==> Building keel::fft benchmarks (Release)..."
cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DKEEL_FFT_BUILD_BENCHMARKS=ON \
    -DKEEL_FFT_BUILD_TESTS=OFF
cmake --build "${BUILD_DIR}" --target bench_fft bench_vs_fftw -j "${JOBS}"

# ------------------------------------------------------------------------------
# 3. Collect hardware & build metadata
# ------------------------------------------------------------------------------
CPU_NAME="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | xargs || uname -p)"
LOG_CORES="${JOBS}"
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
OS_INFO="$(uname -sr)"
DATE_UTC="$(date -u '+%Y-%m-%d %H:%M UTC')"
CXX_COMP="$(grep -m1 '^CMAKE_CXX_COMPILER:' "${BUILD_DIR}/CMakeCache.txt" 2>/dev/null | cut -d= -f2- | xargs basename || echo c++)"

# ------------------------------------------------------------------------------
# 4. Run benchmarks & write benchmarks/results/linux-<arch>.md
# ------------------------------------------------------------------------------
echo "==> Running bench_fft (keel::fft vs PocketFFT)..."
OUT_POCKET="$("${BUILD_DIR}/bench_fft")"

EXTRA_ARGS=()
[[ "${ESTIMATE_ONLY}" -eq 1 ]] && EXTRA_ARGS+=(--estimate-only)
[[ "${SKIP_FFTW}" -eq 0 ]]     && EXTRA_ARGS+=(--fftw-dir "${FFTW_LIB}")

echo "==> Running bench_vs_fftw (1 thread)..."
OUT_FFTW_1T="$("${BUILD_DIR}/bench_vs_fftw" --threads 1 "${EXTRA_ARGS[@]}")"

echo "==> Running bench_vs_fftw (multi-threaded, physical cores)..."
OUT_FFTW_MT="$("${BUILD_DIR}/bench_vs_fftw" --threads 0 "${EXTRA_ARGS[@]}")"

cat > "${OUT_MD}" <<EOF
# keel::fft Benchmark Report — Linux ${ARCH_TAG}

- **Date:** ${DATE_UTC}
- **Commit:** \`${GIT_SHA}\`
- **CPU:** ${CPU_NAME} (${LOG_CORES} logical threads)
- **OS:** ${OS_INFO}
- **Compiler:** \`${CXX_COMP}\` (\`Release\`, \`-O3 -march=native\`)
- **Baselines:** PocketFFT (header-only C++ engine behind \`scipy.fft\` / \`numpy.fft\`) and FFTW 3.3.10 (\`SIMD + Combined Threads\`)
- **Reproduce:** \`./scripts/linux/run_benchmarks.sh\`

---

## 1. \`keel::fft\` vs PocketFFT (Single-Threaded)

\`\`\`text
${OUT_POCKET}
\`\`\`

---

## 2. \`keel::fft\` vs FFTW 3.3.10 — Single-Threaded (\`--threads 1\`)

\`\`\`text
${OUT_FFTW_1T}
\`\`\`

---

## 3. \`keel::fft\` vs FFTW 3.3.10 — Multi-Threaded (\`--threads 0\`, Physical Cores)

\`\`\`text
${OUT_FFTW_MT}
\`\`\`
EOF

echo "==> Saved benchmark report to: ${OUT_MD}"
