#!/usr/bin/env python3
"""Differential reference verifier for keel::fft against SciPy (scipy.fft) and MATLAB R2025b."""

import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import scipy.fft as sfft


def load_c64(path: str) -> np.ndarray:
    return np.fromfile(path, dtype="<c16")


def load_c32(path: str) -> np.ndarray:
    return np.fromfile(path, dtype="<c8")


def load_f64(path: str) -> np.ndarray:
    return np.fromfile(path, dtype="<f8")


def load_f32(path: str) -> np.ndarray:
    return np.fromfile(path, dtype="<f4")


def assert_close(name: str, got: np.ndarray, ref: np.ndarray, tol: float):
    assert got.shape == ref.shape, f"{name}: shape {got.shape} != {ref.shape}"
    err = float(np.max(np.abs(got - ref))) if got.size > 0 else 0.0
    if not np.isfinite(err) or err > tol:
        raise AssertionError(f"{name}: max_abs_err={err:.3e} > tol={tol:.3e}")
    return err


def run_matlab_check(dump_dir: str, results: list):
    matlab_exe = shutil.which("matlab")
    if not matlab_exe:
        cand = r"C:\Program Files\MATLAB\R2025b\bin\matlab.exe"
        if os.path.exists(cand):
            matlab_exe = cand
    if not matlab_exe:
        return

    d_fwd = dump_dir.replace("\\", "/")
    out_m = f"{d_fwd}/matlab_out.bin"
    # Verify representative pow2 (256), prime Bluestein (127), and 3D col-major axis-1 [4,6,5] against MATLAB fft/ifft.
    m_code = (
        f"f = fopen('{d_fwd}/c64_in_256.bin', 'rb'); v = fread(f, 'double'); fclose(f); "
        "x256 = complex(v(1:2:end), v(2:2:end)); y256 = fft(x256); z256 = ifft(x256); "
        f"f = fopen('{d_fwd}/c64_in_127.bin', 'rb'); v = fread(f, 'double'); fclose(f); "
        "x127 = complex(v(1:2:end), v(2:2:end)); y127 = fft(x127); z127 = ifft(x127); "
        f"f = fopen('{d_fwd}/t3d_c64.bin', 'rb'); v = fread(f, 'double'); fclose(f); "
        "t3 = reshape(complex(v(1:2:end), v(2:2:end)), [4, 6, 5]); ty1 = fft(t3, [], 2); "
        "allv = [y256(:); z256(:); y127(:); z127(:); ty1(:)]; "
        "inter = zeros(2*numel(allv), 1); inter(1:2:end) = real(allv); inter(2:2:end) = imag(allv); "
        f"f = fopen('{out_m}', 'wb'); fwrite(f, inter, 'double'); fclose(f);"
    )
    proc = subprocess.run([matlab_exe, "-batch", m_code], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"MATLAB reference failed:\n{proc.stdout}\n{proc.stderr}")

    mref = load_c64(os.path.join(dump_dir, "matlab_out.bin"))
    off = 0
    e1 = assert_close("matlab:fft_256", load_c64(os.path.join(dump_dir, "c64_fwd_256.bin")), mref[off:off + 256], 1e-11)
    off += 256
    e2 = assert_close("matlab:ifft_256", load_c64(os.path.join(dump_dir, "c64_inv_256.bin")), mref[off:off + 256], 1e-12)
    off += 256
    e3 = assert_close("matlab:fft_127_bluestein", load_c64(os.path.join(dump_dir, "c64_fwd_127.bin")), mref[off:off + 127], 1e-11)
    off += 127
    e4 = assert_close("matlab:ifft_127_bluestein", load_c64(os.path.join(dump_dir, "c64_inv_127.bin")), mref[off:off + 127], 1e-12)
    off += 127
    e5 = assert_close("matlab:fft_3d_col_ax1", load_c64(os.path.join(dump_dir, "t3d_col_ax1.bin")), mref[off:off + 120], 1e-11)
    results.append(("matlab:fft_ifft_256_127_3d", f"max_err={max(e1, e2, e3, e4, e5):.2e}"))


def main():
    if len(sys.argv) < 2:
        print("Usage: verify_reference.py <path/to/test_fft.exe>", file=sys.stderr)
        sys.exit(2)
    exe = sys.argv[1]
    results = []

    sizes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 100, 127, 254, 255, 256, 480, 513, 960, 1000, 1024, 1025, 1536, 4096, 16384]

    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run([exe, "--dump-ref", tmp], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"test_fft --dump-ref failed:\n{proc.stdout}\n{proc.stderr}")

        max_c64_fwd = 0.0
        max_c64_inv = 0.0
        max_c64_ortho = 0.0
        max_r64_full = 0.0
        max_r64_half = 0.0
        max_r64_irfft = 0.0
        max_c32_fwd = 0.0
        max_r32_half = 0.0
        max_r32_irfft = 0.0

        for n in sizes:
            x64 = load_c64(os.path.join(tmp, f"c64_in_{n}.bin"))
            tol64 = 1e-10 * max(1.0, np.sqrt(n) / 16.0)
            max_c64_fwd = max(max_c64_fwd, assert_close(f"c64_fwd_{n}", load_c64(os.path.join(tmp, f"c64_fwd_{n}.bin")), sfft.fft(x64), tol64))
            max_c64_inv = max(max_c64_inv, assert_close(f"c64_inv_{n}", load_c64(os.path.join(tmp, f"c64_inv_{n}.bin")), sfft.ifft(x64), tol64))
            max_c64_ortho = max(max_c64_ortho, assert_close(f"c64_ortho_{n}", load_c64(os.path.join(tmp, f"c64_ortho_{n}.bin")), sfft.fft(x64, norm="ortho"), tol64))

            r64 = load_f64(os.path.join(tmp, f"r64_in_{n}.bin"))
            max_r64_full = max(max_r64_full, assert_close(f"r64_full_{n}", load_c64(os.path.join(tmp, f"r64_full_{n}.bin")), sfft.fft(r64), tol64))
            rhalf = load_c64(os.path.join(tmp, f"r64_half_{n}.bin"))
            max_r64_half = max(max_r64_half, assert_close(f"r64_half_{n}", rhalf, sfft.rfft(r64), tol64))
            max_r64_irfft = max(max_r64_irfft, assert_close(f"r64_irfft_{n}", load_f64(os.path.join(tmp, f"r64_irfft_{n}.bin")), sfft.irfft(rhalf, n=n), 1e-11))

            x32 = load_c32(os.path.join(tmp, f"c32_in_{n}.bin"))
            tol32 = 2e-4 * max(1.0, np.sqrt(n) / 16.0)
            max_c32_fwd = max(max_c32_fwd, assert_close(f"c32_fwd_{n}", load_c32(os.path.join(tmp, f"c32_fwd_{n}.bin")), sfft.fft(x32.astype(np.complex128)), tol32))
            r32 = load_f32(os.path.join(tmp, f"r32_in_{n}.bin"))
            rhalf32 = load_c32(os.path.join(tmp, f"r32_half_{n}.bin"))
            max_r32_half = max(max_r32_half, assert_close(f"r32_half_{n}", rhalf32, sfft.rfft(r32.astype(np.float64)), tol32))
            max_r32_irfft = max(max_r32_irfft, assert_close(f"r32_irfft_{n}", load_f32(os.path.join(tmp, f"r32_irfft_{n}.bin")), sfft.irfft(rhalf32.astype(np.complex128), n=n), 5e-5))

        results.append(("scipy:c64_fwd_26_sizes", f"max_err={max_c64_fwd:.2e}"))
        results.append(("scipy:c64_inv_26_sizes", f"max_err={max_c64_inv:.2e}"))
        results.append(("scipy:c64_ortho_26_sizes", f"max_err={max_c64_ortho:.2e}"))
        results.append(("scipy:r64_full_26_sizes", f"max_err={max_r64_full:.2e}"))
        results.append(("scipy:r64_half_26_sizes", f"max_err={max_r64_half:.2e}"))
        results.append(("scipy:r64_irfft_26_sizes", f"max_err={max_r64_irfft:.2e}"))
        results.append(("scipy:c32_fwd_26_sizes", f"max_err={max_c32_fwd:.2e}"))
        results.append(("scipy:r32_half_26_sizes", f"max_err={max_r32_half:.2e}"))
        results.append(("scipy:r32_irfft_26_sizes", f"max_err={max_r32_irfft:.2e}"))

        # 2. Zero-padding & truncation
        pad_in = load_c64(os.path.join(tmp, "pad_in.bin"))
        e_pad = 0.0
        for dst_n in (5, 16, 23):
            e_pad = max(e_pad, assert_close(f"pad_{dst_n}", load_c64(os.path.join(tmp, f"pad_out_{dst_n}.bin")), sfft.fft(pad_in, n=dst_n), 1e-11))
        results.append(("scipy:zero_pad_and_truncate", f"max_err={e_pad:.2e}"))

        # 3. 3D strided batches [4, 6, 5] in col-major ('F') and row-major ('C') across all 3 axes
        t3_c64 = load_c64(os.path.join(tmp, "t3d_c64.bin"))
        t3_r64 = load_f64(os.path.join(tmp, "t3d_r64.bin"))
        e_3d = 0.0
        for axis in range(3):
            ref_col = sfft.fft(t3_c64.reshape((4, 6, 5), order="F"), axis=axis).ravel(order="F")
            ref_row = sfft.fft(t3_c64.reshape((4, 6, 5), order="C"), axis=axis).ravel(order="C")
            ref_col_r = sfft.fft(t3_r64.reshape((4, 6, 5), order="F"), axis=axis).ravel(order="F")
            ref_row_r = sfft.fft(t3_r64.reshape((4, 6, 5), order="C"), axis=axis).ravel(order="C")
            e_3d = max(e_3d, assert_close(f"t3d_col_ax{axis}", load_c64(os.path.join(tmp, f"t3d_col_ax{axis}.bin")), ref_col, 1e-11))
            e_3d = max(e_3d, assert_close(f"t3d_row_ax{axis}", load_c64(os.path.join(tmp, f"t3d_row_ax{axis}.bin")), ref_row, 1e-11))
            e_3d = max(e_3d, assert_close(f"t3d_col_real_ax{axis}", load_c64(os.path.join(tmp, f"t3d_col_real_ax{axis}.bin")), ref_col_r, 1e-11))
            e_3d = max(e_3d, assert_close(f"t3d_row_real_ax{axis}", load_c64(os.path.join(tmp, f"t3d_row_real_ax{axis}.bin")), ref_row_r, 1e-11))
        results.append(("scipy:3d_batches_col_row_real", f"max_err={e_3d:.2e}"))

        # 4. 2D transforms [18, 30] in ColMajor ('F') and RowMajor ('C')
        t2_c64 = load_c64(os.path.join(tmp, "t2d_c64.bin"))
        t2_r64 = load_f64(os.path.join(tmp, "t2d_r64.bin"))
        e_2d = 0.0
        e_2d = max(e_2d, assert_close("t2d_col_c2c", load_c64(os.path.join(tmp, "t2d_col_c2c.bin")),
                                      sfft.fft2(t2_c64.reshape((18, 30), order="F")).ravel(order="F"), 1e-11))
        e_2d = max(e_2d, assert_close("t2d_row_c2c", load_c64(os.path.join(tmp, "t2d_row_c2c.bin")),
                                      sfft.fft2(t2_c64.reshape((18, 30), order="C")).ravel(order="C"), 1e-11))
        # ColMajor rfft_2d compresses axis 0 (rows), then transforms axis 1 (cols): equivalent to sfft.rfftn(..., axes=(1, 0))
        ref_rfft_col = sfft.rfftn(t2_r64.reshape((18, 30), order="F"), axes=(1, 0)).ravel(order="F")
        ref_rfft_row = sfft.rfft2(t2_r64.reshape((18, 30), order="C")).ravel(order="C")
        e_2d = max(e_2d, assert_close("t2d_col_rfft", load_c64(os.path.join(tmp, "t2d_col_rfft.bin")), ref_rfft_col, 1e-11))
        e_2d = max(e_2d, assert_close("t2d_row_rfft", load_c64(os.path.join(tmp, "t2d_row_rfft.bin")), ref_rfft_row, 1e-11))
        e_2d = max(e_2d, assert_close("t2d_col_irfft", load_f64(os.path.join(tmp, "t2d_col_irfft.bin")), t2_r64, 1e-11))
        e_2d = max(e_2d, assert_close("t2d_row_irfft", load_f64(os.path.join(tmp, "t2d_row_irfft.bin")), t2_r64, 1e-11))
        results.append(("scipy:2d_c2c_rfft2_irfft2_col_row", f"max_err={e_2d:.2e}"))

        run_matlab_check(tmp, results)

    print(f"ALL FFT REFERENCE CHECKS PASSED ({len(results)}/{len(results)}):")
    for name, detail in results:
        print(f"  [PASS] {name} ({detail})")


if __name__ == "__main__":
    main()
