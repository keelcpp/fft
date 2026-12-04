#include "fft_portable_impl.h"

namespace keel::fft::detail {

void fft_small_codelet(const c64* src, c64* dst, usize n, FftDirection dir, f64 scale) noexcept {
    portable::small_codelet(src, dst, n, dir, scale);
}

void fft_small_codelet(const c32* src, c32* dst, usize n, FftDirection dir, f32 scale) noexcept {
    portable::small_codelet(src, dst, n, dir, scale);
}

void stockham_exec_aos(const c64* src, c64* dst,
                       const StockhamStage* stages, usize stage_count,
                       const f64* tw_re, const f64* tw_im,
                       f64* scratch_base, usize skew_stride,
                       FftDirection dir, f64 scale) noexcept {
    if (dir == FftDirection::Forward) {
        portable::stockham_exec_aos_dir<f64, false>(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, scale);
    } else {
        portable::stockham_exec_aos_dir<f64, true>(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, scale);
    }
}

void stockham_exec_aos(const c32* src, c32* dst,
                       const StockhamStage* stages, usize stage_count,
                       const f32* tw_re, const f32* tw_im,
                       f32* scratch_base, usize skew_stride,
                       FftDirection dir, f32 scale) noexcept {
    if (dir == FftDirection::Forward) {
        portable::stockham_exec_aos_dir<f32, false>(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, scale);
    } else {
        portable::stockham_exec_aos_dir<f32, true>(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, scale);
    }
}

void stockham_exec_aos_to_soa(const c64* src, f64* dst_re, f64* dst_im,
                              const StockhamStage* stages, usize stage_count,
                              const f64* tw_re, const f64* tw_im,
                              f64* scratch_tmp_re, f64* scratch_tmp_im,
                              FftDirection dir) noexcept {
    if (dir == FftDirection::Forward) {
        portable::stockham_exec_aos_to_soa_dir<f64, false>(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im);
    } else {
        portable::stockham_exec_aos_to_soa_dir<f64, true>(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im);
    }
}

void stockham_exec_aos_to_soa(const c32* src, f32* dst_re, f32* dst_im,
                              const StockhamStage* stages, usize stage_count,
                              const f32* tw_re, const f32* tw_im,
                              f32* scratch_tmp_re, f32* scratch_tmp_im,
                              FftDirection dir) noexcept {
    if (dir == FftDirection::Forward) {
        portable::stockham_exec_aos_to_soa_dir<f32, false>(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im);
    } else {
        portable::stockham_exec_aos_to_soa_dir<f32, true>(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im);
    }
}

void stockham_exec_soa_to_aos(f64* src_re, f64* src_im, c64* dst,
                              const StockhamStage* stages, usize stage_count,
                              const f64* tw_re, const f64* tw_im,
                              f64* scratch_tmp_re, f64* scratch_tmp_im,
                              FftDirection dir, f64 scale) noexcept {
    if (dir == FftDirection::Forward) {
        portable::stockham_exec_soa_to_aos_dir<f64, false>(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, scale);
    } else {
        portable::stockham_exec_soa_to_aos_dir<f64, true>(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, scale);
    }
}

void stockham_exec_soa_to_aos(f32* src_re, f32* src_im, c32* dst,
                              const StockhamStage* stages, usize stage_count,
                              const f32* tw_re, const f32* tw_im,
                              f32* scratch_tmp_re, f32* scratch_tmp_im,
                              FftDirection dir, f32 scale) noexcept {
    if (dir == FftDirection::Forward) {
        portable::stockham_exec_soa_to_aos_dir<f32, false>(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, scale);
    } else {
        portable::stockham_exec_soa_to_aos_dir<f32, true>(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, scale);
    }
}

void stockham_exec_soa(f64* io_re, f64* io_im,
                       const StockhamStage* stages, usize stage_count,
                       const f64* tw_re, const f64* tw_im,
                       f64* scratch_tmp_re, f64* scratch_tmp_im,
                       FftDirection dir) noexcept {
    if (dir == FftDirection::Forward) {
        portable::stockham_exec_soa_dir<f64, false>(io_re, io_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im);
    } else {
        portable::stockham_exec_soa_dir<f64, true>(io_re, io_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im);
    }
}

void stockham_exec_soa(f32* io_re, f32* io_im,
                       const StockhamStage* stages, usize stage_count,
                       const f32* tw_re, const f32* tw_im,
                       f32* scratch_tmp_re, f32* scratch_tmp_im,
                       FftDirection dir) noexcept {
    if (dir == FftDirection::Forward) {
        portable::stockham_exec_soa_dir<f32, false>(io_re, io_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im);
    } else {
        portable::stockham_exec_soa_dir<f32, true>(io_re, io_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im);
    }
}

void bluestein_pre_chirp(const c64* src, usize src_len, usize conv_m,
                         const f64* chirp_re, const f64* chirp_im,
                         FftDirection dir, f64* u_re, f64* u_im) noexcept {
    portable::bluestein_pre_chirp(src, src_len, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pre_chirp(const c32* src, usize src_len, usize conv_m,
                         const f32* chirp_re, const f32* chirp_im,
                         FftDirection dir, f32* u_re, f32* u_im) noexcept {
    portable::bluestein_pre_chirp(src, src_len, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pre_chirp_soa(const f64* src_re, const f64* src_im, usize n, usize conv_m,
                             const f64* chirp_re, const f64* chirp_im,
                             FftDirection dir, f64* u_re, f64* u_im) noexcept {
    portable::bluestein_pre_chirp_soa(src_re, src_im, n, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pre_chirp_soa(const f32* src_re, const f32* src_im, usize n, usize conv_m,
                             const f32* chirp_re, const f32* chirp_im,
                             FftDirection dir, f32* u_re, f32* u_im) noexcept {
    portable::bluestein_pre_chirp_soa(src_re, src_im, n, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pointwise_mul(f64* u_re, f64* u_im,
                             const f64* vf_re, const f64* vf_im,
                             usize conv_m, FftDirection dir) noexcept {
    portable::bluestein_pointwise_mul(u_re, u_im, vf_re, vf_im, conv_m, dir);
}

void bluestein_pointwise_mul(f32* u_re, f32* u_im,
                             const f32* vf_re, const f32* vf_im,
                             usize conv_m, FftDirection dir) noexcept {
    portable::bluestein_pointwise_mul(u_re, u_im, vf_re, vf_im, conv_m, dir);
}

void bluestein_post_chirp(const f64* u_re, const f64* u_im, usize n,
                          const f64* chirp_re, const f64* chirp_im,
                          FftDirection dir, f64 combined_scale, c64* dst) noexcept {
    portable::bluestein_post_chirp(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst);
}

void bluestein_post_chirp(const f32* u_re, const f32* u_im, usize n,
                          const f32* chirp_re, const f32* chirp_im,
                          FftDirection dir, f32 combined_scale, c32* dst) noexcept {
    portable::bluestein_post_chirp(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst);
}

void bluestein_post_chirp_soa(const f64* u_re, const f64* u_im, usize n,
                              const f64* chirp_re, const f64* chirp_im,
                              FftDirection dir, f64 combined_scale,
                              f64* dst_re, f64* dst_im) noexcept {
    portable::bluestein_post_chirp_soa(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst_re, dst_im);
}

void bluestein_post_chirp_soa(const f32* u_re, const f32* u_im, usize n,
                              const f32* chirp_re, const f32* chirp_im,
                              FftDirection dir, f32 combined_scale,
                              f32* dst_re, f32* dst_im) noexcept {
    portable::bluestein_post_chirp_soa(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst_re, dst_im);
}

void rfft_untwist(const f64* z_re, const f64* z_im, usize n,
                  const f64* anchor_re, const f64* anchor_im,
                  const f64* fine_re, const f64* fine_im, f64 scale,
                  c64* dst, bool write_conjugate_tail) noexcept {
    if (write_conjugate_tail) {
        portable::rfft_untwist_body<f64, true>(z_re, z_im, n, anchor_re, anchor_im, fine_re, fine_im, scale, dst);
    } else {
        portable::rfft_untwist_body<f64, false>(z_re, z_im, n, anchor_re, anchor_im, fine_re, fine_im, scale, dst);
    }
}

void rfft_untwist(const f32* z_re, const f32* z_im, usize n,
                  const f32* anchor_re, const f32* anchor_im,
                  const f32* fine_re, const f32* fine_im, f32 scale,
                  c32* dst, bool write_conjugate_tail) noexcept {
    if (write_conjugate_tail) {
        portable::rfft_untwist_body<f32, true>(z_re, z_im, n, anchor_re, anchor_im, fine_re, fine_im, scale, dst);
    } else {
        portable::rfft_untwist_body<f32, false>(z_re, z_im, n, anchor_re, anchor_im, fine_re, fine_im, scale, dst);
    }
}

void irfft_twist(const c64* half_src, usize n,
                 const f64* anchor_re, const f64* anchor_im,
                 const f64* fine_re, const f64* fine_im,
                 f64* z_re, f64* z_im) noexcept {
    portable::irfft_twist_body(half_src, n, anchor_re, anchor_im, fine_re, fine_im, z_re, z_im);
}

void irfft_twist(const c32* half_src, usize n,
                 const f32* anchor_re, const f32* anchor_im,
                 const f32* fine_re, const f32* fine_im,
                 f32* z_re, f32* z_im) noexcept {
    portable::irfft_twist_body(half_src, n, anchor_re, anchor_im, fine_re, fine_im, z_re, z_im);
}

void rfft_untwist_aos_range(const c64* z, usize n,
                            const f64* anchor_re, const f64* anchor_im,
                            const f64* fine_re, const f64* fine_im, f64 scale,
                            c64* dst, bool write_conjugate_tail,
                            usize pair_beg, usize pair_end) noexcept {
    if (write_conjugate_tail) {
        portable::rfft_untwist_aos_range_body<f64, true>(z, n, anchor_re, anchor_im, fine_re, fine_im, scale, dst, pair_beg, pair_end);
    } else {
        portable::rfft_untwist_aos_range_body<f64, false>(z, n, anchor_re, anchor_im, fine_re, fine_im, scale, dst, pair_beg, pair_end);
    }
}

void rfft_untwist_aos_range(const c32* z, usize n,
                            const f32* anchor_re, const f32* anchor_im,
                            const f32* fine_re, const f32* fine_im, f32 scale,
                            c32* dst, bool write_conjugate_tail,
                            usize pair_beg, usize pair_end) noexcept {
    if (write_conjugate_tail) {
        portable::rfft_untwist_aos_range_body<f32, true>(z, n, anchor_re, anchor_im, fine_re, fine_im, scale, dst, pair_beg, pair_end);
    } else {
        portable::rfft_untwist_aos_range_body<f32, false>(z, n, anchor_re, anchor_im, fine_re, fine_im, scale, dst, pair_beg, pair_end);
    }
}

void irfft_twist_aos_range(const c64* half_src, usize n,
                           const f64* anchor_re, const f64* anchor_im,
                           const f64* fine_re, const f64* fine_im,
                           c64* z, usize pair_beg, usize pair_end) noexcept {
    portable::irfft_twist_aos_range_body(half_src, n, anchor_re, anchor_im, fine_re, fine_im, z, pair_beg, pair_end);
}

void irfft_twist_aos_range(const c32* half_src, usize n,
                           const f32* anchor_re, const f32* anchor_im,
                           const f32* fine_re, const f32* fine_im,
                           c32* z, usize pair_beg, usize pair_end) noexcept {
    portable::irfft_twist_aos_range_body(half_src, n, anchor_re, anchor_im, fine_re, fine_im, z, pair_beg, pair_end);
}

void transpose_complex(const c64* src, usize src_ld,
                       c64* dst, usize dst_ld,
                       usize rows, usize cols) noexcept {
    portable::transpose_complex_portable(src, src_ld, dst, dst_ld, rows, cols);
}

void transpose_complex(const c32* src, usize src_ld,
                       c32* dst, usize dst_ld,
                       usize rows, usize cols) noexcept {
    portable::transpose_complex_portable(src, src_ld, dst, dst_ld, rows, cols);
}

void transpose_real(const f64* src, usize src_ld,
                    f64* dst, usize dst_ld,
                    usize rows, usize cols) noexcept {
    portable::transpose_complex_portable(src, src_ld, dst, dst_ld, rows, cols);
}

void transpose_real(const f32* src, usize src_ld,
                    f32* dst, usize dst_ld,
                    usize rows, usize cols) noexcept {
    portable::transpose_complex_portable(src, src_ld, dst, dst_ld, rows, cols);
}

void transpose_square_inplace(f64* data, usize n) noexcept {
    portable::transpose_square_inplace_portable(data, n);
}

void transpose_square_inplace(f32* data, usize n) noexcept {
    portable::transpose_square_inplace_portable(data, n);
}

void transpose_square_inplace(c64* data, usize n) noexcept {
    portable::transpose_square_inplace_portable(data, n);
}

void transpose_square_inplace(c32* data, usize n) noexcept {
    portable::transpose_square_inplace_portable(data, n);
}

void six_step_twiddle_mul_store(const c64* src, c64* dst, usize n1,
                                const f64* anchor_re, const f64* anchor_im,
                                const f64* fine_re, const f64* fine_im,
                                FftDirection dir) noexcept {
    if (dir == FftDirection::Forward) {
        portable::six_step_twiddle_mul_store_dir<f64, false>(src, dst, n1, anchor_re, anchor_im, fine_re, fine_im);
    } else {
        portable::six_step_twiddle_mul_store_dir<f64, true>(src, dst, n1, anchor_re, anchor_im, fine_re, fine_im);
    }
}

void six_step_twiddle_mul_store(const c32* src, c32* dst, usize n1,
                                const f32* anchor_re, const f32* anchor_im,
                                const f32* fine_re, const f32* fine_im,
                                FftDirection dir) noexcept {
    if (dir == FftDirection::Forward) {
        portable::six_step_twiddle_mul_store_dir<f32, false>(src, dst, n1, anchor_re, anchor_im, fine_re, fine_im);
    } else {
        portable::six_step_twiddle_mul_store_dir<f32, true>(src, dst, n1, anchor_re, anchor_im, fine_re, fine_im);
    }
}

} // namespace keel::fft::detail
