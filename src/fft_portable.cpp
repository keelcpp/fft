#include "fft_portable_impl.h"

namespace keel::fft::detail {

void fft_small_codelet_f64(const c64* src, c64* dst, usize n, FftDirection dir, f64 scale) noexcept {
    portable::small_codelet(src, dst, n, dir, scale);
}

void fft_small_codelet_f32(const c32* src, c32* dst, usize n, FftDirection dir, f32 scale) noexcept {
    portable::small_codelet(src, dst, n, dir, scale);
}

void stockham_exec_aos_f64(const c64* src, c64* dst,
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

void stockham_exec_aos_f32(const c32* src, c32* dst,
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

void stockham_exec_aos_to_soa_f64(const c64* src, f64* dst_re, f64* dst_im,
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

void stockham_exec_aos_to_soa_f32(const c32* src, f32* dst_re, f32* dst_im,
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

void stockham_exec_soa_to_aos_f64(f64* src_re, f64* src_im, c64* dst,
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

void stockham_exec_soa_to_aos_f32(f32* src_re, f32* src_im, c32* dst,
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

void stockham_exec_soa_f64(f64* io_re, f64* io_im,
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

void stockham_exec_soa_f32(f32* io_re, f32* io_im,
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

void bluestein_pre_chirp_f64(const c64* src, usize src_len, usize conv_m,
                             const f64* chirp_re, const f64* chirp_im,
                             FftDirection dir, f64* u_re, f64* u_im) noexcept {
    portable::bluestein_pre_chirp(src, src_len, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pre_chirp_f32(const c32* src, usize src_len, usize conv_m,
                             const f32* chirp_re, const f32* chirp_im,
                             FftDirection dir, f32* u_re, f32* u_im) noexcept {
    portable::bluestein_pre_chirp(src, src_len, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pre_chirp_soa_f64(const f64* src_re, const f64* src_im, usize n, usize conv_m,
                                 const f64* chirp_re, const f64* chirp_im,
                                 FftDirection dir, f64* u_re, f64* u_im) noexcept {
    portable::bluestein_pre_chirp_soa(src_re, src_im, n, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pre_chirp_soa_f32(const f32* src_re, const f32* src_im, usize n, usize conv_m,
                                 const f32* chirp_re, const f32* chirp_im,
                                 FftDirection dir, f32* u_re, f32* u_im) noexcept {
    portable::bluestein_pre_chirp_soa(src_re, src_im, n, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pointwise_mul_f64(f64* u_re, f64* u_im,
                                 const f64* vf_re, const f64* vf_im,
                                 usize conv_m, FftDirection dir) noexcept {
    portable::bluestein_pointwise_mul(u_re, u_im, vf_re, vf_im, conv_m, dir);
}

void bluestein_pointwise_mul_f32(f32* u_re, f32* u_im,
                                 const f32* vf_re, const f32* vf_im,
                                 usize conv_m, FftDirection dir) noexcept {
    portable::bluestein_pointwise_mul(u_re, u_im, vf_re, vf_im, conv_m, dir);
}

void bluestein_post_chirp_f64(const f64* u_re, const f64* u_im, usize n,
                              const f64* chirp_re, const f64* chirp_im,
                              FftDirection dir, f64 combined_scale, c64* dst) noexcept {
    portable::bluestein_post_chirp(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst);
}

void bluestein_post_chirp_f32(const f32* u_re, const f32* u_im, usize n,
                              const f32* chirp_re, const f32* chirp_im,
                              FftDirection dir, f32 combined_scale, c32* dst) noexcept {
    portable::bluestein_post_chirp(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst);
}

void bluestein_post_chirp_soa_f64(const f64* u_re, const f64* u_im, usize n,
                                  const f64* chirp_re, const f64* chirp_im,
                                  FftDirection dir, f64 combined_scale,
                                  f64* dst_re, f64* dst_im) noexcept {
    portable::bluestein_post_chirp_soa(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst_re, dst_im);
}

void bluestein_post_chirp_soa_f32(const f32* u_re, const f32* u_im, usize n,
                                  const f32* chirp_re, const f32* chirp_im,
                                  FftDirection dir, f32 combined_scale,
                                  f32* dst_re, f32* dst_im) noexcept {
    portable::bluestein_post_chirp_soa(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst_re, dst_im);
}

void rfft_untwist_f64(const f64* z_re, const f64* z_im, usize n,
                      const f64* w_re, const f64* w_im, f64 scale,
                      c64* dst, bool write_conjugate_tail) noexcept {
    if (write_conjugate_tail) {
        portable::rfft_untwist_body<f64, true>(z_re, z_im, n, w_re, w_im, scale, dst);
    } else {
        portable::rfft_untwist_body<f64, false>(z_re, z_im, n, w_re, w_im, scale, dst);
    }
}

void rfft_untwist_f32(const f32* z_re, const f32* z_im, usize n,
                      const f32* w_re, const f32* w_im, f32 scale,
                      c32* dst, bool write_conjugate_tail) noexcept {
    if (write_conjugate_tail) {
        portable::rfft_untwist_body<f32, true>(z_re, z_im, n, w_re, w_im, scale, dst);
    } else {
        portable::rfft_untwist_body<f32, false>(z_re, z_im, n, w_re, w_im, scale, dst);
    }
}

void irfft_twist_f64(const c64* half_src, usize n,
                     const f64* w_re, const f64* w_im,
                     f64* z_re, f64* z_im) noexcept {
    portable::irfft_twist_body(half_src, n, w_re, w_im, z_re, z_im);
}

void irfft_twist_f32(const c32* half_src, usize n,
                     const f32* w_re, const f32* w_im,
                     f32* z_re, f32* z_im) noexcept {
    portable::irfft_twist_body(half_src, n, w_re, w_im, z_re, z_im);
}

} // namespace keel::fft::detail
