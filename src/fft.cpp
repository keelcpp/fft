#include "fft_internal.h"

#include "keel/lru_cache.h"

#include <cstdlib>

namespace keel::fft {

namespace {

// ============================================================================
// Dedicated System Allocator for Bounded Thread-Local Plan Cache
// ============================================================================
// Decoupled from `keel::default_allocator()` so `set_default_allocator()` overrides
// never dangle cached plans stored in thread-local LRU caches.

constexpr usize kCacheHeaderBytes = 64;
constexpr usize kPlanLruCapacity = 32;
constexpr usize kMaxCachedFftLen = usize{1} << 18; // 262144; larger one-off plans are freed immediately

void* cache_sys_alloc(void* /*ctx*/, usize size, usize align) noexcept {
    const usize actual_align = (align < kCacheHeaderBytes) ? kCacheHeaderBytes : align;
    const usize total = size + actual_align;
    void* raw = std::malloc(total); // keel-lint: ignore
    if (!raw) return nullptr;
    const usize raw_addr = reinterpret_cast<usize>(raw);
    const usize aligned_addr = (raw_addr + actual_align) & ~(actual_align - 1);
    void** slot = reinterpret_cast<void**>(aligned_addr - sizeof(void*));
    *slot = raw;
    return reinterpret_cast<void*>(aligned_addr);
}

void cache_sys_free(void* /*ctx*/, void* ptr, usize /*size*/, usize /*align*/) noexcept {
    if (!ptr) return;
    void** slot = reinterpret_cast<void**>(reinterpret_cast<usize>(ptr) - sizeof(void*));
    std::free(*slot); // keel-lint: ignore
}

void* cache_sys_realloc(void* ctx, void* ptr, usize old_size, usize new_size, usize align) noexcept {
    if (!ptr) return cache_sys_alloc(ctx, new_size, align);
    if (new_size == 0) {
        cache_sys_free(ctx, ptr, old_size, align);
        return nullptr;
    }
    void* next = cache_sys_alloc(ctx, new_size, align);
    if (!next) return nullptr;
    mem_copy(next, ptr, (old_size < new_size) ? old_size : new_size);
    cache_sys_free(ctx, ptr, old_size, align);
    return next;
}

Allocator g_cache_allocator{cache_sys_alloc, cache_sys_realloc, cache_sys_free, nullptr};

// ============================================================================
// Type-Dispatched Backend Bridges (`f64` & `f32`)
// ============================================================================

template <typename T>
inline void call_small_codelet(const Complex<T>* src, Complex<T>* dst, usize n, FftDirection dir, T scale) noexcept {
    if constexpr (IsSame<T, f64>) {
        detail::fft_small_codelet_f64(src, dst, n, dir, scale);
    } else {
        detail::fft_small_codelet_f32(src, dst, n, dir, scale);
    }
}

template <typename T>
inline void call_stockham_aos(const Complex<T>* src, Complex<T>* dst,
                              const detail::StockhamStage* stages, usize stage_count,
                              const T* tw_re, const T* tw_im,
                              T* scratch_base, usize skew_stride,
                              FftDirection dir, T scale) noexcept {
    if constexpr (IsSame<T, f64>) {
        detail::stockham_exec_aos_f64(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, dir, scale);
    } else {
        detail::stockham_exec_aos_f32(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, dir, scale);
    }
}

template <typename T>
inline void call_stockham_aos_to_soa(const Complex<T>* src, T* dst_re, T* dst_im,
                                     const detail::StockhamStage* stages, usize stage_count,
                                     const T* tw_re, const T* tw_im,
                                     T* tmp_re, T* tmp_im, FftDirection dir) noexcept {
    if constexpr (IsSame<T, f64>) {
        detail::stockham_exec_aos_to_soa_f64(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im, dir);
    } else {
        detail::stockham_exec_aos_to_soa_f32(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im, dir);
    }
}

template <typename T>
inline void call_stockham_soa_to_aos(T* src_re, T* src_im, Complex<T>* dst,
                                     const detail::StockhamStage* stages, usize stage_count,
                                     const T* tw_re, const T* tw_im,
                                     T* tmp_re, T* tmp_im, FftDirection dir, T scale) noexcept {
    if constexpr (IsSame<T, f64>) {
        detail::stockham_exec_soa_to_aos_f64(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im, dir, scale);
    } else {
        detail::stockham_exec_soa_to_aos_f32(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im, dir, scale);
    }
}

template <typename T>
inline void call_stockham_soa(T* io_re, T* io_im,
                              const detail::StockhamStage* stages, usize stage_count,
                              const T* tw_re, const T* tw_im,
                              T* tmp_re, T* tmp_im, FftDirection dir) noexcept {
    if constexpr (IsSame<T, f64>) {
        detail::stockham_exec_soa_f64(io_re, io_im, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im, dir);
    } else {
        detail::stockham_exec_soa_f32(io_re, io_im, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im, dir);
    }
}

template <typename T>
inline void call_bluestein_pre(const Complex<T>* src, usize src_len, usize conv_m,
                               const T* cr, const T* ci, FftDirection dir, T* ur, T* ui) noexcept {
    if constexpr (IsSame<T, f64>) {
        detail::bluestein_pre_chirp_f64(src, src_len, conv_m, cr, ci, dir, ur, ui);
    } else {
        detail::bluestein_pre_chirp_f32(src, src_len, conv_m, cr, ci, dir, ur, ui);
    }
}

template <typename T>
inline void call_bluestein_pre_soa(const T* sr, const T* si, usize n, usize conv_m,
                                   const T* cr, const T* ci, FftDirection dir, T* ur, T* ui) noexcept {
    if constexpr (IsSame<T, f64>) {
        detail::bluestein_pre_chirp_soa_f64(sr, si, n, conv_m, cr, ci, dir, ur, ui);
    } else {
        detail::bluestein_pre_chirp_soa_f32(sr, si, n, conv_m, cr, ci, dir, ur, ui);
    }
}

template <typename T>
inline void call_bluestein_mul(T* ur, T* ui, const T* vr, const T* vi, usize conv_m, FftDirection dir) noexcept {
    if constexpr (IsSame<T, f64>) {
        detail::bluestein_pointwise_mul_f64(ur, ui, vr, vi, conv_m, dir);
    } else {
        detail::bluestein_pointwise_mul_f32(ur, ui, vr, vi, conv_m, dir);
    }
}

template <typename T>
inline void call_bluestein_post(const T* ur, const T* ui, usize n,
                                const T* cr, const T* ci, FftDirection dir, T scale, Complex<T>* dst) noexcept {
    if constexpr (IsSame<T, f64>) {
        detail::bluestein_post_chirp_f64(ur, ui, n, cr, ci, dir, scale, dst);
    } else {
        detail::bluestein_post_chirp_f32(ur, ui, n, cr, ci, dir, scale, dst);
    }
}

template <typename T>
inline void call_bluestein_post_soa(const T* ur, const T* ui, usize n,
                                    const T* cr, const T* ci, FftDirection dir, T scale, T* dr, T* di) noexcept {
    if constexpr (IsSame<T, f64>) {
        detail::bluestein_post_chirp_soa_f64(ur, ui, n, cr, ci, dir, scale, dr, di);
    } else {
        detail::bluestein_post_chirp_soa_f32(ur, ui, n, cr, ci, dir, scale, dr, di);
    }
}

template <typename T>
inline void call_rfft_untwist(const T* zr, const T* zi, usize n,
                              const T* wr, const T* wi, T scale, Complex<T>* dst, bool full_tail) noexcept {
    if constexpr (IsSame<T, f64>) {
        detail::rfft_untwist_f64(zr, zi, n, wr, wi, scale, dst, full_tail);
    } else {
        detail::rfft_untwist_f32(zr, zi, n, wr, wi, scale, dst, full_tail);
    }
}

template <typename T>
inline void call_irfft_twist(const Complex<T>* half_src, usize n,
                             const T* wr, const T* wi, T* zr, T* zi) noexcept {
    if constexpr (IsSame<T, f64>) {
        detail::irfft_twist_f64(half_src, n, wr, wi, zr, zi);
    } else {
        detail::irfft_twist_f32(half_src, n, wr, wi, zr, zi);
    }
}

// ============================================================================
// Twiddle & Bluestein Table Builders
// ============================================================================

template <typename T>
void populate_stage_twiddles(const detail::StockhamStage* stages, usize stage_count,
                             T* tw_re, T* tw_im) noexcept {
    for (usize s = 0; s < stage_count; ++s) {
        const usize l = stages[s].l;
        if (l <= 1) continue;
        const usize r = as<usize>(stages[s].radix);
        const usize span = r * l;
        const f64 base_angle = -2.0 * kPi / as<f64>(span);
        T* wr = tw_re + stages[s].tw_off;
        T* wi = tw_im + stages[s].tw_off;
        for (usize p = 1; p < r; ++p) {
            T* p_wr = wr + (p - 1) * l;
            T* p_wi = wi + (p - 1) * l;
            p_wr[0] = T(1);
            p_wi[0] = T(0);
            const f64 p_angle = base_angle * as<f64>(p);
            for (usize k = 1; k < l; ++k) {
                const f64 theta = p_angle * as<f64>(k);
                p_wr[k] = as<T>(keel::cos(theta));
                p_wi[k] = as<T>(keel::sin(theta));
            }
        }
    }
}

template <typename T>
[[nodiscard]] constexpr bool is_direct_codelet_len(usize n) noexcept {
    return n == 1 || n == 2 || n == 3 || n == 4 || n == 5 || n == 8 || n == 16;
}

} // namespace

// ============================================================================
// FftPlan1DT<T>::Impl Definition & Core Execution Recipes
// ============================================================================

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
struct FftPlan1DT<T>::Impl {
    Allocator* alloc = nullptr;
    usize n = 0;
    FftAlgorithm algo = FftAlgorithm::Trivial;
    bool pow2 = false;
    bool codelet = false;

    // Stockham Mixed-Radix `{2, 3, 4, 5, 8}`
    detail::StockhamStage stages[detail::kMaxStockhamStages]{};
    usize stage_count = 0;
    Array<T> tw_re;
    Array<T> tw_im;

    // Bluestein Chirp-Z Convolution (`conv_m` smooth `{2, 3, 5}`)
    usize conv_m = 0;
    detail::StockhamStage conv_stages[detail::kMaxStockhamStages]{};
    usize conv_stage_count = 0;
    Array<T> conv_tw_re;
    Array<T> conv_tw_im;
    Array<T> chirp_re;
    Array<T> chirp_im;
    Array<T> vf_re;
    Array<T> vf_im;

    // Universal Half-Size RFFT / IRFFT (`n >= 2 && (n % 2 == 0)`)
    Impl* half_impl = nullptr;
    Array<T> rfft_w_re;
    Array<T> rfft_w_im;

    usize max_scratch_bytes = 0;

    explicit Impl(Allocator* a) noexcept
        : alloc(a), tw_re(a), tw_im(a), conv_tw_re(a), conv_tw_im(a),
          chirp_re(a), chirp_im(a), vf_re(a), vf_im(a), rfft_w_re(a), rfft_w_im(a) {}

    ~Impl() noexcept {
        if (half_impl != nullptr) {
            half_impl->~Impl();
            alloc->free_bytes(half_impl, sizeof(Impl), alignof(Impl));
            half_impl = nullptr;
        }
    }

    [[nodiscard]] usize c2c_aos_scratch_bytes() const noexcept {
        const usize pad_src_bytes = n * sizeof(Complex<T>) + 128;
        if (codelet) {
            return pad_src_bytes;
        }
        if (algo == FftAlgorithm::Stockham) {
            return pad_src_bytes + 4 * detail::soa_skew_stride<T>(n) * sizeof(T) + 128;
        }
        return 4 * detail::soa_skew_stride<T>(conv_m) * sizeof(T) + 128;
    }

    [[nodiscard]] usize soa_bridge_scratch_bytes() const noexcept {
        if (algo != FftAlgorithm::Bluestein) {
            return (stage_count >= 2) ? (2 * detail::soa_skew_stride<T>(n) * sizeof(T) + 128) : 0;
        }
        return 4 * detail::soa_skew_stride<T>(conv_m) * sizeof(T) + 128;
    }

    void compute_scratch_budget() noexcept {
        usize hi = c2c_aos_scratch_bytes();
        if (half_impl != nullptr) {
            const usize half = n >> 1;
            const usize rfft_bytes = n * sizeof(T) + (half + 1) * sizeof(Complex<T>) +
                                     2 * detail::soa_skew_stride<T>(half) * sizeof(T) +
                                     half_impl->soa_bridge_scratch_bytes() + 256;
            if (rfft_bytes > hi) hi = rfft_bytes;
        } else {
            const usize odd_rfft_bytes = 2 * n * sizeof(Complex<T>) + c2c_aos_scratch_bytes() + 256;
            if (odd_rfft_bytes > hi) hi = odd_rfft_bytes;
        }
        max_scratch_bytes = hi + 512;
    }

    // Core exact-length (`src_len == n` for Stockham/codelet; `src_len <= n` supported natively by Bluestein)
    void exec_c2c_exact_or_padded(const Complex<T>* src, usize src_len, Complex<T>* dst,
                                  FftDirection dir, T scale, Arena& scratch) const noexcept {
        const usize use_len = (src_len < n) ? src_len : n;
        if (algo == FftAlgorithm::Bluestein) {
            ArenaTemp temp = scratch.begin_temp();
            const usize skew = detail::soa_skew_stride<T>(conv_m);
            MutArrayRef<T> work = temp.alloc_slice<T>(4 * skew, 64);
            T* u_re = work.data();
            T* u_im = u_re + skew;
            T* tmp_re = u_re + 2 * skew;
            T* tmp_im = u_re + 3 * skew;

            call_bluestein_pre(src, use_len, conv_m, chirp_re.data(), chirp_im.data(), dir, u_re, u_im);
            call_stockham_soa(u_re, u_im, conv_stages, conv_stage_count,
                              conv_tw_re.data(), conv_tw_im.data(), tmp_re, tmp_im, FftDirection::Forward);
            call_bluestein_mul(u_re, u_im, vf_re.data(), vf_im.data(), conv_m, dir);
            call_stockham_soa(u_re, u_im, conv_stages, conv_stage_count,
                              conv_tw_re.data(), conv_tw_im.data(), tmp_re, tmp_im, FftDirection::Inverse);
            const T combined_scale = scale / as<T>(conv_m);
            call_bluestein_post(u_re, u_im, n, chirp_re.data(), chirp_im.data(), dir, combined_scale, dst);
            return;
        }

        ArenaTemp temp = scratch.begin_temp();
        const Complex<T>* eff_src = src;
        if (use_len < n) {
            MutArrayRef<Complex<T>> padded = temp.alloc_slice<Complex<T>>(n, 64);
            if (use_len > 0) {
                mem_copy(padded.data(), src, use_len * sizeof(Complex<T>));
            }
            mem_zero(padded.data() + use_len, (n - use_len) * sizeof(Complex<T>));
            eff_src = padded.data();
        }

        if (codelet) {
            call_small_codelet(eff_src, dst, n, dir, scale);
            return;
        }

        const usize skew = detail::soa_skew_stride<T>(n);
        MutArrayRef<T> work = temp.alloc_slice<T>(4 * skew, 64);
        call_stockham_aos(eff_src, dst, stages, stage_count, tw_re.data(), tw_im.data(),
                          work.data(), skew, dir, scale);
    }

    void exec_aos_to_soa(const Complex<T>* src, T* dst_re, T* dst_im,
                         FftDirection dir, Arena& scratch) const noexcept {
        if (algo == FftAlgorithm::Bluestein) {
            ArenaTemp temp = scratch.begin_temp();
            const usize skew = detail::soa_skew_stride<T>(conv_m);
            MutArrayRef<T> work = temp.alloc_slice<T>(4 * skew, 64);
            T* u_re = work.data();
            T* u_im = u_re + skew;
            T* tmp_re = u_re + 2 * skew;
            T* tmp_im = u_re + 3 * skew;

            call_bluestein_pre(src, n, conv_m, chirp_re.data(), chirp_im.data(), dir, u_re, u_im);
            call_stockham_soa(u_re, u_im, conv_stages, conv_stage_count,
                              conv_tw_re.data(), conv_tw_im.data(), tmp_re, tmp_im, FftDirection::Forward);
            call_bluestein_mul(u_re, u_im, vf_re.data(), vf_im.data(), conv_m, dir);
            call_stockham_soa(u_re, u_im, conv_stages, conv_stage_count,
                              conv_tw_re.data(), conv_tw_im.data(), tmp_re, tmp_im, FftDirection::Inverse);
            call_bluestein_post_soa(u_re, u_im, n, chirp_re.data(), chirp_im.data(),
                                    dir, T(1) / as<T>(conv_m), dst_re, dst_im);
            return;
        }

        if (stage_count <= 1) {
            call_stockham_aos_to_soa<T>(src, dst_re, dst_im, stages, stage_count,
                                        tw_re.data(), tw_im.data(), nullptr, nullptr, dir);
            return;
        }
        ArenaTemp temp = scratch.begin_temp();
        const usize skew = detail::soa_skew_stride<T>(n);
        MutArrayRef<T> tmp = temp.alloc_slice<T>(2 * skew, 64);
        call_stockham_aos_to_soa(src, dst_re, dst_im, stages, stage_count,
                                 tw_re.data(), tw_im.data(), tmp.data(), tmp.data() + skew, dir);
    }

    void exec_soa_to_aos(T* src_re, T* src_im, Complex<T>* dst,
                         FftDirection dir, T scale, Arena& scratch) const noexcept {
        if (algo == FftAlgorithm::Bluestein) {
            ArenaTemp temp = scratch.begin_temp();
            const usize skew = detail::soa_skew_stride<T>(conv_m);
            MutArrayRef<T> work = temp.alloc_slice<T>(4 * skew, 64);
            T* u_re = work.data();
            T* u_im = u_re + skew;
            T* tmp_re = u_re + 2 * skew;
            T* tmp_im = u_re + 3 * skew;

            call_bluestein_pre_soa(src_re, src_im, n, conv_m, chirp_re.data(), chirp_im.data(), dir, u_re, u_im);
            call_stockham_soa(u_re, u_im, conv_stages, conv_stage_count,
                              conv_tw_re.data(), conv_tw_im.data(), tmp_re, tmp_im, FftDirection::Forward);
            call_bluestein_mul(u_re, u_im, vf_re.data(), vf_im.data(), conv_m, dir);
            call_stockham_soa(u_re, u_im, conv_stages, conv_stage_count,
                              conv_tw_re.data(), conv_tw_im.data(), tmp_re, tmp_im, FftDirection::Inverse);
            call_bluestein_post(u_re, u_im, n, chirp_re.data(), chirp_im.data(),
                                dir, scale / as<T>(conv_m), dst);
            return;
        }

        if (stage_count <= 1) {
            call_stockham_soa_to_aos<T>(src_re, src_im, dst, stages, stage_count,
                                        tw_re.data(), tw_im.data(), nullptr, nullptr, dir, scale);
            return;
        }
        ArenaTemp temp = scratch.begin_temp();
        const usize skew = detail::soa_skew_stride<T>(n);
        MutArrayRef<T> tmp = temp.alloc_slice<T>(2 * skew, 64);
        call_stockham_soa_to_aos(src_re, src_im, dst, stages, stage_count,
                                 tw_re.data(), tw_im.data(), tmp.data(), tmp.data() + skew, dir, scale);
    }

    void exec_rfft_core(ArrayRef<T> real_src, Complex<T>* dst, bool full_complex_tail,
                        FftNormalization norm, Arena& scratch) const noexcept {
        const T scale = detail::compute_norm_scale<T>(n, FftDirection::Forward, norm);
        const usize use_len = (real_src.size() < n) ? real_src.size() : n;

        if (n == 1) {
            const T x0 = (use_len > 0) ? real_src[0] : T(0);
            dst[0] = Complex<T>(x0 * scale, T(0));
            return;
        }

        if (half_impl != nullptr) {
            ArenaTemp temp = scratch.begin_temp();
            const T* eff_real = real_src.data();
            if (use_len < n) {
                MutArrayRef<T> pad = temp.alloc_slice<T>(n, 64);
                if (use_len > 0) {
                    mem_copy(pad.data(), real_src.data(), use_len * sizeof(T));
                }
                mem_zero(pad.data() + use_len, (n - use_len) * sizeof(T));
                eff_real = pad.data();
            }

            const usize half = n >> 1;
            const usize skew = detail::soa_skew_stride<T>(half);
            MutArrayRef<T> z = temp.alloc_slice<T>(2 * skew, 64);
            T* z_re = z.data();
            T* z_im = z_re + skew;

            half_impl->exec_aos_to_soa(reinterpret_cast<const Complex<T>*>(eff_real),
                                       z_re, z_im, FftDirection::Forward, scratch);
            call_rfft_untwist(z_re, z_im, n, rfft_w_re.data(), rfft_w_im.data(), scale, dst, full_complex_tail);
            return;
        }

        // Odd `n >= 3`: widen to complex in scratch and run forward C2C
        ArenaTemp temp = scratch.begin_temp();
        MutArrayRef<Complex<T>> cin = temp.alloc_slice<Complex<T>>(n, 64);
        for (usize i = 0; i < use_len; ++i) {
            cin[i] = Complex<T>(real_src[i], T(0));
        }
        for (usize i = use_len; i < n; ++i) {
            cin[i] = Complex<T>(T(0), T(0));
        }

        if (full_complex_tail) {
            exec_c2c_exact_or_padded(cin.data(), n, dst, FftDirection::Forward, scale, scratch);
            dst[0] = Complex<T>(dst[0].re, T(0));
            const usize half_odd = n >> 1;
            for (usize k = 1; k <= half_odd; ++k) {
                dst[n - k] = conj(dst[k]);
            }
        } else {
            MutArrayRef<Complex<T>> cout = temp.alloc_slice<Complex<T>>(n, 64);
            exec_c2c_exact_or_padded(cin.data(), n, cout.data(), FftDirection::Forward, scale, scratch);
            cout[0] = Complex<T>(cout[0].re, T(0));
            mem_copy(dst, cout.data(), (n / 2 + 1) * sizeof(Complex<T>));
        }
    }

    void exec_irfft_core(ArrayRef<Complex<T>> half_src, MutArrayRef<T> real_dst,
                         FftNormalization norm, Arena& scratch) const noexcept {
        const usize half = n >> 1;
        KEEL_ASSERT(half_src.size() == half + 1);
        KEEL_ASSERT(real_dst.size() == n);

        const T scale = detail::compute_norm_scale<T>(n, FftDirection::Inverse, norm);
        if (n == 1) {
            real_dst[0] = half_src[0].re * scale;
            return;
        }

        if (half_impl != nullptr) {
            ArenaTemp temp = scratch.begin_temp();
            const usize skew = detail::soa_skew_stride<T>(half);
            MutArrayRef<T> z = temp.alloc_slice<T>(2 * skew, 64);
            T* z_re = z.data();
            T* z_im = z_re + skew;

            call_irfft_twist(half_src.data(), n, rfft_w_re.data(), rfft_w_im.data(), z_re, z_im);
            // Unnormalized K-point IDFT yields `(n / 2) * x`, which is half of the unnormalized N-point IDFT `n * x`.
            half_impl->exec_soa_to_aos(z_re, z_im, reinterpret_cast<Complex<T>*>(real_dst.data()),
                                       FftDirection::Inverse, T(2) * scale, scratch);
            return;
        }

        // Odd `n >= 3`: reconstruct conjugate-symmetric full spectrum and run inverse C2C
        ArenaTemp temp = scratch.begin_temp();
        MutArrayRef<Complex<T>> full = temp.alloc_slice<Complex<T>>(n, 64);
        full[0] = Complex<T>(half_src[0].re, T(0));
        for (usize k = 1; k <= half; ++k) {
            full[k] = half_src[k];
            full[n - k] = conj(half_src[k]);
        }
        MutArrayRef<Complex<T>> cout = temp.alloc_slice<Complex<T>>(n, 64);
        exec_c2c_exact_or_padded(full.data(), n, cout.data(), FftDirection::Inverse, scale, scratch);
        for (usize i = 0; i < n; ++i) {
            real_dst[i] = cout[i].re;
        }
    }
};

namespace {

template <typename T>
typename FftPlan1DT<T>::Impl* build_plan_impl(usize n, Allocator* alloc, bool build_even_rfft) {
    using Impl = typename FftPlan1DT<T>::Impl;
    void* mem = alloc->alloc_bytes(sizeof(Impl), alignof(Impl));
    Impl* impl = ::new (mem) Impl(alloc);
    impl->n = n;
    impl->pow2 = detail::is_pow2(n);
    impl->codelet = is_direct_codelet_len<T>(n);

    usize total_tw = 0;
    if (n == 1) {
        impl->algo = FftAlgorithm::Trivial;
    } else if (detail::build_stockham_stages(n, impl->stages, impl->stage_count, total_tw)) {
        impl->algo = FftAlgorithm::Stockham;
        if (total_tw > 0) {
            impl->tw_re.resize(total_tw);
            impl->tw_im.resize(total_tw);
            populate_stage_twiddles(impl->stages, impl->stage_count, impl->tw_re.data(), impl->tw_im.data());
        }
    } else {
        impl->algo = FftAlgorithm::Bluestein;
        impl->codelet = false;
        const usize conv_m = detail::next_smooth_235_mul4(2 * n - 1);
        impl->conv_m = conv_m;

        usize conv_tw = 0;
        const bool ok = detail::build_stockham_stages(conv_m, impl->conv_stages, impl->conv_stage_count, conv_tw);
        KEEL_ASSERT(ok);
        (void)ok;
        if (conv_tw > 0) {
            impl->conv_tw_re.resize(conv_tw);
            impl->conv_tw_im.resize(conv_tw);
            populate_stage_twiddles(impl->conv_stages, impl->conv_stage_count,
                                    impl->conv_tw_re.data(), impl->conv_tw_im.data());
        }

        // Exact `u64` modular phase `(k * k) % (2 * n)` prevents precision loss at large `n`!
        impl->chirp_re.resize(n);
        impl->chirp_im.resize(n);
        const u64 mod = 2 * as<u64>(n);
        const f64 pi_over_n = kPi / as<f64>(n);
        for (usize k = 0; k < n; ++k) {
            const u64 kk = (as<u64>(k) * as<u64>(k)) % mod;
            const f64 angle = pi_over_n * as<f64>(kk);
            impl->chirp_re[k] = as<T>(keel::cos(angle));
            impl->chirp_im[k] = as<T>(keel::sin(angle));
        }

        // Build symmetric convolution kernel `v` in scratch and forward-transform into `(vf_re, vf_im)`
        impl->vf_re.resize(conv_m, T(0));
        impl->vf_im.resize(conv_m, T(0));
        impl->vf_re[0] = impl->chirp_re[0];
        impl->vf_im[0] = impl->chirp_im[0];
        for (usize k = 1; k < n; ++k) {
            impl->vf_re[k] = impl->chirp_re[k];
            impl->vf_im[k] = impl->chirp_im[k];
            impl->vf_re[conv_m - k] = impl->chirp_re[k];
            impl->vf_im[conv_m - k] = impl->chirp_im[k];
        }

        ArenaTemp temp = keel::get_scratch(alloc);
        const usize skew = detail::soa_skew_stride<T>(conv_m);
        MutArrayRef<T> tmp = temp.alloc_slice<T>(2 * skew, 64);
        call_stockham_soa(impl->vf_re.data(), impl->vf_im.data(),
                          impl->conv_stages, impl->conv_stage_count,
                          impl->conv_tw_re.data(), impl->conv_tw_im.data(),
                          tmp.data(), tmp.data() + skew, FftDirection::Forward);
    }

    if (build_even_rfft && n >= 2 && (n & 1) == 0) {
        const usize half = n >> 1;
        impl->half_impl = build_plan_impl<T>(half, alloc, false);
        const usize w_count = (half >> 1) + 1;
        impl->rfft_w_re.resize(w_count);
        impl->rfft_w_im.resize(w_count);
        impl->rfft_w_re[0] = T(1);
        impl->rfft_w_im[0] = T(0);
        const f64 step_angle = -2.0 * kPi / as<f64>(n);
        for (usize k = 1; k < w_count; ++k) {
            const f64 theta = step_angle * as<f64>(k);
            impl->rfft_w_re[k] = as<T>(keel::cos(theta));
            impl->rfft_w_im[k] = as<T>(keel::sin(theta));
        }
    }

    impl->compute_scratch_budget();
    return impl;
}

template <typename T>
typename FftPlan1DT<T>::Impl* clone_plan_impl(const typename FftPlan1DT<T>::Impl* src, Allocator* alloc) {
    if (!src) return nullptr;
    using Impl = typename FftPlan1DT<T>::Impl;
    void* mem = alloc->alloc_bytes(sizeof(Impl), alignof(Impl));
    Impl* dst = ::new (mem) Impl(alloc);
    dst->n = src->n;
    dst->algo = src->algo;
    dst->pow2 = src->pow2;
    dst->codelet = src->codelet;
    dst->stage_count = src->stage_count;
    for (usize i = 0; i < src->stage_count; ++i) dst->stages[i] = src->stages[i];
    dst->tw_re = src->tw_re.clone(alloc);
    dst->tw_im = src->tw_im.clone(alloc);

    dst->conv_m = src->conv_m;
    dst->conv_stage_count = src->conv_stage_count;
    for (usize i = 0; i < src->conv_stage_count; ++i) dst->conv_stages[i] = src->conv_stages[i];
    dst->conv_tw_re = src->conv_tw_re.clone(alloc);
    dst->conv_tw_im = src->conv_tw_im.clone(alloc);
    dst->chirp_re = src->chirp_re.clone(alloc);
    dst->chirp_im = src->chirp_im.clone(alloc);
    dst->vf_re = src->vf_re.clone(alloc);
    dst->vf_im = src->vf_im.clone(alloc);

    if (src->half_impl != nullptr) {
        dst->half_impl = clone_plan_impl<T>(src->half_impl, alloc);
    }
    dst->rfft_w_re = src->rfft_w_re.clone(alloc);
    dst->rfft_w_im = src->rfft_w_im.clone(alloc);
    dst->max_scratch_bytes = src->max_scratch_bytes;
    return dst;
}

// ============================================================================
// Overflow-Safe Batch Bounds Validation & Execution Helpers
// ============================================================================

[[nodiscard]] bool compute_max_index(usize outer_count, usize outer_step,
                                     usize inner_count, usize inner_step,
                                     usize elem_len, usize elem_stride,
                                     usize& max_idx_out) noexcept {
    usize term_o = 0;
    usize term_i = 0;
    usize term_k = 0;
    if (!detail::checked_mul(outer_count - 1, outer_step, term_o)) return false;
    if (!detail::checked_mul(inner_count - 1, inner_step, term_i)) return false;
    if (!detail::checked_mul(elem_len - 1, elem_stride, term_k)) return false;
    usize sum_oi = 0;
    if (!detail::checked_add(term_o, term_i, sum_oi)) return false;
    return detail::checked_add(sum_oi, term_k, max_idx_out);
}

[[nodiscard]] bool validate_batch_bounds(usize src_size, usize dst_size,
                                         const FftBatchLayout& layout,
                                         usize expected_in_len,
                                         usize expected_out_len) noexcept {
    if (layout.outer_count == 0 || layout.inner_count == 0) {
        return true;
    }
    if (layout.elem_stride == 0 || layout.effective_dst_stride() == 0) {
        return false;
    }
    if (expected_in_len > 0) {
        usize max_src = 0;
        if (!compute_max_index(layout.outer_count, layout.outer_src_step,
                               layout.inner_count, layout.inner_step,
                               expected_in_len, layout.elem_stride, max_src)) {
            return false;
        }
        if (max_src >= src_size) return false;
    }
    if (expected_out_len > 0) {
        usize max_dst = 0;
        if (!compute_max_index(layout.outer_count, layout.outer_dst_step,
                               layout.inner_count, layout.inner_step,
                               expected_out_len, layout.effective_dst_stride(), max_dst)) {
            return false;
        }
        if (max_dst >= dst_size) return false;
    }
    return true;
}

template <typename T>
void exec_batch_c2c_impl(const typename FftPlan1DT<T>::Impl& plan,
                         ArrayRef<Complex<T>> src, MutArrayRef<Complex<T>> dst,
                         const FftBatchLayout& layout,
                         FftDirection dir, FftNormalization norm, Arena& scratch) noexcept {
    const usize n = plan.n;
    KEEL_ASSERT(layout.effective_fft_len() == n);
    const bool valid = validate_batch_bounds(src.size(), dst.size(), layout, layout.input_len, n);
    KEEL_ASSERT(valid);
    if (!valid || layout.outer_count == 0 || layout.inner_count == 0) return;

    const T scale = detail::compute_norm_scale<T>(n, dir, norm);
    const usize src_stride = layout.elem_stride;
    const usize dst_stride = layout.effective_dst_stride();
    const usize use_len = (layout.input_len < n) ? layout.input_len : n;

    ArenaTemp temp = scratch.begin_temp();
    const Complex<T>* src_base = src.data();

    // If `src` and `dst` overlap and slice geometry changes (`outer_dst_step != outer_src_step` or strides differ),
    // snapshot `src` into scratch first so slice `o` never clobbers unread slice `o + 1`!
    const bool buffers_overlap = (src.data() < dst.data() + dst.size()) && (dst.data() < src.data() + src.size());
    const bool exact_inplace_geometry = (src.data() == dst.data()) &&
                                        (layout.outer_src_step == layout.outer_dst_step) &&
                                        (src_stride == dst_stride) &&
                                        (layout.input_len == n);
    if (buffers_overlap && !exact_inplace_geometry) {
        MutArrayRef<Complex<T>> snap = temp.alloc_slice<Complex<T>>(src.size(), 64);
        mem_copy(snap.data(), src.data(), src.size() * sizeof(Complex<T>));
        src_base = snap.data();
    }

    // Fast path: contiguous unit-stride slices (`src_stride == 1 && dst_stride == 1`) — ZERO slice_buf copies!
    if (src_stride == 1 && dst_stride == 1) {
        for (usize o = 0; o < layout.outer_count; ++o) {
            const usize ob_src = o * layout.outer_src_step;
            const usize ob_dst = o * layout.outer_dst_step;
            for (usize i = 0; i < layout.inner_count; ++i) {
                const usize off_s = ob_src + i * layout.inner_step;
                const usize off_d = ob_dst + i * layout.inner_step;
                plan.exec_c2c_exact_or_padded(src_base + off_s, use_len, dst.data() + off_d, dir, scale, scratch);
            }
        }
        return;
    }

    // General strided slice gather -> transform -> scatter
    MutArrayRef<Complex<T>> s_in = temp.alloc_slice<Complex<T>>(n, 64);
    MutArrayRef<Complex<T>> s_out = temp.alloc_slice<Complex<T>>(n, 64);
    for (usize o = 0; o < layout.outer_count; ++o) {
        const usize ob_src = o * layout.outer_src_step;
        const usize ob_dst = o * layout.outer_dst_step;
        for (usize i = 0; i < layout.inner_count; ++i) {
            const Complex<T>* sp = src_base + ob_src + i * layout.inner_step;
            Complex<T>* dp = dst.data() + ob_dst + i * layout.inner_step;
            for (usize k = 0; k < use_len; ++k) {
                s_in[k] = sp[k * src_stride];
            }
            if (use_len < n) {
                mem_zero(s_in.data() + use_len, (n - use_len) * sizeof(Complex<T>));
            }
            plan.exec_c2c_exact_or_padded(s_in.data(), n, s_out.data(), dir, scale, scratch);
            for (usize k = 0; k < n; ++k) {
                dp[k * dst_stride] = s_out[k];
            }
        }
    }
}

template <typename T>
void exec_batch_r2c_impl(const typename FftPlan1DT<T>::Impl& plan,
                         ArrayRef<T> src, MutArrayRef<Complex<T>> dst,
                         const FftBatchLayout& layout, bool full_complex_out,
                         FftNormalization norm, Arena& scratch) noexcept {
    const usize n = plan.n;
    const usize out_len = full_complex_out ? n : (n / 2 + 1);
    KEEL_ASSERT(layout.effective_fft_len() == n);
    const bool valid = validate_batch_bounds(src.size(), dst.size(), layout, layout.input_len, out_len);
    KEEL_ASSERT(valid);
    if (!valid || layout.outer_count == 0 || layout.inner_count == 0) return;

    const usize src_stride = layout.elem_stride;
    const usize dst_stride = layout.effective_dst_stride();
    const usize use_len = (layout.input_len < n) ? layout.input_len : n;

    if (src_stride == 1 && dst_stride == 1) {
        for (usize o = 0; o < layout.outer_count; ++o) {
            const usize ob_src = o * layout.outer_src_step;
            const usize ob_dst = o * layout.outer_dst_step;
            for (usize i = 0; i < layout.inner_count; ++i) {
                const T* sp = src.data() + ob_src + i * layout.inner_step;
                Complex<T>* dp = dst.data() + ob_dst + i * layout.inner_step;
                plan.exec_rfft_core(ArrayRef<T>(sp, use_len), dp, full_complex_out, norm, scratch);
            }
        }
        return;
    }

    ArenaTemp temp = scratch.begin_temp();
    MutArrayRef<T> s_in = temp.alloc_slice<T>(n, 64);
    MutArrayRef<Complex<T>> s_out = temp.alloc_slice<Complex<T>>(out_len, 64);
    for (usize o = 0; o < layout.outer_count; ++o) {
        const usize ob_src = o * layout.outer_src_step;
        const usize ob_dst = o * layout.outer_dst_step;
        for (usize i = 0; i < layout.inner_count; ++i) {
            const T* sp = src.data() + ob_src + i * layout.inner_step;
            Complex<T>* dp = dst.data() + ob_dst + i * layout.inner_step;
            for (usize k = 0; k < use_len; ++k) s_in[k] = sp[k * src_stride];
            if (use_len < n) mem_zero(s_in.data() + use_len, (n - use_len) * sizeof(T));
            plan.exec_rfft_core(s_in, s_out.data(), full_complex_out, norm, scratch);
            for (usize k = 0; k < out_len; ++k) dp[k * dst_stride] = s_out[k];
        }
    }
}

template <typename T>
void exec_batch_irfft_impl(const typename FftPlan1DT<T>::Impl& plan,
                           ArrayRef<Complex<T>> src, MutArrayRef<T> dst,
                           const FftBatchLayout& layout, bool symmetric_full_input,
                           FftNormalization norm, Arena& scratch) noexcept {
    const usize n = plan.n;
    const usize half_bins = n / 2 + 1;
    const usize expected_in = symmetric_full_input ? layout.input_len : half_bins;
    if (!symmetric_full_input) {
        KEEL_ASSERT(layout.input_len == half_bins);
    }
    const bool valid = validate_batch_bounds(src.size(), dst.size(), layout, expected_in, n);
    KEEL_ASSERT(valid);
    if (!valid || layout.outer_count == 0 || layout.inner_count == 0) return;

    const usize src_stride = layout.elem_stride;
    const usize dst_stride = layout.effective_dst_stride();

    if (!symmetric_full_input && src_stride == 1 && dst_stride == 1) {
        for (usize o = 0; o < layout.outer_count; ++o) {
            const usize ob_src = o * layout.outer_src_step;
            const usize ob_dst = o * layout.outer_dst_step;
            for (usize i = 0; i < layout.inner_count; ++i) {
                const Complex<T>* sp = src.data() + ob_src + i * layout.inner_step;
                T* dp = dst.data() + ob_dst + i * layout.inner_step;
                plan.exec_irfft_core(ArrayRef<Complex<T>>(sp, half_bins), MutArrayRef<T>(dp, n), norm, scratch);
            }
        }
        return;
    }

    ArenaTemp temp = scratch.begin_temp();
    MutArrayRef<Complex<T>> s_half = temp.alloc_slice<Complex<T>>(half_bins, 64);
    MutArrayRef<T> s_out = temp.alloc_slice<T>(n, 64);
    const usize use_in = (layout.input_len < half_bins) ? layout.input_len : half_bins;

    for (usize o = 0; o < layout.outer_count; ++o) {
        const usize ob_src = o * layout.outer_src_step;
        const usize ob_dst = o * layout.outer_dst_step;
        for (usize i = 0; i < layout.inner_count; ++i) {
            const Complex<T>* sp = src.data() + ob_src + i * layout.inner_step;
            T* dp = dst.data() + ob_dst + i * layout.inner_step;
            for (usize k = 0; k < use_in; ++k) {
                s_half[k] = sp[k * src_stride];
            }
            for (usize k = use_in; k < half_bins; ++k) {
                s_half[k] = Complex<T>(T(0), T(0));
            }
            if (symmetric_full_input) {
                s_half[0] = Complex<T>(s_half[0].re, T(0));
                if ((n & 1) == 0) {
                    s_half[half_bins - 1] = Complex<T>(s_half[half_bins - 1].re, T(0));
                }
            }
            plan.exec_irfft_core(s_half, s_out, norm, scratch);
            for (usize k = 0; k < n; ++k) {
                dp[k * dst_stride] = s_out[k];
            }
        }
    }
}

// ============================================================================
// Bounded Thread-Local Plan Cache & Execution Helper
// ============================================================================

template <typename T, typename Fn>
void with_cached_plan(usize n, Fn&& fn) noexcept {
    if (n == 0) return;
    KEEL_ASSERT(n <= detail::kMaxFftLen);
    if (n > detail::kMaxFftLen) return;

    if (n > kMaxCachedFftLen) {
        auto tmp_plan = FftPlan1DT<T>::create(n, &g_cache_allocator);
        if (tmp_plan.is_ok()) {
            fn(*tmp_plan);
        }
        return;
    }

    thread_local LruCache<usize, FftPlan1DT<T>, kPlanLruCapacity> tl_cache(&g_cache_allocator);
    if (FftPlan1DT<T>* hit = tl_cache.get(n)) {
        fn(*hit);
        return;
    }
    auto created = FftPlan1DT<T>::create(n, &g_cache_allocator);
    if (created.is_ok()) {
        FftPlan1DT<T>& stored = tl_cache.put(n, keel::move(*created));
        fn(stored);
    }
}

// ============================================================================
// Cache-Line Micro-Tiled 2-D Matrix Transpose (Unit-Stride Reads AND Writes!)
// ============================================================================
// Uses an 8x8 register/stack micro-tile so BOTH source loads (`src_ld` row stride)
// and destination stores (`dst_ld` row stride) are 100% unit-stride contiguous,
// eliminating 4 KB power-of-two L1D cache-set and write-combining thrashing!

template <typename Elem>
void transpose_strided(const Elem* src, usize src_ld,
                       Elem* dst, usize dst_ld,
                       usize rows, usize cols) noexcept {
    constexpr usize kBlk = 8;
    Elem tile[kBlk][kBlk];

    const usize r_body = rows & ~(kBlk - 1);
    const usize c_body = cols & ~(kBlk - 1);

    for (usize r0 = 0; r0 < r_body; r0 += kBlk) {
        for (usize c0 = 0; c0 < c_body; c0 += kBlk) {
            for (usize r = 0; r < kBlk; ++r) {
                const Elem* s_row = src + (r0 + r) * src_ld + c0;
                for (usize c = 0; c < kBlk; ++c) {
                    tile[c][r] = s_row[c];
                }
            }
            for (usize c = 0; c < kBlk; ++c) {
                Elem* d_row = dst + (c0 + c) * dst_ld + r0;
                for (usize r = 0; r < kBlk; ++r) {
                    d_row[r] = tile[c][r];
                }
            }
        }
        if (c_body < cols) {
            for (usize r = r0; r < r0 + kBlk; ++r) {
                const Elem* s_row = src + r * src_ld;
                for (usize c = c_body; c < cols; ++c) {
                    dst[c * dst_ld + r] = s_row[c];
                }
            }
        }
    }
    if (r_body < rows) {
        for (usize r = r_body; r < rows; ++r) {
            const Elem* s_row = src + r * src_ld;
            for (usize c = 0; c < cols; ++c) {
                dst[c * dst_ld + r] = s_row[c];
            }
        }
    }
}

[[nodiscard]] constexpr usize padded_2d_stride(usize len) noexcept {
    return ((len & 31) == 0 && len >= 64) ? (len + 4) : len;
}

// Canonical 2-D C2C over `(outer_n, contig_n)` where `contig_n` is unit-stride!
// Notice:
// - `RowMajor [rows, cols]` has `(outer_n = rows, contig_n = cols)`
// - `ColMajor [rows, cols]` has `(outer_n = cols, contig_n = rows)`!
template <typename T>
void fft_2d_canonical(ArrayRef<Complex<T>> src, MutArrayRef<Complex<T>> dst,
                      usize outer_n, usize contig_n,
                      FftDirection dir, FftNormalization norm, Arena& scratch) noexcept {
    const usize total = detail::sat_mul(outer_n, contig_n);
    KEEL_ASSERT(src.size() == total && dst.size() == total);
    if (total == 0) return;

    if (outer_n == 1) {
        with_cached_plan<T>(contig_n, [&](const FftPlan1DT<T>& p) {
            p.exec(src, dst, dir, norm, scratch);
        });
        return;
    }
    if (contig_n == 1) {
        with_cached_plan<T>(outer_n, [&](const FftPlan1DT<T>& p) {
            p.exec(src, dst, dir, norm, scratch);
        });
        return;
    }

    // 1. Contiguous pass directly into `dst` (`src == dst` in-place is safe!) — saves an entire N*M scratch buffer!
    with_cached_plan<T>(contig_n, [&](const FftPlan1DT<T>& p_contig) {
        const FftBatchLayout l1 = FftBatchLayout::contiguous(outer_n, contig_n);
        p_contig.exec_batch(src, dst, l1, dir, norm, scratch);
    });

    // 2. Micro-tiled transpose `dst [outer_n, contig_n] -> buf_t [contig_n, t_stride]` (skew-padded row stride)
    ArenaTemp temp = scratch.begin_temp();
    const usize t_stride = padded_2d_stride(outer_n);
    const usize t_total = detail::sat_mul(contig_n, t_stride);
    MutArrayRef<Complex<T>> buf_t = temp.alloc_slice<Complex<T>>(t_total, 64);
    transpose_strided(dst.data(), contig_n, buf_t.data(), t_stride, outer_n, contig_n);

    // 3. Contiguous pass in-place on `buf_t`: `contig_n` slices of length `outer_n` with slice step `t_stride`
    with_cached_plan<T>(outer_n, [&](const FftPlan1DT<T>& p_outer) {
        const FftBatchLayout l2{
            .input_len = outer_n,
            .fft_len = outer_n,
            .elem_stride = 1,
            .dst_elem_stride = 1,
            .inner_count = 1,
            .inner_step = 1,
            .outer_count = contig_n,
            .outer_src_step = t_stride,
            .outer_dst_step = t_stride,
        };
        p_outer.exec_batch(buf_t, buf_t, l2, dir, norm, scratch);
    });

    // 4. Micro-tiled transpose `buf_t [contig_n, t_stride] -> dst [outer_n, contig_n]`
    transpose_strided(buf_t.data(), t_stride, dst.data(), contig_n, contig_n, outer_n);
}

template <typename T>
void rfft_2d_canonical(ArrayRef<T> src, MutArrayRef<Complex<T>> half_dst,
                       usize outer_n, usize contig_n,
                       FftNormalization norm, Arena& scratch) noexcept {
    const usize total_in = detail::sat_mul(outer_n, contig_n);
    const usize half_contig = contig_n / 2 + 1;
    const usize total_out = detail::sat_mul(outer_n, half_contig);
    KEEL_ASSERT(src.size() == total_in && half_dst.size() == total_out);
    if (total_in == 0) return;

    if (outer_n == 1) {
        with_cached_plan<T>(contig_n, [&](const FftPlan1DT<T>& p) {
            p.exec_rfft(src, half_dst, norm, scratch);
        });
        return;
    }

    // Check if `src` and `half_dst` overlap in memory; if disjoint, Pass 1 writes directly to `half_dst`!
    const u8* s_beg = reinterpret_cast<const u8*>(src.data());
    const u8* s_end = s_beg + total_in * sizeof(T);
    const u8* d_beg = reinterpret_cast<const u8*>(half_dst.data());
    const u8* d_end = d_beg + total_out * sizeof(Complex<T>);
    const bool aliased = (s_beg < d_end) && (d_beg < s_end);

    ArenaTemp temp = scratch.begin_temp();
    MutArrayRef<Complex<T>> pass1_dst = aliased ? temp.alloc_slice<Complex<T>>(total_out, 64) : half_dst;

    // 1. Contiguous RFFT pass: `outer_n` real slices of length `contig_n` -> `pass1_dst [outer_n, half_contig]`
    with_cached_plan<T>(contig_n, [&](const FftPlan1DT<T>& p_contig) {
        const FftBatchLayout l1 = FftBatchLayout::contiguous(outer_n, contig_n, contig_n, half_contig);
        p_contig.exec_batch_rfft(src, pass1_dst, l1, norm, scratch);
    });

    // 2. Micro-tiled transpose `pass1_dst [outer_n, half_contig] -> buf_t [half_contig, t_stride]`
    const usize t_stride = padded_2d_stride(outer_n);
    MutArrayRef<Complex<T>> buf_t = temp.alloc_slice<Complex<T>>(detail::sat_mul(half_contig, t_stride), 64);
    transpose_strided(pass1_dst.data(), half_contig, buf_t.data(), t_stride, outer_n, half_contig);

    // 3. Contiguous C2C forward pass on `buf_t`: `half_contig` slices of length `outer_n`
    with_cached_plan<T>(outer_n, [&](const FftPlan1DT<T>& p_outer) {
        const FftBatchLayout l2{
            .input_len = outer_n,
            .fft_len = outer_n,
            .elem_stride = 1,
            .dst_elem_stride = 1,
            .inner_count = 1,
            .inner_step = 1,
            .outer_count = half_contig,
            .outer_src_step = t_stride,
            .outer_dst_step = t_stride,
        };
        p_outer.exec_batch(buf_t, buf_t, l2, FftDirection::Forward, norm, scratch);
    });

    // 4. Micro-tiled transpose `buf_t [half_contig, t_stride] -> half_dst [outer_n, half_contig]`
    transpose_strided(buf_t.data(), t_stride, half_dst.data(), half_contig, half_contig, outer_n);
}

template <typename T>
void irfft_2d_canonical(ArrayRef<Complex<T>> half_src, MutArrayRef<T> dst,
                        usize outer_n, usize contig_n,
                        FftNormalization norm, Arena& scratch) noexcept {
    const usize total_out = detail::sat_mul(outer_n, contig_n);
    const usize half_contig = contig_n / 2 + 1;
    const usize total_in = detail::sat_mul(outer_n, half_contig);
    KEEL_ASSERT(half_src.size() == total_in && dst.size() == total_out);
    if (total_out == 0) return;

    if (outer_n == 1) {
        with_cached_plan<T>(contig_n, [&](const FftPlan1DT<T>& p) {
            p.exec_irfft(half_src, dst, norm, scratch);
        });
        return;
    }

    ArenaTemp temp = scratch.begin_temp();
    const usize t_stride = padded_2d_stride(outer_n);
    MutArrayRef<Complex<T>> buf_t = temp.alloc_slice<Complex<T>>(detail::sat_mul(half_contig, t_stride), 64);
    MutArrayRef<Complex<T>> buf_h = temp.alloc_slice<Complex<T>>(total_in, 64);

    // 1. Micro-tiled transpose `half_src [outer_n, half_contig] -> buf_t [half_contig, t_stride]`
    transpose_strided(half_src.data(), half_contig, buf_t.data(), t_stride, outer_n, half_contig);

    // 2. Contiguous C2C inverse pass on `buf_t`: `half_contig` slices of length `outer_n`
    with_cached_plan<T>(outer_n, [&](const FftPlan1DT<T>& p_outer) {
        const FftBatchLayout l1{
            .input_len = outer_n,
            .fft_len = outer_n,
            .elem_stride = 1,
            .dst_elem_stride = 1,
            .inner_count = 1,
            .inner_step = 1,
            .outer_count = half_contig,
            .outer_src_step = t_stride,
            .outer_dst_step = t_stride,
        };
        p_outer.exec_batch(buf_t, buf_t, l1, FftDirection::Inverse, norm, scratch);
    });

    // 3. Micro-tiled transpose `buf_t [half_contig, t_stride] -> buf_h [outer_n, half_contig]`
    transpose_strided(buf_t.data(), t_stride, buf_h.data(), half_contig, half_contig, outer_n);

    // 4. Contiguous IRFFT pass: `outer_n` half-spectra of length `half_contig` -> `dst [outer_n, contig_n]`
    with_cached_plan<T>(contig_n, [&](const FftPlan1DT<T>& p_contig) {
        const FftBatchLayout l2 = FftBatchLayout::contiguous(outer_n, half_contig, contig_n, contig_n);
        p_contig.exec_batch_irfft(buf_h, dst, l2, norm, scratch);
    });
}

} // namespace

// ============================================================================
// FftPlan1DT<T> Member Implementations
// ============================================================================

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::destroy() noexcept {
    if (m_impl != nullptr) {
        m_impl->~Impl();
        m_alloc->free_bytes(m_impl, sizeof(Impl), alignof(Impl));
        m_impl = nullptr;
        m_alloc = nullptr;
    }
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Result<FftPlan1DT<T>> FftPlan1DT<T>::create(usize n, Allocator* alloc) {
    if (n == 0 || n > detail::kMaxFftLen) {
        return ErrorCode::InvalidArgument;
    }
    Allocator* actual_alloc = alloc ? alloc : default_allocator();
    Impl* impl = build_plan_impl<T>(n, actual_alloc, true);
    return FftPlan1DT<T>(impl, actual_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
FftPlan1DT<T> FftPlan1DT<T>::clone(Allocator* alloc) const {
    if (!m_impl) return FftPlan1DT<T>();
    Allocator* actual_alloc = alloc ? alloc : m_alloc;
    Impl* cloned = clone_plan_impl<T>(m_impl, actual_alloc);
    return FftPlan1DT<T>(cloned, actual_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
usize FftPlan1DT<T>::size() const noexcept {
    return m_impl ? m_impl->n : 0;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
bool FftPlan1DT<T>::is_power_of_two() const noexcept {
    return m_impl ? m_impl->pow2 : false;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
bool FftPlan1DT<T>::is_smooth() const noexcept {
    return m_impl ? (m_impl->algo != FftAlgorithm::Bluestein) : false;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
FftAlgorithm FftPlan1DT<T>::algorithm() const noexcept {
    return m_impl ? m_impl->algo : FftAlgorithm::Trivial;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
usize FftPlan1DT<T>::scratch_bytes() const noexcept {
    return m_impl ? m_impl->max_scratch_bytes : 0;
}

// --- Explicit Arena Overloads ---

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_inplace(MutArrayRef<ComplexType> buf,
                                 FftDirection dir, FftNormalization norm, Arena& scratch) const noexcept {
    KEEL_ASSERT(m_impl != nullptr && buf.size() == m_impl->n);
    const T scale = detail::compute_norm_scale<T>(m_impl->n, dir, norm);
    m_impl->exec_c2c_exact_or_padded(buf.data(), m_impl->n, buf.data(), dir, scale, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec(ArrayRef<ComplexType> src, MutArrayRef<ComplexType> dst,
                         FftDirection dir, FftNormalization norm, Arena& scratch) const noexcept {
    KEEL_ASSERT(m_impl != nullptr && dst.size() == m_impl->n);
    const T scale = detail::compute_norm_scale<T>(m_impl->n, dir, norm);
    // Guard partial overlap (`src != dst` but overlapping ranges)
    if (src.data() != dst.data() &&
        src.data() < dst.data() + dst.size() &&
        dst.data() < src.data() + src.size()) {
        ArenaTemp temp = scratch.begin_temp();
        const usize use_len = (src.size() < m_impl->n) ? src.size() : m_impl->n;
        MutArrayRef<ComplexType> snap = temp.alloc_slice<ComplexType>(use_len, 64);
        if (use_len > 0) mem_copy(snap.data(), src.data(), use_len * sizeof(ComplexType));
        m_impl->exec_c2c_exact_or_padded(snap.data(), use_len, dst.data(), dir, scale, scratch);
        return;
    }
    m_impl->exec_c2c_exact_or_padded(src.data(), src.size(), dst.data(), dir, scale, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_rfft(ArrayRef<Real> real_src, MutArrayRef<ComplexType> half_spectrum_dst,
                              FftNormalization norm, Arena& scratch) const noexcept {
    KEEL_ASSERT(m_impl != nullptr && half_spectrum_dst.size() == m_impl->n / 2 + 1);
    m_impl->exec_rfft_core(real_src, half_spectrum_dst.data(), false, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_real_to_complex(ArrayRef<Real> real_src, MutArrayRef<ComplexType> full_dst,
                                         FftNormalization norm, Arena& scratch) const noexcept {
    KEEL_ASSERT(m_impl != nullptr && full_dst.size() == m_impl->n);
    m_impl->exec_rfft_core(real_src, full_dst.data(), true, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_irfft(ArrayRef<ComplexType> half_spectrum_src, MutArrayRef<Real> real_dst,
                               FftNormalization norm, Arena& scratch) const noexcept {
    KEEL_ASSERT(m_impl != nullptr);
    m_impl->exec_irfft_core(half_spectrum_src, real_dst, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_symmetric_ifft(ArrayRef<ComplexType> src, MutArrayRef<Real> real_dst,
                                        FftNormalization norm, Arena& scratch) const noexcept {
    KEEL_ASSERT(m_impl != nullptr && real_dst.size() == m_impl->n);
    const usize n = m_impl->n;
    const usize half_bins = n / 2 + 1;
    ArenaTemp temp = scratch.begin_temp();
    MutArrayRef<ComplexType> clean_half = temp.alloc_slice<ComplexType>(half_bins, 64);
    const usize use_len = (src.size() < half_bins) ? src.size() : half_bins;
    if (use_len > 0) {
        mem_copy(clean_half.data(), src.data(), use_len * sizeof(ComplexType));
    }
    for (usize k = use_len; k < half_bins; ++k) {
        clean_half[k] = ComplexType(T(0), T(0));
    }
    clean_half[0] = ComplexType(clean_half[0].re, T(0));
    if ((n & 1) == 0) {
        clean_half[half_bins - 1] = ComplexType(clean_half[half_bins - 1].re, T(0));
    }
    m_impl->exec_irfft_core(clean_half, real_dst, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_batch(ArrayRef<ComplexType> src, MutArrayRef<ComplexType> dst,
                               const FftBatchLayout& layout, FftDirection dir,
                               FftNormalization norm, Arena& scratch) const noexcept {
    KEEL_ASSERT(m_impl != nullptr);
    exec_batch_c2c_impl(*m_impl, src, dst, layout, dir, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_batch_real(ArrayRef<Real> src, MutArrayRef<ComplexType> dst,
                                    const FftBatchLayout& layout,
                                    FftNormalization norm, Arena& scratch) const noexcept {
    KEEL_ASSERT(m_impl != nullptr);
    exec_batch_r2c_impl(*m_impl, src, dst, layout, true, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_batch_rfft(ArrayRef<Real> src, MutArrayRef<ComplexType> half_dst,
                                    const FftBatchLayout& layout,
                                    FftNormalization norm, Arena& scratch) const noexcept {
    KEEL_ASSERT(m_impl != nullptr);
    exec_batch_r2c_impl(*m_impl, src, half_dst, layout, false, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_batch_irfft(ArrayRef<ComplexType> half_src, MutArrayRef<Real> dst,
                                     const FftBatchLayout& layout,
                                     FftNormalization norm, Arena& scratch) const noexcept {
    KEEL_ASSERT(m_impl != nullptr);
    exec_batch_irfft_impl(*m_impl, half_src, dst, layout, false, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_batch_symmetric_ifft(ArrayRef<ComplexType> src, MutArrayRef<Real> dst,
                                              const FftBatchLayout& layout,
                                              FftNormalization norm, Arena& scratch) const noexcept {
    KEEL_ASSERT(m_impl != nullptr);
    exec_batch_irfft_impl(*m_impl, src, dst, layout, true, norm, scratch);
}

// --- Standard Thread-Scratch Overloads (Delegate to keel::get_scratch) ---

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_inplace(MutArrayRef<ComplexType> buf,
                                 FftDirection dir, FftNormalization norm) const noexcept {
    ArenaTemp s = keel::get_scratch(m_alloc);
    exec_inplace(buf, dir, norm, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec(ArrayRef<ComplexType> src, MutArrayRef<ComplexType> dst,
                         FftDirection dir, FftNormalization norm) const noexcept {
    ArenaTemp s = keel::get_scratch(m_alloc);
    exec(src, dst, dir, norm, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_rfft(ArrayRef<Real> real_src, MutArrayRef<ComplexType> half_spectrum_dst,
                              FftNormalization norm) const noexcept {
    ArenaTemp s = keel::get_scratch(m_alloc);
    exec_rfft(real_src, half_spectrum_dst, norm, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_real_to_complex(ArrayRef<Real> real_src, MutArrayRef<ComplexType> full_dst,
                                         FftNormalization norm) const noexcept {
    ArenaTemp s = keel::get_scratch(m_alloc);
    exec_real_to_complex(real_src, full_dst, norm, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_irfft(ArrayRef<ComplexType> half_spectrum_src, MutArrayRef<Real> real_dst,
                               FftNormalization norm) const noexcept {
    ArenaTemp s = keel::get_scratch(m_alloc);
    exec_irfft(half_spectrum_src, real_dst, norm, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_symmetric_ifft(ArrayRef<ComplexType> src, MutArrayRef<Real> real_dst,
                                        FftNormalization norm) const noexcept {
    ArenaTemp s = keel::get_scratch(m_alloc);
    exec_symmetric_ifft(src, real_dst, norm, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_batch(ArrayRef<ComplexType> src, MutArrayRef<ComplexType> dst,
                               const FftBatchLayout& layout,
                               FftDirection dir, FftNormalization norm) const noexcept {
    ArenaTemp s = keel::get_scratch(m_alloc);
    exec_batch(src, dst, layout, dir, norm, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_batch_real(ArrayRef<Real> src, MutArrayRef<ComplexType> dst,
                                    const FftBatchLayout& layout, FftNormalization norm) const noexcept {
    ArenaTemp s = keel::get_scratch(m_alloc);
    exec_batch_real(src, dst, layout, norm, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_batch_rfft(ArrayRef<Real> src, MutArrayRef<ComplexType> half_dst,
                                    const FftBatchLayout& layout, FftNormalization norm) const noexcept {
    ArenaTemp s = keel::get_scratch(m_alloc);
    exec_batch_rfft(src, half_dst, layout, norm, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_batch_irfft(ArrayRef<ComplexType> half_src, MutArrayRef<Real> dst,
                                     const FftBatchLayout& layout, FftNormalization norm) const noexcept {
    ArenaTemp s = keel::get_scratch(m_alloc);
    exec_batch_irfft(half_src, dst, layout, norm, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan1DT<T>::exec_batch_symmetric_ifft(ArrayRef<ComplexType> src, MutArrayRef<Real> dst,
                                              const FftBatchLayout& layout, FftNormalization norm) const noexcept {
    ArenaTemp s = keel::get_scratch(m_alloc);
    exec_batch_symmetric_ifft(src, dst, layout, norm, s.arena());
}

template class FftPlan1DT<f64>;
template class FftPlan1DT<f32>;

// ============================================================================
// Stateless 1-D Wrappers (f64 & f32)
// ============================================================================

void fft_1d_inplace(MutArrayRef<c64> buf, FftNormalization norm) noexcept {
    with_cached_plan<f64>(buf.size(), [&](const FftPlan1D& p) { p.exec_inplace(buf, FftDirection::Forward, norm); });
}

void ifft_1d_inplace(MutArrayRef<c64> buf, FftNormalization norm) noexcept {
    with_cached_plan<f64>(buf.size(), [&](const FftPlan1D& p) { p.exec_inplace(buf, FftDirection::Inverse, norm); });
}

void fft_1d(ArrayRef<c64> src, MutArrayRef<c64> dst, FftNormalization norm) noexcept {
    with_cached_plan<f64>(dst.size(), [&](const FftPlan1D& p) { p.exec(src, dst, FftDirection::Forward, norm); });
}

void ifft_1d(ArrayRef<c64> src, MutArrayRef<c64> dst, FftNormalization norm) noexcept {
    with_cached_plan<f64>(dst.size(), [&](const FftPlan1D& p) { p.exec(src, dst, FftDirection::Inverse, norm); });
}

void fft_1d_real(ArrayRef<f64> src, MutArrayRef<c64> dst, FftNormalization norm) noexcept {
    with_cached_plan<f64>(dst.size(), [&](const FftPlan1D& p) { p.exec_real_to_complex(src, dst, norm); });
}

void rfft_1d(ArrayRef<f64> src, MutArrayRef<c64> half_dst, FftNormalization norm) noexcept {
    if (src.empty()) {
        KEEL_ASSERT(half_dst.empty());
        return;
    }
    const usize n = (half_dst.size() == src.size() / 2 + 1) ? src.size() : ((half_dst.size() - 1) * 2);
    with_cached_plan<f64>(n, [&](const FftPlan1D& p) { p.exec_rfft(src, half_dst, norm); });
}

void irfft_1d(ArrayRef<c64> half_src, MutArrayRef<f64> dst, usize n, FftNormalization norm) noexcept {
    KEEL_ASSERT(dst.size() == n);
    with_cached_plan<f64>(n, [&](const FftPlan1D& p) { p.exec_irfft(half_src, dst, norm); });
}

void ifft_1d_symmetric(ArrayRef<c64> src, MutArrayRef<f64> dst, FftNormalization norm) noexcept {
    with_cached_plan<f64>(dst.size(), [&](const FftPlan1D& p) { p.exec_symmetric_ifft(src, dst, norm); });
}

void fft_1d_inplace(MutArrayRef<c32> buf, FftNormalization norm) noexcept {
    with_cached_plan<f32>(buf.size(), [&](const FftPlan1DF32& p) { p.exec_inplace(buf, FftDirection::Forward, norm); });
}

void ifft_1d_inplace(MutArrayRef<c32> buf, FftNormalization norm) noexcept {
    with_cached_plan<f32>(buf.size(), [&](const FftPlan1DF32& p) { p.exec_inplace(buf, FftDirection::Inverse, norm); });
}

void fft_1d(ArrayRef<c32> src, MutArrayRef<c32> dst, FftNormalization norm) noexcept {
    with_cached_plan<f32>(dst.size(), [&](const FftPlan1DF32& p) { p.exec(src, dst, FftDirection::Forward, norm); });
}

void ifft_1d(ArrayRef<c32> src, MutArrayRef<c32> dst, FftNormalization norm) noexcept {
    with_cached_plan<f32>(dst.size(), [&](const FftPlan1DF32& p) { p.exec(src, dst, FftDirection::Inverse, norm); });
}

void fft_1d_real(ArrayRef<f32> src, MutArrayRef<c32> dst, FftNormalization norm) noexcept {
    with_cached_plan<f32>(dst.size(), [&](const FftPlan1DF32& p) { p.exec_real_to_complex(src, dst, norm); });
}

void rfft_1d(ArrayRef<f32> src, MutArrayRef<c32> half_dst, FftNormalization norm) noexcept {
    if (src.empty()) {
        KEEL_ASSERT(half_dst.empty());
        return;
    }
    const usize n = (half_dst.size() == src.size() / 2 + 1) ? src.size() : ((half_dst.size() - 1) * 2);
    with_cached_plan<f32>(n, [&](const FftPlan1DF32& p) { p.exec_rfft(src, half_dst, norm); });
}

void irfft_1d(ArrayRef<c32> half_src, MutArrayRef<f32> dst, usize n, FftNormalization norm) noexcept {
    KEEL_ASSERT(dst.size() == n);
    with_cached_plan<f32>(n, [&](const FftPlan1DF32& p) { p.exec_irfft(half_src, dst, norm); });
}

void ifft_1d_symmetric(ArrayRef<c32> src, MutArrayRef<f32> dst, FftNormalization norm) noexcept {
    with_cached_plan<f32>(dst.size(), [&](const FftPlan1DF32& p) { p.exec_symmetric_ifft(src, dst, norm); });
}

// ============================================================================
// Stateless Batched Wrappers (f64 & f32)
// ============================================================================

void fft_batch(ArrayRef<c64> src, MutArrayRef<c64> dst, const FftBatchLayout& layout,
               FftDirection dir, FftNormalization norm) noexcept {
    with_cached_plan<f64>(layout.effective_fft_len(),
                          [&](const FftPlan1D& p) { p.exec_batch(src, dst, layout, dir, norm); });
}

void fft_batch_real(ArrayRef<f64> src, MutArrayRef<c64> dst, const FftBatchLayout& layout,
                    FftNormalization norm) noexcept {
    with_cached_plan<f64>(layout.effective_fft_len(),
                          [&](const FftPlan1D& p) { p.exec_batch_real(src, dst, layout, norm); });
}

void rfft_batch(ArrayRef<f64> src, MutArrayRef<c64> half_dst, const FftBatchLayout& layout,
                FftNormalization norm) noexcept {
    with_cached_plan<f64>(layout.effective_fft_len(),
                          [&](const FftPlan1D& p) { p.exec_batch_rfft(src, half_dst, layout, norm); });
}

void irfft_batch(ArrayRef<c64> half_src, MutArrayRef<f64> dst, const FftBatchLayout& layout,
                 FftNormalization norm) noexcept {
    const usize n = (layout.fft_len > 0) ? layout.fft_len : ((layout.input_len > 0) ? (layout.input_len - 1) * 2 : 0);
    with_cached_plan<f64>(n, [&](const FftPlan1D& p) { p.exec_batch_irfft(half_src, dst, layout, norm); });
}

void ifft_batch_symmetric(ArrayRef<c64> src, MutArrayRef<f64> dst, const FftBatchLayout& layout,
                          FftNormalization norm) noexcept {
    with_cached_plan<f64>(layout.effective_fft_len(),
                          [&](const FftPlan1D& p) { p.exec_batch_symmetric_ifft(src, dst, layout, norm); });
}

void fft_batch(ArrayRef<c32> src, MutArrayRef<c32> dst, const FftBatchLayout& layout,
               FftDirection dir, FftNormalization norm) noexcept {
    with_cached_plan<f32>(layout.effective_fft_len(),
                          [&](const FftPlan1DF32& p) { p.exec_batch(src, dst, layout, dir, norm); });
}

void fft_batch_real(ArrayRef<f32> src, MutArrayRef<c32> dst, const FftBatchLayout& layout,
                    FftNormalization norm) noexcept {
    with_cached_plan<f32>(layout.effective_fft_len(),
                          [&](const FftPlan1DF32& p) { p.exec_batch_real(src, dst, layout, norm); });
}

void rfft_batch(ArrayRef<f32> src, MutArrayRef<c32> half_dst, const FftBatchLayout& layout,
                FftNormalization norm) noexcept {
    with_cached_plan<f32>(layout.effective_fft_len(),
                          [&](const FftPlan1DF32& p) { p.exec_batch_rfft(src, half_dst, layout, norm); });
}

void irfft_batch(ArrayRef<c32> half_src, MutArrayRef<f32> dst, const FftBatchLayout& layout,
                 FftNormalization norm) noexcept {
    const usize n = (layout.fft_len > 0) ? layout.fft_len : ((layout.input_len > 0) ? (layout.input_len - 1) * 2 : 0);
    with_cached_plan<f32>(n, [&](const FftPlan1DF32& p) { p.exec_batch_irfft(half_src, dst, layout, norm); });
}

void ifft_batch_symmetric(ArrayRef<c32> src, MutArrayRef<f32> dst, const FftBatchLayout& layout,
                          FftNormalization norm) noexcept {
    with_cached_plan<f32>(layout.effective_fft_len(),
                          [&](const FftPlan1DF32& p) { p.exec_batch_symmetric_ifft(src, dst, layout, norm); });
}

// ============================================================================
// High-Level 2-D Transforms (Explicit FftStorageOrder, f64 & f32)
// ============================================================================

void fft_2d(ArrayRef<c64> src, MutArrayRef<c64> dst, usize rows, usize cols,
            FftStorageOrder order, FftDirection dir, FftNormalization norm, Arena& scratch) noexcept {
    const usize outer_n = (order == FftStorageOrder::RowMajor) ? rows : cols;
    const usize contig_n = (order == FftStorageOrder::RowMajor) ? cols : rows;
    fft_2d_canonical<f64>(src, dst, outer_n, contig_n, dir, norm, scratch);
}

void fft_2d(ArrayRef<c64> src, MutArrayRef<c64> dst, usize rows, usize cols,
            FftStorageOrder order, FftDirection dir, FftNormalization norm) noexcept {
    ArenaTemp s = keel::get_scratch();
    fft_2d(src, dst, rows, cols, order, dir, norm, s.arena());
}

void rfft_2d(ArrayRef<f64> src, MutArrayRef<c64> half_dst, usize rows, usize cols,
             FftStorageOrder order, FftNormalization norm, Arena& scratch) noexcept {
    const usize outer_n = (order == FftStorageOrder::RowMajor) ? rows : cols;
    const usize contig_n = (order == FftStorageOrder::RowMajor) ? cols : rows;
    rfft_2d_canonical<f64>(src, half_dst, outer_n, contig_n, norm, scratch);
}

void rfft_2d(ArrayRef<f64> src, MutArrayRef<c64> half_dst, usize rows, usize cols,
             FftStorageOrder order, FftNormalization norm) noexcept {
    ArenaTemp s = keel::get_scratch();
    rfft_2d(src, half_dst, rows, cols, order, norm, s.arena());
}

void irfft_2d(ArrayRef<c64> half_src, MutArrayRef<f64> dst, usize rows, usize cols,
              FftStorageOrder order, FftNormalization norm, Arena& scratch) noexcept {
    const usize outer_n = (order == FftStorageOrder::RowMajor) ? rows : cols;
    const usize contig_n = (order == FftStorageOrder::RowMajor) ? cols : rows;
    irfft_2d_canonical<f64>(half_src, dst, outer_n, contig_n, norm, scratch);
}

void irfft_2d(ArrayRef<c64> half_src, MutArrayRef<f64> dst, usize rows, usize cols,
              FftStorageOrder order, FftNormalization norm) noexcept {
    ArenaTemp s = keel::get_scratch();
    irfft_2d(half_src, dst, rows, cols, order, norm, s.arena());
}

void fft_2d(ArrayRef<c32> src, MutArrayRef<c32> dst, usize rows, usize cols,
            FftStorageOrder order, FftDirection dir, FftNormalization norm, Arena& scratch) noexcept {
    const usize outer_n = (order == FftStorageOrder::RowMajor) ? rows : cols;
    const usize contig_n = (order == FftStorageOrder::RowMajor) ? cols : rows;
    fft_2d_canonical<f32>(src, dst, outer_n, contig_n, dir, norm, scratch);
}

void fft_2d(ArrayRef<c32> src, MutArrayRef<c32> dst, usize rows, usize cols,
            FftStorageOrder order, FftDirection dir, FftNormalization norm) noexcept {
    ArenaTemp s = keel::get_scratch();
    fft_2d(src, dst, rows, cols, order, dir, norm, s.arena());
}

void rfft_2d(ArrayRef<f32> src, MutArrayRef<c32> half_dst, usize rows, usize cols,
             FftStorageOrder order, FftNormalization norm, Arena& scratch) noexcept {
    const usize outer_n = (order == FftStorageOrder::RowMajor) ? rows : cols;
    const usize contig_n = (order == FftStorageOrder::RowMajor) ? cols : rows;
    rfft_2d_canonical<f32>(src, half_dst, outer_n, contig_n, norm, scratch);
}

void rfft_2d(ArrayRef<f32> src, MutArrayRef<c32> half_dst, usize rows, usize cols,
             FftStorageOrder order, FftNormalization norm) noexcept {
    ArenaTemp s = keel::get_scratch();
    rfft_2d(src, half_dst, rows, cols, order, norm, s.arena());
}

void irfft_2d(ArrayRef<c32> half_src, MutArrayRef<f32> dst, usize rows, usize cols,
              FftStorageOrder order, FftNormalization norm, Arena& scratch) noexcept {
    const usize outer_n = (order == FftStorageOrder::RowMajor) ? rows : cols;
    const usize contig_n = (order == FftStorageOrder::RowMajor) ? cols : rows;
    irfft_2d_canonical<f32>(half_src, dst, outer_n, contig_n, norm, scratch);
}

void irfft_2d(ArrayRef<c32> half_src, MutArrayRef<f32> dst, usize rows, usize cols,
              FftStorageOrder order, FftNormalization norm) noexcept {
    ArenaTemp s = keel::get_scratch();
    irfft_2d(half_src, dst, rows, cols, order, norm, s.arena());
}

// ============================================================================
// Low-Level Kernel Entry Points (`fft_kernels::*` Compatibility Layer)
// ============================================================================

namespace fft_kernels {

void fill_twiddles_f64(MutArrayRef<c64> w, usize n, FftDirection dir) noexcept {
    const usize half = n >> 1;
    KEEL_ASSERT(w.size() >= half);
    if (half == 0) return;
    w[0] = c64(1.0, 0.0);
    const f64 sign = (dir == FftDirection::Forward) ? -1.0 : 1.0;
    const f64 step = sign * 2.0 * kPi / as<f64>(n);
    for (usize k = 1; k < half; ++k) {
        const f64 angle = step * as<f64>(k);
        w[k] = c64(keel::cos(angle), keel::sin(angle));
    }
}

void fill_twiddles_f32(MutArrayRef<c32> w, usize n, FftDirection dir) noexcept {
    const usize half = n >> 1;
    KEEL_ASSERT(w.size() >= half);
    if (half == 0) return;
    w[0] = c32(1.0f, 0.0f);
    const f64 sign = (dir == FftDirection::Forward) ? -1.0 : 1.0;
    const f64 step = sign * 2.0 * kPi / as<f64>(n);
    for (usize k = 1; k < half; ++k) {
        const f64 angle = step * as<f64>(k);
        w[k] = c32(as<f32>(keel::cos(angle)), as<f32>(keel::sin(angle)));
    }
}

void fft_radix2_inplace(c64* buf, usize n, const c64* /*w_fwd*/) noexcept {
    fft_1d_inplace(MutArrayRef<c64>(buf, n), FftNormalization::None);
}

void fft_radix2_inplace(c32* buf, usize n, const c32* /*w_fwd*/) noexcept {
    fft_1d_inplace(MutArrayRef<c32>(buf, n), FftNormalization::None);
}

void fft_radix4_inplace(c64* buf, usize n, const c64* /*w_fwd*/) noexcept {
    fft_1d_inplace(MutArrayRef<c64>(buf, n), FftNormalization::None);
}

void fft_radix4_inplace(c32* buf, usize n, const c32* /*w_fwd*/) noexcept {
    fft_1d_inplace(MutArrayRef<c32>(buf, n), FftNormalization::None);
}

void fft_stockham_inplace(c64* buf, usize n, const c64* /*w_fwd*/) noexcept {
    fft_1d_inplace(MutArrayRef<c64>(buf, n), FftNormalization::None);
}

void fft_stockham_inplace(c32* buf, usize n, const c32* /*w_fwd*/) noexcept {
    fft_1d_inplace(MutArrayRef<c32>(buf, n), FftNormalization::None);
}

void fft_radix2_soa_inplace(c64* buf, usize n, const c64* /*w_fwd*/) noexcept {
    fft_1d_inplace(MutArrayRef<c64>(buf, n), FftNormalization::None);
}

void fft_radix2_soa_inplace(c32* buf, usize n, const c32* /*w_fwd*/) noexcept {
    fft_1d_inplace(MutArrayRef<c32>(buf, n), FftNormalization::None);
}

void fft_radix4_soa_inplace(c64* buf, usize n, const c64* /*w_fwd*/) noexcept {
    fft_1d_inplace(MutArrayRef<c64>(buf, n), FftNormalization::None);
}

void fft_radix4_soa_inplace(c32* buf, usize n, const c32* /*w_fwd*/) noexcept {
    fft_1d_inplace(MutArrayRef<c32>(buf, n), FftNormalization::None);
}

void fft_soa_stages_inplace(f64* re, f64* im, usize n, const c64* /*w_fwd*/) noexcept {
    if (n <= 1) return;
    with_cached_plan<f64>(n, [&](const FftPlan1D& plan) {
        const auto* impl = plan.raw_impl();
        if (!impl || impl->algo != FftAlgorithm::Stockham) return;
        ArenaTemp temp = keel::get_scratch();
        const usize skew = detail::soa_skew_stride<f64>(n);
        MutArrayRef<f64> tmp = temp.alloc_slice<f64>(2 * skew, 64);
        call_stockham_soa(re, im, impl->stages, impl->stage_count,
                          impl->tw_re.data(), impl->tw_im.data(),
                          tmp.data(), tmp.data() + skew, FftDirection::Forward);
    });
}

void fft_soa_stages_inplace(f32* re, f32* im, usize n, const c32* /*w_fwd*/) noexcept {
    if (n <= 1) return;
    with_cached_plan<f32>(n, [&](const FftPlan1DF32& plan) {
        const auto* impl = plan.raw_impl();
        if (!impl || impl->algo != FftAlgorithm::Stockham) return;
        ArenaTemp temp = keel::get_scratch();
        const usize skew = detail::soa_skew_stride<f32>(n);
        MutArrayRef<f32> tmp = temp.alloc_slice<f32>(2 * skew, 64);
        call_stockham_soa(re, im, impl->stages, impl->stage_count,
                          impl->tw_re.data(), impl->tw_im.data(),
                          tmp.data(), tmp.data() + skew, FftDirection::Forward);
    });
}

} // namespace fft_kernels

} // namespace keel::fft
