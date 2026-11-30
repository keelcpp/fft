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
// Twiddle Builders, Overflow-Safe Batch Bounds & Aliasing Helpers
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

[[nodiscard]] inline bool byte_ranges_overlap(const void* a, usize a_bytes,
                                              const void* b, usize b_bytes) noexcept {
    if (a_bytes == 0 || b_bytes == 0) return false;
    const auto* a_beg = static_cast<const u8*>(a);
    const auto* b_beg = static_cast<const u8*>(b);
    return (a_beg < b_beg + b_bytes) && (b_beg < a_beg + a_bytes);
}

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

    [[nodiscard]] static Impl* build(usize len, Allocator* a, bool build_even_rfft) {
        void* mem = a->try_alloc_bytes(sizeof(Impl), alignof(Impl));
        if (!mem) return nullptr;
        Impl* impl = ::new (mem) Impl(a);
        impl->n = len;
        impl->pow2 = detail::is_pow2(len);
        impl->codelet = is_direct_codelet_len<T>(len);

        usize total_tw = 0;
        if (len == 1) {
            impl->algo = FftAlgorithm::Trivial;
        } else if (detail::build_stockham_stages(len, impl->stages, impl->stage_count, total_tw)) {
            impl->algo = FftAlgorithm::Stockham;
            if (total_tw > 0) {
                impl->tw_re.resize(total_tw);
                impl->tw_im.resize(total_tw);
                populate_stage_twiddles(impl->stages, impl->stage_count, impl->tw_re.data(), impl->tw_im.data());
            }
        } else {
            impl->algo = FftAlgorithm::Bluestein;
            impl->codelet = false;
            const usize cm = detail::next_smooth_235_mul4(2 * len - 1);
            impl->conv_m = cm;

            usize conv_tw = 0;
            const bool ok = detail::build_stockham_stages(cm, impl->conv_stages, impl->conv_stage_count, conv_tw);
            KEEL_ASSERT(ok);
            (void)ok;
            if (conv_tw > 0) {
                impl->conv_tw_re.resize(conv_tw);
                impl->conv_tw_im.resize(conv_tw);
                populate_stage_twiddles(impl->conv_stages, impl->conv_stage_count,
                                        impl->conv_tw_re.data(), impl->conv_tw_im.data());
            }

            // Exact `u64` modular phase `(k * k) % (2 * n)` prevents precision loss at large `n`!
            impl->chirp_re.resize(len);
            impl->chirp_im.resize(len);
            const u64 mod = 2 * as<u64>(len);
            const f64 pi_over_n = kPi / as<f64>(len);
            for (usize k = 0; k < len; ++k) {
                const u64 kk = (as<u64>(k) * as<u64>(k)) % mod;
                const f64 angle = pi_over_n * as<f64>(kk);
                impl->chirp_re[k] = as<T>(keel::cos(angle));
                impl->chirp_im[k] = as<T>(keel::sin(angle));
            }

            // Build symmetric convolution kernel `v` and forward-transform into `(vf_re, vf_im)`
            impl->vf_re.resize(cm, T(0));
            impl->vf_im.resize(cm, T(0));
            impl->vf_re[0] = impl->chirp_re[0];
            impl->vf_im[0] = impl->chirp_im[0];
            for (usize k = 1; k < len; ++k) {
                impl->vf_re[k] = impl->chirp_re[k];
                impl->vf_im[k] = impl->chirp_im[k];
                impl->vf_re[cm - k] = impl->chirp_re[k];
                impl->vf_im[cm - k] = impl->chirp_im[k];
            }

            ArenaTemp temp = keel::get_scratch(a);
            const usize skew = detail::soa_skew_stride<T>(cm);
            MutArrayRef<T> tmp = temp.alloc_slice<T>(2 * skew, 64);
            detail::stockham_exec_soa(impl->vf_re.data(), impl->vf_im.data(),
                                      impl->conv_stages, impl->conv_stage_count,
                                      impl->conv_tw_re.data(), impl->conv_tw_im.data(),
                                      tmp.data(), tmp.data() + skew, FftDirection::Forward);
        }

        if (build_even_rfft && len >= 2 && (len & 1) == 0) {
            const usize half = len >> 1;
            impl->half_impl = build(half, a, false);
            const usize w_count = (half >> 1) + 1;
            impl->rfft_w_re.resize(w_count);
            impl->rfft_w_im.resize(w_count);
            impl->rfft_w_re[0] = T(1);
            impl->rfft_w_im[0] = T(0);
            const f64 step_angle = -2.0 * kPi / as<f64>(len);
            for (usize k = 1; k < w_count; ++k) {
                const f64 theta = step_angle * as<f64>(k);
                impl->rfft_w_re[k] = as<T>(keel::cos(theta));
                impl->rfft_w_im[k] = as<T>(keel::sin(theta));
            }
        }

        impl->compute_scratch_budget();
        return impl;
    }

    [[nodiscard]] static Impl* clone(const Impl* src, Allocator* a) {
        if (!src) return nullptr;
        void* mem = a->try_alloc_bytes(sizeof(Impl), alignof(Impl));
        if (!mem) return nullptr;
        Impl* dst = ::new (mem) Impl(a);
        dst->n = src->n;
        dst->algo = src->algo;
        dst->pow2 = src->pow2;
        dst->codelet = src->codelet;
        dst->stage_count = src->stage_count;
        for (usize i = 0; i < src->stage_count; ++i) dst->stages[i] = src->stages[i];
        dst->tw_re = src->tw_re.clone(a);
        dst->tw_im = src->tw_im.clone(a);

        dst->conv_m = src->conv_m;
        dst->conv_stage_count = src->conv_stage_count;
        for (usize i = 0; i < src->conv_stage_count; ++i) dst->conv_stages[i] = src->conv_stages[i];
        dst->conv_tw_re = src->conv_tw_re.clone(a);
        dst->conv_tw_im = src->conv_tw_im.clone(a);
        dst->chirp_re = src->chirp_re.clone(a);
        dst->chirp_im = src->chirp_im.clone(a);
        dst->vf_re = src->vf_re.clone(a);
        dst->vf_im = src->vf_im.clone(a);

        if (src->half_impl != nullptr) {
            dst->half_impl = clone(src->half_impl, a);
        }
        dst->rfft_w_re = src->rfft_w_re.clone(a);
        dst->rfft_w_im = src->rfft_w_im.clone(a);
        dst->max_scratch_bytes = src->max_scratch_bytes;
        return dst;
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

            detail::bluestein_pre_chirp(src, use_len, conv_m, chirp_re.data(), chirp_im.data(), dir, u_re, u_im);
            detail::stockham_exec_soa(u_re, u_im, conv_stages, conv_stage_count,
                                      conv_tw_re.data(), conv_tw_im.data(), tmp_re, tmp_im, FftDirection::Forward);
            detail::bluestein_pointwise_mul(u_re, u_im, vf_re.data(), vf_im.data(), conv_m, dir);
            detail::stockham_exec_soa(u_re, u_im, conv_stages, conv_stage_count,
                                      conv_tw_re.data(), conv_tw_im.data(), tmp_re, tmp_im, FftDirection::Inverse);
            const T combined_scale = scale / as<T>(conv_m);
            detail::bluestein_post_chirp(u_re, u_im, n, chirp_re.data(), chirp_im.data(), dir, combined_scale, dst);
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
            detail::fft_small_codelet(eff_src, dst, n, dir, scale);
            return;
        }

        const usize skew = detail::soa_skew_stride<T>(n);
        MutArrayRef<T> work = temp.alloc_slice<T>(4 * skew, 64);
        detail::stockham_exec_aos(eff_src, dst, stages, stage_count, tw_re.data(), tw_im.data(),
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

            detail::bluestein_pre_chirp(src, n, conv_m, chirp_re.data(), chirp_im.data(), dir, u_re, u_im);
            detail::stockham_exec_soa(u_re, u_im, conv_stages, conv_stage_count,
                                      conv_tw_re.data(), conv_tw_im.data(), tmp_re, tmp_im, FftDirection::Forward);
            detail::bluestein_pointwise_mul(u_re, u_im, vf_re.data(), vf_im.data(), conv_m, dir);
            detail::stockham_exec_soa(u_re, u_im, conv_stages, conv_stage_count,
                                      conv_tw_re.data(), conv_tw_im.data(), tmp_re, tmp_im, FftDirection::Inverse);
            detail::bluestein_post_chirp_soa(u_re, u_im, n, chirp_re.data(), chirp_im.data(),
                                             dir, T(1) / as<T>(conv_m), dst_re, dst_im);
            return;
        }

        if (stage_count <= 1) {
            detail::stockham_exec_aos_to_soa(src, dst_re, dst_im, stages, stage_count,
                                             tw_re.data(), tw_im.data(),
                                             static_cast<T*>(nullptr), static_cast<T*>(nullptr), dir);
            return;
        }
        ArenaTemp temp = scratch.begin_temp();
        const usize skew = detail::soa_skew_stride<T>(n);
        MutArrayRef<T> tmp = temp.alloc_slice<T>(2 * skew, 64);
        detail::stockham_exec_aos_to_soa(src, dst_re, dst_im, stages, stage_count,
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

            detail::bluestein_pre_chirp_soa(src_re, src_im, n, conv_m, chirp_re.data(), chirp_im.data(), dir, u_re, u_im);
            detail::stockham_exec_soa(u_re, u_im, conv_stages, conv_stage_count,
                                      conv_tw_re.data(), conv_tw_im.data(), tmp_re, tmp_im, FftDirection::Forward);
            detail::bluestein_pointwise_mul(u_re, u_im, vf_re.data(), vf_im.data(), conv_m, dir);
            detail::stockham_exec_soa(u_re, u_im, conv_stages, conv_stage_count,
                                      conv_tw_re.data(), conv_tw_im.data(), tmp_re, tmp_im, FftDirection::Inverse);
            detail::bluestein_post_chirp(u_re, u_im, n, chirp_re.data(), chirp_im.data(),
                                         dir, scale / as<T>(conv_m), dst);
            return;
        }

        if (stage_count <= 1) {
            detail::stockham_exec_soa_to_aos(src_re, src_im, dst, stages, stage_count,
                                             tw_re.data(), tw_im.data(),
                                             static_cast<T*>(nullptr), static_cast<T*>(nullptr), dir, scale);
            return;
        }
        ArenaTemp temp = scratch.begin_temp();
        const usize skew = detail::soa_skew_stride<T>(n);
        MutArrayRef<T> tmp = temp.alloc_slice<T>(2 * skew, 64);
        detail::stockham_exec_soa_to_aos(src_re, src_im, dst, stages, stage_count,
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
            detail::rfft_untwist(z_re, z_im, n, rfft_w_re.data(), rfft_w_im.data(), scale, dst, full_complex_tail);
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

    [[nodiscard]] Error exec_irfft_core(ArrayRef<Complex<T>> half_src, MutArrayRef<T> real_dst,
                                        FftNormalization norm, Arena& scratch) const {
        const usize half = n >> 1;
        if (half_src.size() != half + 1 || real_dst.size() != n) {
            return ErrorCode::InvalidArgument;
        }

        const T scale = detail::compute_norm_scale<T>(n, FftDirection::Inverse, norm);
        if (n == 1) {
            real_dst[0] = half_src[0].re * scale;
            return Error::ok();
        }

        if (half_impl != nullptr) {
            ArenaTemp temp = scratch.begin_temp();
            const usize skew = detail::soa_skew_stride<T>(half);
            MutArrayRef<T> z = temp.alloc_slice<T>(2 * skew, 64);
            T* z_re = z.data();
            T* z_im = z_re + skew;

            detail::irfft_twist(half_src.data(), n, rfft_w_re.data(), rfft_w_im.data(), z_re, z_im);
            half_impl->exec_soa_to_aos(z_re, z_im, reinterpret_cast<Complex<T>*>(real_dst.data()),
                                       FftDirection::Inverse, T(2) * scale, scratch);
            return Error::ok();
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
        return Error::ok();
    }

    [[nodiscard]] Error exec_batch_c2c(ArrayRef<Complex<T>> src, MutArrayRef<Complex<T>> dst,
                                       const FftBatchLayout& layout,
                                       FftDirection dir, FftNormalization norm, Arena& scratch) const {
        if (layout.effective_fft_len() != n) {
            return ErrorCode::InvalidArgument;
        }
        if (!validate_batch_bounds(src.size(), dst.size(), layout, layout.input_len, n)) {
            return ErrorCode::InvalidArgument;
        }
        if (layout.outer_count == 0 || layout.inner_count == 0) return Error::ok();

        const T scale = detail::compute_norm_scale<T>(n, dir, norm);
        const usize src_stride = layout.elem_stride;
        const usize dst_stride = layout.effective_dst_stride();
        const usize use_len = (layout.input_len < n) ? layout.input_len : n;

        ArenaTemp temp = scratch.begin_temp();
        const Complex<T>* src_base = src.data();

        const bool buffers_overlap = byte_ranges_overlap(src.data(), src.size() * sizeof(Complex<T>),
                                                         dst.data(), dst.size() * sizeof(Complex<T>));
        const bool exact_inplace_geometry = (src.data() == dst.data()) &&
                                            (layout.outer_src_step == layout.outer_dst_step) &&
                                            (src_stride == dst_stride) &&
                                            (layout.input_len == n);
        if (buffers_overlap && !exact_inplace_geometry) {
            MutArrayRef<Complex<T>> snap = temp.alloc_slice<Complex<T>>(src.size(), 64);
            mem_copy(snap.data(), src.data(), src.size() * sizeof(Complex<T>));
            src_base = snap.data();
        }

        if (src_stride == 1 && dst_stride == 1) {
            for (usize o = 0; o < layout.outer_count; ++o) {
                const usize ob_src = o * layout.outer_src_step;
                const usize ob_dst = o * layout.outer_dst_step;
                for (usize i = 0; i < layout.inner_count; ++i) {
                    const usize off_s = ob_src + i * layout.inner_step;
                    const usize off_d = ob_dst + i * layout.inner_step;
                    exec_c2c_exact_or_padded(src_base + off_s, use_len, dst.data() + off_d, dir, scale, scratch);
                }
            }
            return Error::ok();
        }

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
                exec_c2c_exact_or_padded(s_in.data(), n, s_out.data(), dir, scale, scratch);
                for (usize k = 0; k < n; ++k) {
                    dp[k * dst_stride] = s_out[k];
                }
            }
        }
        return Error::ok();
    }

    [[nodiscard]] Error exec_batch_r2c(ArrayRef<T> src, MutArrayRef<Complex<T>> dst,
                                       const FftBatchLayout& layout, bool full_complex_out,
                                       FftNormalization norm, Arena& scratch) const {
        const usize out_len = full_complex_out ? n : (n / 2 + 1);
        if (layout.effective_fft_len() != n) {
            return ErrorCode::InvalidArgument;
        }
        if (!validate_batch_bounds(src.size(), dst.size(), layout, layout.input_len, out_len)) {
            return ErrorCode::InvalidArgument;
        }
        if (layout.outer_count == 0 || layout.inner_count == 0) return Error::ok();

        const usize src_stride = layout.elem_stride;
        const usize dst_stride = layout.effective_dst_stride();
        const usize use_len = (layout.input_len < n) ? layout.input_len : n;

        ArenaTemp temp = scratch.begin_temp();
        const T* src_base = src.data();

        if (byte_ranges_overlap(src.data(), src.size() * sizeof(T),
                                dst.data(), dst.size() * sizeof(Complex<T>))) {
            MutArrayRef<T> snap = temp.alloc_slice<T>(src.size(), 64);
            mem_copy(snap.data(), src.data(), src.size() * sizeof(T));
            src_base = snap.data();
        }

        if (src_stride == 1 && dst_stride == 1) {
            for (usize o = 0; o < layout.outer_count; ++o) {
                const usize ob_src = o * layout.outer_src_step;
                const usize ob_dst = o * layout.outer_dst_step;
                for (usize i = 0; i < layout.inner_count; ++i) {
                    const T* sp = src_base + ob_src + i * layout.inner_step;
                    Complex<T>* dp = dst.data() + ob_dst + i * layout.inner_step;
                    exec_rfft_core(ArrayRef<T>(sp, use_len), dp, full_complex_out, norm, scratch);
                }
            }
            return Error::ok();
        }

        MutArrayRef<T> s_in = temp.alloc_slice<T>(n, 64);
        MutArrayRef<Complex<T>> s_out = temp.alloc_slice<Complex<T>>(out_len, 64);
        for (usize o = 0; o < layout.outer_count; ++o) {
            const usize ob_src = o * layout.outer_src_step;
            const usize ob_dst = o * layout.outer_dst_step;
            for (usize i = 0; i < layout.inner_count; ++i) {
                const T* sp = src_base + ob_src + i * layout.inner_step;
                Complex<T>* dp = dst.data() + ob_dst + i * layout.inner_step;
                for (usize k = 0; k < use_len; ++k) s_in[k] = sp[k * src_stride];
                if (use_len < n) mem_zero(s_in.data() + use_len, (n - use_len) * sizeof(T));
                exec_rfft_core(s_in, s_out.data(), full_complex_out, norm, scratch);
                for (usize k = 0; k < out_len; ++k) dp[k * dst_stride] = s_out[k];
            }
        }
        return Error::ok();
    }

    [[nodiscard]] Error exec_batch_irfft(ArrayRef<Complex<T>> src, MutArrayRef<T> dst,
                                         const FftBatchLayout& layout, bool symmetric_full_input,
                                         FftNormalization norm, Arena& scratch) const {
        const usize half_bins = n / 2 + 1;
        if (symmetric_full_input) {
            if (layout.effective_fft_len() != n) return ErrorCode::InvalidArgument;
        } else {
            if ((layout.fft_len > 0 && layout.fft_len != n) || layout.input_len != half_bins) {
                return ErrorCode::InvalidArgument;
            }
        }
        const usize expected_in = symmetric_full_input ? layout.input_len : half_bins;
        if (!validate_batch_bounds(src.size(), dst.size(), layout, expected_in, n)) {
            return ErrorCode::InvalidArgument;
        }
        if (layout.outer_count == 0 || layout.inner_count == 0) return Error::ok();

        const usize src_stride = layout.elem_stride;
        const usize dst_stride = layout.effective_dst_stride();

        ArenaTemp temp = scratch.begin_temp();
        const Complex<T>* src_base = src.data();

        if (byte_ranges_overlap(src.data(), src.size() * sizeof(Complex<T>),
                                dst.data(), dst.size() * sizeof(T))) {
            MutArrayRef<Complex<T>> snap = temp.alloc_slice<Complex<T>>(src.size(), 64);
            mem_copy(snap.data(), src.data(), src.size() * sizeof(Complex<T>));
            src_base = snap.data();
        }

        if (!symmetric_full_input && src_stride == 1 && dst_stride == 1) {
            for (usize o = 0; o < layout.outer_count; ++o) {
                const usize ob_src = o * layout.outer_src_step;
                const usize ob_dst = o * layout.outer_dst_step;
                for (usize i = 0; i < layout.inner_count; ++i) {
                    const Complex<T>* sp = src_base + ob_src + i * layout.inner_step;
                    T* dp = dst.data() + ob_dst + i * layout.inner_step;
                    KEEL_TRY(exec_irfft_core(ArrayRef<Complex<T>>(sp, half_bins), MutArrayRef<T>(dp, n), norm, scratch));
                }
            }
            return Error::ok();
        }

        MutArrayRef<Complex<T>> s_half = temp.alloc_slice<Complex<T>>(half_bins, 64);
        MutArrayRef<T> s_out = temp.alloc_slice<T>(n, 64);
        const usize use_in = (layout.input_len < half_bins) ? layout.input_len : half_bins;

        for (usize o = 0; o < layout.outer_count; ++o) {
            const usize ob_src = o * layout.outer_src_step;
            const usize ob_dst = o * layout.outer_dst_step;
            for (usize i = 0; i < layout.inner_count; ++i) {
                const Complex<T>* sp = src_base + ob_src + i * layout.inner_step;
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
                KEEL_TRY(exec_irfft_core(s_half, s_out, norm, scratch));
                for (usize k = 0; k < n; ++k) {
                    dp[k * dst_stride] = s_out[k];
                }
            }
        }
        return Error::ok();
    }
};

namespace {

// ============================================================================
// Bounded Thread-Local Plan Cache & Execution Helper
// ============================================================================

template <typename T, typename Fn>
[[nodiscard]] Error with_cached_plan_arena(usize n, Arena& scratch, Fn&& fn) {
    if (n == 0) return Error::ok();
    if (n > detail::kMaxFftLen) return ErrorCode::InvalidArgument;

    if (n > kMaxCachedFftLen) {
        KEEL_TRY_ASSIGN(FftPlan1DT<T> tmp_plan, FftPlan1DT<T>::create(n, &g_cache_allocator));
        return fn(tmp_plan, scratch);
    }

    thread_local LruCache<usize, FftPlan1DT<T>, kPlanLruCapacity> tl_cache(&g_cache_allocator);
    if (FftPlan1DT<T>* hit = tl_cache.get(n)) {
        return fn(*hit, scratch);
    }
    KEEL_TRY_ASSIGN(FftPlan1DT<T> created, FftPlan1DT<T>::create(n, &g_cache_allocator));
    FftPlan1DT<T>& stored = tl_cache.put(n, keel::move(created));
    return fn(stored, scratch);
}

template <typename T, typename Fn>
[[nodiscard]] Error with_cached_plan(usize n, Allocator* alloc, Fn&& fn) {
    if (n == 0) return Error::ok();
    if (n > detail::kMaxFftLen) return ErrorCode::InvalidArgument;
    ArenaTemp s = keel::get_scratch(alloc);
    return with_cached_plan_arena<T>(n, s.arena(), static_cast<Fn&&>(fn));
}

// ============================================================================
// Cache-Line Micro-Tiled 2-D Matrix Transpose (Unit-Stride Reads AND Writes!)
// ============================================================================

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

template <typename T>
[[nodiscard]] Error fft_2d_canonical(ArrayRef<Complex<T>> src, MutArrayRef<Complex<T>> dst,
                                     usize outer_n, usize contig_n,
                                     FftDirection dir, FftNormalization norm, Arena& scratch) {
    const usize total = detail::sat_mul(outer_n, contig_n);
    if (src.size() != total || dst.size() != total) {
        return ErrorCode::InvalidArgument;
    }
    if (total == 0) return Error::ok();

    if (outer_n == 1) {
        return with_cached_plan_arena<T>(contig_n, scratch, [&](const FftPlan1DT<T>& p, Arena& s) {
            return p.exec(src, dir, norm, dst, s);
        });
    }
    if (contig_n == 1) {
        return with_cached_plan_arena<T>(outer_n, scratch, [&](const FftPlan1DT<T>& p, Arena& s) {
            return p.exec(src, dir, norm, dst, s);
        });
    }

    KEEL_TRY(with_cached_plan_arena<T>(contig_n, scratch, [&](const FftPlan1DT<T>& p_contig, Arena& s) {
        const FftBatchLayout l1 = FftBatchLayout::contiguous(outer_n, contig_n);
        return p_contig.exec_batch(src, l1, dir, norm, dst, s);
    }));

    ArenaTemp temp = scratch.begin_temp();
    const usize t_stride = padded_2d_stride(outer_n);
    const usize t_total = detail::sat_mul(contig_n, t_stride);
    MutArrayRef<Complex<T>> buf_t = temp.alloc_slice<Complex<T>>(t_total, 64);
    transpose_strided(dst.data(), contig_n, buf_t.data(), t_stride, outer_n, contig_n);

    KEEL_TRY(with_cached_plan_arena<T>(outer_n, scratch, [&](const FftPlan1DT<T>& p_outer, Arena& s) {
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
        return p_outer.exec_batch(buf_t, l2, dir, norm, buf_t, s);
    }));

    transpose_strided(buf_t.data(), t_stride, dst.data(), contig_n, contig_n, outer_n);
    return Error::ok();
}

template <typename T>
[[nodiscard]] Error rfft_2d_canonical(ArrayRef<T> src, MutArrayRef<Complex<T>> half_dst,
                                      usize outer_n, usize contig_n,
                                      FftNormalization norm, Arena& scratch) {
    const usize total_in = detail::sat_mul(outer_n, contig_n);
    const usize half_contig = contig_n / 2 + 1;
    const usize total_out = detail::sat_mul(outer_n, half_contig);
    if (src.size() != total_in || half_dst.size() != total_out) {
        return ErrorCode::InvalidArgument;
    }
    if (total_in == 0) return Error::ok();

    if (outer_n == 1) {
        return with_cached_plan_arena<T>(contig_n, scratch, [&](const FftPlan1DT<T>& p, Arena& s) {
            return p.exec_rfft(src, norm, half_dst, s);
        });
    }

    const bool aliased = byte_ranges_overlap(src.data(), total_in * sizeof(T),
                                             half_dst.data(), total_out * sizeof(Complex<T>));

    ArenaTemp temp = scratch.begin_temp();
    MutArrayRef<Complex<T>> pass1_dst = aliased ? temp.alloc_slice<Complex<T>>(total_out, 64) : half_dst;

    KEEL_TRY(with_cached_plan_arena<T>(contig_n, scratch, [&](const FftPlan1DT<T>& p_contig, Arena& s) {
        const FftBatchLayout l1 = FftBatchLayout::contiguous(outer_n, contig_n, contig_n, half_contig);
        return p_contig.exec_batch_rfft(src, l1, norm, pass1_dst, s);
    }));

    const usize t_stride = padded_2d_stride(outer_n);
    MutArrayRef<Complex<T>> buf_t = temp.alloc_slice<Complex<T>>(detail::sat_mul(half_contig, t_stride), 64);
    transpose_strided(pass1_dst.data(), half_contig, buf_t.data(), t_stride, outer_n, half_contig);

    KEEL_TRY(with_cached_plan_arena<T>(outer_n, scratch, [&](const FftPlan1DT<T>& p_outer, Arena& s) {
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
        return p_outer.exec_batch(buf_t, l2, FftDirection::Forward, norm, buf_t, s);
    }));

    transpose_strided(buf_t.data(), t_stride, half_dst.data(), half_contig, half_contig, outer_n);
    return Error::ok();
}

template <typename T>
[[nodiscard]] Error irfft_2d_canonical(ArrayRef<Complex<T>> half_src, MutArrayRef<T> dst,
                                       usize outer_n, usize contig_n,
                                       FftNormalization norm, Arena& scratch) {
    const usize total_out = detail::sat_mul(outer_n, contig_n);
    const usize half_contig = contig_n / 2 + 1;
    const usize total_in = detail::sat_mul(outer_n, half_contig);
    if (half_src.size() != total_in || dst.size() != total_out) {
        return ErrorCode::InvalidArgument;
    }
    if (total_out == 0) return Error::ok();

    if (outer_n == 1) {
        return with_cached_plan_arena<T>(contig_n, scratch, [&](const FftPlan1DT<T>& p, Arena& s) {
            return p.exec_irfft(half_src, norm, dst, s);
        });
    }

    ArenaTemp temp = scratch.begin_temp();
    const usize t_stride = padded_2d_stride(outer_n);
    MutArrayRef<Complex<T>> buf_t = temp.alloc_slice<Complex<T>>(detail::sat_mul(half_contig, t_stride), 64);
    MutArrayRef<Complex<T>> buf_h = temp.alloc_slice<Complex<T>>(total_in, 64);

    transpose_strided(half_src.data(), half_contig, buf_t.data(), t_stride, outer_n, half_contig);

    KEEL_TRY(with_cached_plan_arena<T>(outer_n, scratch, [&](const FftPlan1DT<T>& p_outer, Arena& s) {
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
        return p_outer.exec_batch(buf_t, l1, FftDirection::Inverse, norm, buf_t, s);
    }));

    transpose_strided(buf_t.data(), t_stride, buf_h.data(), half_contig, half_contig, outer_n);

    return with_cached_plan_arena<T>(contig_n, scratch, [&](const FftPlan1DT<T>& p_contig, Arena& s) {
        const FftBatchLayout l2 = FftBatchLayout::contiguous(outer_n, half_contig, contig_n, contig_n);
        return p_contig.exec_batch_irfft(buf_h, l2, norm, dst, s);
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
    Impl* impl = Impl::build(n, actual_alloc, true);
    if (!impl) {
        return ErrorCode::Overflow;
    }
    return FftPlan1DT<T>(impl, actual_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Result<FftPlan1DT<T>> FftPlan1DT<T>::clone(Allocator* alloc) const {
    if (!m_impl) return FftPlan1DT<T>();
    Allocator* actual_alloc = alloc ? alloc : m_alloc;
    Impl* cloned = Impl::clone(m_impl, actual_alloc);
    if (!cloned) {
        return ErrorCode::Overflow;
    }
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
Error FftPlan1DT<T>::exec_inplace(MutArrayRef<ComplexType> buf, FftDirection dir,
                                  FftNormalization norm, Arena& scratch) const {
    if (m_impl == nullptr || buf.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    const T scale = detail::compute_norm_scale<T>(m_impl->n, dir, norm);
    m_impl->exec_c2c_exact_or_padded(buf.data(), m_impl->n, buf.data(), dir, scale, scratch);
    return Error::ok();
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec(ArrayRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                          MutArrayRef<ComplexType> dst, Arena& scratch) const {
    if (m_impl == nullptr || dst.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    const T scale = detail::compute_norm_scale<T>(m_impl->n, dir, norm);
    if (src.data() != dst.data() &&
        src.data() < dst.data() + dst.size() &&
        dst.data() < src.data() + src.size()) {
        ArenaTemp temp = scratch.begin_temp();
        const usize use_len = (src.size() < m_impl->n) ? src.size() : m_impl->n;
        MutArrayRef<ComplexType> snap = temp.alloc_slice<ComplexType>(use_len, 64);
        if (use_len > 0) mem_copy(snap.data(), src.data(), use_len * sizeof(ComplexType));
        m_impl->exec_c2c_exact_or_padded(snap.data(), use_len, dst.data(), dir, scale, scratch);
        return Error::ok();
    }
    m_impl->exec_c2c_exact_or_padded(src.data(), src.size(), dst.data(), dir, scale, scratch);
    return Error::ok();
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_rfft(ArrayRef<Real> real_src, FftNormalization norm,
                               MutArrayRef<ComplexType> half_spectrum_dst, Arena& scratch) const {
    if (m_impl == nullptr || half_spectrum_dst.size() != m_impl->n / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    m_impl->exec_rfft_core(real_src, half_spectrum_dst.data(), false, norm, scratch);
    return Error::ok();
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_real_to_complex(ArrayRef<Real> real_src, FftNormalization norm,
                                          MutArrayRef<ComplexType> full_dst, Arena& scratch) const {
    if (m_impl == nullptr || full_dst.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
    m_impl->exec_rfft_core(real_src, full_dst.data(), true, norm, scratch);
    return Error::ok();
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_irfft(ArrayRef<ComplexType> half_spectrum_src, FftNormalization norm,
                                MutArrayRef<Real> real_dst, Arena& scratch) const {
    if (m_impl == nullptr) {
        return ErrorCode::InvalidArgument;
    }
    return m_impl->exec_irfft_core(half_spectrum_src, real_dst, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_symmetric_ifft(ArrayRef<ComplexType> src, FftNormalization norm,
                                         MutArrayRef<Real> real_dst, Arena& scratch) const {
    if (m_impl == nullptr || real_dst.size() != m_impl->n) {
        return ErrorCode::InvalidArgument;
    }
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
    return m_impl->exec_irfft_core(clean_half, real_dst, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                FftDirection dir, FftNormalization norm,
                                MutArrayRef<ComplexType> dst, Arena& scratch) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_c2c(src, dst, layout, dir, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_real(ArrayRef<Real> src, const FftBatchLayout& layout,
                                     FftNormalization norm, MutArrayRef<ComplexType> dst,
                                     Arena& scratch) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_r2c(src, dst, layout, true, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_rfft(ArrayRef<Real> src, const FftBatchLayout& layout,
                                     FftNormalization norm, MutArrayRef<ComplexType> half_dst,
                                     Arena& scratch) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_r2c(src, half_dst, layout, false, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_irfft(ArrayRef<ComplexType> half_src, const FftBatchLayout& layout,
                                      FftNormalization norm, MutArrayRef<Real> dst,
                                      Arena& scratch) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_irfft(half_src, dst, layout, false, norm, scratch);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_symmetric_ifft(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                               FftNormalization norm, MutArrayRef<Real> dst,
                                               Arena& scratch) const {
    if (m_impl == nullptr) return ErrorCode::InvalidArgument;
    return m_impl->exec_batch_irfft(src, dst, layout, true, norm, scratch);
}

// --- Standard Thread-Scratch Overloads (Delegate to keel::get_scratch) ---

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_inplace(MutArrayRef<ComplexType> buf,
                                  FftDirection dir, FftNormalization norm) const {
    ArenaTemp s = keel::get_scratch(m_alloc);
    return exec_inplace(buf, dir, norm, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec(ArrayRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                          MutArrayRef<ComplexType> dst) const {
    ArenaTemp s = keel::get_scratch(m_alloc);
    return exec(src, dir, norm, dst, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_rfft(ArrayRef<Real> real_src, FftNormalization norm,
                               MutArrayRef<ComplexType> half_spectrum_dst) const {
    ArenaTemp s = keel::get_scratch(m_alloc);
    return exec_rfft(real_src, norm, half_spectrum_dst, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_real_to_complex(ArrayRef<Real> real_src, FftNormalization norm,
                                          MutArrayRef<ComplexType> full_dst) const {
    ArenaTemp s = keel::get_scratch(m_alloc);
    return exec_real_to_complex(real_src, norm, full_dst, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_irfft(ArrayRef<ComplexType> half_spectrum_src, FftNormalization norm,
                                MutArrayRef<Real> real_dst) const {
    ArenaTemp s = keel::get_scratch(m_alloc);
    return exec_irfft(half_spectrum_src, norm, real_dst, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_symmetric_ifft(ArrayRef<ComplexType> src, FftNormalization norm,
                                         MutArrayRef<Real> real_dst) const {
    ArenaTemp s = keel::get_scratch(m_alloc);
    return exec_symmetric_ifft(src, norm, real_dst, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                FftDirection dir, FftNormalization norm,
                                MutArrayRef<ComplexType> dst) const {
    ArenaTemp s = keel::get_scratch(m_alloc);
    return exec_batch(src, layout, dir, norm, dst, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_real(ArrayRef<Real> src, const FftBatchLayout& layout,
                                     FftNormalization norm, MutArrayRef<ComplexType> dst) const {
    ArenaTemp s = keel::get_scratch(m_alloc);
    return exec_batch_real(src, layout, norm, dst, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_rfft(ArrayRef<Real> src, const FftBatchLayout& layout,
                                     FftNormalization norm, MutArrayRef<ComplexType> half_dst) const {
    ArenaTemp s = keel::get_scratch(m_alloc);
    return exec_batch_rfft(src, layout, norm, half_dst, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_irfft(ArrayRef<ComplexType> half_src, const FftBatchLayout& layout,
                                      FftNormalization norm, MutArrayRef<Real> dst) const {
    ArenaTemp s = keel::get_scratch(m_alloc);
    return exec_batch_irfft(half_src, layout, norm, dst, s.arena());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan1DT<T>::exec_batch_symmetric_ifft(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                               FftNormalization norm, MutArrayRef<Real> dst) const {
    ArenaTemp s = keel::get_scratch(m_alloc);
    return exec_batch_symmetric_ifft(src, layout, norm, dst, s.arena());
}

template class FftPlan1DT<f64>;
template class FftPlan1DT<f32>;

// ============================================================================
// Stateless 1-D Wrappers (f64 & f32)
// ============================================================================

Error fft_1d_inplace(MutArrayRef<c64> buf, FftNormalization norm, Allocator* alloc) {
    if (buf.empty()) return Error::ok();
    return with_cached_plan<f64>(buf.size(), alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec_inplace(buf, FftDirection::Forward, norm, s);
    });
}

Error ifft_1d_inplace(MutArrayRef<c64> buf, FftNormalization norm, Allocator* alloc) {
    if (buf.empty()) return Error::ok();
    return with_cached_plan<f64>(buf.size(), alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec_inplace(buf, FftDirection::Inverse, norm, s);
    });
}

Error fft_1d(ArrayRef<c64> src, FftNormalization norm, MutArrayRef<c64> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f64>(dst.size(), alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec(src, FftDirection::Forward, norm, dst, s);
    });
}

Error ifft_1d(ArrayRef<c64> src, FftNormalization norm, MutArrayRef<c64> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f64>(dst.size(), alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec(src, FftDirection::Inverse, norm, dst, s);
    });
}

Error fft_1d_real(ArrayRef<f64> src, FftNormalization norm, MutArrayRef<c64> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f64>(dst.size(), alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec_real_to_complex(src, norm, dst, s);
    });
}

Error rfft_1d(ArrayRef<f64> src, FftNormalization norm, MutArrayRef<c64> half_dst, Allocator* alloc) {
    if (src.empty()) {
        return half_dst.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    }
    if (half_dst.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = (half_dst.size() == src.size() / 2 + 1)
                        ? src.size()
                        : ((half_dst.size() == 1) ? usize{1} : ((half_dst.size() - 1) * 2));
    return with_cached_plan<f64>(n, alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec_rfft(src, norm, half_dst, s);
    });
}

Error irfft_1d(ArrayRef<c64> half_src, usize n, FftNormalization norm,
               MutArrayRef<f64> dst, Allocator* alloc) {
    if (n == 0) {
        return (half_src.empty() && dst.empty()) ? Error::ok() : Error(ErrorCode::InvalidArgument);
    }
    if (dst.size() != n || half_src.size() != n / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return with_cached_plan<f64>(n, alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec_irfft(half_src, norm, dst, s);
    });
}

Error ifft_1d_symmetric(ArrayRef<c64> src, FftNormalization norm, MutArrayRef<f64> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f64>(dst.size(), alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec_symmetric_ifft(src, norm, dst, s);
    });
}

Error fft_1d_inplace(MutArrayRef<c32> buf, FftNormalization norm, Allocator* alloc) {
    if (buf.empty()) return Error::ok();
    return with_cached_plan<f32>(buf.size(), alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec_inplace(buf, FftDirection::Forward, norm, s);
    });
}

Error ifft_1d_inplace(MutArrayRef<c32> buf, FftNormalization norm, Allocator* alloc) {
    if (buf.empty()) return Error::ok();
    return with_cached_plan<f32>(buf.size(), alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec_inplace(buf, FftDirection::Inverse, norm, s);
    });
}

Error fft_1d(ArrayRef<c32> src, FftNormalization norm, MutArrayRef<c32> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f32>(dst.size(), alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec(src, FftDirection::Forward, norm, dst, s);
    });
}

Error ifft_1d(ArrayRef<c32> src, FftNormalization norm, MutArrayRef<c32> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f32>(dst.size(), alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec(src, FftDirection::Inverse, norm, dst, s);
    });
}

Error fft_1d_real(ArrayRef<f32> src, FftNormalization norm, MutArrayRef<c32> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f32>(dst.size(), alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec_real_to_complex(src, norm, dst, s);
    });
}

Error rfft_1d(ArrayRef<f32> src, FftNormalization norm, MutArrayRef<c32> half_dst, Allocator* alloc) {
    if (src.empty()) {
        return half_dst.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    }
    if (half_dst.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = (half_dst.size() == src.size() / 2 + 1)
                        ? src.size()
                        : ((half_dst.size() == 1) ? usize{1} : ((half_dst.size() - 1) * 2));
    return with_cached_plan<f32>(n, alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec_rfft(src, norm, half_dst, s);
    });
}

Error irfft_1d(ArrayRef<c32> half_src, usize n, FftNormalization norm,
               MutArrayRef<f32> dst, Allocator* alloc) {
    if (n == 0) {
        return (half_src.empty() && dst.empty()) ? Error::ok() : Error(ErrorCode::InvalidArgument);
    }
    if (dst.size() != n || half_src.size() != n / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return with_cached_plan<f32>(n, alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec_irfft(half_src, norm, dst, s);
    });
}

Error ifft_1d_symmetric(ArrayRef<c32> src, FftNormalization norm, MutArrayRef<f32> dst, Allocator* alloc) {
    if (dst.empty()) return src.empty() ? Error::ok() : Error(ErrorCode::InvalidArgument);
    return with_cached_plan<f32>(dst.size(), alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec_symmetric_ifft(src, norm, dst, s);
    });
}

// ============================================================================
// Stateless Batched Wrappers (f64 & f32)
// ============================================================================

Error fft_batch(ArrayRef<c64> src, const FftBatchLayout& layout,
                FftDirection dir, FftNormalization norm, MutArrayRef<c64> dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f64>(layout.effective_fft_len(), alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec_batch(src, layout, dir, norm, dst, s);
    });
}

Error fft_batch_real(ArrayRef<f64> src, const FftBatchLayout& layout,
                     FftNormalization norm, MutArrayRef<c64> dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f64>(layout.effective_fft_len(), alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec_batch_real(src, layout, norm, dst, s);
    });
}

Error rfft_batch(ArrayRef<f64> src, const FftBatchLayout& layout,
                 FftNormalization norm, MutArrayRef<c64> half_dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f64>(layout.effective_fft_len(), alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec_batch_rfft(src, layout, norm, half_dst, s);
    });
}

Error irfft_batch(ArrayRef<c64> half_src, const FftBatchLayout& layout,
                  FftNormalization norm, MutArrayRef<f64> dst, Allocator* alloc) {
    const usize n = (layout.fft_len > 0)
                        ? layout.fft_len
                        : ((layout.input_len == 0)
                               ? usize{0}
                               : ((layout.input_len == 1) ? usize{1} : (layout.input_len - 1) * 2));
    if (n == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f64>(n, alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec_batch_irfft(half_src, layout, norm, dst, s);
    });
}

Error ifft_batch_symmetric(ArrayRef<c64> src, const FftBatchLayout& layout,
                           FftNormalization norm, MutArrayRef<f64> dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f64>(layout.effective_fft_len(), alloc, [&](const FftPlan1D& p, Arena& s) {
        return p.exec_batch_symmetric_ifft(src, layout, norm, dst, s);
    });
}

Error fft_batch(ArrayRef<c32> src, const FftBatchLayout& layout,
                FftDirection dir, FftNormalization norm, MutArrayRef<c32> dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f32>(layout.effective_fft_len(), alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec_batch(src, layout, dir, norm, dst, s);
    });
}

Error fft_batch_real(ArrayRef<f32> src, const FftBatchLayout& layout,
                     FftNormalization norm, MutArrayRef<c32> dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f32>(layout.effective_fft_len(), alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec_batch_real(src, layout, norm, dst, s);
    });
}

Error rfft_batch(ArrayRef<f32> src, const FftBatchLayout& layout,
                 FftNormalization norm, MutArrayRef<c32> half_dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f32>(layout.effective_fft_len(), alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec_batch_rfft(src, layout, norm, half_dst, s);
    });
}

Error irfft_batch(ArrayRef<c32> half_src, const FftBatchLayout& layout,
                  FftNormalization norm, MutArrayRef<f32> dst, Allocator* alloc) {
    const usize n = (layout.fft_len > 0)
                        ? layout.fft_len
                        : ((layout.input_len == 0)
                               ? usize{0}
                               : ((layout.input_len == 1) ? usize{1} : (layout.input_len - 1) * 2));
    if (n == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f32>(n, alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec_batch_irfft(half_src, layout, norm, dst, s);
    });
}

Error ifft_batch_symmetric(ArrayRef<c32> src, const FftBatchLayout& layout,
                           FftNormalization norm, MutArrayRef<f32> dst, Allocator* alloc) {
    if (layout.effective_fft_len() == 0) {
        return (layout.outer_count == 0 || layout.inner_count == 0)
                   ? Error::ok()
                   : Error(ErrorCode::InvalidArgument);
    }
    return with_cached_plan<f32>(layout.effective_fft_len(), alloc, [&](const FftPlan1DF32& p, Arena& s) {
        return p.exec_batch_symmetric_ifft(src, layout, norm, dst, s);
    });
}

// ============================================================================
// High-Level 2-D Transforms (Column-Major MatRef & Row-Major RowMatRef)
// ============================================================================

// --- f64 Column-Major (`MatRef` / `MutMatRef`) ---
Error fft_2d(MatRef<c64> src, FftDirection dir, FftNormalization norm,
             MutMatRef<c64> dst, Arena& scratch) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) return ErrorCode::InvalidArgument;
    return fft_2d_canonical<f64>(src.flat(), dst.flat(), src.cols(), src.rows(), dir, norm, scratch);
}

Error fft_2d(MatRef<c64> src, FftDirection dir, FftNormalization norm,
             MutMatRef<c64> dst, Allocator* alloc) {
    ArenaTemp s = keel::get_scratch(alloc);
    return fft_2d(src, dir, norm, dst, s.arena());
}

Error rfft_2d(MatRef<f64> src, FftNormalization norm, MutMatRef<c64> half_dst, Arena& scratch) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.rows() != src.rows() / 2 + 1 || half_dst.cols() != src.cols()) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_2d_canonical<f64>(src.flat(), half_dst.flat(), src.cols(), src.rows(), norm, scratch);
}

Error rfft_2d(MatRef<f64> src, FftNormalization norm, MutMatRef<c64> half_dst, Allocator* alloc) {
    ArenaTemp s = keel::get_scratch(alloc);
    return rfft_2d(src, norm, half_dst, s.arena());
}

Error irfft_2d(MatRef<c64> half_src, FftNormalization norm, MutMatRef<f64> dst, Arena& scratch) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (dst.empty() || half_src.rows() != dst.rows() / 2 + 1 || half_src.cols() != dst.cols()) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_2d_canonical<f64>(half_src.flat(), dst.flat(), dst.cols(), dst.rows(), norm, scratch);
}

Error irfft_2d(MatRef<c64> half_src, FftNormalization norm, MutMatRef<f64> dst, Allocator* alloc) {
    ArenaTemp s = keel::get_scratch(alloc);
    return irfft_2d(half_src, norm, dst, s.arena());
}

// --- f64 Row-Major (`RowMatRef` / `MutRowMatRef`) ---
Error fft_2d(RowMatRef<c64> src, FftDirection dir, FftNormalization norm,
             MutRowMatRef<c64> dst, Arena& scratch) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) return ErrorCode::InvalidArgument;
    return fft_2d_canonical<f64>(src.flat(), dst.flat(), src.rows(), src.cols(), dir, norm, scratch);
}

Error fft_2d(RowMatRef<c64> src, FftDirection dir, FftNormalization norm,
             MutRowMatRef<c64> dst, Allocator* alloc) {
    ArenaTemp s = keel::get_scratch(alloc);
    return fft_2d(src, dir, norm, dst, s.arena());
}

Error rfft_2d(RowMatRef<f64> src, FftNormalization norm, MutRowMatRef<c64> half_dst, Arena& scratch) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.rows() != src.rows() || half_dst.cols() != src.cols() / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_2d_canonical<f64>(src.flat(), half_dst.flat(), src.rows(), src.cols(), norm, scratch);
}

Error rfft_2d(RowMatRef<f64> src, FftNormalization norm, MutRowMatRef<c64> half_dst, Allocator* alloc) {
    ArenaTemp s = keel::get_scratch(alloc);
    return rfft_2d(src, norm, half_dst, s.arena());
}

Error irfft_2d(RowMatRef<c64> half_src, FftNormalization norm, MutRowMatRef<f64> dst, Arena& scratch) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (dst.empty() || half_src.rows() != dst.rows() || half_src.cols() != dst.cols() / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_2d_canonical<f64>(half_src.flat(), dst.flat(), dst.rows(), dst.cols(), norm, scratch);
}

Error irfft_2d(RowMatRef<c64> half_src, FftNormalization norm, MutRowMatRef<f64> dst, Allocator* alloc) {
    ArenaTemp s = keel::get_scratch(alloc);
    return irfft_2d(half_src, norm, dst, s.arena());
}

// --- f32 Column-Major (`MatRef` / `MutMatRef`) ---
Error fft_2d(MatRef<c32> src, FftDirection dir, FftNormalization norm,
             MutMatRef<c32> dst, Arena& scratch) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) return ErrorCode::InvalidArgument;
    return fft_2d_canonical<f32>(src.flat(), dst.flat(), src.cols(), src.rows(), dir, norm, scratch);
}

Error fft_2d(MatRef<c32> src, FftDirection dir, FftNormalization norm,
             MutMatRef<c32> dst, Allocator* alloc) {
    ArenaTemp s = keel::get_scratch(alloc);
    return fft_2d(src, dir, norm, dst, s.arena());
}

Error rfft_2d(MatRef<f32> src, FftNormalization norm, MutMatRef<c32> half_dst, Arena& scratch) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.rows() != src.rows() / 2 + 1 || half_dst.cols() != src.cols()) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_2d_canonical<f32>(src.flat(), half_dst.flat(), src.cols(), src.rows(), norm, scratch);
}

Error rfft_2d(MatRef<f32> src, FftNormalization norm, MutMatRef<c32> half_dst, Allocator* alloc) {
    ArenaTemp s = keel::get_scratch(alloc);
    return rfft_2d(src, norm, half_dst, s.arena());
}

Error irfft_2d(MatRef<c32> half_src, FftNormalization norm, MutMatRef<f32> dst, Arena& scratch) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (dst.empty() || half_src.rows() != dst.rows() / 2 + 1 || half_src.cols() != dst.cols()) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_2d_canonical<f32>(half_src.flat(), dst.flat(), dst.cols(), dst.rows(), norm, scratch);
}

Error irfft_2d(MatRef<c32> half_src, FftNormalization norm, MutMatRef<f32> dst, Allocator* alloc) {
    ArenaTemp s = keel::get_scratch(alloc);
    return irfft_2d(half_src, norm, dst, s.arena());
}

// --- f32 Row-Major (`RowMatRef` / `MutRowMatRef`) ---
Error fft_2d(RowMatRef<c32> src, FftDirection dir, FftNormalization norm,
             MutRowMatRef<c32> dst, Arena& scratch) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) return ErrorCode::InvalidArgument;
    return fft_2d_canonical<f32>(src.flat(), dst.flat(), src.rows(), src.cols(), dir, norm, scratch);
}

Error fft_2d(RowMatRef<c32> src, FftDirection dir, FftNormalization norm,
             MutRowMatRef<c32> dst, Allocator* alloc) {
    ArenaTemp s = keel::get_scratch(alloc);
    return fft_2d(src, dir, norm, dst, s.arena());
}

Error rfft_2d(RowMatRef<f32> src, FftNormalization norm, MutRowMatRef<c32> half_dst, Arena& scratch) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.rows() != src.rows() || half_dst.cols() != src.cols() / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_2d_canonical<f32>(src.flat(), half_dst.flat(), src.rows(), src.cols(), norm, scratch);
}

Error rfft_2d(RowMatRef<f32> src, FftNormalization norm, MutRowMatRef<c32> half_dst, Allocator* alloc) {
    ArenaTemp s = keel::get_scratch(alloc);
    return rfft_2d(src, norm, half_dst, s.arena());
}

Error irfft_2d(RowMatRef<c32> half_src, FftNormalization norm, MutRowMatRef<f32> dst, Arena& scratch) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (dst.empty() || half_src.rows() != dst.rows() || half_src.cols() != dst.cols() / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_2d_canonical<f32>(half_src.flat(), dst.flat(), dst.rows(), dst.cols(), norm, scratch);
}

Error irfft_2d(RowMatRef<c32> half_src, FftNormalization norm, MutRowMatRef<f32> dst, Allocator* alloc) {
    ArenaTemp s = keel::get_scratch(alloc);
    return irfft_2d(half_src, norm, dst, s.arena());
}

} // namespace keel::fft
