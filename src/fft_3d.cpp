#include "fft_internal.h"

#include "keel/atomic.h"
#include "keel/thread_pool.h"

#include <new>

namespace keel::fft {

using detail::PlanHolder;
using detail::acquire_plan;
using detail::approx_fft_ops;
using detail::byte_ranges_overlap;
using detail::choose_panel_width;
using detail::effective_fft_threads;
using detail::min_parallel_ops;
using detail::padded_2d_stride;
using detail::split_range;

// ============================================================================
// L2-Panel-Tiled 3-D Transforms & Reusable FftPlan3DT<T>
// ============================================================================

namespace {

template <typename T>
[[nodiscard]] Error exec_fft_3d_plans(ArrayRef<Complex<T>> src, MutArrayRef<Complex<T>> dst,
                                      usize m0, usize m1, usize m2,
                                      const FftPlan1DT<T>* p_m0,
                                      const FftPlan1DT<T>* p_m1,
                                      const FftPlan1DT<T>* p_m2,
                                      FftDirection dir, FftNormalization norm,
                                      Arena* explicit_scratch, bool allow_threads,
                                      Allocator* alloc) noexcept {
    const usize slab_elems = detail::sat_mul(m1, m2);
    const usize total = detail::sat_mul(m0, slab_elems);
    if (src.size() != total || dst.size() != total) {
        return ErrorCode::InvalidArgument;
    }
    if (total == 0) return Error::ok();

    if (m0 == 1 && m1 == 1) {
        return explicit_scratch ? p_m2->exec(src, dir, norm, dst, *explicit_scratch)
                                : p_m2->exec(src, dir, norm, dst);
    }
    if (m0 == 1 && m2 == 1) {
        return explicit_scratch ? p_m1->exec(src, dir, norm, dst, *explicit_scratch)
                                : p_m1->exec(src, dir, norm, dst);
    }
    if (m1 == 1 && m2 == 1) {
        return explicit_scratch ? p_m0->exec(src, dir, norm, dst, *explicit_scratch)
                                : p_m0->exec(src, dir, norm, dst);
    }

    ArenaTemp shared_s;
    Arena& base_arena = explicit_scratch ? *explicit_scratch : (shared_s = keel::get_scratch(alloc), shared_s.arena());
    Arena* conflict_arena = &base_arena;
    ArenaTemp temp = base_arena.begin_temp();

    const Complex<T>* src_ptr = src.data();
    if (src.data() != dst.data() &&
        byte_ranges_overlap(src.data(), total * sizeof(Complex<T>),
                            dst.data(), total * sizeof(Complex<T>))) {
        Complex<T>* snap = base_arena.try_alloc_array<Complex<T>>(total, 64);
        if (!snap) return ErrorCode::Overflow;
        mem_copy(snap, src.data(), total * sizeof(Complex<T>));
        src_ptr = snap;
    }

    const usize bw1_max = choose_panel_width<T>(m1);
    const usize bw0_max = choose_panel_width<T>(m0);
    const usize p1_ld = padded_2d_stride(m1);
    const usize p0_ld = padded_2d_stride(m0);
    const usize panel_elems = keel::max(bw1_max * p1_ld, bw0_max * p0_ld);

    const usize total_ops = approx_fft_ops(m0 * m1, m2) +
                            approx_fft_ops(m0 * m2, m1) +
                            approx_fft_ops(slab_elems, m0);
    const usize rows_m2 = m0 * m1;
    const u32 max_cap = (rows_m2 > 0 && rows_m2 < 65536) ? as<u32>(rows_m2) : 65536u;
    const u32 nt = effective_fft_threads(total_ops, min_parallel_ops<T>(), allow_threads, max_cap);

    Atomic<u32> alloc_fail{0u};

    auto team_body = [&](u32 tid, u32 actual_nt, TeamBarrier& barrier, Arena& w_arena) noexcept {
        u32 sense = 0u;
        ArenaTemp wt = w_arena.begin_temp();
        Complex<T>* panel = (panel_elems > 0) ? w_arena.try_alloc_array<Complex<T>>(panel_elems, 64) : nullptr;
        if (panel_elems > 0 && !panel) {
            alloc_fail.store(1u, MemoryOrder::Relaxed);
        }

        // Pass 1: Contiguous axis `m2` across all `m0 * m1` rows
        usize r_beg = 0, r_end = 0;
        split_range(rows_m2, tid, actual_nt, r_beg, r_end);
        if (m2 == 1) {
            if (src_ptr != dst.data() && r_beg < r_end) {
                mem_copy(dst.data() + r_beg, src_ptr + r_beg, (r_end - r_beg) * sizeof(Complex<T>));
            }
        } else {
            for (usize r = r_beg; r < r_end; ++r) {
                const usize off = r * m2;
                keel::discard(p_m2->exec(ArrayRef<Complex<T>>(src_ptr + off, m2),
                                         dir, norm,
                                         MutArrayRef<Complex<T>>(dst.data() + off, m2),
                                         w_arena));
            }
        }

        if (actual_nt > 1u) {
            barrier.wait(sense);
        }
        if (alloc_fail.load(MemoryOrder::Relaxed) != 0u) return;

        // Pass 2: Middle axis `m1` within each of the `m0` slabs `[m1 x m2]`
        if (m1 > 1) {
            if (m2 == 1) {
                usize s_beg = 0, s_end = 0;
                split_range(m0, tid, actual_nt, s_beg, s_end);
                for (usize s = s_beg; s < s_end; ++s) {
                    MutArrayRef<Complex<T>> col_slice(dst.data() + s * m1, m1);
                    keel::discard(p_m1->exec_inplace(col_slice, dir, norm, w_arena));
                }
            } else {
                const usize bw1 = choose_panel_width<T>(m1, m0 * m2, actual_nt);
                const usize panels_per_slab = (m2 + bw1 - 1) / bw1;
                const usize total_p1 = m0 * panels_per_slab;
                usize p_beg = 0, p_end = 0;
                split_range(total_p1, tid, actual_nt, p_beg, p_end);
                for (usize tp = p_beg; tp < p_end; ++tp) {
                    const usize s = tp / panels_per_slab;
                    const usize p = tp % panels_per_slab;
                    const usize c0 = p * bw1;
                    const usize bw = (c0 + bw1 <= m2) ? bw1 : (m2 - c0);
                    Complex<T>* slab_ptr = dst.data() + s * slab_elems;
                    detail::transpose_complex(slab_ptr + c0, m2, panel, p1_ld, m1, bw);
                    for (usize b = 0; b < bw; ++b) {
                        MutArrayRef<Complex<T>> col_slice(panel + b * p1_ld, m1);
                        keel::discard(p_m1->exec_inplace(col_slice, dir, norm, w_arena));
                    }
                    detail::transpose_complex(panel, p1_ld, slab_ptr + c0, m2, bw, m1);
                }
            }
            if (actual_nt > 1u && m0 > 1) {
                barrier.wait(sense);
            }
        }

        // Pass 3: Outermost axis `m0` across `m1 * m2` fibers (`[m0 x slab_elems]`)
        if (m0 > 1) {
            const usize bw0 = choose_panel_width<T>(m0, slab_elems, actual_nt);
            const usize num_p0 = (slab_elems + bw0 - 1) / bw0;
            usize p_beg = 0, p_end = 0;
            split_range(num_p0, tid, actual_nt, p_beg, p_end);
            for (usize p = p_beg; p < p_end; ++p) {
                const usize c0 = p * bw0;
                const usize bw = (c0 + bw0 <= slab_elems) ? bw0 : (slab_elems - c0);
                detail::transpose_complex(dst.data() + c0, slab_elems, panel, p0_ld, m0, bw);
                for (usize b = 0; b < bw; ++b) {
                    MutArrayRef<Complex<T>> col_slice(panel + b * p0_ld, m0);
                    keel::discard(p_m0->exec_inplace(col_slice, dir, norm, w_arena));
                }
                detail::transpose_complex(panel, p0_ld, dst.data() + c0, slab_elems, bw, m0);
            }
        }
    };

    if (nt <= 1u) {
        TeamBarrier single(1u);
        team_body(0u, 1u, single, base_arena);
    } else {
        keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& barrier) noexcept {
            ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
            team_body(tid, actual_nt, barrier, w_scratch.arena());
        });
    }
    return (alloc_fail.load(MemoryOrder::Relaxed) == 0u) ? Error::ok() : Error(ErrorCode::Overflow);
}

template <typename T>
[[nodiscard]] Error exec_rfft_3d_plans(ArrayRef<T> src, MutArrayRef<Complex<T>> half_dst,
                                       usize m0, usize m1, usize m2,
                                       const FftPlan1DT<T>* p_m0,
                                       const FftPlan1DT<T>* p_m1,
                                       const FftPlan1DT<T>* p_m2,
                                       FftNormalization norm,
                                       Arena* explicit_scratch, bool allow_threads,
                                       Allocator* alloc) noexcept {
    const usize h2 = m2 / 2 + 1;
    const usize rows_m2 = detail::sat_mul(m0, m1);
    const usize total_in = detail::sat_mul(rows_m2, m2);
    const usize slab_out = detail::sat_mul(m1, h2);
    const usize total_out = detail::sat_mul(m0, slab_out);
    if (src.size() != total_in || half_dst.size() != total_out) {
        return ErrorCode::InvalidArgument;
    }
    if (total_in == 0) return Error::ok();

    if (m0 == 1 && m1 == 1) {
        return explicit_scratch ? p_m2->exec_rfft(src, norm, half_dst, *explicit_scratch)
                                : p_m2->exec_rfft(src, norm, half_dst);
    }

    ArenaTemp shared_s;
    Arena& base_arena = explicit_scratch ? *explicit_scratch : (shared_s = keel::get_scratch(alloc), shared_s.arena());
    Arena* conflict_arena = &base_arena;
    ArenaTemp temp = base_arena.begin_temp();

    const bool aliased = byte_ranges_overlap(src.data(), total_in * sizeof(T),
                                             half_dst.data(), total_out * sizeof(Complex<T>));
    Complex<T>* work_ptr = half_dst.data();
    if (aliased) {
        work_ptr = base_arena.try_alloc_array<Complex<T>>(total_out, 64);
        if (!work_ptr) return ErrorCode::Overflow;
    }

    const usize bw1_max = choose_panel_width<T>(m1);
    const usize bw0_max = choose_panel_width<T>(m0);
    const usize p1_ld = padded_2d_stride(m1);
    const usize p0_ld = padded_2d_stride(m0);
    const usize panel_elems = keel::max(bw1_max * p1_ld, bw0_max * p0_ld);

    const usize total_ops = approx_fft_ops(rows_m2, (m2 >= 2) ? (m2 / 2) : 1) +
                            approx_fft_ops(m0 * h2, m1) +
                            approx_fft_ops(slab_out, m0);
    const u32 max_cap = (rows_m2 > 0 && rows_m2 < 65536) ? as<u32>(rows_m2) : 65536u;
    const u32 nt = effective_fft_threads(total_ops, min_parallel_ops<T>(), allow_threads, max_cap);

    Atomic<u32> alloc_fail{0u};

    auto team_body = [&](u32 tid, u32 actual_nt, TeamBarrier& barrier, Arena& w_arena) noexcept {
        u32 sense = 0u;
        ArenaTemp wt = w_arena.begin_temp();
        Complex<T>* panel = (panel_elems > 0) ? w_arena.try_alloc_array<Complex<T>>(panel_elems, 64) : nullptr;
        if (panel_elems > 0 && !panel) {
            alloc_fail.store(1u, MemoryOrder::Relaxed);
        }

        // Pass 1: Contiguous real-to-complex rows `m2 -> h2`
        usize r_beg = 0, r_end = 0;
        split_range(rows_m2, tid, actual_nt, r_beg, r_end);
        for (usize r = r_beg; r < r_end; ++r) {
            keel::discard(p_m2->exec_rfft(ArrayRef<T>(src.data() + r * m2, m2),
                                          norm,
                                          MutArrayRef<Complex<T>>(work_ptr + r * h2, h2),
                                          w_arena));
        }

        if (actual_nt > 1u) {
            barrier.wait(sense);
        }
        if (alloc_fail.load(MemoryOrder::Relaxed) != 0u) return;

        // Pass 2: Middle axis `m1` within each slab `[m1 x h2]`
        if (m1 > 1) {
            Complex<T>* dst2 = (m0 > 1) ? work_ptr : half_dst.data();
            if (h2 == 1) {
                usize s_beg = 0, s_end = 0;
                split_range(m0, tid, actual_nt, s_beg, s_end);
                for (usize s = s_beg; s < s_end; ++s) {
                    keel::discard(p_m1->exec(ArrayRef<Complex<T>>(work_ptr + s * m1, m1),
                                             FftDirection::Forward, norm,
                                             MutArrayRef<Complex<T>>(dst2 + s * m1, m1),
                                             w_arena));
                }
            } else {
                const usize bw1 = choose_panel_width<T>(m1, m0 * h2, actual_nt);
                const usize panels_per_slab = (h2 + bw1 - 1) / bw1;
                const usize total_p1 = m0 * panels_per_slab;
                usize p_beg = 0, p_end = 0;
                split_range(total_p1, tid, actual_nt, p_beg, p_end);
                for (usize tp = p_beg; tp < p_end; ++tp) {
                    const usize s = tp / panels_per_slab;
                    const usize p = tp % panels_per_slab;
                    const usize c0 = p * bw1;
                    const usize bw = (c0 + bw1 <= h2) ? bw1 : (h2 - c0);
                    const Complex<T>* s_in = work_ptr + s * slab_out;
                    Complex<T>* s_out = dst2 + s * slab_out;
                    detail::transpose_complex(s_in + c0, h2, panel, p1_ld, m1, bw);
                    for (usize b = 0; b < bw; ++b) {
                        MutArrayRef<Complex<T>> col_slice(panel + b * p1_ld, m1);
                        keel::discard(p_m1->exec_inplace(col_slice, FftDirection::Forward, norm, w_arena));
                    }
                    detail::transpose_complex(panel, p1_ld, s_out + c0, h2, bw, m1);
                }
            }
            if (actual_nt > 1u && m0 > 1) {
                barrier.wait(sense);
            }
        }

        // Pass 3: Outermost axis `m0` across `[m0 x slab_out]`
        if (m0 > 1) {
            if (slab_out == 1) {
                if (tid == 0u) {
                    keel::discard(p_m0->exec(ArrayRef<Complex<T>>(work_ptr, m0),
                                             FftDirection::Forward, norm,
                                             half_dst, w_arena));
                }
            } else {
                const usize bw0 = choose_panel_width<T>(m0, slab_out, actual_nt);
                const usize num_p0 = (slab_out + bw0 - 1) / bw0;
                usize p_beg = 0, p_end = 0;
                split_range(num_p0, tid, actual_nt, p_beg, p_end);
                for (usize p = p_beg; p < p_end; ++p) {
                    const usize c0 = p * bw0;
                    const usize bw = (c0 + bw0 <= slab_out) ? bw0 : (slab_out - c0);
                    detail::transpose_complex(work_ptr + c0, slab_out, panel, p0_ld, m0, bw);
                    for (usize b = 0; b < bw; ++b) {
                        MutArrayRef<Complex<T>> col_slice(panel + b * p0_ld, m0);
                        keel::discard(p_m0->exec_inplace(col_slice, FftDirection::Forward, norm, w_arena));
                    }
                    detail::transpose_complex(panel, p0_ld, half_dst.data() + c0, slab_out, bw, m0);
                }
            }
        }
    };

    if (nt <= 1u) {
        TeamBarrier single(1u);
        team_body(0u, 1u, single, base_arena);
    } else {
        keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& barrier) noexcept {
            ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
            team_body(tid, actual_nt, barrier, w_scratch.arena());
        });
    }
    return (alloc_fail.load(MemoryOrder::Relaxed) == 0u) ? Error::ok() : Error(ErrorCode::Overflow);
}

template <typename T>
[[nodiscard]] Error exec_irfft_3d_plans(ArrayRef<Complex<T>> half_src, MutArrayRef<T> dst,
                                        usize m0, usize m1, usize m2,
                                        const FftPlan1DT<T>* p_m0,
                                        const FftPlan1DT<T>* p_m1,
                                        const FftPlan1DT<T>* p_m2,
                                        FftNormalization norm,
                                        Arena* explicit_scratch, bool allow_threads,
                                        Allocator* alloc) noexcept {
    const usize h2 = m2 / 2 + 1;
    const usize rows_m2 = detail::sat_mul(m0, m1);
    const usize slab_in = detail::sat_mul(m1, h2);
    const usize total_in = detail::sat_mul(m0, slab_in);
    const usize total_out = detail::sat_mul(rows_m2, m2);
    if (half_src.size() != total_in || dst.size() != total_out) {
        return ErrorCode::InvalidArgument;
    }
    if (total_out == 0) return Error::ok();

    if (m0 == 1 && m1 == 1) {
        return explicit_scratch ? p_m2->exec_irfft(half_src, norm, dst, *explicit_scratch)
                                : p_m2->exec_irfft(half_src, norm, dst);
    }

    ArenaTemp shared_s;
    Arena& base_arena = explicit_scratch ? *explicit_scratch : (shared_s = keel::get_scratch(alloc), shared_s.arena());
    Arena* conflict_arena = &base_arena;
    ArenaTemp temp = base_arena.begin_temp();

    Complex<T>* buf_h = base_arena.try_alloc_array<Complex<T>>(total_in, 64);
    if (!buf_h) return ErrorCode::Overflow;

    const usize bw1_max = choose_panel_width<T>(m1);
    const usize bw0_max = choose_panel_width<T>(m0);
    const usize p1_ld = padded_2d_stride(m1);
    const usize p0_ld = padded_2d_stride(m0);
    const usize panel_elems = keel::max(bw1_max * p1_ld, bw0_max * p0_ld);

    const usize total_ops = approx_fft_ops(slab_in, m0) +
                            approx_fft_ops(m0 * h2, m1) +
                            approx_fft_ops(rows_m2, (m2 >= 2) ? (m2 / 2) : 1);
    const u32 max_cap = (rows_m2 > 0 && rows_m2 < 65536) ? as<u32>(rows_m2) : 65536u;
    const u32 nt = effective_fft_threads(total_ops, min_parallel_ops<T>(), allow_threads, max_cap);

    Atomic<u32> alloc_fail{0u};

    auto team_body = [&](u32 tid, u32 actual_nt, TeamBarrier& barrier, Arena& w_arena) noexcept {
        u32 sense = 0u;
        ArenaTemp wt = w_arena.begin_temp();
        Complex<T>* panel = (panel_elems > 0) ? w_arena.try_alloc_array<Complex<T>>(panel_elems, 64) : nullptr;
        if (panel_elems > 0 && !panel) {
            alloc_fail.store(1u, MemoryOrder::Relaxed);
            if (actual_nt > 1u) barrier.wait(sense);
            return;
        }
        if (actual_nt > 1u) {
            barrier.wait(sense);
        }
        if (alloc_fail.load(MemoryOrder::Relaxed) != 0u) return;

        const Complex<T>* cur_src = half_src.data();

        // Pass 1: Outermost inverse C2C along `m0` (`[m0 x slab_in] -> buf_h`)
        if (m0 > 1) {
            if (slab_in == 1) {
                if (tid == 0u) {
                    keel::discard(p_m0->exec(half_src, FftDirection::Inverse, norm,
                                             MutArrayRef<Complex<T>>(buf_h, m0), w_arena));
                }
            } else {
                const usize bw0 = choose_panel_width<T>(m0, slab_in, actual_nt);
                const usize num_p0 = (slab_in + bw0 - 1) / bw0;
                usize p_beg = 0, p_end = 0;
                split_range(num_p0, tid, actual_nt, p_beg, p_end);
                for (usize p = p_beg; p < p_end; ++p) {
                    const usize c0 = p * bw0;
                    const usize bw = (c0 + bw0 <= slab_in) ? bw0 : (slab_in - c0);
                    detail::transpose_complex(cur_src + c0, slab_in, panel, p0_ld, m0, bw);
                    for (usize b = 0; b < bw; ++b) {
                        MutArrayRef<Complex<T>> col_slice(panel + b * p0_ld, m0);
                        keel::discard(p_m0->exec_inplace(col_slice, FftDirection::Inverse, norm, w_arena));
                    }
                    detail::transpose_complex(panel, p0_ld, buf_h + c0, slab_in, bw, m0);
                }
            }
            cur_src = buf_h;
            if (actual_nt > 1u) {
                barrier.wait(sense);
            }
        }

        // Pass 2: Middle inverse C2C along `m1` within each slab `[m1 x h2] -> buf_h`
        if (m1 > 1) {
            if (h2 == 1) {
                usize s_beg = 0, s_end = 0;
                split_range(m0, tid, actual_nt, s_beg, s_end);
                for (usize s = s_beg; s < s_end; ++s) {
                    keel::discard(p_m1->exec(ArrayRef<Complex<T>>(cur_src + s * m1, m1),
                                             FftDirection::Inverse, norm,
                                             MutArrayRef<Complex<T>>(buf_h + s * m1, m1),
                                             w_arena));
                }
            } else {
                const usize bw1 = choose_panel_width<T>(m1, m0 * h2, actual_nt);
                const usize panels_per_slab = (h2 + bw1 - 1) / bw1;
                const usize total_p1 = m0 * panels_per_slab;
                usize p_beg = 0, p_end = 0;
                split_range(total_p1, tid, actual_nt, p_beg, p_end);
                for (usize tp = p_beg; tp < p_end; ++tp) {
                    const usize s = tp / panels_per_slab;
                    const usize p = tp % panels_per_slab;
                    const usize c0 = p * bw1;
                    const usize bw = (c0 + bw1 <= h2) ? bw1 : (h2 - c0);
                    const Complex<T>* s_in = cur_src + s * slab_in;
                    Complex<T>* s_out = buf_h + s * slab_in;
                    detail::transpose_complex(s_in + c0, h2, panel, p1_ld, m1, bw);
                    for (usize b = 0; b < bw; ++b) {
                        MutArrayRef<Complex<T>> col_slice(panel + b * p1_ld, m1);
                        keel::discard(p_m1->exec_inplace(col_slice, FftDirection::Inverse, norm, w_arena));
                    }
                    detail::transpose_complex(panel, p1_ld, s_out + c0, h2, bw, m1);
                }
            }
            if (actual_nt > 1u) {
                barrier.wait(sense);
            }
        }

        // Pass 3: Contiguous complex-to-real rows `h2 -> m2`
        usize r_beg = 0, r_end = 0;
        split_range(rows_m2, tid, actual_nt, r_beg, r_end);
        for (usize r = r_beg; r < r_end; ++r) {
            keel::discard(p_m2->exec_irfft(ArrayRef<Complex<T>>(buf_h + r * h2, h2),
                                           norm,
                                           MutArrayRef<T>(dst.data() + r * m2, m2),
                                           w_arena));
        }
    };

    if (nt <= 1u) {
        TeamBarrier single(1u);
        team_body(0u, 1u, single, base_arena);
    } else {
        keel::parallel_team(nt, [&](u32 tid, u32 actual_nt, TeamBarrier& barrier) noexcept {
            ArenaTemp w_scratch = (tid == 0u) ? keel::get_scratch(&conflict_arena, 1) : keel::get_scratch();
            team_body(tid, actual_nt, barrier, w_scratch.arena());
        });
    }
    return (alloc_fail.load(MemoryOrder::Relaxed) == 0u) ? Error::ok() : Error(ErrorCode::Overflow);
}

template <typename T>
[[nodiscard]] Error fft_3d_canonical(ArrayRef<Complex<T>> src, MutArrayRef<Complex<T>> dst,
                                     usize m0, usize m1, usize m2,
                                     FftDirection dir, FftNormalization norm,
                                     Arena* explicit_scratch, bool allow_threads, Allocator* alloc) {
    KEEL_TRY_ASSIGN(PlanHolder<T> h0, acquire_plan<T>(m0));
    PlanHolder<T> h1{};
    PlanHolder<T> h2{};
    const FftPlan1DT<T>* p0 = h0.ptr;
    const FftPlan1DT<T>* p1 = p0;
    if (m1 != m0) {
        KEEL_TRY_ASSIGN(h1, acquire_plan<T>(m1));
        p1 = h1.ptr;
    }
    const FftPlan1DT<T>* p2 = p0;
    if (m2 == m1) {
        p2 = p1;
    } else if (m2 != m0) {
        KEEL_TRY_ASSIGN(h2, acquire_plan<T>(m2));
        p2 = h2.ptr;
    }
    return exec_fft_3d_plans<T>(src, dst, m0, m1, m2, p0, p1, p2, dir, norm, explicit_scratch, allow_threads, alloc);
}

template <typename T>
[[nodiscard]] Error rfft_3d_canonical(ArrayRef<T> src, MutArrayRef<Complex<T>> half_dst,
                                      usize m0, usize m1, usize m2,
                                      FftNormalization norm,
                                      Arena* explicit_scratch, bool allow_threads, Allocator* alloc) {
    KEEL_TRY_ASSIGN(PlanHolder<T> h0, acquire_plan<T>(m0));
    PlanHolder<T> h1{};
    PlanHolder<T> h2{};
    const FftPlan1DT<T>* p0 = h0.ptr;
    const FftPlan1DT<T>* p1 = p0;
    if (m1 != m0) {
        KEEL_TRY_ASSIGN(h1, acquire_plan<T>(m1));
        p1 = h1.ptr;
    }
    const FftPlan1DT<T>* p2 = p0;
    if (m2 == m1) {
        p2 = p1;
    } else if (m2 != m0) {
        KEEL_TRY_ASSIGN(h2, acquire_plan<T>(m2));
        p2 = h2.ptr;
    }
    return exec_rfft_3d_plans<T>(src, half_dst, m0, m1, m2, p0, p1, p2, norm, explicit_scratch, allow_threads, alloc);
}

template <typename T>
[[nodiscard]] Error irfft_3d_canonical(ArrayRef<Complex<T>> half_src, MutArrayRef<T> dst,
                                       usize m0, usize m1, usize m2,
                                       FftNormalization norm,
                                       Arena* explicit_scratch, bool allow_threads, Allocator* alloc) {
    KEEL_TRY_ASSIGN(PlanHolder<T> h0, acquire_plan<T>(m0));
    PlanHolder<T> h1{};
    PlanHolder<T> h2{};
    const FftPlan1DT<T>* p0 = h0.ptr;
    const FftPlan1DT<T>* p1 = p0;
    if (m1 != m0) {
        KEEL_TRY_ASSIGN(h1, acquire_plan<T>(m1));
        p1 = h1.ptr;
    }
    const FftPlan1DT<T>* p2 = p0;
    if (m2 == m1) {
        p2 = p1;
    } else if (m2 != m0) {
        KEEL_TRY_ASSIGN(h2, acquire_plan<T>(m2));
        p2 = h2.ptr;
    }
    return exec_irfft_3d_plans<T>(half_src, dst, m0, m1, m2, p0, p1, p2, norm, explicit_scratch, allow_threads, alloc);
}

} // namespace

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
struct FftPlan3DT<T>::Impl {
    usize d0 = 0;
    usize d1 = 0;
    usize d2 = 0;
    usize total_elems = 0;
    FftPlan1DT<T> plan0;
    FftPlan1DT<T> plan1;
    FftPlan1DT<T> plan2;
    const FftPlan1DT<T>* p0 = nullptr;
    const FftPlan1DT<T>* p1 = nullptr;
    const FftPlan1DT<T>* p2 = nullptr;
    usize max_scratch_bytes = 0;

    void bind_pointers_and_budget() noexcept {
        p0 = &plan0;
        p1 = (d1 == d0) ? &plan0 : &plan1;
        if (d2 == d0) {
            p2 = &plan0;
        } else if (d2 == d1) {
            p2 = p1;
        } else {
            p2 = &plan2;
        }

        const usize s1d = keel::max(p0->scratch_bytes(), keel::max(p1->scratch_bytes(), p2->scratch_bytes()));
        const usize pe0 = choose_panel_width<T>(d0) * padded_2d_stride(d0);
        const usize pe1 = choose_panel_width<T>(d1) * padded_2d_stride(d1);
        const usize pe2 = choose_panel_width<T>(d2) * padded_2d_stride(d2);
        const usize max_panel_bytes = keel::max(pe0, keel::max(pe1, pe2)) * sizeof(Complex<T>);

        const usize h_col = rfft_3d_complex_count(d0, d1, d2, FftStorageOrder::ColMajor);
        const usize h_row = rfft_3d_complex_count(d0, d1, d2, FftStorageOrder::RowMajor);
        const usize max_vol_elems = keel::max(total_elems, keel::max(h_col, h_row));
        const usize vol_bytes = detail::sat_mul(max_vol_elems, sizeof(Complex<T>));
        max_scratch_bytes = vol_bytes + max_panel_bytes + s1d + 4096;
    }
};

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
void FftPlan3DT<T>::destroy() noexcept {
    if (m_impl != nullptr) {
        m_impl->~Impl();
        m_alloc->free_bytes(m_impl, sizeof(Impl), alignof(Impl));
        m_impl = nullptr;
        m_alloc = nullptr;
    }
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Result<FftPlan3DT<T>> FftPlan3DT<T>::create(usize d0, usize d1, usize d2, Allocator* alloc) {
    if (d0 == 0 || d1 == 0 || d2 == 0 ||
        d0 > detail::kMaxFftLen || d1 > detail::kMaxFftLen || d2 > detail::kMaxFftLen) {
        return ErrorCode::InvalidArgument;
    }
    usize d01 = 0;
    usize total = 0;
    if (!detail::checked_mul(d0, d1, d01) || !detail::checked_mul(d01, d2, total)) {
        return ErrorCode::Overflow;
    }

    Allocator* actual_alloc = alloc ? alloc : default_allocator();
    KEEL_TRY_ASSIGN(FftPlan1DT<T> pl0, FftPlan1DT<T>::create(d0, actual_alloc));
    FftPlan1DT<T> pl1;
    if (d1 != d0) {
        KEEL_TRY_ASSIGN(pl1, FftPlan1DT<T>::create(d1, actual_alloc));
    }
    FftPlan1DT<T> pl2;
    if (d2 != d0 && d2 != d1) {
        KEEL_TRY_ASSIGN(pl2, FftPlan1DT<T>::create(d2, actual_alloc));
    }

    void* mem = actual_alloc->try_alloc_bytes(sizeof(Impl), alignof(Impl));
    if (!mem) return ErrorCode::Overflow;
    Impl* impl = ::new (mem) Impl{};
    impl->d0 = d0;
    impl->d1 = d1;
    impl->d2 = d2;
    impl->total_elems = total;
    impl->plan0 = keel::move(pl0);
    impl->plan1 = keel::move(pl1);
    impl->plan2 = keel::move(pl2);
    impl->bind_pointers_and_budget();
    return FftPlan3DT<T>(impl, actual_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Result<FftPlan3DT<T>> FftPlan3DT<T>::clone(Allocator* alloc) const {
    if (!m_impl) return FftPlan3DT<T>();
    Allocator* actual_alloc = alloc ? alloc : m_alloc;
    KEEL_TRY_ASSIGN(FftPlan1DT<T> pl0, m_impl->plan0.clone(actual_alloc));
    FftPlan1DT<T> pl1;
    if (!m_impl->plan1.empty()) {
        KEEL_TRY_ASSIGN(pl1, m_impl->plan1.clone(actual_alloc));
    }
    FftPlan1DT<T> pl2;
    if (!m_impl->plan2.empty()) {
        KEEL_TRY_ASSIGN(pl2, m_impl->plan2.clone(actual_alloc));
    }
    void* mem = actual_alloc->try_alloc_bytes(sizeof(Impl), alignof(Impl));
    if (!mem) return ErrorCode::Overflow;
    Impl* impl = ::new (mem) Impl{};
    impl->d0 = m_impl->d0;
    impl->d1 = m_impl->d1;
    impl->d2 = m_impl->d2;
    impl->total_elems = m_impl->total_elems;
    impl->plan0 = keel::move(pl0);
    impl->plan1 = keel::move(pl1);
    impl->plan2 = keel::move(pl2);
    impl->bind_pointers_and_budget();
    return FftPlan3DT<T>(impl, actual_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
usize FftPlan3DT<T>::d0() const noexcept { return m_impl ? m_impl->d0 : 0; }

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
usize FftPlan3DT<T>::d1() const noexcept { return m_impl ? m_impl->d1 : 0; }

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
usize FftPlan3DT<T>::d2() const noexcept { return m_impl ? m_impl->d2 : 0; }

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
usize FftPlan3DT<T>::extent(usize axis) const noexcept {
    if (!m_impl || axis >= 3) return 0;
    if (axis == 0) return m_impl->d0;
    if (axis == 1) return m_impl->d1;
    return m_impl->d2;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
StaticArray<usize, 3> FftPlan3DT<T>::shape() const noexcept {
    if (!m_impl) return {};
    return StaticArray<usize, 3>{{m_impl->d0, m_impl->d1, m_impl->d2}};
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
usize FftPlan3DT<T>::size() const noexcept { return m_impl ? m_impl->total_elems : 0; }

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
usize FftPlan3DT<T>::scratch_bytes() const noexcept { return m_impl ? m_impl->max_scratch_bytes : 0; }

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan3DT<T>::exec(VolRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                          MutVolRef<ComplexType> dst, Arena& scratch) const noexcept {
    if (!m_impl || src.empty() || dst.empty()) return ErrorCode::InvalidArgument;
    if (src.extent(0) != m_impl->d0 || src.extent(1) != m_impl->d1 || src.extent(2) != m_impl->d2 ||
        dst.shape() != src.shape()) {
        return ErrorCode::InvalidArgument;
    }
    return exec_fft_3d_plans<T>(src.flat(), dst.flat(),
                                m_impl->d2, m_impl->d1, m_impl->d0,
                                m_impl->p2, m_impl->p1, m_impl->p0,
                                dir, norm, &scratch, false, nullptr);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan3DT<T>::exec(RowVolRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                          MutRowVolRef<ComplexType> dst, Arena& scratch) const noexcept {
    if (!m_impl || src.empty() || dst.empty()) return ErrorCode::InvalidArgument;
    if (src.extent(0) != m_impl->d0 || src.extent(1) != m_impl->d1 || src.extent(2) != m_impl->d2 ||
        dst.shape() != src.shape()) {
        return ErrorCode::InvalidArgument;
    }
    return exec_fft_3d_plans<T>(src.flat(), dst.flat(),
                                m_impl->d0, m_impl->d1, m_impl->d2,
                                m_impl->p0, m_impl->p1, m_impl->p2,
                                dir, norm, &scratch, false, nullptr);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan3DT<T>::exec_rfft(VolRef<Real> src, FftNormalization norm,
                               MutVolRef<ComplexType> half_dst, Arena& scratch) const noexcept {
    if (!m_impl || src.empty() || half_dst.empty()) return ErrorCode::InvalidArgument;
    if (src.extent(0) != m_impl->d0 || src.extent(1) != m_impl->d1 || src.extent(2) != m_impl->d2 ||
        half_dst.extent(0) != m_impl->d0 / 2 + 1 ||
        half_dst.extent(1) != m_impl->d1 ||
        half_dst.extent(2) != m_impl->d2) {
        return ErrorCode::InvalidArgument;
    }
    return exec_rfft_3d_plans<T>(src.flat(), half_dst.flat(),
                                 m_impl->d2, m_impl->d1, m_impl->d0,
                                 m_impl->p2, m_impl->p1, m_impl->p0,
                                 norm, &scratch, false, nullptr);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan3DT<T>::exec_rfft(RowVolRef<Real> src, FftNormalization norm,
                               MutRowVolRef<ComplexType> half_dst, Arena& scratch) const noexcept {
    if (!m_impl || src.empty() || half_dst.empty()) return ErrorCode::InvalidArgument;
    if (src.extent(0) != m_impl->d0 || src.extent(1) != m_impl->d1 || src.extent(2) != m_impl->d2 ||
        half_dst.extent(0) != m_impl->d0 ||
        half_dst.extent(1) != m_impl->d1 ||
        half_dst.extent(2) != m_impl->d2 / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return exec_rfft_3d_plans<T>(src.flat(), half_dst.flat(),
                                 m_impl->d0, m_impl->d1, m_impl->d2,
                                 m_impl->p0, m_impl->p1, m_impl->p2,
                                 norm, &scratch, false, nullptr);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan3DT<T>::exec_irfft(VolRef<ComplexType> half_src, FftNormalization norm,
                                MutVolRef<Real> dst, Arena& scratch) const noexcept {
    if (!m_impl || half_src.empty() || dst.empty()) return ErrorCode::InvalidArgument;
    if (dst.extent(0) != m_impl->d0 || dst.extent(1) != m_impl->d1 || dst.extent(2) != m_impl->d2 ||
        half_src.extent(0) != m_impl->d0 / 2 + 1 ||
        half_src.extent(1) != m_impl->d1 ||
        half_src.extent(2) != m_impl->d2) {
        return ErrorCode::InvalidArgument;
    }
    return exec_irfft_3d_plans<T>(half_src.flat(), dst.flat(),
                                  m_impl->d2, m_impl->d1, m_impl->d0,
                                  m_impl->p2, m_impl->p1, m_impl->p0,
                                  norm, &scratch, false, nullptr);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan3DT<T>::exec_irfft(RowVolRef<ComplexType> half_src, FftNormalization norm,
                                MutRowVolRef<Real> dst, Arena& scratch) const noexcept {
    if (!m_impl || half_src.empty() || dst.empty()) return ErrorCode::InvalidArgument;
    if (dst.extent(0) != m_impl->d0 || dst.extent(1) != m_impl->d1 || dst.extent(2) != m_impl->d2 ||
        half_src.extent(0) != m_impl->d0 ||
        half_src.extent(1) != m_impl->d1 ||
        half_src.extent(2) != m_impl->d2 / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return exec_irfft_3d_plans<T>(half_src.flat(), dst.flat(),
                                  m_impl->d0, m_impl->d1, m_impl->d2,
                                  m_impl->p0, m_impl->p1, m_impl->p2,
                                  norm, &scratch, false, nullptr);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan3DT<T>::exec(VolRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                          MutVolRef<ComplexType> dst, Allocator* alloc) const {
    if (!m_impl || src.empty() || dst.empty()) return ErrorCode::InvalidArgument;
    if (src.extent(0) != m_impl->d0 || src.extent(1) != m_impl->d1 || src.extent(2) != m_impl->d2 ||
        dst.shape() != src.shape()) {
        return ErrorCode::InvalidArgument;
    }
    return exec_fft_3d_plans<T>(src.flat(), dst.flat(),
                                m_impl->d2, m_impl->d1, m_impl->d0,
                                m_impl->p2, m_impl->p1, m_impl->p0,
                                dir, norm, nullptr, true, alloc ? alloc : m_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan3DT<T>::exec(RowVolRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                          MutRowVolRef<ComplexType> dst, Allocator* alloc) const {
    if (!m_impl || src.empty() || dst.empty()) return ErrorCode::InvalidArgument;
    if (src.extent(0) != m_impl->d0 || src.extent(1) != m_impl->d1 || src.extent(2) != m_impl->d2 ||
        dst.shape() != src.shape()) {
        return ErrorCode::InvalidArgument;
    }
    return exec_fft_3d_plans<T>(src.flat(), dst.flat(),
                                m_impl->d0, m_impl->d1, m_impl->d2,
                                m_impl->p0, m_impl->p1, m_impl->p2,
                                dir, norm, nullptr, true, alloc ? alloc : m_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan3DT<T>::exec_rfft(VolRef<Real> src, FftNormalization norm,
                               MutVolRef<ComplexType> half_dst, Allocator* alloc) const {
    if (!m_impl || src.empty() || half_dst.empty()) return ErrorCode::InvalidArgument;
    if (src.extent(0) != m_impl->d0 || src.extent(1) != m_impl->d1 || src.extent(2) != m_impl->d2 ||
        half_dst.extent(0) != m_impl->d0 / 2 + 1 ||
        half_dst.extent(1) != m_impl->d1 ||
        half_dst.extent(2) != m_impl->d2) {
        return ErrorCode::InvalidArgument;
    }
    return exec_rfft_3d_plans<T>(src.flat(), half_dst.flat(),
                                 m_impl->d2, m_impl->d1, m_impl->d0,
                                 m_impl->p2, m_impl->p1, m_impl->p0,
                                 norm, nullptr, true, alloc ? alloc : m_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan3DT<T>::exec_rfft(RowVolRef<Real> src, FftNormalization norm,
                               MutRowVolRef<ComplexType> half_dst, Allocator* alloc) const {
    if (!m_impl || src.empty() || half_dst.empty()) return ErrorCode::InvalidArgument;
    if (src.extent(0) != m_impl->d0 || src.extent(1) != m_impl->d1 || src.extent(2) != m_impl->d2 ||
        half_dst.extent(0) != m_impl->d0 ||
        half_dst.extent(1) != m_impl->d1 ||
        half_dst.extent(2) != m_impl->d2 / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return exec_rfft_3d_plans<T>(src.flat(), half_dst.flat(),
                                 m_impl->d0, m_impl->d1, m_impl->d2,
                                 m_impl->p0, m_impl->p1, m_impl->p2,
                                 norm, nullptr, true, alloc ? alloc : m_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan3DT<T>::exec_irfft(VolRef<ComplexType> half_src, FftNormalization norm,
                                MutVolRef<Real> dst, Allocator* alloc) const {
    if (!m_impl || half_src.empty() || dst.empty()) return ErrorCode::InvalidArgument;
    if (dst.extent(0) != m_impl->d0 || dst.extent(1) != m_impl->d1 || dst.extent(2) != m_impl->d2 ||
        half_src.extent(0) != m_impl->d0 / 2 + 1 ||
        half_src.extent(1) != m_impl->d1 ||
        half_src.extent(2) != m_impl->d2) {
        return ErrorCode::InvalidArgument;
    }
    return exec_irfft_3d_plans<T>(half_src.flat(), dst.flat(),
                                  m_impl->d2, m_impl->d1, m_impl->d0,
                                  m_impl->p2, m_impl->p1, m_impl->p0,
                                  norm, nullptr, true, alloc ? alloc : m_alloc);
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
Error FftPlan3DT<T>::exec_irfft(RowVolRef<ComplexType> half_src, FftNormalization norm,
                                MutRowVolRef<Real> dst, Allocator* alloc) const {
    if (!m_impl || half_src.empty() || dst.empty()) return ErrorCode::InvalidArgument;
    if (dst.extent(0) != m_impl->d0 || dst.extent(1) != m_impl->d1 || dst.extent(2) != m_impl->d2 ||
        half_src.extent(0) != m_impl->d0 ||
        half_src.extent(1) != m_impl->d1 ||
        half_src.extent(2) != m_impl->d2 / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return exec_irfft_3d_plans<T>(half_src.flat(), dst.flat(),
                                  m_impl->d0, m_impl->d1, m_impl->d2,
                                  m_impl->p0, m_impl->p1, m_impl->p2,
                                  norm, nullptr, true, alloc ? alloc : m_alloc);
}

template class FftPlan3DT<f64>;
template class FftPlan3DT<f32>;

// --- High-Level 3-D Wrappers (f64 & f32, Col-Major & Row-Major) ---

Error fft_3d(VolRef<c64> src, FftDirection dir, FftNormalization norm, MutVolRef<c64> dst, Arena& scratch) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.empty() || dst.empty() || src.shape() != dst.shape()) return ErrorCode::InvalidArgument;
    return fft_3d_canonical<f64>(src.flat(), dst.flat(), src.extent(2), src.extent(1), src.extent(0), dir, norm, &scratch, false, nullptr);
}

Error fft_3d(VolRef<c64> src, FftDirection dir, FftNormalization norm, MutVolRef<c64> dst, Allocator* alloc) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.empty() || dst.empty() || src.shape() != dst.shape()) return ErrorCode::InvalidArgument;
    return fft_3d_canonical<f64>(src.flat(), dst.flat(), src.extent(2), src.extent(1), src.extent(0), dir, norm, nullptr, true, alloc);
}

Error rfft_3d(VolRef<f64> src, FftNormalization norm, MutVolRef<c64> half_dst, Arena& scratch) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.empty() ||
        half_dst.extent(0) != src.extent(0) / 2 + 1 ||
        half_dst.extent(1) != src.extent(1) ||
        half_dst.extent(2) != src.extent(2)) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_3d_canonical<f64>(src.flat(), half_dst.flat(), src.extent(2), src.extent(1), src.extent(0), norm, &scratch, false, nullptr);
}

Error rfft_3d(VolRef<f64> src, FftNormalization norm, MutVolRef<c64> half_dst, Allocator* alloc) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.empty() ||
        half_dst.extent(0) != src.extent(0) / 2 + 1 ||
        half_dst.extent(1) != src.extent(1) ||
        half_dst.extent(2) != src.extent(2)) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_3d_canonical<f64>(src.flat(), half_dst.flat(), src.extent(2), src.extent(1), src.extent(0), norm, nullptr, true, alloc);
}

Error irfft_3d(VolRef<c64> half_src, FftNormalization norm, MutVolRef<f64> dst, Arena& scratch) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (half_src.empty() || dst.empty() ||
        half_src.extent(0) != dst.extent(0) / 2 + 1 ||
        half_src.extent(1) != dst.extent(1) ||
        half_src.extent(2) != dst.extent(2)) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_3d_canonical<f64>(half_src.flat(), dst.flat(), dst.extent(2), dst.extent(1), dst.extent(0), norm, &scratch, false, nullptr);
}

Error irfft_3d(VolRef<c64> half_src, FftNormalization norm, MutVolRef<f64> dst, Allocator* alloc) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (half_src.empty() || dst.empty() ||
        half_src.extent(0) != dst.extent(0) / 2 + 1 ||
        half_src.extent(1) != dst.extent(1) ||
        half_src.extent(2) != dst.extent(2)) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_3d_canonical<f64>(half_src.flat(), dst.flat(), dst.extent(2), dst.extent(1), dst.extent(0), norm, nullptr, true, alloc);
}

Error fft_3d(RowVolRef<c64> src, FftDirection dir, FftNormalization norm, MutRowVolRef<c64> dst, Arena& scratch) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.empty() || dst.empty() || src.shape() != dst.shape()) return ErrorCode::InvalidArgument;
    return fft_3d_canonical<f64>(src.flat(), dst.flat(), src.extent(0), src.extent(1), src.extent(2), dir, norm, &scratch, false, nullptr);
}

Error fft_3d(RowVolRef<c64> src, FftDirection dir, FftNormalization norm, MutRowVolRef<c64> dst, Allocator* alloc) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.empty() || dst.empty() || src.shape() != dst.shape()) return ErrorCode::InvalidArgument;
    return fft_3d_canonical<f64>(src.flat(), dst.flat(), src.extent(0), src.extent(1), src.extent(2), dir, norm, nullptr, true, alloc);
}

Error rfft_3d(RowVolRef<f64> src, FftNormalization norm, MutRowVolRef<c64> half_dst, Arena& scratch) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.empty() ||
        half_dst.extent(0) != src.extent(0) ||
        half_dst.extent(1) != src.extent(1) ||
        half_dst.extent(2) != src.extent(2) / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_3d_canonical<f64>(src.flat(), half_dst.flat(), src.extent(0), src.extent(1), src.extent(2), norm, &scratch, false, nullptr);
}

Error rfft_3d(RowVolRef<f64> src, FftNormalization norm, MutRowVolRef<c64> half_dst, Allocator* alloc) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.empty() ||
        half_dst.extent(0) != src.extent(0) ||
        half_dst.extent(1) != src.extent(1) ||
        half_dst.extent(2) != src.extent(2) / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_3d_canonical<f64>(src.flat(), half_dst.flat(), src.extent(0), src.extent(1), src.extent(2), norm, nullptr, true, alloc);
}

Error irfft_3d(RowVolRef<c64> half_src, FftNormalization norm, MutRowVolRef<f64> dst, Arena& scratch) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (half_src.empty() || dst.empty() ||
        half_src.extent(0) != dst.extent(0) ||
        half_src.extent(1) != dst.extent(1) ||
        half_src.extent(2) != dst.extent(2) / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_3d_canonical<f64>(half_src.flat(), dst.flat(), dst.extent(0), dst.extent(1), dst.extent(2), norm, &scratch, false, nullptr);
}

Error irfft_3d(RowVolRef<c64> half_src, FftNormalization norm, MutRowVolRef<f64> dst, Allocator* alloc) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (half_src.empty() || dst.empty() ||
        half_src.extent(0) != dst.extent(0) ||
        half_src.extent(1) != dst.extent(1) ||
        half_src.extent(2) != dst.extent(2) / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_3d_canonical<f64>(half_src.flat(), dst.flat(), dst.extent(0), dst.extent(1), dst.extent(2), norm, nullptr, true, alloc);
}

Error fft_3d(VolRef<c32> src, FftDirection dir, FftNormalization norm, MutVolRef<c32> dst, Arena& scratch) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.empty() || dst.empty() || src.shape() != dst.shape()) return ErrorCode::InvalidArgument;
    return fft_3d_canonical<f32>(src.flat(), dst.flat(), src.extent(2), src.extent(1), src.extent(0), dir, norm, &scratch, false, nullptr);
}

Error fft_3d(VolRef<c32> src, FftDirection dir, FftNormalization norm, MutVolRef<c32> dst, Allocator* alloc) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.empty() || dst.empty() || src.shape() != dst.shape()) return ErrorCode::InvalidArgument;
    return fft_3d_canonical<f32>(src.flat(), dst.flat(), src.extent(2), src.extent(1), src.extent(0), dir, norm, nullptr, true, alloc);
}

Error rfft_3d(VolRef<f32> src, FftNormalization norm, MutVolRef<c32> half_dst, Arena& scratch) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.empty() ||
        half_dst.extent(0) != src.extent(0) / 2 + 1 ||
        half_dst.extent(1) != src.extent(1) ||
        half_dst.extent(2) != src.extent(2)) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_3d_canonical<f32>(src.flat(), half_dst.flat(), src.extent(2), src.extent(1), src.extent(0), norm, &scratch, false, nullptr);
}

Error rfft_3d(VolRef<f32> src, FftNormalization norm, MutVolRef<c32> half_dst, Allocator* alloc) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.empty() ||
        half_dst.extent(0) != src.extent(0) / 2 + 1 ||
        half_dst.extent(1) != src.extent(1) ||
        half_dst.extent(2) != src.extent(2)) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_3d_canonical<f32>(src.flat(), half_dst.flat(), src.extent(2), src.extent(1), src.extent(0), norm, nullptr, true, alloc);
}

Error irfft_3d(VolRef<c32> half_src, FftNormalization norm, MutVolRef<f32> dst, Arena& scratch) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (half_src.empty() || dst.empty() ||
        half_src.extent(0) != dst.extent(0) / 2 + 1 ||
        half_src.extent(1) != dst.extent(1) ||
        half_src.extent(2) != dst.extent(2)) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_3d_canonical<f32>(half_src.flat(), dst.flat(), dst.extent(2), dst.extent(1), dst.extent(0), norm, &scratch, false, nullptr);
}

Error irfft_3d(VolRef<c32> half_src, FftNormalization norm, MutVolRef<f32> dst, Allocator* alloc) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (half_src.empty() || dst.empty() ||
        half_src.extent(0) != dst.extent(0) / 2 + 1 ||
        half_src.extent(1) != dst.extent(1) ||
        half_src.extent(2) != dst.extent(2)) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_3d_canonical<f32>(half_src.flat(), dst.flat(), dst.extent(2), dst.extent(1), dst.extent(0), norm, nullptr, true, alloc);
}

Error fft_3d(RowVolRef<c32> src, FftDirection dir, FftNormalization norm, MutRowVolRef<c32> dst, Arena& scratch) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.empty() || dst.empty() || src.shape() != dst.shape()) return ErrorCode::InvalidArgument;
    return fft_3d_canonical<f32>(src.flat(), dst.flat(), src.extent(0), src.extent(1), src.extent(2), dir, norm, &scratch, false, nullptr);
}

Error fft_3d(RowVolRef<c32> src, FftDirection dir, FftNormalization norm, MutRowVolRef<c32> dst, Allocator* alloc) {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.empty() || dst.empty() || src.shape() != dst.shape()) return ErrorCode::InvalidArgument;
    return fft_3d_canonical<f32>(src.flat(), dst.flat(), src.extent(0), src.extent(1), src.extent(2), dir, norm, nullptr, true, alloc);
}

Error rfft_3d(RowVolRef<f32> src, FftNormalization norm, MutRowVolRef<c32> half_dst, Arena& scratch) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.empty() ||
        half_dst.extent(0) != src.extent(0) ||
        half_dst.extent(1) != src.extent(1) ||
        half_dst.extent(2) != src.extent(2) / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_3d_canonical<f32>(src.flat(), half_dst.flat(), src.extent(0), src.extent(1), src.extent(2), norm, &scratch, false, nullptr);
}

Error rfft_3d(RowVolRef<f32> src, FftNormalization norm, MutRowVolRef<c32> half_dst, Allocator* alloc) {
    if (src.empty() && half_dst.empty()) return Error::ok();
    if (src.empty() || half_dst.empty() ||
        half_dst.extent(0) != src.extent(0) ||
        half_dst.extent(1) != src.extent(1) ||
        half_dst.extent(2) != src.extent(2) / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return rfft_3d_canonical<f32>(src.flat(), half_dst.flat(), src.extent(0), src.extent(1), src.extent(2), norm, nullptr, true, alloc);
}

Error irfft_3d(RowVolRef<c32> half_src, FftNormalization norm, MutRowVolRef<f32> dst, Arena& scratch) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (half_src.empty() || dst.empty() ||
        half_src.extent(0) != dst.extent(0) ||
        half_src.extent(1) != dst.extent(1) ||
        half_src.extent(2) != dst.extent(2) / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_3d_canonical<f32>(half_src.flat(), dst.flat(), dst.extent(0), dst.extent(1), dst.extent(2), norm, &scratch, false, nullptr);
}

Error irfft_3d(RowVolRef<c32> half_src, FftNormalization norm, MutRowVolRef<f32> dst, Allocator* alloc) {
    if (half_src.empty() && dst.empty()) return Error::ok();
    if (half_src.empty() || dst.empty() ||
        half_src.extent(0) != dst.extent(0) ||
        half_src.extent(1) != dst.extent(1) ||
        half_src.extent(2) != dst.extent(2) / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    return irfft_3d_canonical<f32>(half_src.flat(), dst.flat(), dst.extent(0), dst.extent(1), dst.extent(2), norm, nullptr, true, alloc);
}


} // namespace keel::fft
