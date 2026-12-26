/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

enum { NAPA_LENS_KNOTS = 33 };
typedef struct {
    int m;
    vec2 p[NAPA_LENS_KNOTS], dp[NAPA_LENS_KNOTS];
    double n[NAPA_LENS_KNOTS][4];
    unsigned char ok[NAPA_LENS_KNOTS];
    double sx, sy;
} lens_side;

static NAPA_NOINLINE int lens_side_init(const lens_frame *f, vec2 a, vec2 b, double pixel_len, double cnx, double cny, lens_side *ls) {
    const double ex = b.x - a.x, ey = b.y - a.y, len = vec_length(ex, ey);
    int m = (int)(pixel_len / NAPA_LENS_KNOT_PX) + 2;
    if (m > NAPA_LENS_KNOTS) m = NAPA_LENS_KNOTS;
    if (!(len > 0)) return 0;
    ls->m = m, ls->sx = ex / len, ls->sy = ey / len;
    for (int i = 0; i < m; i++) {
        const double t = (double)i / (m - 1);
        double J[4];
        if (!lens_from_plane_d(f, a.x + ex * t, a.y + ey * t, &ls->p[i], J)) return 0;
        ls->dp[i].x = J[0] * ex + J[1] * ey, ls->dp[i].y = J[2] * ex + J[3] * ey;
        const double det = J[0] * J[3] - J[1] * J[2], tx = J[0] * ls->sx + J[1] * ls->sy, ty = J[2] * ls->sx + J[3] * ls->sy;
        const double tl = sqrt(tx * tx + ty * ty);
        ls->ok[i] = det > 0 && tl > 0;
        if (!ls->ok[i]) continue;
        double mx = -ty / tl, my = tx / tl;
        if (mx * cnx + my * cny < 0) mx = -mx, my = -my;
        ls->n[i][0] = mx, ls->n[i][1] = my, ls->n[i][2] = (J[3] * mx - J[1] * my) / det, ls->n[i][3] = (J[0] * my - J[2] * mx) / det;
    }
    return 1;
}

static inline int lens_profile(const lens_side *ls, double t, vec2 *b, double *nx, double *ny, double *back_x, double *back_y) {
    const double g = t * (ls->m - 1);
    int i = (int)g;
    if (i < 0) i = 0;
    if (i > ls->m - 2) i = ls->m - 2;
    if (!ls->ok[i] || !ls->ok[i + 1]) return 0;
    const double s = g - i, step = 1.0 / (ls->m - 1), s2 = s * s, s3 = s2 * s;
    const double h00 = 2 * s3 - 3 * s2 + 1, h10 = (s3 - 2 * s2 + s) * step, h01 = 3 * s2 - 2 * s3, h11 = (s3 - s2) * step;
    b->x = h00 * ls->p[i].x + h10 * ls->dp[i].x + h01 * ls->p[i + 1].x + h11 * ls->dp[i + 1].x;
    b->y = h00 * ls->p[i].y + h10 * ls->dp[i].y + h01 * ls->p[i + 1].y + h11 * ls->dp[i + 1].y;
    const double *u = ls->n[i], *v = ls->n[i + 1];
    *nx = u[0] + s * (v[0] - u[0]), *ny = u[1] + s * (v[1] - u[1]);
    *back_x = u[2] + s * (v[2] - u[2]), *back_y = u[3] + s * (v[3] - u[3]);
    return 1;
}

typedef struct {
    vec2 q[NAPA_SIDE_SAMPLES], b[NAPA_SIDE_SAMPLES], n[NAPA_SIDE_SAMPLES], back[NAPA_SIDE_SAMPLES];
    int32_t ix[NAPA_SIDE_SAMPLES], iy[NAPA_SIDE_SAMPLES];
    unsigned char ok[NAPA_SIDE_SAMPLES];
} lens_profile_set;

static NAPA_NOINLINE void lens_profiles(const lens_side *ls, vec2 a, vec2 b, double margin, double dt, int np, double step, lens_profile_set *set) {
    for (int i = 0; i < np; i++) {
        const double t = margin + dt * (i + 0.5);
        set->q[i].x = a.x + (b.x - a.x) * t, set->q[i].y = a.y + (b.y - a.y) * t;
        set->ok[i] = (unsigned char)lens_profile(ls, t, &set->b[i], &set->n[i].x, &set->n[i].y, &set->back[i].x, &set->back[i].y);
        if (!set->ok[i]) continue;
        const double sx = set->n[i].x * step * 65536.0, sy = set->n[i].y * step * 65536.0;
        set->ix[i] = (int32_t)(sx < 0 ? sx - 0.5 : sx + 0.5), set->iy[i] = (int32_t)(sy < 0 ? sy - 0.5 : sy + 0.5);
    }
}

static NAPA_FORCE_INLINE double gradient_center(const uint32_t *g, int left, int right, int peak) {
    int64_t sum = 0, moment = 0;
    for (int j = left; j <= right; j++) {
        sum += g[j];
        moment += (int64_t)g[j] * j;
    }
    return sum > 0 ? (double)moment / (double)sum : peak;
}

static double nearest_midpoint_crossing(const uint32_t *prof, int K, int jl, int jr, double mid, double center) {
    double best_c = -1, best_d = 1e9;
    if (!(mid >= -9223372036854775808.0 && mid < 9223372036854775808.0)) return -1;
    int64_t level = (int64_t)mid;
    if ((double)level < mid) level++;
    for (int j = jl - 1; j <= jr && j + 1 < K; j++) {
        if (j < 0 || !(prof[j] >= level && prof[j + 1] < level)) continue;
        double c = j + ((double)prof[j] - mid) / (double)(prof[j] - prof[j + 1]);
        double d = fabs(c - center);
        if (d < best_d) best_d = d, best_c = c;
    }
    return best_c;
}

static double lobe_crossing(const uint32_t *prof, int K, int jl, int jr, double mid, double center) {
    if (!(center >= jl - 1 && center < jr + 1))
        return nearest_midpoint_crossing(prof, K, jl, jr, mid, center);
    int j = (int)center;
    if (prof[j] >= mid && (j < jl || prof[j - 1] >= mid)) {
        while (prof[j + 1] >= mid) {
            if (j == jr) return -1;
            j++;
        }
    } else if (prof[j] < mid && prof[j + 1] < mid) {
        while (prof[j] < mid) {
            if (j == jl - 1) return -1;
            j--;
        }
    } else {
        return nearest_midpoint_crossing(prof, K, jl, jr, mid, center);
    }
    return j + ((double)prof[j] - mid) / (double)(prof[j] - prof[j + 1]);
}

static int observed_profile_edge(const image_view *im, const uint32_t *prof, int K, vec2 base, vec2 normal,
                                 double r_out, double step, double mid, int min_edge,
                                 double *position, double *weight) {
    int lo = K, hi = -1;
    for (int j = 0; j < K; j++) {
        const double o = -r_out + j * step;
        if (sample_is_observed(im, base.x + normal.x * o, base.y + normal.y * o)) {
            if (lo == K) lo = j;
            hi = j;
        }
    }
    if (lo >= hi) return 0;
    mid *= 16777216.0;
    double crossing = nearest_midpoint_crossing(prof + lo, hi - lo + 1, 1, hi - lo - 1,
                                                mid, r_out / step - lo);
    if (!(crossing >= 0) || crossing < 1.0 / step || crossing + 1.0 / step > hi - lo) return 0;
    const int j = lo + (int)crossing;
    const double strength = ((double)prof[j] - prof[j + 1]) / 16777216.0;
    if (!(strength >= 0.25 * min_edge * step)) return 0;
    crossing = lo + balanced_crossing(prof + lo, hi - lo + 1, 1.0 / step, crossing, mid);
    *position = -r_out + crossing * step;
    *weight = 2 * strength;
    return 1;
}

static NAPA_FORCE_INLINE int initial_plateau_peak(const uint32_t *prof, int K, double min_drop) {
    int64_t total = 0, left = 0, right = 0;
    for (int j = 0; j < K; j++) total += prof[j];
    double best_score = 0;
    int split = -1;
    for (int j = 1; j <= K / 2; j++) {
        left += prof[j - 1];
        right += prof[K - j];
        const int64_t a = left * K - total * j, b = total * j - right * K;
        const int at = a >= b ? j : K - j;
        const double drop = (double)(a >= b ? a : b);
        const double product = j * (K - j);
        if (drop <= 0 || drop < min_drop * product) continue;
        const double score = drop * drop / product;
        if (score > best_score || (score == best_score && at < split)) {
            best_score = score;
            split = at;
        }
    }
    if (split < 0) return -1;
    int peak = split - 1;
    if (peak < 1) peak = 1;
    if (split > 1 && peak < K - 2 && (int64_t)prof[peak] - prof[peak + 2] > (int64_t)prof[peak - 1] - prof[peak + 1]) peak++;
    return peak;
}

static int prefer_coarse_grid(const image_view *im, const vec2 first[4], const vec2 strong[4],
                              int min_contrast);

static NAPA_NOINLINE void space_visible_profiles(const image_view *im, vec2 a, vec2 b, double nx, double ny,
                                                 double outer, double inner, double length, int initial,
                                                 int count, double *margin, double *step) {
    double lo = *margin, hi = 1 - lo;
    for (int axis = 0; axis < 2; axis++) {
        double start = axis ? a.y : a.x;
        double delta = (axis ? b.y : b.x) - start;
        double normal = axis ? ny : nx;
        double lower = fmax(normal * outer, -normal * inner);
        double upper = (axis ? im->h : im->w) - 1 + fmin(normal * outer, -normal * inner);
        if (delta == 0) {
            if (start < lower || start > upper) return;
        } else {
            double from = (lower - start) / delta, to = (upper - start) / delta;
            lo = fmax(lo, fmin(from, to));
            hi = fmin(hi, fmax(from, to));
        }
    }
    if ((hi - lo) * length < 3) return;
    if (initial) {
        double first = ceil((lo - *margin) / *step - .5);
        double last = floor((hi - *margin) / *step - .5);
        if (last < first || last - first >= 2) return;
    }
    *margin = lo;
    *step = (hi - lo) / count;
}

#ifdef NAPA_SSE41_DISPATCH
NAPA_TARGET("sse4.1")
static NAPA_NOINLINE uint32_t profile_grad_sse41(const uint32_t *prof, uint32_t *g, int K) {
    __m128i max_g = _mm_setzero_si128();
    for (int j = 1;; j += 4) {
        if (j > K - 5) j = K - 5;
        const __m128i before = _mm_loadu_si128((const __m128i *)(prof + j - 1));
        const __m128i after = _mm_loadu_si128((const __m128i *)(prof + j + 1));
        const __m128i gradient = _mm_sub_epi32(_mm_max_epu32(before, after), after);
        _mm_storeu_si128((__m128i *)(g + j), gradient);
        max_g = _mm_max_epu32(max_g, gradient);
        if (j == K - 5) break;
    }
    max_g = _mm_max_epu32(max_g, _mm_shuffle_epi32(max_g, _MM_SHUFFLE(1, 0, 3, 2)));
    max_g = _mm_max_epu32(max_g, _mm_shuffle_epi32(max_g, _MM_SHUFFLE(2, 3, 0, 1)));
    return (uint32_t)_mm_cvtsi128_si32(max_g);
}
#endif

enum { NAPA_LOBE_FLOOR_DIV = 20 };
#define NAPA_MIN_SIDE_PX 6.0

typedef char napa_gradient_groups_fit[(INITIAL_PROFILE_POINTS - 3) % 4 == 0 &&
                                      (REFINEMENT_PROFILE_POINTS - 3) % 4 == 0 ? 1 : -1];

static NAPA_FORCE_INLINE uint64_t gradient_mask(const uint32_t *g, int K, uint32_t floor_weight) {
    const unsigned tail = (unsigned)(g[K - 2] > floor_weight) << (K - 2);
#if defined(NAPA_NEON64)
    static const uint32_t weights[4] = {1, 2, 4, 8};
    const uint32x4_t floor4 = vdupq_n_u32(floor_weight);
    uint32x4_t bits = vld1q_u32(weights), mask = vdupq_n_u32(0);
    for (int j = 1; j < K - 2; j += 4) {
        const uint32x4_t above = vcgtq_u32(vld1q_u32(g + j), floor4);
        mask = vorrq_u32(mask, vandq_u32(above, bits));
        bits = vshlq_n_u32(bits, 4);
    }
    return (vaddvq_u32(mask) << 1) | tail;
#elif defined(NAPA_SSE2)
    const __m128i sign = _mm_set1_epi32(INT32_MIN);
    const __m128i floor4 = _mm_set1_epi32((int)(floor_weight ^ UINT32_C(0x80000000)));
    unsigned mask = tail;
    for (int j = 1; j < K - 2; j += 4) {
        const __m128i v = _mm_loadu_si128((const __m128i *)(g + j));
        const __m128i above = _mm_cmpgt_epi32(_mm_xor_si128(v, sign), floor4);
        mask |= (unsigned)_mm_movemask_ps(_mm_castsi128_ps(above)) << j;
    }
    return mask;
#else
    unsigned mask = tail;
    for (int j = 1; j < K - 2; j++) mask |= (unsigned)(g[j] > floor_weight) << j;
    return mask;
#endif
}

static NAPA_FORCE_INLINE void gradient_lobe(const uint32_t *g, int K, uint32_t best, int peak,
                                           int *left, int *right) {
    const uint64_t above = gradient_mask(g, K, best / NAPA_LOBE_FLOOR_DIV);
    if (peak < 0) {
        const uint64_t ends = above & ~(above >> 1);
        if (!(ends & (ends - 1))) {
            *left = napa_ctz64(above);
            *right = 63 - napa_clz64(above);
            return;
        }
        peak = napa_ctz64(gradient_mask(g, K, best - 1));
    }
    *left = 64 - napa_clz64(~above & ((UINT64_C(1) << peak) - 1));
    *right = peak + napa_ctz64(~above >> (peak + 1));
}

static NAPA_FORCE_INLINE int missed_end_sample(int np, double margin, double dt, int left_n, int right_n) {
    const double left = margin + dt * (left_n + 0.5);
    if (left < NAPA_SIDE_MARGIN) return 1;
    const double right = margin + dt * (np - right_n - 0.5);
    return right > 1 - NAPA_SIDE_MARGIN;
}

static NAPA_FORCE_INLINE int side_ends_broken(const double *px, const double *py, const double *wt,
                                              int good, int first, int end, vec2 o, double ex, double ey,
                                              double nx, double ny, double len, double cells) {
    double sw = 0, su = 0, sv = 0, suu = 0, suv = 0;
    for (int i = first; i < end; i++) {
        const double u = (px[i] - o.x) * ex + (py[i] - o.y) * ey, v = (px[i] - o.x) * nx + (py[i] - o.y) * ny;
        sw += wt[i], su += wt[i] * u, sv += wt[i] * v, suu += wt[i] * u * u, suv += wt[i] * u * v;
    }
    const int middle = end - first;
    const double typical = sw / middle, den = sw * suu - su * su;
    if (!(den > 0)) return 1;
    const double slope = (sw * suv - su * sv) / den, offset = (sv - slope * su) / sw;
    double reach_px = NAPA_SIDE_END_REACH_CELLS * len / cells;
    if (reach_px < 0.5) reach_px = 0.5;
    for (int j = 0; j < good - middle; j++) {
        const int i = j < first ? j : j + middle;
        const double u = (px[i] - o.x) * ex + (py[i] - o.y) * ey, v = (px[i] - o.x) * nx + (py[i] - o.y) * ny;
        if (!(wt[i] >= NAPA_SIDE_END_MIN_STRENGTH * typical && wt[i] <= NAPA_SIDE_END_MAX_STRENGTH * typical) ||
            fabs(v - offset - slope * u) > reach_px) return 1;
    }
    return 0;
}

#define NAPA_STRONG_SHARE 0.3
#define NAPA_STRONG_SPREAD_PX 0.35
#define NAPA_STRONG_TURN 0.08
#define NAPA_STRONG_TIGHT_PX 0.5
#define NAPA_NATIVE_REACH 2.5

static NAPA_FORCE_INLINE void prefer_strong_line(const double *px0, const double *py0, const double *wt0, int good,
                                                 double whi, double reach, double r_out, double r_in, double len,
                                                 double ex, double ey, int unequal_strength, double *lx, double *ly,
                                                 double *dx, double *dy) {
    double l_smax = 0;
    int nstrong = 0;
    for (int i = 0; i < good; i++) {
        if (wt0[i] >= NAPA_STRONG_SHARE * whi) {
            const double d_ = fabs((px0[i] - *lx) * (-*dy) + (py0[i] - *ly) * *dx);
            if (d_ > l_smax) l_smax = d_;
            nstrong++;
        }
    }
    if (nstrong >= 3 && l_smax > NAPA_STRONG_SPREAD_PX) {
        double spx[INITIAL_SIDE_POINTS], spy[INITIAL_SIDE_POINTS], swt[INITIAL_SIDE_POINTS];
        memcpy(spx, px0, sizeof spx), memcpy(spy, py0, sizeof spy);
        for (int i = 0; i < good; i++) swt[i] = wt0[i] * wt0[i];
        double strong_lx, strong_ly, strong_dx, strong_dy;
        if (fit_side_line(spx, spy, swt, good, reach, &strong_lx, &strong_ly, &strong_dx, &strong_dy) &&
            fabs(*dx * strong_dy - *dy * strong_dx) >= NAPA_STRONG_TURN) {
            int s_tight = 0, s_hi = 0, loses_inlier = 0, near_outlier = 0;
            int outlier_sides = 0;
            double s_sum = 0, l_sum = 0;
            for (int i = 0; i < good; i++) {
                if (wt0[i] >= NAPA_STRONG_SHARE * whi) {
                    const double residual = (px0[i] - strong_lx) * (-strong_dy) + (py0[i] - strong_ly) * strong_dx;
                    const double sd_ = fabs(residual);
                    if (sd_ > NAPA_STRONG_TIGHT_PX) {
                        outlier_sides |= residual > 0 ? 1 : 2;
                        near_outlier |= sd_ <= 1.0 + 0.1 * reach;
                    }
                    const double ld_ = fabs((px0[i] - *lx) * (-*dy) + (py0[i] - *ly) * *dx);
                    if (r_out <= NAPA_NATIVE_REACH && wt0[i] >= 0.5 * whi && ld_ <= 1.0 + 0.1 * reach &&
                        sd_ > 1.0 + 0.1 * reach &&
                        fabs(ex * *dy - ey * *dx) < fabs(ex * strong_dy - ey * strong_dx))
                        loses_inlier = 1;
                    if (sd_ <= NAPA_STRONG_TIGHT_PX) {
                        s_tight++;
                        if (wt0[i] >= 0.5 * whi) s_hi++;
                        s_sum += sd_, l_sum += ld_;
                    }
                }
            }
            const int line_majority = s_tight * 2 > good && outlier_sides != 0 && outlier_sides != 3 && !near_outlier;
            if (!loses_inlier && s_tight >= 3 && s_hi >= 2 && l_sum >= 2.0 * s_sum &&
                (unequal_strength || line_majority)) {
                int linear_tight = 0;
                if (r_out <= NAPA_NATIVE_REACH && fabs(ex * *dy - ey * *dx) * len <= 1 &&
                    fabs(ex * strong_dy - ey * strong_dx) * len > r_out + r_in) {
                    for (int i = 0; i < good; i++)
                        linear_tight += fabs((px0[i] - *lx) * *dy - (py0[i] - *ly) * *dx) <= NAPA_STRONG_TIGHT_PX;
                }
                if (2 * linear_tight <= good)
                    *lx = strong_lx, *ly = strong_ly, *dx = strong_dx, *dy = strong_dy;
            }
        }
    }
}

enum { PROFILE_LOOKAHEAD = 4, SIDE_PREFETCH_MIN_BYTES = 1 << 20 };

#if defined(NAPA_LINUX_AARCH64) && defined(NAPA_NEON64)
#define NAPA_PROFILE_PREFETCH(p) NAPA_SAMPLE_PREFETCH(p)
#else
#define NAPA_PROFILE_PREFETCH(p) NAPA_PREFETCH_KEEP(p)
#endif

static NAPA_FORCE_INLINE void prefetch_profile_fixed(const uint8_t *img, int stride, uint32_t sx, uint32_t sy,
                                                     uint32_t ex, uint32_t ey) {
    const uint8_t *start = img + (size_t)(sy >> 16) * stride + (sx >> 16);
    const uint8_t *end = img + (size_t)(ey >> 16) * stride + (ex >> 16);
    NAPA_PROFILE_PREFETCH(start), NAPA_PROFILE_PREFETCH(start + stride);
    NAPA_PROFILE_PREFETCH(end), NAPA_PROFILE_PREFETCH(end + stride);
}

enum { FIT_REFINE, FIT_INITIAL, FIT_INITIAL_COARSE };

static NAPA_FORCE_INLINE int fit_sides_impl(const image_view *im, const vec2 in[4], vec2 out[4], double r_out, double r_in, int min_edge,
                     int pass, int max_points, double *edge_width, edge_levels *levels, double cells,
                     vec2 alternate[4], vec2 curved[4], vec2 est_lens[4], int *est_ok, double *width_ratio,
                     int *frame_sides, vec2 centred[4], int clipped_seed) {
    const uint8_t *img = im->p;
    const int w = im->w, h = im->h, stride = im->stride;
    const int large_frame = (size_t)h * stride > SIDE_PREFETCH_MIN_BYTES;
    double width_sum = 0;
    int width_n = 0;
    double reach = 0.5 * (r_out + r_in);
    enum { MAXP = NAPA_SIDE_SAMPLES, KMAX = REFINEMENT_PROFILE_POINTS, KPAD = PROFILE_STRIDE };
    const int initial = pass != FIT_REFINE, coarse = pass == FIT_INITIAL_COARSE;
    const int dense = max_points > 24;
    const int K = initial ? INITIAL_PROFILE_POINTS : KMAX;
    vec2 cen = {0, 0};
    for (int k = 0; k < 4; k++) {
        cen.x += in[k].x * 0.25;
        cen.y += in[k].y * 0.25;
    }
    double lx[4], ly[4], dx[4], dy[4];
    double slx[4], sly[4], sdx[4], sdy[4];
    double alx[4], aly[4], adx[4], ady[4];
    double clx[4], cly[4], cdx[4], cdy[4];
    int any_alternate = 0, any_crossed = 0;
    curve_side curves[4];
    lens_frame lens_view;
    vec2 plane[4], plane_out[4];
    const int frame_cut = frame_sides != NULL && *frame_sides != 0;
    const int use_lens = im->lens != NULL && !initial && !frame_cut && lens_frame_init(im->lens, in, &lens_view, plane,
                                                        dense ? NAPA_LENS_STRAIGHT_PX : NAPA_LENS_STRAIGHT_COARSE_PX);
    side_samples samples, crossing_samples;
    int partial_possible = 0, needs_partial = 0, track_lens = 0;
    const double profile_reach = fmax(r_out, r_in);
    for (int k = 0; k < 4; k++)
        partial_possible |= in[k].x < profile_reach || in[k].y < profile_reach ||
            in[k].x > w - 1 - profile_reach || in[k].y > h - 1 - profile_reach;
    if (est_lens != NULL && !use_lens) {
        const int fw = im->frame_w ? im->frame_w : w, fh = im->frame_h ? im->frame_h : h;
        double pad = 4 * reach + 4;
        for (int k = 0; k < 4; k++) {
            const double fx = in[k].x + im->frame_x, fy = in[k].y + im->frame_y;
            track_lens |= !(fx >= pad && fy >= pad && fx <= fw - 1 - pad && fy <= fh - 1 - pad);
        }
        *est_ok = 0;
    }
    edge_levels partial_levels = {.black = 255, .white = 0};
    const family_layout *partial_family = track_lens && levels != NULL &&
        (levels->model_pending || levels->has_model) ? levels->model_family : NULL;
    int partial_levels_ready = 0;
#ifdef NAPA_SSE41_DISPATCH
    const int use_sse41 = im->sse41;
#endif
#ifdef NAPA_AVX2_DISPATCH
    const int use_avx2 = im->avx2;
#endif
    const int defer_alt = alternate != NULL && !use_lens && !track_lens && levels != NULL && levels->defer_alt;
    double side_width[4] = {0, 0, 0, 0};
    int side_widths[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; k++) {
        vec2 a = in[k], b = in[(k + 1) & 3];
        double ex = b.x - a.x, ey = b.y - a.y;
        double len = sqrt(ex * ex + ey * ey);
        if (!(len >= NAPA_MIN_SIDE_PX)) return 0;
        ex /= len;
        ey /= len;
        double nx = -ey, ny = ex;
        if ((cen.x - a.x) * nx + (cen.y - a.y) * ny < 0) {
            nx = -nx;
            ny = -ny;
        }
        vec2 fit_a = a;
        double fit_ex = ex, fit_ey = ey, fit_nx = nx, fit_ny = ny;
        lens_side lside;
        lens_profile_set lprof;
        if (use_lens) {
            if (!lens_side_init(&lens_view, plane[k], plane[(k + 1) & 3], len, nx, ny, &lside)) return 0;
            fit_a = plane[k], fit_ex = lside.sx, fit_ey = lside.sy, fit_nx = -fit_ey, fit_ny = fit_ex;
        }
        int np = (int)(len / (dense ? 1.5 : 4.0));
        if (np < 6) np = 6;
        if (np > max_points) np = max_points;
        if (np > MAXP) np = MAXP;
        double px[MAXP], py[MAXP], wt[MAXP];
        double cpx[MAXP], cpy[MAXP];
        int side_crossed = 0;
        int good = 0;
        const double side_width_sum = width_sum;
        const int side_width_n = width_n;
        double step = (r_out + r_in) / (K - 1);
        double margin = NAPA_SIDE_MARGIN;
        if (dense) {
            margin = NAPA_SIDE_MARGIN_WINDOWS * (r_out + r_in) / len;
            if (margin < NAPA_SIDE_MARGIN_PIXELS / len) margin = NAPA_SIDE_MARGIN_PIXELS / len;
            if (margin < NAPA_SIDE_MIN_MARGIN) margin = NAPA_SIDE_MIN_MARGIN;
            if (margin > NAPA_SIDE_MARGIN) margin = NAPA_SIDE_MARGIN;
        }
        double dt = (1 - 2 * margin) / np, min_g = min_edge * 0.5 * step * 16777216.0;
#ifdef NAPA_AVX2_DISPATCH
        const uint32_t min_g_u32 = min_g > 0.0 && min_g < 4294967295.0 ? (uint32_t)min_g : 0;
#endif
#ifdef NAPA_NEON64_LE
        const int min_g_unreachable = min_g > 4294967295.0;
        const uint32_t min_g_ceil = (!min_g_unreachable && min_g > 1.0) ? (uint32_t)ceil(min_g) : 1u;
#endif
        if (partial_possible && (clipped_seed || (levels && levels->weak_small_border)) && !im->lens &&
            (a.x < -.5 || b.x < -.5 || a.y < -.5 || b.y < -.5 ||
             a.x > w - .5 || b.x > w - .5 || a.y > h - .5 || b.y > h - .5))
            space_visible_profiles(im, a, b, nx, ny, r_out, r_in, len, initial, np, &margin, &dt);
        const double cell_len = len / cells, cross_limit = NAPA_CROSSING_CELLS * len / cells, half_cell = len / (2.0 * cells);
#ifdef NAPA_NEON64_LE
        const double prof_limit = (levels != NULL && levels->black < levels->white) ? cross_limit : 1e30;
#endif
        if (!(step > 0.0 && step < 16384.0)) return 0;
        const double balance_h = 1.0 / step;
        double ixd = nx * step * 65536.0, iyd = ny * step * 65536.0;
        int32_t ixp = (int32_t)(ixd < 0 ? ixd - 0.5 : ixd + 0.5), iyp = (int32_t)(iyd < 0 ? iyd - 0.5 : iyd + 0.5);
        const double guard = profile_reach + 2;
        const int interior = !use_lens && a.x >= guard && b.x >= guard && a.y >= guard && b.y >= guard &&
                             a.x <= w - guard && b.x <= w - guard && a.y <= h - guard && b.y <= h - guard;
        unsigned char observed_at[MAXP];
        uint32_t late_prof[MAXP][KPAD];
        int late_at[MAXP], late_index[MAXP], late_left[MAXP], late_right[MAXP];
        double late_cj[MAXP], late_mass[MAXP], late_mid[MAXP], late_x[MAXP], late_y[MAXP], late_nx[MAXP], late_ny[MAXP];
        unsigned char late_crossed[MAXP];
        uint32_t profiles[2][KPAD];
        int retaken = 0;
        int previous = 0, cached_left = 0, cached_right = 0;
        uint32_t cached_peak = 0;
        double cached_center = 0;
retake:
        side_crossed = 0;
        int late = 0, left_n = 0, right_n = 0;
        if (use_lens) lens_profiles(&lside, fit_a, plane[(k + 1) & 3], margin, dt, np, step, &lprof);
        const int ahead = interior && large_frame;
        uint32_t pfx = 0, pfy = 0, pfex = 0, pfey = 0, pf_dx = 0, pf_dy = 0;
        if (ahead) {
            const double t_init = margin + dt * 0.5;
            const double bx_init = a.x + (b.x - a.x) * t_init, by_init = a.y + (b.y - a.y) * t_init;
            pfx = (uint32_t)(int32_t)((bx_init - nx * r_out) * 65536.0);
            pfy = (uint32_t)(int32_t)((by_init - ny * r_out) * 65536.0);
            pfex = (uint32_t)(int32_t)((bx_init + nx * r_in) * 65536.0);
            pfey = (uint32_t)(int32_t)((by_init + ny * r_in) * 65536.0);
            pf_dx = (uint32_t)(int32_t)((b.x - a.x) * dt * 65536.0);
            pf_dy = (uint32_t)(int32_t)((b.y - a.y) * dt * 65536.0);
            for (int p = 0; p < PROFILE_LOOKAHEAD && p < np; p++) {
                prefetch_profile_fixed(img, stride, pfx, pfy, pfex, pfey);
                pfx += pf_dx, pfy += pf_dy, pfex += pf_dx, pfey += pf_dy;
            }
        }
        int pi = 0;
#ifdef NAPA_NEON64_LE
        if (interior && !track_lens && (!initial || levels == NULL)) {
            if (min_g_unreachable) pi = np;
            const int has_levels = levels != NULL && levels->black < levels->white;
            for (; pi + 1 < np && good + (np - pi) >= 4; pi += 2) {
                if (ahead) {
                    if (pi + PROFILE_LOOKAHEAD < np) {
                        prefetch_profile_fixed(img, stride, pfx, pfy, pfex, pfey);
                        pfx += pf_dx, pfy += pf_dy, pfex += pf_dx, pfey += pf_dy;
                    }
                    if (pi + 1 + PROFILE_LOOKAHEAD < np) {
                        prefetch_profile_fixed(img, stride, pfx, pfy, pfex, pfey);
                        pfx += pf_dx, pfy += pf_dy, pfex += pf_dx, pfey += pf_dy;
                    }
                }
                const double t0 = margin + dt * (pi + 0.5), t1 = margin + dt * (pi + 1.5);
                const double bx0 = a.x + (b.x - a.x) * t0, by0 = a.y + (b.y - a.y) * t0;
                const double bx1 = a.x + (b.x - a.x) * t1, by1 = a.y + (b.y - a.y) * t1;
                const int32_t fxp0 = (int32_t)((bx0 - nx * r_out) * 65536.0);
                const int32_t fyp0 = (int32_t)((by0 - ny * r_out) * 65536.0);
                const int32_t fxp1 = (int32_t)((bx1 - nx * r_out) * 65536.0);
                const int32_t fyp1 = (int32_t)((by1 - ny * r_out) * 65536.0);
                uint32_t best0, best1;
                int jl0 = 0, jr0 = 0, jl1 = 0, jr1 = 0;
                double cj0 = 0, cj1 = 0;
                if (initial) {
                    profile_fixed_init2_neon64(img, stride, fxp0, fyp0, fxp1, fyp1, ixp, iyp, im->invert, min_g,
                                               min_g_ceil, &best0, &jl0, &jr0, &cj0, &best1, &jl1, &jr1, &cj1);
                } else {
                    profile_fixed_refine2_neon64(img, stride, fxp0, fyp0, fxp1, fyp1, ixp, iyp, im->invert, min_g_ceil,
                                                 &best0, &jl0, &jr0, &cj0, &best1, &jl1, &jr1, &cj1);
                }
                if (best0) {
                    const double w0 = (jr0 - jl0 + 1) * step;
                    if (has_levels && w0 > cross_limit) {
                        profile_fixed_store15_neon64(img, stride, fxp0, fyp0, ixp, iyp, im->invert, late_prof[late]);
                        late_at[late] = good, late_index[late] = pi, late_left[late] = jl0, late_right[late] = jr0;
                        late_cj[late] = late_mass[late] = cj0;
                        late_x[late] = bx0, late_y[late] = by0, late_nx[late] = nx, late_ny[late] = ny, late_crossed[late] = 0;
                        late++;
                    }
                    width_sum += w0, width_n++;
                    side_width[k] += w0, side_widths[k]++;
                    const double pos0 = -r_out + cj0 * step;
                    px[good] = bx0 + nx * pos0, py[good] = by0 + ny * pos0;
                    if (centred != NULL) cpx[good] = px[good], cpy[good] = py[good];
                    wt[good] = (double)best0 * (1.0 / (1 << 24));
                    left_n += t0 < NAPA_SIDE_MARGIN, right_n += t0 > 1 - NAPA_SIDE_MARGIN;
                    good++;
                }
                if (best1) {
                    const double w1 = (jr1 - jl1 + 1) * step;
                    if (has_levels && w1 > cross_limit) {
                        profile_fixed_store15_neon64(img, stride, fxp1, fyp1, ixp, iyp, im->invert, late_prof[late]);
                        late_at[late] = good, late_index[late] = pi + 1, late_left[late] = jl1, late_right[late] = jr1;
                        late_cj[late] = late_mass[late] = cj1;
                        late_x[late] = bx1, late_y[late] = by1, late_nx[late] = nx, late_ny[late] = ny, late_crossed[late] = 0;
                        late++;
                    }
                    width_sum += w1, width_n++;
                    side_width[k] += w1, side_widths[k]++;
                    const double pos1 = -r_out + cj1 * step;
                    px[good] = bx1 + nx * pos1, py[good] = by1 + ny * pos1;
                    if (centred != NULL) cpx[good] = px[good], cpy[good] = py[good];
                    wt[good] = (double)best1 * (1.0 / (1 << 24));
                    left_n += t1 < NAPA_SIDE_MARGIN, right_n += t1 > 1 - NAPA_SIDE_MARGIN;
                    good++;
                }
            }
        }
#endif
        for (int i = pi; i < np && good + (np - i) >= 3; i++) {
            if (ahead && i + PROFILE_LOOKAHEAD < np) {
                prefetch_profile_fixed(img, stride, pfx, pfy, pfex, pfey);
                pfx += pf_dx, pfy += pf_dy, pfex += pf_dx, pfey += pf_dy;
            }
            double t = margin + dt * (i + 0.5);
            double bx, by, pnx = nx, pny = ny, back_x = 0, back_y = 0;
            int32_t pixp = ixp, piyp = iyp;
            vec2 q = {0, 0};
            if (use_lens) {
                if (!lprof.ok[i]) continue;
                q = lprof.q[i], bx = lprof.b[i].x, by = lprof.b[i].y, pnx = lprof.n[i].x, pny = lprof.n[i].y;
                back_x = lprof.back[i].x, back_y = lprof.back[i].y, pixp = lprof.ix[i], piyp = lprof.iy[i];
            } else {
                bx = a.x + (b.x - a.x) * t, by = a.y + (b.y - a.y) * t;
            }
            uint32_t *prof = profiles[previous ^ 1];
            double sx0 = bx - pnx * r_out, sy0 = by - pny * r_out;
            int32_t fxp = 0, fyp = 0;
            int complete = interior, inside = interior;
            if (interior) {
                fxp = (int32_t)(sx0 * 65536.0); fyp = (int32_t)(sy0 * 65536.0);
            } else {
                double sx1 = bx + pnx * r_in, sy1 = by + pny * r_in;
                complete = sx0 >= 0 && sy0 >= 0 && sx1 >= 0 && sy1 >= 0 && sx0 <= w - 1 && sx1 <= w - 1 &&
                           sy0 <= h - 1 && sy1 <= h - 1;
                inside = complete && sx0 < w - 1 && sx1 < w - 1 && sy0 < h - 1 && sy1 < h - 1;
                if (inside) {
                    fxp = (int32_t)(sx0 * 65536.0); fyp = (int32_t)(sy0 * 65536.0);
                    int64_t endx = fxp + (int64_t)(K - 1) * pixp, endy = fyp + (int64_t)(K - 1) * piyp;
                    inside = endx >= 0 && endy >= 0 && endx < ((int64_t)(w - 1) << 16) && endy < ((int64_t)(h - 1) << 16);
                }
            }
            int fused = 0;
            uint32_t g[KMAX];
            uint32_t best = 0;
            int jl, jr;
            double cj;
#ifdef NAPA_NEON64_LE
            if (inside && !initial) {
                if (min_g_unreachable) continue;
                best = profile_fixed_refine_neon64(img, stride, fxp, fyp, pixp, piyp, im->invert, min_g_ceil,
                                                   track_lens, step, prof_limit, prof, &jl, &jr, &cj);
                if (best == 0) continue;
                goto have_profile;
            }
            if (inside) {
                if (min_g_unreachable) continue;
                best = profile_fixed_init_neon64(img, stride, fxp, fyp, pixp, piyp, im->invert, min_g, min_g_ceil,
                                                 track_lens, step, prof_limit, prof, &jl, &jr, &cj);
                if (best == 0) continue;
                goto have_profile;
            } else
#else
            if (inside) {
#ifdef NAPA_AVX2_DISPATCH
                if (use_avx2) {
                    best = profile_fixed_and_grad_avx2(img, stride, fxp, fyp, pixp, piyp, im->invert, K, min_g_u32, prof, g);
                    if (best == 0 || (double)best < min_g) continue;
                    fused = 1;
                } else
#endif
                {
#ifdef NAPA_SSE41_DISPATCH
                    if (use_sse41) profile_fixed_sse41(img, stride, fxp, fyp, pixp, piyp, K, prof);
                    else
#endif
                    profile_fixed_at_edge(img, stride, fxp, fyp, pixp, piyp, K, prof);
                    if (im->invert)
                        for (int j = 0; j < K; j++) prof[j] = (255u << 24) - prof[j];
                }
            } else
#endif
            {
                for (int j = 0; j < K; j++) {
                    double o = -r_out + j * step;
                    prof[j] = (uint32_t)(sample_bilinear(im, bx + pnx * o, by + pny * o) * 16777216.0 + 0.5);
                }
            }
            if (cached_peak && prof[K / 2] == profiles[previous][K / 2] &&
                memcmp(prof, profiles[previous], (size_t)K * sizeof *prof) == 0) {
                jl = cached_left, jr = cached_right, cj = cached_center, best = cached_peak;
            } else {
                if (!fused) {
                best = 0;
#ifdef NAPA_NEON64
                uint32x4_t max_g = vdupq_n_u32(0);
                for (int j = 1; j <= K - 5; j += 4) {
                    uint32x4_t gradient = vqsubq_u32(vld1q_u32(prof + j - 1), vld1q_u32(prof + j + 1));
                    vst1q_u32(g + j, gradient);
                    max_g = vmaxq_u32(max_g, gradient);
                }
                uint32x4_t tail_g = vqsubq_u32(vld1q_u32(prof + K - 6), vld1q_u32(prof + K - 4));
                vst1q_u32(g + K - 5, tail_g);
                best = vmaxvq_u32(vmaxq_u32(max_g, tail_g));
#elif defined(NAPA_SSE2)
#ifdef NAPA_SSE41_DISPATCH
                if (use_sse41) best = profile_grad_sse41(prof, g, K);
                else
#endif
                {
                const __m128i sign = _mm_set1_epi32(INT32_MIN);
                __m128i max_g = sign;
                for (int j = 1;; j += 4) {
                    if (j > K - 5) j = K - 5;
                    const __m128i before = _mm_loadu_si128((const __m128i *)(prof + j - 1));
                    const __m128i after = _mm_loadu_si128((const __m128i *)(prof + j + 1));
                    const __m128i gradient = _mm_and_si128(
                        _mm_cmpgt_epi32(_mm_xor_si128(before, sign), _mm_xor_si128(after, sign)), _mm_sub_epi32(before, after));
                    _mm_storeu_si128((__m128i *)(g + j), gradient);
                    const __m128i flipped = _mm_xor_si128(gradient, sign);
                    max_g = sse2_select(_mm_cmpgt_epi32(flipped, max_g), flipped, max_g);
                    if (j == K - 5) break;
                }
                __m128i other = _mm_shuffle_epi32(max_g, _MM_SHUFFLE(1, 0, 3, 2));
                max_g = sse2_select(_mm_cmpgt_epi32(other, max_g), other, max_g);
                other = _mm_shuffle_epi32(max_g, _MM_SHUFFLE(2, 3, 0, 1));
                max_g = sse2_select(_mm_cmpgt_epi32(other, max_g), other, max_g);
                best = (uint32_t)_mm_cvtsi128_si32(max_g) ^ UINT32_C(0x80000000);
                }
#else
                for (int j = 1; j < K - 1; j++) {
                    g[j] = prof[j - 1] > prof[j + 1] ? prof[j - 1] - prof[j + 1] : 0;
                    if (g[j] > best) best = g[j];
                }
#endif
                if (best == 0 || (double)best < min_g) continue;
                }
                int peak = -1;
                if (initial) {
                    peak = initial_plateau_peak(prof, K, min_g);
                    if (peak < 0 || (double)g[peak] < min_g) continue;
                    best = g[peak];
                }
                gradient_lobe(g, K, best, peak, &jl, &jr);
                if (jr > K - 2) jr = K - 2;
                cj = jl == 1 && jr == K - 2 ? gradient_center(g, 1, K - 2, peak) : gradient_center(g, jl, jr, peak);
                cached_left = jl, cached_right = jr, cached_center = cj, cached_peak = best;
                previous ^= 1;
            }
#ifdef NAPA_NEON64_LE
have_profile:
#endif
            if (levels != NULL && levels->black < levels->white &&
                (jr - jl + 1) * step > cross_limit) {
                memcpy(late_prof[late], prof, (size_t)K * sizeof *prof);
                late_at[late] = good, late_index[late] = i, late_left[late] = jl, late_right[late] = jr, late_cj[late] = late_mass[late] = cj;
                late_x[late] = bx, late_y[late] = by, late_nx[late] = pnx, late_ny[late] = pny, late_crossed[late] = 0;
                late++;
            }
            width_sum += (jr - jl + 1) * step;
            width_n++;
            side_width[k] += (jr - jl + 1) * step, side_widths[k]++;
            double pos = -r_out + cj * step;
            if (use_lens) px[good] = q.x + back_x * pos, py[good] = q.y + back_y * pos;
            else px[good] = bx + pnx * pos, py[good] = by + pny * pos;
            if (centred != NULL) cpx[good] = px[good], cpy[good] = py[good];
            wt[good] = (double)best * (1.0 / (1 << 24));
            if (track_lens) {
                samples.x[k][good] = px[good], samples.y[k][good] = py[good];
                samples.w[k][good] = complete ? wt[good] : 0;
                crossing_samples.x[k][good] = px[good], crossing_samples.y[k][good] = py[good];
                crossing_samples.w[k][good] = 0;
                observed_at[good] = 0;
                if (partial_possible && levels != NULL && levels->white > levels->black) {
                    if (!partial_levels_ready) {
                        if (partial_family != NULL) {
                            partial_levels = (edge_levels){.model_family = partial_family};
                            refresh_edge_light(im, in, &partial_levels, 1);
                        }
                        partial_levels_ready = 1;
                    }
                    if (partial_levels.white - partial_levels.black >= min_edge) {
                        const double mid = partial_levels.has_model ? partial_levels.midpoint[0] +
                            partial_levels.midpoint[1] * (bx - partial_levels.cx) / partial_levels.scale +
                            partial_levels.midpoint[2] * (by - partial_levels.cy) / partial_levels.scale :
                            0.5 * (partial_levels.white + partial_levels.black);
                        double offset, weight;
                        if (observed_profile_edge(im, prof, K, (vec2){bx, by}, (vec2){pnx, pny},
                                                  r_out, step, mid, min_edge, &offset, &weight)) {
                            crossing_samples.x[k][good] = bx + pnx * offset, crossing_samples.y[k][good] = by + pny * offset;
                            crossing_samples.w[k][good] = weight;
                            observed_at[good] = 1;
                        }
                    }
                }
            }
            left_n += t < NAPA_SIDE_MARGIN;
            right_n += t > 1 - NAPA_SIDE_MARGIN;
            good++;
        }
        if (alternate != NULL && late > 0 && levels->model_pending) {
            if (defer_alt) levels->alt_deferred = 1;
            else {
                refresh_edge_light(im, in, levels, 0);
                levels->model_pending = 0;
            }
        }
        enum { ROUND = 16 };
        int active[MAXP], na = late;
        for (int m = 0; m < late; m++) active[m] = m;
        for (int iter = 0; iter < 3 && na > 0; iter++) {
            int still = 0;
            for (int from = 0; from < na; from += ROUND) {
                const int count = na - from < ROUND ? na - from : ROUND;
                double level_x[2 * ROUND], level_y[2 * ROUND], level[2 * ROUND];
                for (int j = 0; j < count; j++) {
                    const int m = active[from + j];
                    const double pos0 = -r_out + late_cj[m] * step;
                    level_x[2 * j] = late_x[m] + late_nx[m] * (pos0 - half_cell);
                    level_x[2 * j + 1] = late_x[m] + late_nx[m] * (pos0 + half_cell);
                    level_y[2 * j] = late_y[m] + late_ny[m] * (pos0 - half_cell);
                    level_y[2 * j + 1] = late_y[m] + late_ny[m] * (pos0 + half_cell);
                }
                sample_at(im, level_x, level_y, 2 * count, level);
                for (int j = 0; j < count; j++) {
                    const int m = active[from + j];
                    const double mid = 0.5 * (level[2 * j] + level[2 * j + 1]) * 16777216.0;
                    const double best_c = lobe_crossing(late_prof[m], K, late_left[m], late_right[m], mid, late_cj[m]);
                    if (best_c < 0) continue;
                    const double move = fabs(best_c - late_cj[m]);
                    late_cj[m] = best_c, late_mid[m] = mid, late_crossed[m] = 1;
                    if (!(move < 1e-3)) active[still++] = m;
                }
            }
            na = still;
        }
        int pick[MAXP], picked = 0;
        for (int m = 0; m < late; m++) pick[picked] = m, picked += late_crossed[m] != 0;
        if (picked > 0 && cell_len >= NAPA_BALANCE_MIN_CELL)
            balanced_crossings((const uint32_t (*)[KPAD])late_prof, K, balance_h, pick, picked, late_mid, late_cj);
        for (int j = 0; j < picked; j++) {
            const int m = pick[j], n = late_at[m], i = late_index[m];
            const double cj = late_cj[m];
            const double pos = -r_out + cj * step;
            if (use_lens) px[n] = lprof.q[i].x + lprof.back[i].x * pos, py[n] = lprof.q[i].y + lprof.back[i].y * pos;
            else px[n] = late_x[m] + late_nx[m] * pos, py[n] = late_y[m] + late_ny[m] * pos;
            if (centred != NULL) side_crossed |= cj != late_mass[m];
            if (track_lens) {
                samples.x[k][n] = px[n], samples.y[k][n] = py[n];
                if (!observed_at[n]) crossing_samples.x[k][n] = px[n], crossing_samples.y[k][n] = py[n];
            }
        }
        if (good < 3) {
            width_sum = side_width_sum, width_n = side_width_n;
            if (use_lens || frame_sides == NULL) return 0;
            if (frame_side(im, a, b, r_out, &lx[k], &ly[k], &dx[k], &dy[k])) {
                *frame_sides |= 1 << k;
            } else {
                if (!initial || !clipped_seed || (inside_frame(im, a) && inside_frame(im, b))) return 0;
                int projected = 0, left = 0, right = 0, top = 0, bottom = 0;
                for (int j = 0; j < 4; j++) {
                    projected |= !sample_is_observed(im, in[j].x, in[j].y);
                    left |= in[j].x <= 0; right |= in[j].x >= w - 1;
                    top |= in[j].y <= 0; bottom |= in[j].y >= h - 1;
                }
                if (!projected && !(left && right) && !(top && bottom)) return 0;
                lx[k] = good ? px[0] : a.x; ly[k] = good ? py[0] : a.y;
                dx[k] = ex; dy[k] = ey;
            }
            if (coarse) slx[k] = lx[k], sly[k] = ly[k], sdx[k] = dx[k], sdy[k] = dy[k];
            clx[k] = lx[k], cly[k] = ly[k], cdx[k] = dx[k], cdy[k] = dy[k];
            curves[k].qualified = 0, samples.n[k] = crossing_samples.n[k] = 0;
            side_width[k] = 0, side_widths[k] = 0;
            alx[k] = lx[k], aly[k] = ly[k], adx[k] = dx[k], ady[k] = dy[k];
            continue;
        }
        if (margin < NAPA_SIDE_MARGIN && !retaken && good - left_n - right_n >= 4) {
            const int missed = good != np && missed_end_sample(np, margin, dt, left_n, right_n);
            if (missed || side_ends_broken(px, py, wt, good, left_n, good - right_n, fit_a, fit_ex, fit_ey,
                                           fit_nx, fit_ny, len, cells)) {
                retaken = 1, margin = NAPA_SIDE_MARGIN, dt = (1 - 2 * margin) / np, good = 0;
                width_sum = side_width_sum, width_n = side_width_n, side_width[k] = 0, side_widths[k] = 0;
                goto retake;
            }
        }
        int alternate_ok = 0;
        if (alternate != NULL && late > 0 && levels->has_model) {
            if (defer_alt) levels->alt_deferred = 1;
            else {
                double apx[MAXP], apy[MAXP];
                memcpy(apx, px, (size_t)good * sizeof(double));
                memcpy(apy, py, (size_t)good * sizeof(double));
                double model_mid[MAXP], acj[MAXP];
                int crossed = 0;
                for (int m = 0; m < late; m++) {
                    model_mid[m] = (levels->midpoint[0] +
                        levels->midpoint[1] * (late_x[m] - levels->cx) / levels->scale +
                        levels->midpoint[2] * (late_y[m] - levels->cy) / levels->scale) * 16777216.0;
                    acj[m] = lobe_crossing(late_prof[m], K, late_left[m], late_right[m], model_mid[m], late_mass[m]);
                    pick[crossed] = m, crossed += !(acj[m] < 0);
                }
                if (crossed > 0 && cell_len >= NAPA_BALANCE_MIN_CELL)
                    balanced_crossings((const uint32_t (*)[KPAD])late_prof, K, balance_h, pick, crossed, model_mid, acj);
                for (int j = 0; j < crossed; j++) {
                    const int m = pick[j], n = late_at[m], i = late_index[m];
                    const double apos = -r_out + acj[m] * step;
                    if (use_lens)
                        apx[n] = lprof.q[i].x + lprof.back[i].x * apos, apy[n] = lprof.q[i].y + lprof.back[i].y * apos;
                    else apx[n] = late_x[m] + late_nx[m] * apos, apy[n] = late_y[m] + late_ny[m] * apos;
                }
                any_alternate |= crossed > 0;
                if (crossed > 0)
                    alternate_ok = fit_side_line_soft(apx, apy, wt, good, reach, &alx[k], &aly[k], &adx[k], &ady[k]);
            }
        }
        if (curved != NULL) fit_curve_side(&curves[k], fit_a, use_lens ? plane[(k + 1) & 3] : b, px, py, wt, good);
        if (track_lens) {
            samples.n[k] = crossing_samples.n[k] = good;
            int complete_points = 0;
            for (int i = 0; i < good; i++) complete_points += samples.w[k][i] > 0;
            needs_partial |= complete_points < NAPA_LENS_MIN_SIDE_POINTS;
        }
        if (centred != NULL && side_crossed) {
            double cwt[MAXP];
            memcpy(cwt, wt, (size_t)good * sizeof(double));
            if (!fit_side_line(cpx, cpy, cwt, good, reach, &clx[k], &cly[k], &cdx[k], &cdy[k])) side_crossed = 0;
        }
        double wlo = 0, whi = 0, px0[INITIAL_SIDE_POINTS], py0[INITIAL_SIDE_POINTS], wt0[INITIAL_SIDE_POINTS];
        const int check_strong = initial && good >= 4 && good <= INITIAL_SIDE_POINTS;
        if (check_strong || coarse) {
            memcpy(px0, px, sizeof px0), memcpy(py0, py, sizeof py0), memcpy(wt0, wt, sizeof wt0);
            wlo = whi = wt[0];
            for (int i = 0; i < good; i++) {
                if (wt[i] < wlo) wlo = wt[i];
                if (wt[i] > whi) whi = wt[i];
            }
        }
        if (!initial && !use_lens && reach > cell_len && reach < 2 * cell_len &&
            levels && levels->all_border_dark && levels->supported_word) {
            if (!fit_unresolved_side(px, py, wt, good, reach, a, b, nx, ny, cell_len, &lx[k], &ly[k], &dx[k], &dy[k])) return 0;
        } else if (!fit_side_line(px, py, wt, good, reach, &lx[k], &ly[k], &dx[k], &dy[k]))
            return 0;
        const int unequal_strength = good >= 5 && whi >= 2 * wlo;
        if (check_strong && (unequal_strength || (r_out > NAPA_NATIVE_REACH && len <= (good - 1) * (r_out + r_in))))
            prefer_strong_line(px0, py0, wt0, good, whi, reach, r_out, r_in, len, ex, ey, unequal_strength, &lx[k],
                               &ly[k], &dx[k], &dy[k]);
        if (coarse) {
            int separated = 0;
            if (r_out + r_in > 0.5 * len && r_out > 3 && good >= 5) {
                for (int i = 0; i < good; i++)
                    separated |= fabs((px0[i] - lx[k]) * dy[k] - (py0[i] - ly[k]) * dx[k]) > 0.5;
            }
            if (!separated ||
                !fit_profile_majority(px0, py0, wt0, good, reach, &slx[k], &sly[k], &sdx[k], &sdy[k])) {
                for (int i = 0; i < good; i++) wt0[i] *= wt0[i];
                if (!fit_side_line(px0, py0, wt0, good, reach, &slx[k], &sly[k], &sdx[k], &sdy[k])) {
                    slx[k] = lx[k], sly[k] = ly[k], sdx[k] = dx[k], sdy[k] = dy[k];
                }
            }
        }
        if (centred != NULL && !side_crossed) clx[k] = lx[k], cly[k] = ly[k], cdx[k] = dx[k], cdy[k] = dy[k];
        any_crossed |= side_crossed;
        if (alternate != NULL && !alternate_ok) {
            alx[k] = lx[k], aly[k] = ly[k], adx[k] = dx[k], ady[k] = dy[k];
        }
    }
    *edge_width = width_n ? width_sum / width_n : 0;
    for (int k = 0; k < 4; k++) {
        const double cross = side_cross(dx, dy, k);
        if (fabs(cross) < NAPA_CORNER_MIN_SIN) return 0;
        out[k] = side_corner(lx, ly, dx, dy, k, cross);
        if (use_lens) {
            plane_out[k] = out[k];
            if (!lens_from_plane(&lens_view, out[k].x, out[k].y, &out[k])) return 0;
        }
        double mv = fabs(out[k].x - in[k].x) + fabs(out[k].y - in[k].y);
        if (mv > corner_reach(reach)) {
            if (initial && clipped_seed) {
                if ((in[k].x == 0 && out[k].x < 0) || (in[k].x == w - 1 && out[k].x > w - 1))
                    mv -= fmin(0.5, fabs(out[k].x - in[k].x));
                if ((in[k].y == 0 && out[k].y < 0) || (in[k].y == h - 1 && out[k].y > h - 1))
                    mv -= fmin(0.5, fabs(out[k].y - in[k].y));
                if (mv <= corner_reach(reach)) continue;
            }
            if (!initial || !clipped_seed || sample_is_observed(im, in[k].x, in[k].y)) return 0;
            out[k] = in[k];
        }
    }
    if (coarse) {
        vec2 strong[4];
        double shift = 0;
        int complete = 1;
        for (int k = 0; k < 4; k++) {
            const double cross = side_cross(sdx, sdy, k);
            if (fabs(cross) < NAPA_CORNER_MIN_SIN) {
                complete = 0;
                break;
            }
            strong[k] = side_corner(slx, sly, sdx, sdy, k, cross);
            if (fabs(strong[k].x - in[k].x) + fabs(strong[k].y - in[k].y) > corner_reach(reach)) {
                complete = 0;
                break;
            }
            shift = fmax(shift, fmax(fabs(strong[k].x - out[k].x), fabs(strong[k].y - out[k].y)));
        }
        if (complete && shift > 0.5 && prefer_coarse_grid(im, out, strong, min_edge))
            memcpy(out, strong, sizeof strong);
    }
    if (use_lens) lens_memo_chain(&lens_view, in, out, plane_out);
    if (centred != NULL) {
        int valid = any_crossed && !use_lens;
        for (int k = 0; k < 4 && valid; k++) {
            const double cross = side_cross(cdx, cdy, k);
            if (!(fabs(cross) >= NAPA_CORNER_MIN_SIN)) { valid = 0; break; }
            centred[k] = side_corner(clx, cly, cdx, cdy, k, cross);
            double mv = fabs(centred[k].x - in[k].x) + fabs(centred[k].y - in[k].y);
            if (!(mv <= corner_reach(reach))) valid = 0;
        }
        if (!valid) memcpy(centred, out, 4 * sizeof(vec2));
    }
    if (alternate != NULL && !any_alternate) memcpy(alternate, out, 4 * sizeof(vec2));
    else if (alternate != NULL) {
        int valid = 1;
        for (int k = 0; k < 4; k++) {
            const double cross = side_cross(adx, ady, k);
            if (fabs(cross) < NAPA_CORNER_MIN_SIN) { valid = 0; break; }
            alternate[k] = side_corner(alx, aly, adx, ady, k, cross);
            if (use_lens && !lens_from_plane(&lens_view, alternate[k].x, alternate[k].y, &alternate[k])) { valid = 0; break; }
            double mv = fabs(alternate[k].x - in[k].x) + fabs(alternate[k].y - in[k].y);
            if (!(mv <= corner_reach(reach))) { valid = 0; break; }
        }
        if (!valid) memcpy(alternate, out, 4 * sizeof(vec2));
    }
    if (curved != NULL) {
        vec2 proposal[4];
        memcpy(curved, out, 4 * sizeof(vec2));
        if (!use_lens) {
            if (intersect_curves(curves, in, out, lx, ly, dx, dy, reach, proposal)) memcpy(curved, proposal, sizeof proposal);
        } else if (intersect_curves(curves, plane, plane_out, lx, ly, dx, dy, reach, proposal)) {
            int mapped = 1;
            for (int k = 0; k < 4 && mapped; k++) mapped = lens_from_plane(&lens_view, proposal[k].x, proposal[k].y, &proposal[k]);
            if (mapped) memcpy(curved, proposal, sizeof proposal);
        }
    }
    if (width_ratio != NULL) {
        double narrow = HUGE_VAL, wide = 0;
        for (int k = 0; k < 4; k++) {
            const double mean = side_widths[k] ? side_width[k] / side_widths[k] : 0;
            if (mean < narrow) narrow = mean;
            if (mean > wide) wide = mean;
        }
        width_ratio[0] = narrow > 0 ? wide / narrow : 1;
        width_ratio[1] = wide;
    }
    if (est_lens != NULL && use_lens) *est_ok = 0;
    else if (track_lens) {
        int near_frame = 0, corner_clear[4], side_clear[4];
        for (int k = 0; k < 4; k++) {
            corner_clear[k] = inside_frame(im, out[k]) && inside_frame(im, curved[k]);
            near_frame |= !corner_clear[k];
        }
        for (int k = 0; k < 4; k++) side_clear[k] = corner_clear[k] && corner_clear[(k + 1) & 3];
        *est_ok = near_frame && shared_lens_quad(im, needs_partial ? &crossing_samples : &samples, side_clear, in, reach, est_lens);
    }
    return 1;
}

static int fit_sides(const image_view *im, const vec2 in[4], vec2 out[4], double r_out, double r_in, int min_edge,
                     int max_points, double *edge_width, edge_levels *levels, double cells, int *frame_sides) {
    return fit_sides_impl(im, in, out, r_out, r_in, min_edge, FIT_REFINE, max_points, edge_width, levels, cells,
                          NULL, NULL, NULL, NULL, NULL, frame_sides, NULL, 0);
}

static int fit_initial_sides(const image_view *im, const vec2 in[4], vec2 out[4],
                             double r_out, double r_in, int min_edge, double *width,
                             double cells, int *frame_sides, int coarse, int clipped_seed) {
    for (int k = 1; k < 4; k++) {
        double x = in[(k + 1) & 3].x - in[k].x, y = in[(k + 1) & 3].y - in[k].y;
        if (!(x * x + y * y >= NAPA_MIN_SIDE_PX * NAPA_MIN_SIDE_PX)) return 0;
    }
    if (coarse)
        return fit_sides_impl(im, in, out, r_out, r_in, min_edge, FIT_INITIAL_COARSE, INITIAL_SIDE_POINTS, width, NULL,
                              cells, NULL, NULL, NULL, NULL, NULL, frame_sides, NULL, clipped_seed);
    return fit_sides_impl(im, in, out, r_out, r_in, min_edge, FIT_INITIAL, INITIAL_SIDE_POINTS, width, NULL,
                          cells, NULL, NULL, NULL, NULL, NULL, frame_sides, NULL, clipped_seed);
}

static int fit_sides_alternate(const image_view *im, const vec2 in[4], vec2 out[4], double r_out, double r_in,
                               int min_edge, int max_points, double *edge_width, edge_levels *levels, double cells,
                               vec2 alternate[4], vec2 curved[4], vec2 est_lens[4], int *est_ok, double *width_ratio,
                               int *frame_sides) {
    return fit_sides_impl(im, in, out, r_out, r_in, min_edge, FIT_REFINE, max_points, edge_width, levels, cells,
                          alternate, curved, est_lens, est_ok, width_ratio, frame_sides, NULL, 0);
}

static NAPA_NOINLINE int fit_sides_alternate_centred(const image_view *im, const vec2 in[4], vec2 out[4], double r_out,
                                                     double r_in, int min_edge, int max_points, double *edge_width,
                                                     edge_levels *levels, double cells, vec2 alternate[4],
                                                     vec2 curved[4], vec2 est_lens[4], int *est_ok,
                                                     double *width_ratio, int *frame_sides, vec2 centred[4]) {
    return fit_sides_impl(im, in, out, r_out, r_in, min_edge, FIT_REFINE, max_points, edge_width, levels, cells,
                          alternate, curved, est_lens, est_ok, width_ratio, frame_sides, centred, 0);
}

static NAPA_NOINLINE int fit_independent_alternate(const image_view *im, const vec2 in[4], vec2 alternate[4],
                         double reach, int min_edge, double cells, const edge_levels *levels) {
    edge_levels independent = *levels;
    memcpy(independent.midpoint, levels->independent_midpoint, sizeof independent.midpoint);
    independent.model_pending = 0;
    independent.defer_alt = 0;
    independent.alt_deferred = 0;
    vec2 ordinary[4];
    double width = 0;
    return fit_sides_alternate(im, in, ordinary, reach, reach, min_edge, NAPA_FINAL_POINTS,
                              &width, &independent, cells, alternate, NULL, NULL, NULL, NULL, NULL);
}
