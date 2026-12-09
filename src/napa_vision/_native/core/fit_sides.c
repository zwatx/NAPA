/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * fitting a quad's four sides to their edges, through the lens when one is set. */

/* One side as the lens draws it: at knots about NAPA_LENS_KNOT_PX apart, the pixel, its rate along the side, the side's
 * pixel normal there (oriented like the caller's), and the plane offset per pixel moved along that normal. Profiles
 * between knots interpolate them (cubic Hermite for the position), which costs far less than projecting every profile and
 * stays within a few thousandths of a pixel of it. */
enum { NAPA_LENS_KNOTS = 33 };
typedef struct {
    int m;
    vec2 p[NAPA_LENS_KNOTS], dp[NAPA_LENS_KNOTS];
    double n[NAPA_LENS_KNOTS][4]; /* normal x, y; plane offset x, y per pixel along it */
    unsigned char ok[NAPA_LENS_KNOTS]; /* 0 where the lens folds */
    double sx, sy;                /* the side's unit direction in the plane */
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
        /* Square to the drawn side, and back to the plane through the inverse of J. */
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

/* A profile across the side at t (0 to 1 along it): the pixel there, the side's pixel normal there, and the plane offset
 * per pixel moved along that normal. */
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

/* Every profile of one pass along a side, worked out before its samples are read: where it crosses the side in the plane
 * (q) and in pixels (b), its pixel normal, the plane offset per pixel along it, and its 16.16 fixed-point step. */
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

/* Nearest falling midpoint crossing; equal distances retain the first crossing. */
static double nearest_midpoint_crossing(const uint32_t *prof, int K, int jl, int jr, double mid, double center) {
    double best_c = -1, best_d = 1e9;
    /* prof holds fixed-point grey levels in [0, 255 * 2^24], which a double holds exactly, so for an entry p the tests
     * (double)p >= mid and (double)p < mid are p >= ceil(mid) and p < ceil(mid): scan in integers and convert only a
     * found crossing. A mid outside the int64 range (or NaN) has no level a profile falls through. */
    if (!(mid >= -9223372036854775808.0 && mid < 9223372036854775808.0)) return -1;
    /* ceil(mid) without a libm call: truncation toward zero already rounds up below zero. */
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

/* The edge in a profile the frame cuts short: where it crosses mid, the level between the tag's visible black
 * and white cells. Every sample used, including those balanced_crossing reads, lies inside the image. */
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
    /* balanced_crossing reads a pixel's worth of samples on each side of the crossing. */
    if (!(crossing >= 0) || crossing < 1.0 / step || crossing + 1.0 / step > hi - lo) return 0;
    const int j = lo + (int)crossing;
    const double strength = ((double)prof[j] - prof[j + 1]) / 16777216.0;
    /* Same derivative-strength requirement as the ordinary central difference, over one step. */
    if (!(strength >= 0.25 * min_edge * step)) return 0;
    crossing = lo + balanced_crossing(prof + lo, hi - lo + 1, step, crossing, mid);
    *position = -r_out + crossing * step;
    *weight = 2 * strength;
    return 1;
}

/* The split of an initial profile into a white then a black plateau that most reduces the squared residual,
 * n_left * n_right / K * (white - black)^2. A sharp step's central difference equals its plateau amplitude,
 * so min_drop is the caller's gradient limit; the subpixel position comes from the gradient
 * lobe's centroid, not from here. K is INITIAL_PROFILE_POINTS: only the initial fit calls this. */
static int initial_plateau_peak(const uint32_t *prof, int K, double min_drop) {
    int64_t total = 0, left = 0, right = 0;
    for (int j = 0; j < K; j++) total += prof[j];
    double best_score = 0;
    int split = -1;
    /* Splits j and K-j have the same divisor. Only the larger positive drop can win, with the earlier split winning
     * ties. At eleven 8.24 samples these integer drops are below 2^40, so distinct positive drops still have distinct
     * squared scores when divided by the same product. */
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

/* Where a corner off the frame leaves few of a side's scheduled profiles on the sensor, spread them over the part of
 * the side whose profiles lie wholly on observed pixels. Nothing changes when that part is under 3 px long or, on the
 * initial pass, when it holds no scheduled profile or already holds three. */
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

#if defined(NAPA_SSSE3_DISPATCH) && !defined(_MSC_VER) && defined(__x86_64__)
__attribute__((target("sse4.1")))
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

/* A gradient lobe ends where the gradient falls to 1/NAPA_LOBE_FLOOR_DIV of its peak. */
enum { NAPA_LOBE_FLOOR_DIV = 20 };
#define NAPA_MIN_SIDE_PX 6.0 /* the shortest side, in pixels, the side fit takes */

/* fit_sides_impl's end-zone test for one side: whether an end of it (zone 1 or 2) breaks the border the middle
 * (zone 0) sets. Sample i lies at (px[i], py[i]) with weight wt[i]; (ex, ey) runs along the side from o and (nx, ny)
 * across it. got / tried count the profiles that found an edge, and that were taken, in each zone. */
static NAPA_FORCE_INLINE int side_ends_broken(const double *px, const double *py, const double *wt,
                                              const unsigned char *zone, int good, const int tried[3],
                                              const int got[3], vec2 o, double ex, double ey, double nx, double ny,
                                              double len, double cells) {
    double sw = 0, su = 0, sv = 0, suu = 0, suv = 0;
    for (int i = 0; i < good; i++) {
        if (zone[i]) continue;
        const double u = (px[i] - o.x) * ex + (py[i] - o.y) * ey, v = (px[i] - o.x) * nx + (py[i] - o.y) * ny;
        sw += wt[i], su += wt[i] * u, sv += wt[i] * v, suu += wt[i] * u * u, suv += wt[i] * u * v;
    }
    const double typical = sw / got[0], den = sw * suu - su * su;
    int broken = got[1] < tried[1] || got[2] < tried[2] || !(den > 0);
    if (!broken) {
        const double slope = (sw * suv - su * sv) / den, offset = (sv - slope * su) / sw;
        double reach_px = NAPA_SIDE_END_REACH_CELLS * len / cells;
        if (reach_px < 0.5) reach_px = 0.5;
        for (int i = 0; i < good && !broken; i++) {
            if (!zone[i]) continue;
            const double u = (px[i] - o.x) * ex + (py[i] - o.y) * ey, v = (px[i] - o.x) * nx + (py[i] - o.y) * ny;
            broken = !(wt[i] >= NAPA_SIDE_END_MIN_STRENGTH * typical &&
                       wt[i] <= NAPA_SIDE_END_MAX_STRENGTH * typical) ||
                     fabs(v - offset - slope * u) > reach_px;
        }
    }
    return broken;
}

/* The squared-weight line choice's gates. */
#define NAPA_STRONG_SHARE 0.3 /* a profile is strong at this share of the side's strongest profile weight */
#define NAPA_STRONG_SPREAD_PX 0.35 /* pixels: the ordinary line must miss some strong profile by more */
#define NAPA_STRONG_TURN 0.08 /* sine of the least turn from the ordinary line to the strong one, about 4.6 degrees */
#define NAPA_STRONG_TIGHT_PX 0.5 /* pixels: a profile this close to a line is tight */
#define NAPA_NATIVE_REACH 2.5 /* pixels: an r_out up to this samples the image at native resolution */

/* fit_sides_impl's choice, on the initial fit, between a side's line (*lx, *ly) along (*dx, *dy) and the line its
 * profiles give with squared weights; the squared-weight line replaces it when it fits the strong profiles better.
 * (px0[i], py0[i]) is profile i's edge and wt0[i] its weight, whi the largest; (ex, ey) is the seed side's direction.
 * A profile is high at 0.5 of whi, and an outlier within 1 + 0.1 * reach px of the squared-weight line is near. */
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
        for (int i = 0; i < good; i++) spx[i] = px0[i], spy[i] = py0[i], swt[i] = wt0[i] * wt0[i];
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
                    /* At native resolution the threshold outline independently measures the side direction. Keep its
                     * corroborated line if squaring discards a strong inlier. */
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
                /* A strong neighbouring edge can pull the fit beyond the profile window. Keep the native outline when
                 * it agrees with the ordinary line and most of the measured points. */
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

enum { FIT_REFINE, FIT_INITIAL, FIT_INITIAL_COARSE }; /* fit_sides_impl's pass */

/* Fit each side to the outer border edge searched from r_out outside to r_in inside the given quad. Sides taken
 * from the frame edge instead are added to *frame_sides (bit k: side k, from in[k] to in[k + 1]); with frame_sides
 * NULL, a side with no edge fails the fit. pass: FIT_REFINE, FIT_INITIAL or FIT_INITIAL_COARSE. */
static NAPA_FORCE_INLINE int fit_sides_impl(const image_view *im, const vec2 in[4], vec2 out[4], double r_out, double r_in, int min_edge,
                     int pass, int max_points, double *edge_width, edge_levels *levels, double cells,
                     vec2 alternate[4], vec2 curved[4], vec2 est_lens[4], int *est_ok, double *width_ratio,
                     int *frame_sides, vec2 centred[4], int clipped_seed) {
    const uint8_t *img = im->p;
    const int w = im->w, h = im->h, stride = im->stride;
    double width_sum = 0;
    int width_n = 0;
    double reach = 0.5 * (r_out + r_in);
    enum { MAXP = NAPA_SIDE_SAMPLES, KMAX = REFINEMENT_PROFILE_POINTS };
    const int initial = pass != FIT_REFINE, coarse = pass == FIT_INITIAL_COARSE;
    const int dense = max_points > 24; /* the final pass: NAPA_FINAL_POINTS profiles */
    /* The initial fit only has to land within a fraction of a cell for the early decode: a shorter profile does. */
    const int K = initial ? INITIAL_PROFILE_POINTS : KMAX;
    vec2 cen = {0, 0};
    for (int k = 0; k < 4; k++) {
        cen.x += in[k].x * 0.25;
        cen.y += in[k].y * 0.25;
    }
    double lx[4], ly[4], dx[4], dy[4];
    double slx[4], sly[4], sdx[4], sdy[4];
    /* With coarse native sampling, the threshold outline can move a side onto a neighbouring edge. Keep both line
     * estimates from these same profiles until the complete quadrilaterals can be compared. */
    double alx[4], aly[4], adx[4], ady[4];
    double clx[4], cly[4], cdx[4], cdy[4];
    int any_alternate = 0, any_crossed = 0;
    curve_side curves[4];
    /* Through a known lens the sides are fitted where they are straight: in the plane facing the tag (lens_frame). */
    lens_frame lens_view;
    vec2 plane[4], plane_out[4];
    /* The frame edge isn't straight in the lens plane, so a tag with a side on it (marked by the first fit, which is
     * always in pixels) is fitted in pixels. */
    const int frame_cut = frame_sides != NULL && *frame_sides != 0;
    const int use_lens = im->lens != NULL && !initial && !frame_cut && lens_frame_init(im->lens, in, &lens_view, plane,
                                                        dense ? NAPA_LENS_STRAIGHT_PX : NAPA_LENS_STRAIGHT_COARSE_PX);
    side_samples samples, crossing_samples;
    /* A normal window stays in the frame when every input corner clears its reach. */
    int partial_possible = 0, needs_partial = 0, track_lens = 0;
    const double profile_reach = fmax(r_out, r_in);
    for (int k = 0; k < 4; k++)
        partial_possible |= in[k].x < profile_reach || in[k].y < profile_reach ||
            in[k].x > w - 1 - profile_reach || in[k].y > h - 1 - profile_reach;
    /* Both the straight and curved fits bound each corner's movement from in by corner_reach(reach). A corner farther
     * inside than that plus inside_frame's margin cannot trigger the shared-lens fit, which only runs at the frame. */
    if (est_lens != NULL && !use_lens) {
        double pad = 4 * reach + 4;
        for (int k = 0; k < 4; k++)
            track_lens |= !(in[k].x >= pad && in[k].y >= pad && in[k].x <= w - 1 - pad && in[k].y <= h - 1 - pad);
        *est_ok = 0;
    }
    edge_levels partial_levels = {.black = 255, .white = 0};
    const family_layout *partial_family = track_lens && levels != NULL &&
        (levels->model_pending || levels->has_model) ? levels->model_family : NULL;
    int partial_levels_ready = 0;
#if defined(NAPA_SSSE3_DISPATCH) && !defined(_MSC_VER) && defined(__x86_64__)
    const int use_sse41 = __builtin_cpu_supports("sse4.1") != 0;
#endif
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
        /* The side's own frame for the samples (fit_*): the pixels, or through a lens the plane. Three normals
         * follow: nx, ny the side's in pixels; pnx, pny each profile's in pixels (through a lens, square to the
         * side where the lens draws it); fit_nx, fit_ny the side's in the fit frame. */
        vec2 fit_a = a;
        double fit_ex = ex, fit_ey = ey, fit_nx = nx, fit_ny = ny;
        lens_side lside;
        lens_profile_set lprof;
        if (use_lens) {
            if (!lens_side_init(&lens_view, plane[k], plane[(k + 1) & 3], len, nx, ny, &lside)) return 0;
            fit_a = plane[k], fit_ex = lside.sx, fit_ey = lside.sy, fit_nx = -fit_ey, fit_ny = fit_ex;
        }
        /* Dense passes take a profile every 1.5 px, averaging down sensor noise. */
        int np = (int)(len / (dense ? 1.5 : 4.0));
        if (np < 6) np = 6;
        if (np > max_points) np = max_points;
        if (np > MAXP) np = MAXP;
        double px[MAXP], py[MAXP], wt[MAXP];
        double apx[MAXP], apy[MAXP], awt[MAXP];
        double cpx[MAXP], cpy[MAXP];
        int side_changed = 0, side_crossed = 0;
        int good = 0;
        const double side_width_sum = width_sum; /* the widths before this side's, restored if its edge is rejected */
        const int side_width_n = width_n;
        double step = (r_out + r_in) / (K - 1);
        double margin = NAPA_SIDE_MARGIN;
        if (dense) {
            margin = NAPA_SIDE_MARGIN_WINDOWS * (r_out + r_in) / len;
            if (margin < NAPA_SIDE_MARGIN_PIXELS / len) margin = NAPA_SIDE_MARGIN_PIXELS / len;
            if (margin < NAPA_SIDE_MIN_MARGIN) margin = NAPA_SIDE_MIN_MARGIN;
            if (margin > NAPA_SIDE_MARGIN) margin = NAPA_SIDE_MARGIN;
        }
        double dt = (1 - 2 * margin) / np, min_g = min_edge * 0.5 * step * 16777216.0; /* best / (2 step) >= min_edge / 4 */
        /* Border runs end at the outer pixel face. Redistribute only if the segment extends past that face. */
        if (partial_possible && (clipped_seed || (levels && levels->weak_small_border)) && !im->lens &&
            (a.x < -.5 || b.x < -.5 || a.y < -.5 || b.y < -.5 ||
             a.x > w - .5 || b.x > w - .5 || a.y > h - .5 || b.y > h - .5))
            space_visible_profiles(im, a, b, nx, ny, r_out, r_in, len, initial, np, &margin, &dt);
        const double cell_len = len / cells, cross_limit = NAPA_CROSSING_CELLS * len / cells, half_cell = len / (2.0 * cells);
        /* The profile step in 16.16 fixed point, rounded to nearest. Under 16384 px, step * 65536 stays below 2^30, so
         * the casts here and in lens_profiles are defined. */
        if (!(step > 0.0 && step < 16384.0)) return 0;
        double ixd = nx * step * 65536.0, iyd = ny * step * 65536.0;
        int32_t ixp = (int32_t)(ixd < 0 ? ixd - 0.5 : ixd + 0.5), iyp = (int32_t)(iyd < 0 ? iyd - 0.5 : iyd + 0.5);
        /* With a pixel to spare at both ends, rounding the 16.16 profile step (at most K/2 units) can't leave the
         * bilinear sampling domain. */
        const double guard = profile_reach + 2;
        const int interior = !use_lens && a.x >= guard && b.x >= guard && a.y >= guard && b.y >= guard &&
                             a.x <= w - guard && b.x <= w - guard && a.y <= h - guard && b.y <= h - guard;
        unsigned char zone[MAXP]; /* 0: the middle of the side; 1, 2: the ends the coarse passes leave out */
        int tried[3] = {0, 0, 0}, got[3] = {0, 0, 0}, retaken = 0;
        /* Adjacent samples of a straight, uniform edge can have identical fixed-point profiles. Only the lobe
         * calculation depends on the profile alone, so it is reused. */
        uint32_t profiles[2][(KMAX + 3) & ~3];
        int previous = 0, cached_left = 0, cached_right = 0;
        uint32_t cached_peak = 0;
        double cached_center = 0;
retake:
        side_crossed = 0;
        if (use_lens) lens_profiles(&lside, fit_a, plane[(k + 1) & 3], margin, dt, np, step, &lprof);
        for (int i = 0; i < np && good + (np - i) >= 3; i++) { /* stop once 3 edge points are out of reach */
            double t = margin + dt * (i + 0.5);
            const int z = t < NAPA_SIDE_MARGIN ? 1 : t > 1 - NAPA_SIDE_MARGIN ? 2 : 0;
            tried[z]++;
            double bx, by, pnx = nx, pny = ny, back_x = 0, back_y = 0;
            int32_t pixp = ixp, piyp = iyp;
            vec2 q = {0, 0};
            if (use_lens) {
                /* The profile crosses the side where the lens draws it, square to it there. */
                if (!lprof.ok[i]) continue;
                q = lprof.q[i], bx = lprof.b[i].x, by = lprof.b[i].y, pnx = lprof.n[i].x, pny = lprof.n[i].y;
                back_x = lprof.back[i].x, back_y = lprof.back[i].y, pixp = lprof.ix[i], piyp = lprof.iy[i];
            } else {
                bx = a.x + (b.x - a.x) * t, by = a.y + (b.y - a.y) * t;
            }
            uint32_t *prof = profiles[previous ^ 1]; /* grey levels in 8.24 fixed point */
            double sx0 = bx - pnx * r_out, sy0 = by - pny * r_out;
            /* Whole profile inside the image: skip per-sample clamping, and step in 16.16 fixed point with 12-bit
             * interpolation weights (1/8192 px); the profile and its gradient stay in fixed point, with no conversion
             * per sample. The fixed-point walk is checked end to end, since its rounded step can drift past a profile
             * that ends right at the border (the floating-point test comes first and also rejects NaN). */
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
            if (inside) {
#if defined(NAPA_SSSE3_DISPATCH) && !defined(_MSC_VER) && defined(__x86_64__)
                if (use_sse41) profile_fixed_sse41(img, stride, fxp, fyp, pixp, piyp, K, prof);
                else
#endif
                profile_fixed_at_edge(img, stride, fxp, fyp, pixp, piyp, K, prof);
                if (im->invert)
                    for (int j = 0; j < K; j++) prof[j] = (255u << 24) - prof[j];
            } else {
                for (int j = 0; j < K; j++) {
                    double o = -r_out + j * step;
                    prof[j] = (uint32_t)(sample_bilinear(im, bx + pnx * o, by + pny * o) * 16777216.0 + 0.5);
                }
            }
            /* outside (white) minus inside (black): the outer border edge is a positive peak. */
            int jl, jr;
            double cj;
            uint32_t best;
            if (cached_peak && prof[K / 2] == profiles[previous][K / 2] &&
                memcmp(prof, profiles[previous], (size_t)K * sizeof *prof) == 0) {
                jl = cached_left, jr = cached_right, cj = cached_center, best = cached_peak;
            } else {
                /* Both kernels fill g[1..K-2]. Each peak selector returns an index in that
                 * interval (or rejects the profile), and the lobe expansion stays inside it. */
                uint32_t g[KMAX];
                best = 0;
#ifdef NAPA_NEON64
                /* K is 11 or 15. Cover every positive central difference with a four-lane saturating subtract; the
                 * last vector overlaps the prior one so both of its loads stay inside the profile. */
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
#if defined(NAPA_SSSE3_DISPATCH) && !defined(_MSC_VER) && defined(__x86_64__)
                if (use_sse41) best = profile_grad_sse41(prof, g, K);
                else
#endif
                {
                /* The NEON block's twin. Flip the sign bits for unsigned comparisons; a lane's difference is kept only
                 * when positive. */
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
                int bj;
                if (initial) {
                    bj = initial_plateau_peak(prof, K, min_g);
                    if (bj < 0 || (double)g[bj] < min_g) continue;
                    best = g[bj];
                } else {
                    for (bj = 1; bj < K - 2 && g[bj] != best; bj++) {}
                }
                /* Centre of mass of the positive gradient lobe around the peak. For an area-sampled edge
                 * this is the edge for an isolated symmetric ramp; trimming or squaring the weights biases
                 * sharp edges. The lobe ends where the gradient falls to 1/NAPA_LOBE_FLOOR_DIV of its peak, and the
                 * final window is capped below half a cell, so the next payload edge never contributes. */
                jl = jr = bj;
                uint32_t floor_weight = best / NAPA_LOBE_FLOOR_DIV;
                while (jl > 1 && g[jl - 1] > floor_weight) jl--;
                while (jr < K - 2 && g[jr + 1] > floor_weight) jr++;
                int64_t sg = 0, sj = 0;
                for (int j = jl; j <= jr; j++) {
                    sg += g[j];
                    sj += (int64_t)g[j] * j;
                }
                cj = sg > 0 ? (double)sj / (double)sg : bj;
                cached_left = jl, cached_right = jr, cached_center = cj, cached_peak = best;
                previous ^= 1;
            }
            const double mass_cj = cj;
            double acj = 0;
            int alternate_crossing = 0;
            /* When the edge ramp is wide against a cell (motion or defocus blur), the next edge's ramp
             * overlaps this one and biases the centre of mass. The crossing of the midpoint between
             * the tag's black and white reduces that bias when those local levels are measured accurately.
             * Black is scaled by the local white, so it follows lighting that varies across the tag. */
            if (levels != NULL && levels->black < levels->white &&
                (jr - jl + 1) * step > cross_limit) {
                /* Levels from the centres of the cells either side (white margin, black border), half
                 * a cell from the edge: outside the blurred ramp the window would sit in. */
                if (alternate != NULL) {
                    if (levels->model_pending) {
                        refresh_edge_light(im, in, levels, 0);
                        levels->model_pending = 0;
                    }
                    if (levels->has_model) {
                        double local_mid = levels->midpoint[0] +
                            levels->midpoint[1] * (bx - levels->cx) / levels->scale +
                            levels->midpoint[2] * (by - levels->cy) / levels->scale;
                        double mid = local_mid * 16777216.0;
                        double crossing = nearest_midpoint_crossing(prof, K, jl, jr, mid, cj);
                        if (crossing >= 0) acj = crossing, alternate_crossing = 1;
                        if (alternate_crossing && cell_len >= NAPA_BALANCE_MIN_CELL) acj = balanced_crossing(prof, K, step, acj, mid);
                    }
                }
                /* The midpoint between the plateau levels half a cell either side of the estimate.
                 * Up to three fixed-point iterations converge on blurred and oblique edges; small
                 * tags also keep the pre-crossing centre-of-mass sides in centred[] for single-pass
                 * decoding when half-cell probes pull into neighbouring payload cells. */
                double last_mid = 0;
                int crossed = 0;
                for (int iter = 0; iter < 3; iter++) {
                    double pos0 = -r_out + cj * step, level[2]; /* white outside, black inside */
                    const double level_x[2] = {bx + pnx * (pos0 - half_cell), bx + pnx * (pos0 + half_cell)};
                    const double level_y[2] = {by + pny * (pos0 - half_cell), by + pny * (pos0 + half_cell)};
#ifdef NAPA_NEON64
                    vst1q_f64(level, sample_bilinear_pair(im, vld1q_f64(level_x), vld1q_f64(level_y)));
#else
                    sample_at(im, level_x, level_y, 2, level);
#endif
                    double mid = 0.5 * (level[0] + level[1]) * 16777216.0;
                    double best_c = nearest_midpoint_crossing(prof, K, jl, jr, mid, cj);
                    if (best_c < 0) break;
                    const double move = fabs(best_c - cj);
                    cj = best_c;
                    last_mid = mid;
                    crossed = 1;
                    if (move < 1e-3) break;
                }
                if (crossed && cell_len >= NAPA_BALANCE_MIN_CELL) cj = balanced_crossing(prof, K, step, cj, last_mid);
            }
            width_sum += (jr - jl + 1) * step;
            width_n++;
            side_width[k] += (jr - jl + 1) * step, side_widths[k]++;
            double pos = -r_out + cj * step;
            if (use_lens) px[good] = q.x + back_x * pos, py[good] = q.y + back_y * pos;
            else px[good] = bx + pnx * pos, py[good] = by + pny * pos;
            if (centred != NULL) {
                const double mass_pos = -r_out + mass_cj * step;
                if (use_lens) cpx[good] = q.x + back_x * mass_pos, cpy[good] = q.y + back_y * mass_pos;
                else cpx[good] = bx + pnx * mass_pos, cpy[good] = by + pny * mass_pos;
                side_crossed |= cj != mass_cj;
            }
            wt[good] = (double)best * (1.0 / (1 << 24));
            if (track_lens) {
                samples.x[k][good] = px[good], samples.y[k][good] = py[good];
                samples.w[k][good] = complete ? wt[good] : 0;
                crossing_samples.x[k][good] = px[good], crossing_samples.y[k][good] = py[good];
                crossing_samples.w[k][good] = 0;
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
                        }
                    }
                }
            }
            if (alternate != NULL && (alternate_crossing || side_changed)) {
                if (!side_changed) {
                    memcpy(apx, px, (size_t)good * sizeof(double));
                    memcpy(apy, py, (size_t)good * sizeof(double));
                    memcpy(awt, wt, (size_t)good * sizeof(double));
                }
                double apos = alternate_crossing ? -r_out + acj * step : pos;
                if (use_lens) apx[good] = q.x + back_x * apos, apy[good] = q.y + back_y * apos;
                else apx[good] = bx + pnx * apos, apy[good] = by + pny * apos;
                awt[good] = wt[good];
                side_changed |= alternate_crossing;
            }
            zone[good] = (unsigned char)z, got[z]++;
            good++;
        }
        if (good < 3) {
            width_sum = side_width_sum, width_n = side_width_n; /* this side's few edge points aren't its edge */
            /* Only a caller that passes frame_sides may take the side from the frame edge, and only in pixels: the
             * frame isn't straight in the lens plane. */
            if (use_lens || frame_sides == NULL) return 0;
            if (frame_side(im, a, b, r_out, &lx[k], &ly[k], &dx[k], &dy[k])) {
                *frame_sides |= 1 << k;
            } else {
                /* A projected vertex, or an outline spanning the entire frame, can leave fewer than three
                 * observations on a real ink edge. Keep its seed direction through a measured point if available. A
                 * component ending at just one frame corner can still restore its clipped extreme from the other
                 * contour points. */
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
        if (margin < NAPA_SIDE_MARGIN && !retaken && got[0] >= 4) {
            /* An end of the side joins the fit only where the border runs through it unbroken: every profile found an
             * edge, each about as strong as the middle of the side's and close to the line through the middle. Anything
             * lying across the border near a corner breaks one of the three, and the side is sampled again with the
             * plain margin. */
            if (side_ends_broken(px, py, wt, zone, good, tried, got, fit_a, fit_ex, fit_ey, fit_nx, fit_ny, len,
                                 cells)) {
                retaken = 1, margin = NAPA_SIDE_MARGIN, dt = (1 - 2 * margin) / np, good = 0, side_changed = 0;
                tried[0] = tried[1] = tried[2] = got[0] = got[1] = got[2] = 0;
                width_sum = side_width_sum, width_n = side_width_n, side_width[k] = 0, side_widths[k] = 0;
                goto retake;
            }
        }
        /* fit_side_line drops outliers in place, so assess curvature from the full weighted samples first. */
        if (curved != NULL) fit_curve_side(&curves[k], fit_a, use_lens ? plane[(k + 1) & 3] : b, px, py, wt, good);
        if (track_lens) {
            samples.n[k] = crossing_samples.n[k] = good;
            /* Prefer complete gradients. If one side needs recovery, use crossings on all four sides:
             * mixing the two position estimators can make pixel-phase differences look like a lens. */
            int complete_points = 0;
            for (int i = 0; i < good; i++) complete_points += samples.w[k][i] > 0;
            needs_partial |= complete_points < NAPA_LENS_MIN_SIDE_POINTS;
        }
        if (centred != NULL && side_crossed) {
            double cwt[MAXP]; /* the line fit drops outliers in place */
            memcpy(cwt, wt, (size_t)good * sizeof(double));
            if (!fit_side_line(cpx, cpy, cwt, good, reach, &clx[k], &cly[k], &cdx[k], &cdy[k])) side_crossed = 0;
        }
        double wlo = 0, whi = 0, px0[INITIAL_SIDE_POINTS], py0[INITIAL_SIDE_POINTS], wt0[INITIAL_SIDE_POINTS];
        /* The initial fits sample at most INITIAL_SIDE_POINTS profiles; the bound guards px0's size. */
        const int check_strong = initial && good >= 4 && good <= INITIAL_SIDE_POINTS;
        if (check_strong || coarse) {
            wlo = whi = wt[0];
            for (int i = 0; i < good; i++) {
                px0[i] = px[i], py0[i] = py[i], wt0[i] = wt[i];
                if (wt[i] < wlo) wlo = wt[i];
                if (wt[i] > whi) whi = wt[i];
            }
        }
        if (!initial && !use_lens && reach > cell_len && reach < 2 * cell_len &&
            levels && levels->all_border_dark && levels->supported_word) {
            if (!fit_unresolved_side(px, py, wt, good, reach, a, b, nx, ny, cell_len, &lx[k], &ly[k], &dx[k], &dy[k])) return 0;
        } else if (!fit_side_line(px, py, wt, good, reach, &lx[k], &ly[k], &dx[k], &dy[k]))
            return 0;
        /* Fit the same profiles with stronger weights when edge strengths differ substantially or
         * the profile windows overlap on a coarse level. In the latter case the stronger line
         * must have a majority of inliers and the displaced samples all to one side. */
        const int unequal_strength = good >= 5 && whi >= 2 * wlo;
        if (check_strong && (unequal_strength || (r_out > NAPA_NATIVE_REACH && len <= (good - 1) * (r_out + r_in))))
            prefer_strong_line(px0, py0, wt0, good, whi, reach, r_out, r_in, len, ex, ey, unequal_strength, &lx[k],
                               &ly[k], &dx[k], &dy[k]);
        if (coarse) {
            /* Separated: profile windows covering over half the side, reaching over 3 px out, with some profile more
             * than 0.5 px off the ordinary line. */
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
        if (alternate != NULL) {
            any_alternate |= side_changed;
            if (!side_changed || !fit_side_line_soft(apx, apy, awt, good, reach, &alx[k], &aly[k], &adx[k], &ady[k])) {
                alx[k] = lx[k]; aly[k] = ly[k]; adx[k] = dx[k]; ady[k] = dy[k];
            }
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
            /* At a clipped edge the last pixel centre stands in for the boundary halfway to the next pixel. Include
             * that half-pixel allowance only along a cut axis on the initial fit. */
            if (initial && clipped_seed) {
                if ((in[k].x == 0 && out[k].x < 0) || (in[k].x == w - 1 && out[k].x > w - 1))
                    mv -= fmin(0.5, fabs(out[k].x - in[k].x));
                if ((in[k].y == 0 && out[k].y < 0) || (in[k].y == h - 1 && out[k].y > h - 1))
                    mv -= fmin(0.5, fabs(out[k].y - in[k].y));
                if (mv <= corner_reach(reach)) continue;
            }
            if (!initial || !clipped_seed || sample_is_observed(im, in[k].x, in[k].y)) return 0;
            /* Extrapolating a short visible span can move the intersection far outside the sensor. Keep the proposed
             * vertex for the initial read. */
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
            /* What bow is left in the plane is the tag's own (a bent sheet), not the lens. */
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
    if (est_lens != NULL && use_lens) *est_ok = 0; /* the lens is already known */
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
    /* The fitter rejects any side under NAPA_MIN_SIDE_PX, but only once it reaches it: check sides 1-3 before
     * sampling. */
    for (int k = 1; k < 4; k++) {
        double x = in[(k + 1) & 3].x - in[k].x, y = in[(k + 1) & 3].y - in[k].y;
        if (!(x * x + y * y >= NAPA_MIN_SIDE_PX * NAPA_MIN_SIDE_PX)) return 0;
    }
    /* Two calls, so each inlined copy of fit_sides_impl is specialised for its pass. */
    if (coarse)
        return fit_sides_impl(im, in, out, r_out, r_in, min_edge, FIT_INITIAL_COARSE, INITIAL_SIDE_POINTS, width, NULL,
                              cells, NULL, NULL, NULL, NULL, NULL, frame_sides, NULL, clipped_seed);
    return fit_sides_impl(im, in, out, r_out, r_in, min_edge, FIT_INITIAL, INITIAL_SIDE_POINTS, width, NULL,
                          cells, NULL, NULL, NULL, NULL, NULL, frame_sides, NULL, clipped_seed);
}

/* fit_sides with the alternatives the final fit weighs. est_lens / est_ok: near the frame and without a calibrated
 * lens, the corners a radial lens estimated from the tag's own bowed sides would give (shared_lens_quad), and whether
 * one was found; a non-NULL est_lens needs est_ok and curved too. Ordinary tags keep centred compile-time NULL so its
 * stack arrays stay off the hot pass; small and undersized tags call fit_sides_alternate_centred to also capture each
 * profile's pre-crossing centre-of-mass sides. */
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

/* The sides fitted against the midpoint of separately fitted black and white light planes, instead of the one whose
 * slope follows the white ring. */
static NAPA_NOINLINE int fit_independent_alternate(const image_view *im, const vec2 in[4], vec2 alternate[4],
                         double reach, int min_edge, double cells, const edge_levels *levels) {
    edge_levels independent = *levels;
    memcpy(independent.midpoint, levels->independent_midpoint, sizeof independent.midpoint);
    independent.model_pending = 0;
    vec2 ordinary[4];
    double width = 0;
    return fit_sides_alternate(im, in, ordinary, reach, reach, min_edge, NAPA_FINAL_POINTS,
                              &width, &independent, cells, alternate, NULL, NULL, NULL, NULL, NULL);
}
