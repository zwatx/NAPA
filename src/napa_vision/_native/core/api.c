/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

/* OpenCV BGR-to-gray weights in Q15 fixed point (sum = 32768). */
#define NAPA_GRAY_B 3735u
#define NAPA_GRAY_G 19235u
#define NAPA_GRAY_R 9798u
typedef char napa_gray_split_check[(NAPA_GRAY_B == 128u * 29u + 23u &&
                                    NAPA_GRAY_G == 128u * 150u + 35u &&
                                    NAPA_GRAY_R == 128u * 76u + 70u) ? 1 : -1];

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    int width, height, stride, dst_stride, pixel_bytes, colour, chunks, ssse3;
} gray_job;

#ifdef NAPA_SSSE3_DISPATCH
NAPA_TARGET("ssse3")
static NAPA_NOINLINE void gray_rows_ssse3(const gray_job *job, int y0, int y1) {
    const int w = job->width, step = job->pixel_bytes;
    const __m128i w_bg = _mm_setr_epi16((short)NAPA_GRAY_B, (short)NAPA_GRAY_G, (short)NAPA_GRAY_B, (short)NAPA_GRAY_G,
                                        (short)NAPA_GRAY_B, (short)NAPA_GRAY_G, (short)NAPA_GRAY_B, (short)NAPA_GRAY_G);
    const __m128i w_r = _mm_setr_epi16((short)NAPA_GRAY_R, 0, (short)NAPA_GRAY_R, 0, (short)NAPA_GRAY_R, 0,
                                       (short)NAPA_GRAY_R, 0);
    const __m128i rnd = _mm_set1_epi32(16384);
    const __m128i bg3 = _mm_setr_epi8(0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1);
    const __m128i r3 = _mm_setr_epi8(2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1);
    const __m128i bg4 = _mm_setr_epi8(0, -1, 1, -1, 4, -1, 5, -1, 8, -1, 9, -1, 12, -1, 13, -1);
    const __m128i r4 = _mm_setr_epi8(2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1, -1);
    const __m128i p2 = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i p4 = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const int safe_end = step == 3 ? w - 2 : w - 1;
    for (int y = y0; y < y1; y++) {
        const uint8_t *s = job->src + (size_t)y * job->stride;
        uint8_t *d = job->dst + (size_t)y * job->dst_stride;
        int x = 0;
        if (!job->colour) {
            if (step == 1) {
                memmove(d, s, (size_t)w); /* a caller may convert in place */
                continue;
            }
            if (step == 2) {
                for (; x + 16 <= safe_end; x += 16) {
                    const __m128i a = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(s + 2 * x)), p2);
                    const __m128i b = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(s + 2 * x + 16)), p2);
                    _mm_storeu_si128((__m128i *)(d + x), _mm_unpacklo_epi64(a, b));
                }
            } else if (step == 4) {
                for (; x + 16 <= safe_end; x += 16) {
                    const __m128i a = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(s + 4 * x)), p4);
                    const __m128i b = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(s + 4 * x + 16)), p4);
                    const __m128i c = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(s + 4 * x + 32)), p4);
                    const __m128i e = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(s + 4 * x + 48)), p4);
                    _mm_storeu_si128((__m128i *)(d + x), _mm_unpacklo_epi64(_mm_unpacklo_epi32(a, b), _mm_unpacklo_epi32(c, e)));
                }
            }
            for (; x < w; x++) d[x] = s[(size_t)x * step];
            continue;
        }
        const __m128i sh_bg = step == 3 ? bg3 : bg4;
        const __m128i sh_r = step == 3 ? r3 : r4;
        for (; x + 8 <= safe_end; x += 8) {
            const __m128i v0 = _mm_loadu_si128((const __m128i *)(s + (size_t)x * step));
            const __m128i v1 = _mm_loadu_si128((const __m128i *)(s + (size_t)(x + 4) * step));
            const __m128i g0 = _mm_srli_epi32(
                _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_shuffle_epi8(v0, sh_bg), w_bg),
                                            _mm_madd_epi16(_mm_shuffle_epi8(v0, sh_r), w_r)), rnd), 15);
            const __m128i g1 = _mm_srli_epi32(
                _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_shuffle_epi8(v1, sh_bg), w_bg),
                                            _mm_madd_epi16(_mm_shuffle_epi8(v1, sh_r), w_r)), rnd), 15);
            const __m128i packed = _mm_packus_epi16(_mm_packs_epi32(g0, g1), _mm_setzero_si128());
            _mm_storel_epi64((__m128i *)(d + x), packed);
        }
        for (; x < w; x++) {
            const uint8_t *p = s + (size_t)x * step;
            d[x] = (uint8_t)((p[0] * NAPA_GRAY_B + p[1] * NAPA_GRAY_G + p[2] * NAPA_GRAY_R + 16384u) >> 15);
        }
    }
}
#endif

static void gray_rows(void *arg, int k, int worker) {
    (void)worker;
    const gray_job *job = (const gray_job *)arg;
    const int y0 = (int)((long long)job->height * k / job->chunks), y1 = (int)((long long)job->height * (k + 1) / job->chunks);
#ifdef NAPA_SSSE3_DISPATCH
    if (job->ssse3) {
        gray_rows_ssse3(job, y0, y1);
        return;
    }
#endif
    const int w = job->width, step = job->pixel_bytes;
#ifdef NAPA_NEON
    /* Leave the last pixel scalar: a strided view may end before pixel_bytes on the final pixel. */
    const int vector_end = w - 1;
#endif
    for (int y = y0; y < y1; y++) {
        const uint8_t *s = job->src + (size_t)y * job->stride;
        uint8_t *d = job->dst + (size_t)y * job->dst_stride;
        int x = 0;
        if (!job->colour) {
            if (step == 1) {
                memmove(d, s, (size_t)w); /* a caller may convert in place */
                continue;
            }
#ifdef NAPA_NEON
            if (step == 2)
                for (; x + 16 <= vector_end; x += 16) vst1q_u8(d + x, vld2q_u8(s + 2 * x).val[0]);
            else if (step == 3)
                for (; x + 16 <= vector_end; x += 16) vst1q_u8(d + x, vld3q_u8(s + 3 * x).val[0]);
            else if (step == 4)
                for (; x + 16 <= vector_end; x += 16) vst1q_u8(d + x, vld4q_u8(s + 4 * x).val[0]);
#endif
            for (; x < w; x++) d[x] = s[(size_t)x * step];
            continue;
        }
#ifdef NAPA_NEON
        /* Exact Q15 split: (3735, 19235, 9798) = 128*(29, 150, 76) + (23, 35, 70).
         * H + (L >> 7) <= 255*255 + 255 = 65280 fits in uint16_t, and vrshrn_n_u16(..., 8)
         * computes (H + (L >> 7) + 128) >> 8 == (128*H + L + 16384) >> 15 with zero rounding error. */
        const uint8x8_t w_bh = vdup_n_u8(29), w_gh = vdup_n_u8(150), w_rh = vdup_n_u8(76);
        const uint8x8_t w_bl = vdup_n_u8(23), w_gl = vdup_n_u8(35), w_rl = vdup_n_u8(70);
#ifdef NAPA_NEON64
        const uint8x16_t q_bh = vdupq_n_u8(29), q_gh = vdupq_n_u8(150), q_rh = vdupq_n_u8(76);
        const uint8x16_t q_bl = vdupq_n_u8(23), q_gl = vdupq_n_u8(35), q_rl = vdupq_n_u8(70);
#endif
        for (; x + 16 <= vector_end; x += 16) {
            uint8x16_t b, g, r;
            if (step == 3) {
                uint8x16x3_t p = vld3q_u8(s + 3 * x);
                b = p.val[0], g = p.val[1], r = p.val[2];
            } else {
                uint8x16x4_t p = vld4q_u8(s + 4 * x);
                b = p.val[0], g = p.val[1], r = p.val[2];
            }
            const uint8x8_t b0 = vget_low_u8(b), g0 = vget_low_u8(g), r0 = vget_low_u8(r);
            uint16x8_t h0 = vmull_u8(g0, w_gh);
            h0 = vmlal_u8(h0, r0, w_rh);
            h0 = vmlal_u8(h0, b0, w_bh);
            uint16x8_t l0 = vmull_u8(r0, w_rl);
            l0 = vmlal_u8(l0, g0, w_gl);
            l0 = vmlal_u8(l0, b0, w_bl);
            h0 = vsraq_n_u16(h0, l0, 7);
#ifdef NAPA_NEON64
            uint16x8_t h1 = vmull_high_u8(g, q_gh);
            h1 = vmlal_high_u8(h1, r, q_rh);
            h1 = vmlal_high_u8(h1, b, q_bh);
            uint16x8_t l1 = vmull_high_u8(r, q_rl);
            l1 = vmlal_high_u8(l1, g, q_gl);
            l1 = vmlal_high_u8(l1, b, q_bl);
            h1 = vsraq_n_u16(h1, l1, 7);
            vst1q_u8(d + x, vrshrn_high_n_u16(vrshrn_n_u16(h0, 8), h1, 8));
#else
            const uint8x8_t b1 = vget_high_u8(b), g1 = vget_high_u8(g), r1 = vget_high_u8(r);
            uint16x8_t h1 = vmull_u8(g1, w_gh);
            h1 = vmlal_u8(h1, r1, w_rh);
            h1 = vmlal_u8(h1, b1, w_bh);
            uint16x8_t l1 = vmull_u8(r1, w_rl);
            l1 = vmlal_u8(l1, g1, w_gl);
            l1 = vmlal_u8(l1, b1, w_bl);
            h1 = vsraq_n_u16(h1, l1, 7);
            vst1q_u8(d + x, vcombine_u8(vrshrn_n_u16(h0, 8), vrshrn_n_u16(h1, 8)));
#endif
        }
#endif
        for (; x < w; x++) {
            const uint8_t *p = s + (size_t)x * step;
            d[x] = (uint8_t)((p[0] * NAPA_GRAY_B + p[1] * NAPA_GRAY_G + p[2] * NAPA_GRAY_R + 16384u) >> 15);
        }
    }
}

int napa_gray_from_pixels(napa_detector *det, const uint8_t *src, int width, int height, int stride, int pixel_bytes,
                          int colour, uint8_t *dst, int dst_stride) {
    if (src == NULL || dst == NULL || width < 1 || height < 1 || width > NAPA_MAX_SIDE || height > NAPA_MAX_SIDE) return -1;
    if (pixel_bytes < 1 || pixel_bytes > 4 || (colour != 0 && colour != 1) || (colour && pixel_bytes < 3) ||
        dst_stride < width) return -1;
    if (stride < (width - 1) * pixel_bytes + (colour ? 3 : 1)) return -1;
    const size_t pixels = (size_t)width * height;
    napa_pool *pool = colour && det != NULL ? pool_for(det, pixels) : NULL;
    int max_t = pool ? det->threads : 1;
    const size_t ws = pixels * (size_t)(pixel_bytes + 1);
    const int probe = pool != NULL && det->threads > 2 && ws >= NAPA_BW_MIN_BYTES;
    if (probe) max_t = bw_pick_threads(det->threads, &det->gray_bw, 2);
    int chunks = max_t > 1 ? max_t * 2 : 1;
    gray_job job = {src, dst, width, height, stride, dst_stride, pixel_bytes, colour != 0, chunks, det != NULL && det->ssse3};
    const uint64_t t0 = (probe && det->gray_bw.state != 2) ? napa_mono_ns() : 0;
    pool_run_max(chunks > 1 ? pool : NULL, gray_rows, &job, chunks, max_t);
    if (t0) bw_record(&det->gray_bw, (uint64_t)ws, napa_mono_ns() - t0, 2, 3, 1.02, 2, 0);
    return 0;
}

int napa_set_threads(napa_detector *det, int threads) {
    if (det == NULL || threads < 1 || threads > NAPA_MAX_THREADS) return -1;
    if (threads == det->threads) return 0;
    napa_pool *pool = NULL;
    napa_detector *workers = NULL;
    if (threads > 1 && ((pool = pool_create(threads - 1)) == NULL || (workers = new_workers(det, threads - 1)) == NULL)) {
        pool_destroy(pool);
        return -2;
    }
    pool_destroy(det->pool);
    free_workers(det);
    det->pool = pool, det->threads = threads;
    det->workers = workers, det->worker_count = threads - 1;
    det->rake_cap = 0, det->rake_cool = 0, det->rake_low = 0;
    memset(&det->gray_bw, 0, sizeof det->gray_bw);
    memset(&det->place_bw, 0, sizeof det->place_bw);
    return 0;
}

int napa_set_tag_shape(napa_detector *det, int shape) {
    if (det == NULL || (shape != 0 && shape != NAPA_TAG_SHAPE_TALL && shape != NAPA_TAG_SHAPE_WIDE)) return -1;
    det->tag_shape = shape;
    return 0;
}

int napa_set_fast_lens_guide(napa_detector *det, int on) {
    if (det == NULL || (on != 0 && on != 1)) return -1;
    det->fast_lens_guide = on;
    return 0;
}

int napa_set_regrow_small_tags(napa_detector *det, int on) {
    if (det == NULL || (on != 0 && on != 1)) return -1;
    det->regrow_small_tags = on;
    return 0;
}

int napa_set_work_budget(napa_detector *det, int failures) {
    if (det == NULL || (failures != 0 && (failures < NAPA_MIN_WORK_BUDGET || failures > NAPA_MAX_WORK_BUDGET ||
                                          !det->fam.is_tag36h11))) return -1;
    det->work_budget = failures;
    return 0;
}

int napa_work_budget_cut(const napa_detector *det) { return det == NULL ? -1 : det->budget_cut; }

int napa_set_fine_search(napa_detector *det, int on) {
    if (det == NULL || (on != 0 && on != 1)) return -1;
    det->fine.on = on;
    return 0;
}

int napa_set_camera_gamma(napa_detector *det, double gamma) {
    if (det == NULL || !isfinite(gamma) || gamma < 1 || gamma > 4 || !det->fam.is_tag36h11) return -1;
    det->has_camera_gamma = gamma > 1;
    for (int v = 0; v < 256; v++)
        det->linearize[v] = (uint8_t)(255.0 * portable_exp(gamma * portable_log(v / 255.0)) + 0.5);
    return 0;
}

int napa_set_lens(napa_detector *det, int model, const double *intrinsics, const double *coefficients, int count) {
    if (det == NULL) return -1;
    if (model == NAPA_LENS_NONE) {
        memset(&det->lens, 0, sizeof det->lens);
        return 0;
    }
    if ((model != NAPA_LENS_BROWN_CONRADY && model != NAPA_LENS_FISHEYE) || intrinsics == NULL || coefficients == NULL) return -1;
    if (model == NAPA_LENS_FISHEYE ? count != 4 : count != 4 && count != 5 && count != 8 && count != 12 && count != 14) return -1;
    for (int i = 0; i < 5; i++)
        if (!isfinite(intrinsics[i])) return -1;
    for (int i = 0; i < count; i++)
        if (!isfinite(coefficients[i]) || fabs(coefficients[i]) > 1e6) return -1;
    if (!(intrinsics[0] > 0) || !(intrinsics[1] > 0) || (count == 14 && (coefficients[12] != 0 || coefficients[13] != 0))) return -1;
    napa_lens L;
    memset(&L, 0, sizeof L);
    L.model = model, L.fx = intrinsics[0], L.fy = intrinsics[1], L.cx = intrinsics[2], L.cy = intrinsics[3];
    L.skew = model == NAPA_LENS_FISHEYE ? intrinsics[4] : 0;
    for (int i = 0; i < count && i < 12; i++) L.k[i] = coefficients[i];
    L.rational = L.k[5] != 0 || L.k[6] != 0 || L.k[7] != 0;
    L.prism = L.k[8] != 0 || L.k[9] != 0 || L.k[10] != 0 || L.k[11] != 0;
    memset(&det->lens_cache, 0, sizeof det->lens_cache);
    L.memo = &det->lens_cache;
    det->lens = L;
    return 0;
}

int napa_border_bias_cells(napa_detector *det, const uint8_t *img, int width, int height, int stride, const napa_params *params,
                           const double corners[8], double *bias_cells, double *edge_cells) {
    if (det == NULL || img == NULL || corners == NULL || bias_cells == NULL || !params_valid(params) ||
        width < 2 || height < 2 || width > NAPA_MAX_SIDE || height > NAPA_MAX_SIDE || stride < width) return -1;
    for (int k = 0; k < 8; k++)
        if (!isfinite(corners[k])) return -1;
    const image_view view = {img, width, height, stride, det->fam.f->reversed, NULL, det->ssse3, det->sse41, det->avx2, 0, 0, 0, 0};
    vec2 q[4];
    double delta = NAN, disagreement = 0, thin_cell;
    for (int k = 0; k < 4; k++) q[k].x = corners[2 * k], q[k].y = corners[2 * k + 1];
    wind_positive(q);
    const double side = mean_side(q);
    const double cell = side / det->fam.width;
    if (!(cell > 0 && isfinite(cell))) return 1;
    edge_levels levels;
    napa_detection unused;
    levels.black = 255, levels.white = 0;
    decode_quad(det, &view, q, params, 0, &unused, NULL, &levels, NULL);
    if (!(levels.black < levels.white)) return 1;
    border_bias(&det->fam, &view, q, levels.black, levels.white, &delta, &disagreement, &thin_cell);
    if (!isfinite(delta)) return 1;
    *bias_cells = delta / cell;
    if (edge_cells != NULL) {
        vec2 fitted[4];
        double edge_w = 0, reach = 0.75 * cell + 1.0;
        *edge_cells = fit_sides(&view, q, fitted, reach, reach, params->min_contrast, 8, &edge_w, NULL, det->fam.width, NULL) && edge_w > 0
                          ? edge_w / cell : NAN;
    }
    return 0;
}

static int recovery_duplicate(const napa_detection *out, int n, const napa_detection *d) {
    vec2 q[4], center;
    double aspect, side;
    if (!detection_quad(d, q)) return 1;
    recovery_geometry(q, &aspect, &side, &center);
    const double area = convex_area(q);
    for (int i = 0; i < n; i++) {
        vec2 other[4], other_center;
        if (!detection_quad(&out[i], other)) continue;
        recovery_geometry(other, &aspect, &side, &other_center);
        const double dx = center.x - other_center.x, dy = center.y - other_center.y;
        if (d->id == out[i].id && dx * dx + dy * dy <= 4) return 1;
        const double other_area = convex_area(other);
        if (quad_intersection(q, other) >= 0.5 * (area < other_area ? area : other_area)) return 1;
    }
    return 0;
}

enum { LATTICE_ROUNDS = 8, LATTICE_GRID_BUCKETS = 512, LATTICE_GRID_MASK = 511 };
#define LATTICE_TINY_MAX_SIDE 24.0
#define LATTICE_MAX_SIDE 256.0

typedef struct {
    double H[9], side;
    vec2 center;
    int tiny;
} lattice_site;

static int lattice_site_of(const napa_detection *d, lattice_site *a, double max_side) {
    vec2 q[4];
    if (!detection_quad(d, q)) return 0;
    a->side = mean_side(q);
    square_to_quad(q, a->H);
    a->center = project(a->H, 0.5, 0.5);
    a->tiny = a->side < max_side;
    return 1;
}

static int unit_coords(const double H[9], vec2 p, double *u, double *v) {
    const double w = (H[3] * H[7] - H[4] * H[6]) * p.x + (H[1] * H[6] - H[0] * H[7]) * p.y + H[0] * H[4] - H[1] * H[3];
    if (!(fabs(w) > 1e-12)) return 0;
    *u = ((H[4] * H[8] - H[5] * H[7]) * p.x + (H[2] * H[7] - H[1] * H[8]) * p.y + H[1] * H[5] - H[2] * H[4]) / w;
    *v = ((H[5] * H[6] - H[3] * H[8]) * p.x + (H[0] * H[8] - H[2] * H[6]) * p.y + H[2] * H[3] - H[0] * H[5]) / w;
    return 1;
}

/* 19*dx + 3*dy stays non-zero and distinct mod 512 for |dx|,|dy| <= 2. */
static inline unsigned lattice_cell_hash(int gx, int gy) {
    return ((unsigned)gx * 19u + (unsigned)gy * 3u) & LATTICE_GRID_MASK;
}

static inline int lattice_cell_coord(double x, double inv_cell) {
    const double scaled = x * inv_cell;
    const int i = (int)scaled;
    return scaled < (double)i ? i - 1 : i;
}

typedef struct {
    int head[LATTICE_GRID_BUCKETS];
    int *next;
    double cell, inv_cell;
} lattice_grid;

static void lattice_grid_init(lattice_grid *g, int *next, double cell) {
    memset(g->head, -1, sizeof g->head);
    g->next = next;
    g->cell = cell;
    g->inv_cell = 1.0 / cell;
}

static inline void lattice_grid_add(lattice_grid *g, int idx, vec2 c) {
    const unsigned b = lattice_cell_hash(lattice_cell_coord(c.x, g->inv_cell), lattice_cell_coord(c.y, g->inv_cell));
    g->next[idx] = g->head[b];
    g->head[b] = idx;
}

static inline int lattice_record_gap(const lattice_site *a, const lattice_site *b, double *gaps, int *count, int cap) {
    double u, v;
    if (!b->tiny || fabs(b->center.x - a->center.x) + fabs(b->center.y - a->center.y) > 2.5 * a->side ||
        b->side < 0.8 * a->side || b->side > 1.25 * a->side || !unit_coords(a->H, b->center, &u, &v))
        return 0;
    u = fabs(u - 0.5), v = fabs(v - 0.5);
    const double along = u > v ? u : v, across = u > v ? v : u;
    if (along > 1.05 && along < 1.8 && across < 0.1 * along) {
        if (*count == cap) return -1;
        gaps[(*count)++] = along;
        return 1;
    }
    return 0;
}

static double lattice_pitch(const lattice_site *sites, int n, int *scratch_next) {
    enum { GAPS = 256 };
    double gaps[GAPS];
    int count = 0;
    double max_side = 0;
    for (int i = 0; i < n; i++)
        if (sites[i].tiny && sites[i].side > max_side) max_side = sites[i].side;
    if (!(max_side > 0)) return 0;
    if (n > 24 && scratch_next != NULL) {
        lattice_grid g;
        lattice_grid_init(&g, scratch_next, 2.5 * max_side);
        for (int i = 0; i < n; i++)
            if (sites[i].tiny) lattice_grid_add(&g, i, sites[i].center);
        for (int i = 0; i < n && count < GAPS; i++) {
            const lattice_site *a = &sites[i];
            if (!a->tiny) continue;
            if (GAPS - count < 16) {
                for (int j = 0; j < n && count < GAPS; j++)
                    if (j != i) lattice_record_gap(a, &sites[j], gaps, &count, GAPS);
                continue;
            }
            const int gx = lattice_cell_coord(a->center.x, g.inv_cell);
            const int gy = lattice_cell_coord(a->center.y, g.inv_cell);
            const int saved = count;
            int overflow = 0;
            for (int dy = -1; dy <= 1 && !overflow; dy++)
                for (int dx = -1; dx <= 1 && !overflow; dx++)
                    for (int j = g.head[lattice_cell_hash(gx + dx, gy + dy)]; j >= 0; j = g.next[j])
                        if (j != i && lattice_record_gap(a, &sites[j], gaps, &count, GAPS) < 0) {
                            overflow = 1;
                            break;
                        }
            if (overflow) {
                count = saved;
                for (int j = 0; j < n && count < GAPS; j++)
                    if (j != i) lattice_record_gap(a, &sites[j], gaps, &count, GAPS);
            }
        }
    } else {
        for (int i = 0; i < n && count < GAPS; i++) {
            const lattice_site *a = &sites[i];
            if (!a->tiny) continue;
            for (int j = 0; j < n && count < GAPS; j++)
                if (j != i) lattice_record_gap(a, &sites[j], gaps, &count, GAPS);
        }
    }
    if (count < 4) return 0;
    for (int gap = count / 2; gap > 0; gap /= 2)
        for (int i = gap; i < count; i++) {
            const double t = gaps[i];
            int j = i;
            for (; j >= gap && gaps[j - gap] > t; j -= gap) gaps[j] = gaps[j - gap];
            gaps[j] = t;
        }
    const double pitch = gaps[count / 2];
    int agree = 0;
    for (int i = 0; i < count; i++) agree += fabs(gaps[i] - pitch) < 0.05 * pitch;
    return 2 * agree >= count ? pitch : 0;
}

static int lattice_occupied(const lattice_site *sites, int n, const lattice_grid *sgrid,
                            const vec2 *tried, int ntried, const lattice_grid *tgrid, vec2 c, double side) {
    const double half = 0.5 * side;
    if (sgrid != NULL && half < sgrid->cell) {
        const int gx = lattice_cell_coord(c.x, sgrid->inv_cell);
        const int gy = lattice_cell_coord(c.y, sgrid->inv_cell);
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
                for (int i = sgrid->head[lattice_cell_hash(gx + dx, gy + dy)]; i >= 0; i = sgrid->next[i])
                    if (fabs(sites[i].center.x - c.x) < half && fabs(sites[i].center.y - c.y) < half) return 1;
    } else {
        for (int i = 0; i < n; i++)
            if (fabs(sites[i].center.x - c.x) < half && fabs(sites[i].center.y - c.y) < half) return 1;
    }
    const double tlim = 0.4 * side;
    if (tgrid != NULL && tlim < tgrid->cell) {
        const int gx = lattice_cell_coord(c.x, tgrid->inv_cell);
        const int gy = lattice_cell_coord(c.y, tgrid->inv_cell);
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
                for (int i = tgrid->head[lattice_cell_hash(gx + dx, gy + dy)]; i >= 0; i = tgrid->next[i])
                    if (fabs(tried[i].x - c.x) < tlim && fabs(tried[i].y - c.y) < tlim) return 1;
    } else {
        for (int i = 0; i < ntried; i++)
            if (fabs(tried[i].x - c.x) < tlim && fabs(tried[i].y - c.y) < tlim) return 1;
    }
    return 0;
}

static int lattice_site_quiet_pass(const image_view *view, const double H[9], double du, double dv, int min_contrast) {
    static const double bu[16] = {.25, .25, .75, .75, 1.08, .92, 1.08, .92,
                                  .25, .25, .75, .75, -.08, .08, -.08, .08};
    static const double bv[16] = {-.08, .08, -.08, .08, .25, .25, .75, .75,
                                  1.08, .92, 1.08, .92, .25, .25, .75, .75};
    double u[16], v[16], values[16];
    for (int i = 0; i < 16; i++) u[i] = bu[i] + du, v[i] = bv[i] + dv;
    sample_points(view, H, u, v, 16, values);
    int good = 0;
    const double thresh = min_contrast * QUIET_SIDE_SHARE;
    for (int k = 0; k < 4; k++)
        good += (values[4 * k] - values[4 * k + 1]) + (values[4 * k + 2] - values[4 * k + 3]) >= thresh;
    return good >= 3;
}

static int lattice_corners_in_frame(const napa_detection *d, const image_view *view) {
    for (int k = 0; k < 4; k++) {
        const double x = d->corners[2 * k], y = d->corners[2 * k + 1];
        if (!(x >= 0 && y >= 0 && x <= view->w - 1 && y <= view->h - 1)) return 0;
    }
    return 1;
}

typedef struct {
    int site_idx;
    double du, dv, side;
    vec2 site;
    candidate_outcome result;
    lattice_site found;
    int status;
} lattice_work;

typedef struct {
    napa_detector *det;
    const image_view *view;
    const napa_params *params;
    const decode_policy *policy;
    double max_side;
    const lattice_site *sites;
    lattice_work *work;
} lattice_job;

static void lattice_eval_job(void *arg, int index, int worker) {
    const lattice_job *job = (const lattice_job *)arg;
    lattice_work *w = &job->work[index];
    const double *H = job->sites[w->site_idx].H;
    w->status = 0;
    vec2 rough[4];
    rough[0] = project(H, w->du, w->dv), rough[1] = project(H, 1 + w->du, w->dv);
    rough[2] = project(H, 1 + w->du, 1 + w->dv), rough[3] = project(H, w->du, 1 + w->dv);
    candidate_fit fit;
    const double outer_r = 0.15 * w->side > 2.5 ? 0.15 * w->side : 2.5;
    const double inner_r = 0.10 * w->side > 1.5 ? 0.10 * w->side : 1.5;
    fit.edge_w = 0, fit.frame_sides = 0, fit.reach = outer_r;
    if (!fit_initial_sides(job->view, rough, fit.fine, outer_r, inner_r, job->params->min_contrast, &fit.edge_w,
                           job->det->fam.cells, &fit.frame_sides, 0, 0)) return;
    napa_detector *td = thread_detector(job->det, worker);
    if (decode_and_refine(td, job->view, job->policy, &fit, rough, 0, &w->result) < 0) {
        w->status = -2;
        return;
    }
    if (!w->result.decoded || w->result.refined != REFINE_ACCEPTED) return;
    const int one_bit = w->result.d.hamming <= 1 ||
        (w->result.weighed && fit.early.hamming <= 1 && fit.early.id == w->result.d.id);
    if (!one_bit || !lattice_site_of(&w->result.d, &w->found, job->max_side) || w->found.side < 0.8 * w->side ||
        w->found.side > 1.25 * w->side || fabs(w->found.center.x - w->site.x) > 0.25 * w->side ||
        fabs(w->found.center.y - w->site.y) > 0.25 * w->side ||
        (w->side >= LATTICE_TINY_MAX_SIDE && !lattice_corners_in_frame(&w->result.d, job->view))) return;
    w->status = 1;
}

static int lattice_recover(napa_detector *det, const image_view *view, const napa_params *params,
                           napa_detection *out, int n, int max_out, int soft, int generalized) {
    const double max_side = generalized ? LATTICE_MAX_SIDE : LATTICE_TINY_MAX_SIDE;
    int tiny = 0;
    for (int i = 0; i < n; i++) {
        vec2 q[4];
        tiny += detection_quad(&out[i], q) && mean_side(q) < max_side;
    }
    if (tiny < 3) return n;
    lattice_site stack_sites[32];
    lattice_site *sites = n <= 32 ? stack_sites : (lattice_site *)malloc((size_t)n * sizeof *sites);
    int *pitch_next = n > 24 ? (int *)malloc((size_t)n * sizeof *pitch_next) : NULL;
    if (sites == NULL || (n > 24 && pitch_next == NULL)) {
        if (sites != stack_sites) free(sites);
        free(pitch_next);
        return -2;
    }
    int nsites = 0, ntried = 0;
    for (int i = 0; i < n; i++) nsites += lattice_site_of(&out[i], &sites[nsites], max_side);
    const double pitch = lattice_pitch(sites, nsites, pitch_next);
    free(pitch_next);
    if (pitch == 0) {
        if (sites != stack_sites) free(sites);
        return n;
    }
    double occ_cell = 0;
    for (int i = 0; i < nsites; i++)
        if (sites[i].side > occ_cell) occ_cell = sites[i].side;
    const int use_grid = nsites > 16 && occ_cell > 0;
    const size_t max_sites = (size_t)max_out;
    const size_t tried_limit = (size_t)max_out > (size_t)INT_MAX / 4 ? (size_t)INT_MAX : (size_t)4 * (size_t)max_out;
    size_t sites_cap = (size_t)nsites > 64 ? (size_t)nsites : 64;
    if (sites_cap > max_sites) sites_cap = max_sites;
    size_t tried_cap = 256;
    if (tried_cap > tried_limit) tried_cap = tried_limit;
    lattice_site *grown;
    if (sites == stack_sites) {
        grown = (lattice_site *)malloc(sites_cap * sizeof *sites);
        if (grown != NULL) memcpy(grown, stack_sites, (size_t)nsites * sizeof *sites);
    } else {
        grown = (lattice_site *)realloc(sites, sites_cap * sizeof *sites);
    }
    vec2 *tried = tried_cap ? (vec2 *)malloc(tried_cap * sizeof *tried) : NULL;
    int *snext = use_grid ? (int *)malloc(sites_cap * sizeof *snext) : NULL;
    int *tnext = use_grid && tried_cap ? (int *)malloc(tried_cap * sizeof *tnext) : NULL;
    if (grown == NULL || (tried_cap && tried == NULL) || (use_grid && (snext == NULL || (tried_cap && tnext == NULL)))) {
        if (grown != NULL) free(grown);
        else if (sites != stack_sites) free(sites);
        free(tried), free(snext), free(tnext);
        return -2;
    }
    sites = grown;
    lattice_grid sgrid, tgrid;
    if (use_grid) {
        lattice_grid_init(&sgrid, snext, 1.5 * occ_cell);
        lattice_grid_init(&tgrid, tnext, 1.5 * occ_cell);
        for (int i = 0; i < nsites; i++) lattice_grid_add(&sgrid, i, sites[i].center);
    }
    const decode_policy policy = {params, params, 0, 0, -1};
    const int parallel = det->pool != NULL && !view->lens && can_decode_ahead(det);
    /* Not on the stack: an entry holds a whole outcome, and refining a site needs most of a small thread stack. */
    lattice_work *work = NULL;
    int work_cap = 0;
    for (int round = 0, first = 0; round < LATTICE_ROUNDS && n < max_out; round++) {
        const int last = nsites;
        int nwork = 0;
        for (int a = first; a < last; a++) {
            if (!sites[a].tiny) continue;
            const double *H = sites[a].H, side = sites[a].side;
            for (int dir = 0; dir < 4; dir++) {
                const double du = dir == 0 ? pitch : dir == 1 ? -pitch : 0, dv = dir == 2 ? pitch : dir == 3 ? -pitch : 0;
                const vec2 site = project(H, 0.5 + du, 0.5 + dv);
                if (!(site.x >= 0 && site.y >= 0 && site.x <= view->w - 1 && site.y <= view->h - 1) ||
                    lattice_occupied(sites, nsites, use_grid ? &sgrid : NULL,
                                     tried, ntried, use_grid ? &tgrid : NULL, site, side) ||
                    (size_t)ntried >= tried_limit) continue;
                if ((size_t)ntried == tried_cap) {
                    const size_t next_cap = tried_cap <= tried_limit / 2 ? 2 * tried_cap : tried_limit;
                    vec2 *nt = (vec2 *)realloc(tried, next_cap * sizeof *nt);
                    if (nt == NULL) {
                        free(work), free(sites), free(tried), free(snext), free(tnext);
                        return -2;
                    }
                    tried = nt;
                    if (use_grid) {
                        int *nn = (int *)realloc(tnext, next_cap * sizeof *nn);
                        if (nn == NULL) {
                            free(work), free(sites), free(tried), free(snext), free(tnext);
                            return -2;
                        }
                        tnext = nn;
                        tgrid.next = tnext;
                    }
                    tried_cap = next_cap;
                }
                if (use_grid) lattice_grid_add(&tgrid, ntried, site);
                tried[ntried++] = site;
                if (side >= 20.0 && !lattice_site_quiet_pass(view, H, du, dv, params->min_contrast)) continue;
                if (nwork == work_cap) {
                    const int next_cap = work_cap ? 2 * work_cap : 64;
                    lattice_work *nw = (lattice_work *)realloc(work, (size_t)next_cap * sizeof *nw);
                    if (nw == NULL) {
                        free(work), free(sites), free(tried), free(snext), free(tnext);
                        return -2;
                    }
                    work = nw;
                    work_cap = next_cap;
                }
                work[nwork].site_idx = a;
                work[nwork].du = du, work[nwork].dv = dv, work[nwork].side = side;
                work[nwork].site = site;
                work[nwork].status = 0;
                nwork++;
            }
        }
        if (nwork == 0) break;
        lattice_job job = {det, view, params, &policy, max_side, sites, work};
        if (parallel && nwork >= 4) {
            prepare_workers(det);
            pool_run(det->pool, lattice_eval_job, &job, nwork);
        } else {
            for (int i = 0; i < nwork; i++) lattice_eval_job(&job, i, 0);
        }
        for (int i = 0; i < nwork; i++) {
            if (work[i].status < 0) {
                free(work), free(sites), free(tried), free(snext), free(tnext);
                return -2;
            }
        }
        for (int i = 0; i < nwork && n < max_out; i++) {
            if (work[i].status == 0) continue;
            if (recovery_duplicate(out, n, &work[i].result.d)) continue;
            if (!save_center(&det->out_centers, &det->out_center_capacity, n, &work[i].result.d) ||
                (soft && !keep_soft_replaceable(det, &work[i].result.d)) ||
                !note_placed(det, &work[i].result, NAPA_NOISE_ORDINARY_PX)) {
                free(work), free(sites), free(tried), free(snext), free(tnext);
                return -2;
            }
            if ((size_t)nsites == sites_cap) {
                const size_t next_cap = sites_cap <= max_sites / 2 ? 2 * sites_cap : max_sites;
                lattice_site *ns = (lattice_site *)realloc(sites, next_cap * sizeof *ns);
                if (ns == NULL) {
                    free(work), free(sites), free(tried), free(snext), free(tnext);
                    return -2;
                }
                sites = ns;
                if (use_grid) {
                    int *nn = (int *)realloc(snext, next_cap * sizeof *nn);
                    if (nn == NULL) {
                        free(work), free(sites), free(tried), free(snext), free(tnext);
                        return -2;
                    }
                    snext = nn;
                    sgrid.next = snext;
                }
                sites_cap = next_cap;
            }
            out[n++] = work[i].result.d;
            if (use_grid) lattice_grid_add(&sgrid, nsites, work[i].found.center);
            sites[nsites++] = work[i].found;
        }
        if (nsites == last) break;
        first = last;
    }
    free(work), free(sites), free(tried), free(snext), free(tnext);
    return n;
}

static int gamma_fallback_pass(napa_detector *det, const image_view *view, const napa_params *params,
                               napa_detection *out, int n, int max_out) {
    if (n < 0 || n >= max_out) return n;
    const int soft = det->soft_capturing;
    det->soft_capturing = 0;
    lens_memo ordinary_lens;
    if (view->lens) ordinary_lens = det->lens_cache;
    for (size_t i = 0; i < det->blurred_count && n >= 0 && n < max_out; i++) {
        const blurred_fit *saved = &det->blurred_fits[i];
        const decode_policy policy = {params, params, 0, saved->piece, -1};
        candidate_fit fit;
        load_fit_geometry(&fit, &saved->fit);
        const int decoded = decode_initial_candidate(det, view, &policy, &fit, saved->fit.fine, 0);
        if (decoded < 0) n = -2;
        if (decoded <= 0 || fit.early.hamming > params->max_hamming || recovery_duplicate(out, n, &fit.early)) continue;
        napa_detection d;
        const refinement_result refined = refine_gamma_fallback(det, view, &policy, &fit, &d);
        if (refined == REFINE_NO_MEMORY) n = -2;
        if (refined != REFINE_ACCEPTED || (saved->piece && d.hamming > det->fam.piece_hamming) ||
            recovery_duplicate(out, n, &d)) continue;
        if (save_center(&det->out_centers, &det->out_center_capacity, n, &d)) out[n++] = d;
        else n = -2;
    }
    det->soft_capturing = soft;
    if (view->lens) det->lens_cache = ordinary_lens;
    return n;
}

typedef struct {
    int out_idx;
    const edge_fit_spec *spec;
    double weight;
} edge_fit_match;

typedef struct {
    napa_detector *det;
    const image_view *view;
    napa_detection *out;
    const edge_fit_match *matches;
    int failed;
} edge_fit_job;

static int fit_tag_edges_one(napa_detector *det, const image_view *base_view, const edge_fit_spec *spec,
                             napa_detection *slot, double *noise_px) {
    image_view v = *base_view;
    napa_lens lin_lens;
    const int ox = spec->linear ? spec->lin_box[0] : 0, oy = spec->linear ? spec->lin_box[1] : 0;
    if (spec->linear) {
        const int cw = spec->lin_box[2] - ox + 1, ch = spec->lin_box[3] - oy + 1;
        const size_t need = (size_t)cw * (size_t)ch;
        if (det->linear_capacity < need) {
            uint8_t *buf = (uint8_t *)realloc(det->linear_frame, need);
            if (buf == NULL) return 0;
            det->linear_frame = buf, det->linear_capacity = need;
        }
        map_box(&v, spec->lin_box, det->linearize, det->linear_frame, cw);
        v.frame_w = base_view->frame_w ? base_view->frame_w : base_view->w;
        v.frame_h = base_view->frame_h ? base_view->frame_h : base_view->h;
        v.p = det->linear_frame, v.w = cw, v.h = ch, v.stride = cw;
        v.frame_x += ox, v.frame_y += oy;
        if (base_view->lens != NULL) {
            lin_lens = *base_view->lens;
            lin_lens.cx -= ox, lin_lens.cy -= oy;
            lin_lens.memo = NULL, lin_lens.replay = NULL;
            v.lens = &lin_lens;
        }
    }
    trial_scope trial;
    begin_trial(det, &v, &trial);
    napa_detection e = spec->from;
    memcpy(e.corners, spec->start_corners, sizeof e.corners);
    const decode_policy policy = {&spec->decode_params, &spec->decode_params, 0, 0, -1};
    vec2 fitted[4];
    double noise;
    if (fit_tag_edges(&det->fam, &trial.view, &e, spec->black, spec->white, spec->min_contrast, spec->side_width,
                      spec->curved, &det->edge_tile, fitted, &noise)) {
        int near = 1;
        if (spec->curved) {
            for (int k = 0; k < 4; k++)
                near &= vec_length(fitted[k].x - (spec->from.corners[2 * k] - ox),
                                   fitted[k].y - (spec->from.corners[2 * k + 1] - oy)) <= NAPA_EDGE_MOVE_PX;
        }
        if (near && redecode_no_worse(det, &trial.view, &policy, fitted, 0, &e)) {
            if (spec->linear) {
                for (int k = 0; k < 4; k++) e.corners[2 * k] += ox, e.corners[2 * k + 1] += oy;
            }
            *slot = e;
            if (noise < HUGE_VAL) *noise_px = noise;
        }
    }
    end_trial(det, &trial);
    return 1;
}

static void fit_tag_edges_worker(void *arg, int k, int worker) {
    edge_fit_job *j = (edge_fit_job *)arg;
    napa_detector *wd = thread_detector(j->det, worker);
    const int at = j->matches[k].out_idx;
    if (!fit_tag_edges_one(wd, j->view, j->matches[k].spec, &j->out[at], &j->det->corner_noise[at])) {
        napa_mutex_lock(&j->det->pool->lock);
        j->failed = 1;
        napa_mutex_unlock(&j->det->pool->lock);
    }
}

static double edge_fit_weight(const edge_fit_spec *s) {
    const double *c = s->start_corners;
    const double d0 = vec_length(c[2] - c[0], c[3] - c[1]);
    const double d1 = vec_length(c[4] - c[2], c[5] - c[3]);
    const double side = 0.5 * (d0 + d1);
    /* Wide-edge tags may invoke the whole-tag blur solver; schedule them first to limit tail skew. */
    const double blur_boost = !s->curved && side > 0 && s->side_width > 0.08 * side ? 1e6 : 0.0;
    return blur_boost + side + 8.0 * s->side_width;
}

static int edge_fit_match_desc(const void *a, const void *b) {
    const double wa = ((const edge_fit_match *)a)->weight, wb = ((const edge_fit_match *)b)->weight;
    return (wb > wa) - (wb < wa);
}

static const edge_fit_spec *find_edge_spec(const napa_detector *det, const napa_detection *d) {
    for (int w = 0; w <= det->worker_count; w++) {
        const napa_detector *src = w == 0 ? det : &det->workers[w - 1];
        for (size_t i = 0; i < src->edge_spec_n; i++) {
            const edge_fit_spec *s = &src->edge_specs[i];
            if (s->from.id == d->id && s->from.hamming == d->hamming &&
                !memcmp(s->from.corners, d->corners, sizeof d->corners))
                return s;
        }
    }
    return NULL;
}

static int fit_tag_edges_pass(napa_detector *det, const image_view *view, napa_detection *out, int n) {
    size_t total = det->edge_spec_n;
    for (int w = 0; w < det->worker_count; w++) total += det->workers[w].edge_spec_n;
    if (total == 0) return 1;
    edge_fit_match stack_matches[64];
    edge_fit_match *matches = n <= 64 ? stack_matches : (edge_fit_match *)malloc((size_t)n * sizeof *matches);
    if (matches == NULL) return 0;
    int todo = 0;
    for (int k = 0; k < n; k++) {
        const edge_fit_spec *s = find_edge_spec(det, &out[k]);
        if (s != NULL) matches[todo++] = (edge_fit_match){k, s, 0.0};
    }
    int ok = 1;
    if (todo >= 2 && det->pool != NULL && det->worker_count == det->threads - 1) {
        if (todo > det->threads) {
            for (int k = 0; k < todo; k++) matches[k].weight = edge_fit_weight(matches[k].spec);
            qsort(matches, (size_t)todo, sizeof *matches, edge_fit_match_desc);
        }
        edge_fit_job job = {det, view, out, matches, 0};
        prepare_workers(det);
        pool_run(det->pool, fit_tag_edges_worker, &job, todo);
        ok = !job.failed;
    } else {
        for (int k = 0; k < todo; k++)
            if (!fit_tag_edges_one(det, view, matches[k].spec, &out[matches[k].out_idx],
                                   &det->corner_noise[matches[k].out_idx])) {
                ok = 0;
                break;
            }
    }
    if (matches != stack_matches) free(matches);
    return ok;
}

static int replay_small_candidates(napa_detector *det, const image_view *view, const napa_params *params,
                                   napa_detection *out, int n, int max_out) {
    if (!det->recovery_count || n >= max_out) return n;
    napa_params retry_params = *params;
    retry_params.max_hamming = 2;
    if (retry_params.min_border_cells < 22) retry_params.min_border_cells = 22;
    const decode_policy policy = {params, &retry_params, 0, 0, 2};
    lens_memo ordinary_lens;
    if (view->lens) ordinary_lens = det->lens_cache;
    det->recovery_support = out;
    for (size_t i = 0; i < det->recovery_count && n < max_out; i++) {
        const recovery_fit *saved = &det->recovery_fits[i];
        candidate_fit fit;
        memcpy(fit.fine, saved->fine, sizeof fit.fine);
        fit.reach = saved->reach, fit.edge_w = saved->edge_w, fit.frame_sides = saved->frame_sides;
        const size_t spec_before = det->edge_spec_n;
        candidate_outcome result;
        if (decode_and_refine(det, view, &policy, &fit, saved->fine, 0, &result) < 0) {
            n = -2;
            break;
        }
        if (result.decoded && result.refined == REFINE_ACCEPTED && result.d.hamming <= 2 &&
            !recovery_duplicate(out, n, &result.d)) {
            double noise = NAPA_NOISE_ORDINARY_PX;
            if (det->edge_spec_n > spec_before) {
                /* Re-decode while recovery_support is active so small-tag recovery guards still apply. */
                const edge_fit_spec spec = det->edge_specs[--det->edge_spec_n];
                if (!fit_tag_edges_one(det, view, &spec, &result.placed, &noise)) {
                    n = -2;
                    break;
                }
            }
            if (!note_placed(det, &result, noise)) {
                n = -2;
                break;
            }
            out[n++] = result.d;
        } else {
            det->edge_spec_n = spec_before;
        }
    }
    det->recovery_support = NULL;
    if (view->lens) det->lens_cache = ordinary_lens;
    return n;
}

int napa_detect_options(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                        const napa_params *params, napa_detection *out, int max_out, int recover_shadows,
                        int shadow_min_tag_px, unsigned options) {
    const unsigned known = NAPA_OPTION_SOFT_DECODE | NAPA_OPTION_ALIGN_CORNERS | NAPA_OPTION_RECOVER_SMALL_TAGS |
                           NAPA_OPTION_FIT_TAG_EDGES;
    if (det == NULL) return -1;
    det->corner_noise_n = 0;
    if ((recover_shadows != 0 && recover_shadows != 1) || (options & ~known) != 0 || !det->fam.is_tag36h11) return -1;
    const int soft = (options & NAPA_OPTION_SOFT_DECODE) != 0;
    const int recover_small = (options & NAPA_OPTION_RECOVER_SMALL_TAGS) != 0 &&
        params != NULL && params->max_hamming >= 2 && max_out > 0;
    const int align = (options & NAPA_OPTION_ALIGN_CORNERS) != 0, edges = (options & NAPA_OPTION_FIT_TAG_EDGES) != 0;
    det->align_corners = align, det->fit_tag_edges = edges;
    det->soft_count = 0, det->blocked_count = 0, det->soft_failed = 0, det->soft_capturing = soft;
    det->kept_early_count = 0;
    det->recovery_count = 0, det->recovery_failed = 0, det->recovery_capture = recover_small;
    det->fine.defer = 1;
    int n = recover_shadows ? napa_detect_shadows_configured(det, img, width, height, stride, params, out, max_out, shadow_min_tag_px)
                            : napa_detect(det, img, width, height, stride, params, out, max_out);
    det->soft_capturing = 0, det->recovery_capture = 0, det->align_corners = 0, det->fit_tag_edges = 0;
    const int centred = n;
    const image_view view = {img, width, height, stride, 0, det->lens.model ? &det->lens : NULL,
                             det->ssse3, det->sse41, det->avx2, 0, 0, 0, 0};
    if (n >= 0 && (det->soft_failed || det->recovery_failed)) n = -2;
    if (n >= 0 && soft) {
        n = soft_pass(det, &view, out, n, max_out);
        if (n >= 0) n = blocked_pass(det, &view, params, out, n, max_out);
    }
    if (n >= 0 && recover_small) {
        det->align_corners = align, det->fit_tag_edges = edges;
        n = replay_small_candidates(det, &view, params, out, n, max_out);
        det->align_corners = 0, det->fit_tag_edges = 0;
    }
    det->recovery_support_count = 0;
    det->fine.defer = 0, det->align_corners = align, det->fit_tag_edges = edges;
    n = fine_search_pass(det, img, width, height, stride, params, out, max_out, n, centred);
    det->align_corners = 0, det->fit_tag_edges = 0;
    if (n > 0 && edges) {
        if (det->corner_noise_capacity < (size_t)n) {
            double *noise = (double *)grown(det->corner_noise, &det->corner_noise_capacity, (size_t)n, sizeof *noise);
            if (noise == NULL) return -2;
            det->corner_noise = noise;
        }
        for (int k = 0; k < n; k++) {
            const placed_read *p = find_placed(det, &out[k]); /* small-tag recovery has already fitted its tags */
            det->corner_noise[k] = p != NULL ? p->noise_px : NAPA_NOISE_ORDINARY_PX;
        }
    }
    substitute_placed(det, out, n);
    if (n > 0 && edges) {
        if (!fit_tag_edges_pass(det, &view, out, n)) return -2;
        det->corner_noise_n = (size_t)n;
    }
    return n;
}

int napa_corner_noise(const napa_detector *det, double *out, int max_out) {
    if (det == NULL || max_out < 0 || (out == NULL && max_out > 0)) return -1;
    const int n = det->corner_noise_n < (size_t)max_out ? (int)det->corner_noise_n : max_out;
    if (n > 0) memcpy(out, det->corner_noise, (size_t)n * sizeof *out);
    return n;
}

int napa_detect_soft(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                     const napa_params *params, napa_detection *out, int max_out, int recover_shadows,
                     int shadow_min_tag_px) {
    return napa_detect_options(det, img, width, height, stride, params, out, max_out, recover_shadows, shadow_min_tag_px, NAPA_OPTION_SOFT_DECODE);
}

#ifdef NAPA_PYTHON_EXTENSION
/* Linker stub required by setuptools on Windows; library is loaded via ctypes. */
NAPA_API void *PyInit__napa_core(void) { return 0; }
#endif
