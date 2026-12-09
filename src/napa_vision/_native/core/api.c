/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * input conversion (napa_gray_from_pixels), settings and the remaining public entry points. */

/* ---------------------------------------------------------------- input conversion */

/* OpenCV's BGR-to-grey weights, in 15-bit fixed point: cv2.cvtColor gives exactly these values. */
#define NAPA_GRAY_B 3735u
#define NAPA_GRAY_G 19235u
#define NAPA_GRAY_R 9798u

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    int width, height, stride, dst_stride, pixel_bytes, colour, chunks;
} gray_job;

static void gray_rows(void *arg, int k, int worker) {
    (void)worker;
    const gray_job *job = (const gray_job *)arg;
    const int y0 = (int)((long long)job->height * k / job->chunks), y1 = (int)((long long)job->height * (k + 1) / job->chunks);
    const int w = job->width, step = job->pixel_bytes;
#ifdef NAPA_NEON
    /* Vector loads read every byte of their 16 pixels; a view's last pixel can end a byte or more early (its last
     * channel only), so the last pixel of each row is always left to the scalar loop. */
    const int vector_end = w - 1;
#endif
    for (int y = y0; y < y1; y++) {
        const uint8_t *s = job->src + (size_t)y * job->stride;
        uint8_t *d = job->dst + (size_t)y * job->dst_stride;
        int x = 0;
        if (!job->colour) { /* one byte of each pixel: a strided view, such as YUYV's luma */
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
        for (; x + 16 <= vector_end; x += 16) {
            uint8x16_t b, g, r;
            if (step == 3) {
                uint8x16x3_t p = vld3q_u8(s + 3 * x);
                b = p.val[0], g = p.val[1], r = p.val[2];
            } else {
                uint8x16x4_t p = vld4q_u8(s + 4 * x);
                b = p.val[0], g = p.val[1], r = p.val[2];
            }
            uint16x8_t parts[3][2] = {{vmovl_u8(vget_low_u8(b)), vmovl_u8(vget_high_u8(b))},
                                      {vmovl_u8(vget_low_u8(g)), vmovl_u8(vget_high_u8(g))},
                                      {vmovl_u8(vget_low_u8(r)), vmovl_u8(vget_high_u8(r))}};
            uint16x8_t half[2];
            for (int h = 0; h < 2; h++) {
                uint32x4_t lo = vmull_n_u16(vget_low_u16(parts[0][h]), NAPA_GRAY_B);
                uint32x4_t hi = vmull_n_u16(vget_high_u16(parts[0][h]), NAPA_GRAY_B);
                lo = vmlal_n_u16(lo, vget_low_u16(parts[1][h]), NAPA_GRAY_G);
                hi = vmlal_n_u16(hi, vget_high_u16(parts[1][h]), NAPA_GRAY_G);
                lo = vmlal_n_u16(lo, vget_low_u16(parts[2][h]), NAPA_GRAY_R);
                hi = vmlal_n_u16(hi, vget_high_u16(parts[2][h]), NAPA_GRAY_R);
                half[h] = vcombine_u16(vrshrn_n_u32(lo, 15), vrshrn_n_u32(hi, 15)); /* + 2^14, >> 15 */
            }
            vst1q_u8(d + x, vcombine_u8(vmovn_u16(half[0]), vmovn_u16(half[1])));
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
    if (pixel_bytes < 1 || pixel_bytes > 4 || (colour && pixel_bytes < 3) || dst_stride < width) return -1;
    if (stride < (width - 1) * pixel_bytes + (colour ? 3 : 1)) return -1;
    const size_t pixels = (size_t)width * height;
    /* Copying one byte per pixel is all memory traffic: threads only help the arithmetic of colour. */
    const int chunks = colour && det != NULL && pool_for(det, pixels) ? det->threads * 2 : 1;
    gray_job job = {src, dst, width, height, stride, dst_stride, pixel_bytes, colour != 0, chunks};
    pool_run(chunks > 1 ? det->pool : NULL, gray_rows, &job, chunks);
    return 0;
}

int napa_set_threads(napa_detector *det, int threads) {
    if (det == NULL || threads < 1 || threads > NAPA_MAX_THREADS) return -1;
    if (threads == det->threads) return 0;
    napa_pool *pool = NULL;
    if (threads > 1 && (pool = pool_create(threads - 1)) == NULL) return -2;
    pool_destroy(det->pool);
    det->pool = pool, det->threads = threads;
    free_workers(det);
    if (threads > 1) make_workers(det, threads - 1);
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

int napa_set_camera_gamma(napa_detector *det, double gamma) {
    if (det == NULL || !isfinite(gamma) || gamma < 1 || gamma > 4 || !det->fam.is_tag36h11) return -1;
    det->has_camera_gamma = gamma > 1;
    for (int v = 0; v < 256; v++) det->linearize[v] = (uint8_t)(255.0 * pow(v / 255.0, gamma) + 0.5);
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
        /* No real lens comes near 1e6; the limit keeps the distortion polynomials far from overflow. */
        if (!isfinite(coefficients[i]) || fabs(coefficients[i]) > 1e6) return -1;
    if (!(intrinsics[0] > 0) || !(intrinsics[1] > 0) || (count == 14 && (coefficients[12] != 0 || coefficients[13] != 0))) return -1;
    napa_lens L;
    memset(&L, 0, sizeof L);
    L.model = model, L.fx = intrinsics[0], L.fy = intrinsics[1], L.cx = intrinsics[2], L.cy = intrinsics[3];
    L.skew = model == NAPA_LENS_FISHEYE ? intrinsics[4] : 0; /* OpenCV's standard model ignores it */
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
    const image_view view = {img, width, height, stride, det->fam.f->reversed, NULL}; /* measured in pixels, as given */
    vec2 q[4];
    double delta = NAN, disagreement = 0, thin_cell;
    for (int k = 0; k < 4; k++) q[k].x = corners[2 * k], q[k].y = corners[2 * k + 1];
    wind_positive(q);
    const double side = mean_side(q);
    edge_levels levels;
    napa_detection unused;
    levels.black = 255, levels.white = 0;
    decode_quad(det, &view, q, params, 0, &unused, NULL, &levels, NULL);
    if (!(levels.black < levels.white)) return 1;
    border_bias(&det->fam, &view, q, levels.black, levels.white, &delta, &disagreement, &thin_cell);
    if (!isfinite(delta)) return 1;
    const double cell = side / det->fam.width;
    *bias_cells = delta / cell;
    if (edge_cells != NULL) {
        /* The blur of the tag's outer edges: profiles reach most of a cell each way, so wide blur is not cut short. */
        vec2 fitted[4];
        double edge_w = 0, reach = 0.75 * cell + 1.0;
        *edge_cells = fit_sides(&view, q, fitted, reach, reach, params->min_contrast, 8, &edge_w, NULL, det->fam.width, NULL) && edge_w > 0
                          ? edge_w / cell : NAN;
    }
    return 0;
}

/* An addition may not replace an ordinary tag, even if their decoded IDs
 * differ. Check the intersection against the smaller footprint. */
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

static int replay_small_candidates(napa_detector *det, const image_view *view, const napa_params *params,
                                   napa_detection *out, int n, int max_out) {
    if (!det->recovery_count || n >= max_out) return n;
    napa_params retry_params = *params;
    retry_params.max_hamming = 2;
    if (retry_params.min_border_cells < 22) retry_params.min_border_cells = 22;
    const decode_policy policy = {params, &retry_params, 0, 0, 2};
    /* Keep the ordinary pass's lens memo for the next frame. Recovery can replace it with
     * a nearby candidate whose straightness decision would then affect ordinary detection. */
    lens_memo ordinary_lens;
    if (view->lens) ordinary_lens = det->lens_cache;
    det->recovery_support = out;
    for (size_t i = 0; i < det->recovery_count && n < max_out; i++) {
        const recovery_fit *saved = &det->recovery_fits[i];
        candidate_fit fit;
        memcpy(fit.fine, saved->fine, sizeof fit.fine);
        fit.reach = saved->reach, fit.edge_w = saved->edge_w, fit.frame_sides = saved->frame_sides;
        candidate_outcome result;
        /* The first fit already exists. A retry does not regrow a component. */
        if (decode_and_refine(det, view, &policy, &fit, saved->fine, 0, &result) < 0) {
            n = -2;
            break;
        }
        if (result.decoded && result.refined == REFINE_ACCEPTED && result.d.hamming <= 2 &&
            !recovery_duplicate(out, n, &result.d)) out[n++] = result.d;
    }
    det->recovery_support = NULL;
    if (view->lens) det->lens_cache = ordinary_lens;
    return n;
}

int napa_detect_options(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                        const napa_params *params, napa_detection *out, int max_out, int recover_shadows,
                        int shadow_min_tag_px, unsigned options) {
    const unsigned known = NAPA_OPTION_SOFT_DECODE | NAPA_OPTION_ALIGN_CORNERS | NAPA_OPTION_RECOVER_SMALL_TAGS;
    if (det == NULL || (recover_shadows != 0 && recover_shadows != 1) || (options & ~known) != 0 ||
        !det->fam.is_tag36h11) return -1;
    const int soft = (options & NAPA_OPTION_SOFT_DECODE) != 0;
    const int recover_small = (options & NAPA_OPTION_RECOVER_SMALL_TAGS) != 0 &&
        params != NULL && params->max_hamming >= 2 && max_out > 0;
    const int align = (options & NAPA_OPTION_ALIGN_CORNERS) != 0;
    det->align_corners = align;
    det->soft_count = 0, det->blocked_count = 0, det->soft_failed = 0, det->soft_capturing = soft;
    det->recovery_count = 0, det->recovery_failed = 0, det->recovery_capture = recover_small;
    int n = recover_shadows ? napa_detect_shadows_configured(det, img, width, height, stride, params, out, max_out, shadow_min_tag_px)
                            : napa_detect(det, img, width, height, stride, params, out, max_out);
    det->soft_capturing = 0, det->recovery_capture = 0, det->align_corners = 0;
    const image_view view = {img, width, height, stride, 0, det->lens.model ? &det->lens : NULL};
    if (n >= 0 && (det->soft_failed || det->recovery_failed)) n = -2;
    if (n >= 0 && soft) {
        n = soft_pass(det, &view, out, n, max_out);
        if (n >= 0) n = blocked_pass(det, &view, params, out, n, max_out);
    }
    if (n >= 0 && recover_small) {
        det->align_corners = align;
        n = replay_small_candidates(det, &view, params, out, n, max_out);
        det->align_corners = 0;
    }
    det->recovery_support_count = 0;
    return n;
}

int napa_detect_soft(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                     const napa_params *params, napa_detection *out, int max_out, int recover_shadows,
                     int shadow_min_tag_px) {
    return napa_detect_options(det, img, width, height, stride, params, out, max_out, recover_shadows, shadow_min_tag_px, NAPA_OPTION_SOFT_DECODE);
}

/* setuptools links every extension with a module-init export on Windows. The library is loaded
 * with ctypes, never imported, so this placeholder only satisfies the linker. */
NAPA_API void *PyInit__napa_core(void) { return 0; }
