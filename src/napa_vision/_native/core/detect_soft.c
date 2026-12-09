/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * the soft-decode and blocked-code post-passes. */

/* The soft blur bins' width, in cells of blur (see NAPA_SOFT_FIRST_BIN). */
#define NAPA_SOFT_BIN_WIDTH 0.02

/* Soft decoding: a post-pass for tiny tags whose bits can't be read one by one. Each kept decode attempt is compared,
 * as a whole picture of the tag, against every code. See docs/detection.md for what it does and doesn't promise. */
typedef struct {
    float blur[NAPA_SOFT_SAMPLES][6];  /* how much each payload row or column reaches each row or column of samples */
    float base[NAPA_SOFT_AREA];        /* the tag with its payload cells at mid grey */
    float sigma[NAPA_SOFT_IDS];        /* each ID's template spread: rotating a tag doesn't change it */
    float nontag_sigma[NAPA_SOFT_NONTAGS];
    double free_fit[NAPA_SOFT_FIT][NAPA_SOFT_FIT]; /* inverse normal matrix for [1, base, each payload cell] */
} soft_bin;

struct soft_tables {
    float payload[NAPA_SOFT_CODES][36]; /* +1 white, -1 black, for every code in every rotation as observed */
    float nontag[NAPA_SOFT_NONTAGS][36];
    soft_bin bins[NAPA_SOFT_BINS];
};

static double normal_cdf(double x) { return 0.5 * (1 + erf(x / sqrt(2.0))); }

static inline double soft_position(int i) { return (i + 0.5) / 3 - 1; } /* in cells: the tag and its white ring span -1 to 9 */

static void soft_template(const soft_bin *B, const float p[36], float out[NAPA_SOFT_AREA]) {
    float across[NAPA_SOFT_SAMPLES][6];
    for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
        for (int c = 0; c < 6; c++) {
            float v = 0;
            for (int k = 0; k < 6; k++) v += B->blur[r][k] * p[k * 6 + c];
            across[r][c] = v;
        }
    }
    for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
        for (int c = 0; c < NAPA_SOFT_SAMPLES; c++) {
            float v = B->base[r * NAPA_SOFT_SAMPLES + c];
            for (int k = 0; k < 6; k++) v += across[r][k] * B->blur[c][k];
            out[r * NAPA_SOFT_SAMPLES + c] = v;
        }
    }
}

static float standardize(float *a, int n) {
    float mean = 0, squares = 0;
    for (int i = 0; i < n; i++) mean += a[i];
    mean /= (float)n;
    for (int i = 0; i < n; i++) a[i] -= mean, squares += a[i] * a[i];
    const float sigma = sqrtf(squares / (float)n);
    if (sigma > 1e-6f) for (int i = 0; i < n; i++) a[i] /= sigma;
    else for (int i = 0; i < n; i++) a[i] = 0;
    return sigma;
}

static float template_spread(const soft_bin *B, const float p[36]) {
    float t[NAPA_SOFT_AREA];
    soft_template(B, p, t);
    return standardize(t, NAPA_SOFT_AREA);
}

static void nontag_payload(int kind, float p[36]) {
    for (int r = 0; r < 6; r++) {
        for (int c = 0; c < 6; c++) {
            int white = 0;
            switch (kind) {
            case 1: white = c >= 3; break;
            case 2: white = c < 3; break;
            case 3: white = r < 3; break;
            case 4: white = r >= 3; break;
            case 5: white = (r < 3 && c < 3) || (r >= 3 && c >= 3); break;
            case 6: white = c >= 2 && c < 4; break;
            case 7: white = r >= 2 && r < 4; break;
            default: break; /* blank */
            }
            p[r * 6 + c] = white ? 1.0f : -1.0f;
        }
    }
}

typedef struct {
    float sum_base, projection[36];
} soft_projection;

/* Inverts a symmetric positive definite matrix in place by Gauss-Jordan elimination. */
static int invert_fit_matrix(double a[NAPA_SOFT_FIT][NAPA_SOFT_FIT]) {
    double m[NAPA_SOFT_FIT][2 * NAPA_SOFT_FIT];
    for (int r = 0; r < NAPA_SOFT_FIT; r++)
        for (int c = 0; c < NAPA_SOFT_FIT; c++) m[r][c] = a[r][c], m[r][NAPA_SOFT_FIT + c] = r == c;
    for (int p = 0; p < NAPA_SOFT_FIT; p++) {
        int pivot = p;
        for (int r = p + 1; r < NAPA_SOFT_FIT; r++) if (fabs(m[r][p]) > fabs(m[pivot][p])) pivot = r;
        if (fabs(m[pivot][p]) < 1e-12) return 0;
        if (pivot != p) for (int c = 0; c < 2 * NAPA_SOFT_FIT; c++) { double w = m[p][c]; m[p][c] = m[pivot][c]; m[pivot][c] = w; }
        const double scale = m[p][p];
        for (int c = 0; c < 2 * NAPA_SOFT_FIT; c++) m[p][c] /= scale;
        for (int r = 0; r < NAPA_SOFT_FIT; r++) {
            if (r == p) continue;
            const double f = m[r][p];
            if (f != 0) for (int c = 0; c < 2 * NAPA_SOFT_FIT; c++) m[r][c] -= f * m[p][c];
        }
    }
    for (int r = 0; r < NAPA_SOFT_FIT; r++)
        for (int c = 0; c < NAPA_SOFT_FIT; c++) a[r][c] = m[r][NAPA_SOFT_FIT + c];
    return 1;
}

static int soft_prepare_fit(soft_bin *B) {
    float *columns = (float *)malloc(NAPA_SOFT_FIT * NAPA_SOFT_AREA * sizeof *columns);
    if (columns == NULL) return 0;
    for (int i = 0; i < NAPA_SOFT_AREA; i++) columns[i] = 1, columns[NAPA_SOFT_AREA + i] = B->base[i];
    for (int k = 0; k < 36; k++)
        for (int r = 0; r < NAPA_SOFT_SAMPLES; r++)
            for (int c = 0; c < NAPA_SOFT_SAMPLES; c++)
                columns[(k + 2) * NAPA_SOFT_AREA + r * NAPA_SOFT_SAMPLES + c] = B->blur[r][k / 6] * B->blur[c][k % 6];
    for (int r = 0; r < NAPA_SOFT_FIT; r++) {
        for (int c = r; c < NAPA_SOFT_FIT; c++) {
            double v = 0;
            for (int i = 0; i < NAPA_SOFT_AREA; i++) v += (double)columns[r * NAPA_SOFT_AREA + i] * columns[c * NAPA_SOFT_AREA + i];
            B->free_fit[r][c] = B->free_fit[c][r] = v;
        }
    }
    free(columns);
    return invert_fit_matrix(B->free_fit);
}

/* The share of the freely fitted payload amplitude that contradicts the code. Blur leaves cell centres unreliable,
 * but a fit that knows the blur recovers each cell, and a real tag's cells then agree with its code almost entirely. */
static double soft_disagreement(const soft_bin *B, const soft_projection *P, const float code[36]) {
    double right[NAPA_SOFT_FIT], fit[NAPA_SOFT_FIT];
    right[0] = 0, right[1] = P->sum_base;
    for (int k = 0; k < 36; k++) right[k + 2] = P->projection[k];
    for (int r = 0; r < NAPA_SOFT_FIT; r++) {
        double v = 0;
        for (int c = 0; c < NAPA_SOFT_FIT; c++) v += B->free_fit[r][c] * right[c];
        fit[r] = v;
    }
    const double sign = fit[1] + 1e-9 >= 0 ? 1 : -1;
    double against = 0, amplitude = 0;
    for (int k = 0; k < 36; k++) {
        const double opposed = -code[k] * sign * fit[k + 2];
        if (opposed > 0) against += opposed;
        amplitude += fabs(fit[k + 2]);
    }
    return against / (amplitude > 1e-9 ? amplitude : 1e-9);
}

static int soft_prepare(napa_detector *det) {
    if (det->soft != NULL) return 1;
    soft_tables *T = (soft_tables *)malloc(sizeof *T);
    if (T == NULL) return 0;
    const family_layout *L = &det->fam;
    for (int t = 0; t < NAPA_SOFT_CODES; t++) {
        for (int k = 0; k < 36; k++) {
            const int r = L->cell[k] / L->grid - 1, c = L->cell[k] % L->grid - 1;
            T->payload[t][r * 6 + c] = (L->codes[t] >> (35 - k) & 1) ? 1.0f : -1.0f;
        }
    }
    for (int m = 0; m < NAPA_SOFT_NONTAGS; m++) nontag_payload(m, T->nontag[m]);
    for (int b = 0; b < NAPA_SOFT_BINS; b++) {
        soft_bin *B = &T->bins[b];
        const double blur = (b + NAPA_SOFT_FIRST_BIN) * NAPA_SOFT_BIN_WIDTH;
        float full[NAPA_SOFT_SAMPLES][10], ring[10][10], row[NAPA_SOFT_SAMPLES][10];
        for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
            for (int c = 0; c < 10; c++) {
                const double a = c - 1.0;
                full[r][c] = (float)(normal_cdf((soft_position(r) - a) / blur) - normal_cdf((soft_position(r) - a - 1) / blur));
            }
            for (int c = 0; c < 6; c++) B->blur[r][c] = full[r][c + 2];
        }
        for (int r = 0; r < 10; r++)
            for (int c = 0; c < 10; c++)
                ring[r][c] = (r == 0 || r == 9 || c == 0 || c == 9) ? 1.0f : (r >= 2 && r < 8 && c >= 2 && c < 8) ? 0.0f : -1.0f;
        for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
            for (int c = 0; c < 10; c++) {
                float v = 0;
                for (int k = 0; k < 10; k++) v += full[r][k] * ring[k][c];
                row[r][c] = v;
            }
        }
        for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
            for (int c = 0; c < NAPA_SOFT_SAMPLES; c++) {
                float v = 0;
                for (int k = 0; k < 10; k++) v += row[r][k] * full[c][k];
                B->base[r * NAPA_SOFT_SAMPLES + c] = v;
            }
        }
        for (int i = 0; i < NAPA_SOFT_IDS; i++) B->sigma[i] = 0;
        for (int t = 0; t < NAPA_SOFT_CODES; t++)
            if (B->sigma[L->ids[t]] == 0) B->sigma[L->ids[t]] = template_spread(B, T->payload[t]);
        for (int m = 0; m < NAPA_SOFT_NONTAGS; m++) B->nontag_sigma[m] = template_spread(B, T->nontag[m]);
        if (!soft_prepare_fit(B)) { free(T); return 0; }
    }
    det->soft = T;
    return 1;
}

static void soft_sample(const image_view *view, const vec2 q[4], float S[NAPA_SOFT_AREA]) {
    double H[9];
    square_to_quad(q, H);
    for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
        for (int c = 0; c < NAPA_SOFT_SAMPLES; c++) {
            const vec2 p = project(H, soft_position(c) / 8, soft_position(r) / 8);
            S[r * NAPA_SOFT_SAMPLES + c] = (float)sample_bilinear(view, p.x, p.y);
        }
    }
    standardize(S, NAPA_SOFT_AREA);
}

static void soft_project(const soft_bin *B, const float S[NAPA_SOFT_AREA], soft_projection *P) {
    float by_row[NAPA_SOFT_SAMPLES][6];
    P->sum_base = 0;
    for (int i = 0; i < NAPA_SOFT_AREA; i++) P->sum_base += S[i] * B->base[i];
    for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
        for (int j = 0; j < 6; j++) {
            float x = 0;
            for (int k = 0; k < NAPA_SOFT_SAMPLES; k++) x += S[r * NAPA_SOFT_SAMPLES + k] * B->blur[k][j];
            by_row[r][j] = x;
        }
    }
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            float x = 0;
            for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) x += by_row[r][j] * B->blur[r][i];
            P->projection[i * 6 + j] = x;
        }
    }
}

static inline float soft_score(const soft_projection *P, const float p[36], float sigma) {
    float d = P->sum_base;
    for (int i = 0; i < 36; i++) d += p[i] * P->projection[i];
    return d / (NAPA_SOFT_AREA * sigma);
}

/* The best code over all rotations, and the best code of any other ID. */
static void soft_rank(const family_layout *L, const soft_tables *T, const soft_bin *B, const soft_projection *P, int *best_code,
                      float *best, float *rival) {
    float score[NAPA_SOFT_CODES];
    int top = 0;
    for (int t = 0; t < NAPA_SOFT_CODES; t++) {
        score[t] = soft_score(P, T->payload[t], B->sigma[L->ids[t]]);
        if (score[t] > score[top]) top = t;
    }
    float second = -9;
    for (int t = 0; t < NAPA_SOFT_CODES; t++)
        if (L->ids[t] != L->ids[top] && score[t] > second) second = score[t];
    *best_code = top, *best = score[top], *rival = second;
}

/* Twice the signed area when the quad is convex and wound positively; otherwise 0. */
static double convex_area(const vec2 q[4]) {
    double area = 0;
    for (int k = 0; k < 4; k++) {
        const vec2 a = q[k], b = q[(k + 1) & 3], c = q[(k + 2) & 3];
        if ((b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x) <= 0) return 0;
        area += a.x * b.y - b.x * a.y;
    }
    return area;
}

/* Twice the intersection area of two convex quads, each wound positively. */
static double quad_intersection(const vec2 a[4], const vec2 b[4]) {
    vec2 poly[12], next[12];
    int n = 4;
    memcpy(poly, a, 4 * sizeof *poly);
    for (int k = 0; k < 4 && n > 0; k++) {
        const vec2 e0 = b[k], e1 = b[(k + 1) & 3];
        int m = 0;
        for (int i = 0; i < n; i++) {
            const vec2 p = poly[i], s = poly[(i + 1) % n];
            const double dp = (e1.x - e0.x) * (p.y - e0.y) - (e1.y - e0.y) * (p.x - e0.x);
            const double ds = (e1.x - e0.x) * (s.y - e0.y) - (e1.y - e0.y) * (s.x - e0.x);
            if (dp >= 0) next[m++] = p;
            if ((dp >= 0) != (ds >= 0)) {
                const double f = dp / (dp - ds);
                next[m].x = p.x + f * (s.x - p.x), next[m].y = p.y + f * (s.y - p.y), m++;
            }
        }
        n = m;
        memcpy(poly, next, (size_t)n * sizeof *poly);
    }
    if (n < 3) return 0;
    double overlap = 0;
    for (int i = 0; i < n; i++) overlap += poly[i].x * poly[(i + 1) % n].y - poly[(i + 1) % n].x * poly[i].y;
    return fabs(overlap);
}

/* Intersection over union of two convex quads, each wound positively. */
static double quad_overlap(const vec2 a[4], const vec2 b[4]) {
    const double overlap = quad_intersection(a, b);
    const double total = convex_area(a) + convex_area(b) - overlap;
    return total > 0 ? overlap / total : 0;
}

/* A detection's corners, wound positively, or 0 if they aren't a convex quad. */
static int detection_quad(const napa_detection *d, vec2 q[4]) {
    for (int k = 0; k < 4; k++) q[k].x = d->corners[2 * k], q[k].y = d->corners[2 * k + 1];
    wind_positive(q);
    return convex_area(q) > 0;
}

static int overlaps_found(const napa_detection *out, int n, const vec2 q[4]) {
    for (int i = 0; i < n; i++) {
        vec2 other[4];
        if (detection_quad(&out[i], other) && quad_overlap(q, other) >= 0.5) return 1;
    }
    return 0;
}

static float soft_correlation(const float *a, const float *b) {
    float d = 0;
    for (int i = 0; i < NAPA_SOFT_AREA; i++) d += a[i] * b[i];
    return d / NAPA_SOFT_AREA;
}

/* Gauss-Newton on the eight corner coordinates, pulling the sampled tag onto the winning code's picture. */
static void soft_align(const image_view *view, const float t[NAPA_SOFT_AREA], const vec2 start[4], double limit, vec2 out[4]) {
    double x[8], origin[8], kept[8];
    float now[NAPA_SOFT_AREA], moved[NAPA_SOFT_AREA], jacobian[8][NAPA_SOFT_AREA];
    for (int k = 0; k < 4; k++) x[2 * k] = start[k].x, x[2 * k + 1] = start[k].y;
    memcpy(origin, x, sizeof origin);
    memcpy(kept, x, sizeof kept);
    soft_sample(view, start, now);
    float best = soft_correlation(now, t);
    for (int iter = 0; iter < 4; iter++) {
        vec2 q[4];
        for (int k = 0; k < 4; k++) q[k].x = x[2 * k], q[k].y = x[2 * k + 1];
        for (int m = 0; m < 8; m++) {
            double *coordinate = m & 1 ? &q[m / 2].y : &q[m / 2].x;
            const double was = *coordinate;
            *coordinate = was + 0.25;
            soft_sample(view, q, moved);
            *coordinate = was;
            for (int i = 0; i < NAPA_SOFT_AREA; i++) jacobian[m][i] = (moved[i] - now[i]) / 0.25f;
        }
        double a[8][9], trace = 0, step[8];
        for (int r = 0; r < 8; r++) {
            for (int c = r; c < 8; c++) {
                double v = 0;
                for (int i = 0; i < NAPA_SOFT_AREA; i++) v += (double)jacobian[r][i] * jacobian[c][i];
                a[r][c] = a[c][r] = v;
            }
            double v = 0;
            for (int i = 0; i < NAPA_SOFT_AREA; i++) v += (double)jacobian[r][i] * (t[i] - now[i]);
            a[r][8] = v;
            trace += a[r][r];
        }
        for (int r = 0; r < 8; r++) a[r][r] += 1e-2 * trace / 8;
        if (!solve_linear((double *)a, 8, step)) break;
        for (int m = 0; m < 8; m++) x[m] += step[m];
        for (int k = 0; k < 4; k++) {
            const double dx = x[2 * k] - origin[2 * k], dy = x[2 * k + 1] - origin[2 * k + 1], len = vec_length(dx, dy);
            if (len > limit) x[2 * k] = origin[2 * k] + dx * limit / len, x[2 * k + 1] = origin[2 * k + 1] + dy * limit / len;
        }
        for (int k = 0; k < 4; k++) q[k].x = x[2 * k], q[k].y = x[2 * k + 1];
        soft_sample(view, q, now);
        const float value = soft_correlation(now, t);
        if (value > best) best = value, memcpy(kept, x, sizeof kept);
    }
    for (int k = 0; k < 4; k++) out[k].x = kept[2 * k], out[k].y = kept[2 * k + 1];
}

typedef struct {
    vec2 q[4];
    int code, bin;
    float lead;
    double side, black, white;
} soft_accepted;

static int compare_soft_rounded(const void *a, const void *b) {
    const soft_candidate *x = (const soft_candidate *)a, *y = (const soft_candidate *)b;
    for (int k = 0; k < 8; k++) {
        const long l = lrintf(x->quad[k]), m = lrintf(y->quad[k]);
        if (l != m) return l < m ? -1 : 1;
    }
    return (x->order > y->order) - (x->order < y->order);
}

static int compare_soft_lead(const void *a, const void *b) {
    const soft_accepted *x = (const soft_accepted *)a, *y = (const soft_accepted *)b;
    return (x->lead < y->lead) - (x->lead > y->lead);
}

/* Whether two kept attempts round to the same corners. */
static int same_rounded_quad(const soft_candidate *a, const soft_candidate *b) {
    int same = 1;
    for (int k = 0; k < 8 && same; k++) same = lrintf(a->quad[k]) == lrintf(b->quad[k]);
    return same;
}

/* The detection of code (one code in one rotation) on quad q, with the smaller of its cells' mean margins. */
static void soft_detection(const family_layout *L, int code, const vec2 q[4], double white_margin, double black_margin,
                           napa_detection *d) {
    const int rot = L->rotations[code];
    for (int k = 0; k < 4; k++) {
        const vec2 c = q[(k - rot + 4) & 3];
        d->corners[2 * k] = c.x, d->corners[2 * k + 1] = c.y;
    }
    d->id = L->ids[code];
    d->hamming = NAPA_SOFT_DECODED;
    d->decision_margin = (float)(white_margin < black_margin ? white_margin : black_margin);
}

static int soft_pass(napa_detector *det, const image_view *view, napa_detection *out, int n, int max_out) {
    if (det->soft_count == 0 || n >= max_out) return n;
    if (!soft_prepare(det)) return -2;
    const family_layout *L = &det->fam;
    const soft_tables *T = det->soft;
    qsort(det->soft_candidates, det->soft_count, sizeof *det->soft_candidates, compare_soft_rounded);
    soft_accepted *accepted = (soft_accepted *)malloc(det->soft_count * sizeof *accepted);
    if (accepted == NULL) return -2;
    size_t count = 0;
    for (size_t index = 0; index < det->soft_count; index++) {
        const soft_candidate *e = &det->soft_candidates[index];
        if (index > 0 && same_rounded_quad(e, e - 1)) continue;
        vec2 q[4];
        for (int k = 0; k < 4; k++) q[k].x = e->quad[2 * k], q[k].y = e->quad[2 * k + 1];
        const double side = mean_side(q);
        if (convex_area(q) <= 0 || overlaps_found(out, n, q)) continue;
        /* Many attempts land on one tag: one good reading is enough. */
        int known = 0;
        for (size_t j = 0; j < count && !known; j++) known = quad_overlap(q, accepted[j].q) >= 0.5;
        if (known) continue;
        /* The bin for 0.7 px of blur, in cells of this candidate's size. */
        int b = (int)floor(0.7 * 8 / side / NAPA_SOFT_BIN_WIDTH + 0.5) - NAPA_SOFT_FIRST_BIN;
        b = b < 0 ? 0 : b >= NAPA_SOFT_BINS ? NAPA_SOFT_BINS - 1 : b;
        const soft_bin *B = &T->bins[b];
        float S[NAPA_SOFT_AREA], best, rival;
        soft_projection P;
        int code;
        soft_sample(view, q, S);
        soft_project(B, S, &P);
        soft_rank(L, T, B, &P, &code, &best, &rival);
        if (!(best > NAPA_SOFT_MIN_NCC)) continue;
        const float gap = 1 - best > 1e-3f ? 1 - best : 1e-3f, lead = (best - rival) / gap;
        if (!(lead > NAPA_SOFT_MIN_LEAD)) continue;
        const float mid = 0.5f * (e->black + e->white), half = 0.5f * (e->white - e->black);
        float white_sum = 0, black_sum = 0;
        int white_cells = 0;
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < 6; j++) {
                float z = (e->grid[(i + 1) * 8 + j + 1] - mid) / half;
                z = z < -1.5f ? -1.5f : z > 1.5f ? 1.5f : z;
                if (T->payload[code][i * 6 + j] > 0) white_sum += z, white_cells++;
                else black_sum += z;
            }
        }
        if (white_cells == 0 || white_cells == 36) continue;
        if (!(white_sum / (float)white_cells - black_sum / (float)(36 - white_cells) >= NAPA_SOFT_MIN_SEPARATION)) continue;
        float nontag = -9;
        for (int m = 0; m < NAPA_SOFT_NONTAGS; m++) {
            const float v = soft_score(&P, T->nontag[m], B->nontag_sigma[m]);
            if (v > nontag) nontag = v;
        }
        if (!(best - nontag >= NAPA_SOFT_MIN_NONTAG_LEAD)) continue;
        soft_accepted *a = &accepted[count++];
        memcpy(a->q, q, sizeof q);
        a->code = code, a->bin = b, a->lead = lead, a->side = side, a->black = e->black, a->white = e->white;
    }
    qsort(accepted, count, sizeof *accepted, compare_soft_lead);
    for (size_t index = 0; index < count && n < max_out; index++) {
        const soft_accepted *a = &accepted[index];
        const soft_bin *B = &T->bins[a->bin];
        int clash = 0;
        for (size_t j = 0; j < index && !clash; j++) clash = quad_overlap(a->q, accepted[j].q) >= 0.5;
        if (clash) continue;
        /* Line the quad up with the winning code, then score it again from scratch: it must be the same code in the same rotation. */
        float t[NAPA_SOFT_AREA], S[NAPA_SOFT_AREA], best, rival;
        soft_projection P;
        vec2 q[4];
        int code;
        soft_template(B, T->payload[a->code], t);
        standardize(t, NAPA_SOFT_AREA);
        soft_align(view, t, a->q, a->side / 8 > 2 ? a->side / 8 : 2, q);
        if (convex_area(q) <= 0 || overlaps_found(out, n, q)) continue;
        soft_sample(view, q, S);
        soft_project(B, S, &P);
        soft_rank(L, T, B, &P, &code, &best, &rival);
        if (code != a->code || !(best > NAPA_SOFT_MIN_NCC)) continue;
        if (!(soft_disagreement(B, &P, T->payload[code]) <= NAPA_SOFT_MAX_DISAGREEMENT)) continue;
        double H[9], white_sum = 0, black_sum = 0;
        int white_cells = 0;
        const double threshold = 0.5 * (a->black + a->white);
        square_to_quad(q, H);
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < 6; j++) {
                const vec2 p = project(H, (j + 1.5) / 8, (i + 1.5) / 8);
                const double v = sample_bilinear(view, p.x, p.y);
                if (T->payload[code][i * 6 + j] > 0) white_sum += v - threshold, white_cells++;
                else black_sum += threshold - v;
            }
        }
        soft_detection(L, code, q, white_sum / white_cells, black_sum / (36 - white_cells), &out[n++]);
    }
    free(accepted);
    return n;
}

static int blocked_prepare(napa_detector *det) {
    if (det->blocked_codes != NULL) return 1;
    uint64_t *boards = (uint64_t *)malloc(NAPA_SOFT_CODES * sizeof *boards);
    if (boards == NULL) return 0;
    const family_layout *L = &det->fam;
    for (int t = 0; t < NAPA_SOFT_CODES; t++) {
        uint64_t board = 0;
        for (int k = 0; k < 36; k++)
            if (L->codes[t] >> (35 - k) & 1) board |= (uint64_t)1 << ((L->cell[k] / L->grid - 1) * 6 + L->cell[k] % L->grid - 1);
        boards[t] = board;
    }
    det->blocked_codes = boards;
    return 1;
}

/* The one code whose wrong cells a flat rectangle explains, or -1 if none does or more than one tag could. */
static int blocked_code(const napa_detector *det, const soft_candidate *e, int *x0_out, int *x1_out, int *y0_out, int *y1_out) {
    const float mid = 0.5f * (e->black + e->white), allowed = (float)(NAPA_BLOCKED_MAX_SPAN * (e->white - e->black > 1e-3f ? e->white - e->black : 1e-3f));
    uint64_t read = 0;
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++)
            if (e->grid[(r + 1) * 8 + c + 1] > mid) read |= (uint64_t)1 << (r * 6 + c);
    int found = -1;
    for (int t = 0; t < NAPA_SOFT_CODES; t++) {
        const uint64_t wrong = read ^ det->blocked_codes[t];
        const int count = napa_popcount64(wrong);
        if (count < NAPA_BLOCKED_MIN_WRONG || count > NAPA_BLOCKED_MAX_WRONG) continue;
        unsigned columns = 0;
        int y0 = -1, y1 = -1;
        for (int r = 0; r < 6; r++) {
            const unsigned row = (unsigned)(wrong >> (r * 6)) & 63u;
            if (row) { columns |= row; if (y0 < 0) y0 = r; y1 = r; }
        }
        /* columns isn't 0: at least NAPA_BLOCKED_MIN_WRONG bits are wrong. */
        const int x0 = napa_ctz64(columns), x1 = 63 - napa_clz64(columns);
        if ((x1 - x0 + 1) * (y1 - y0 + 1) > NAPA_BLOCKED_MAX_AREA) continue;
        float lo = HUGE_VALF, hi = -HUGE_VALF;
        for (int r = y0; r <= y1; r++)
            for (int c = x0; c <= x1; c++) {
                const float v = e->grid[(r + 1) * 8 + c + 1];
                lo = v < lo ? v : lo, hi = v > hi ? v : hi;
            }
        if (hi - lo > allowed) continue;
        if (found >= 0) return -1;
        found = t, *x0_out = x0, *x1_out = x1, *y0_out = y0, *y1_out = y1;
    }
    return found;
}

/* Tags with part of the payload hidden: run after every other pass. The winner gets the ordinary side fit, then must
 * explain its samples the same way from the fitted corners. */
static int blocked_pass(napa_detector *det, const image_view *view, const napa_params *params, napa_detection *out, int n, int max_out) {
    if (det->blocked_count == 0 || n >= max_out) return n;
    if (!blocked_prepare(det)) return -2;
    const family_layout *L = &det->fam;
    qsort(det->blocked_candidates, det->blocked_count, sizeof *det->blocked_candidates, compare_soft_rounded);
    for (size_t index = 0; index < det->blocked_count && n < max_out; index++) {
        const soft_candidate *e = &det->blocked_candidates[index];
        if (index > 0 && same_rounded_quad(e, e - 1)) continue;
        vec2 q[4], fine[4], refined[4];
        double edge = 0;
        for (int k = 0; k < 4; k++) q[k].x = e->quad[2 * k], q[k].y = e->quad[2 * k + 1];
        const double side = mean_side(q);
        if (convex_area(q) <= 0 || overlaps_found(out, n, q)) continue;
        int x0, x1, y0, y1;
        const int code = blocked_code(det, e, &x0, &x1, &y0, &y1);
        if (code < 0) continue;
        const double cell = side / 8, reach = 0.45 * cell >= 1.5 ? 0.45 * cell : 1.5;
        if (!fit_sides(view, q, fine, reach, reach, params->min_contrast, 8, &edge, NULL, 8, NULL)) continue;
        if (!fit_sides(view, fine, refined, reach, reach, params->min_contrast, NAPA_FINAL_POINTS, &edge, NULL, 8, NULL)) continue;
        wind_positive(refined);
        if (convex_area(refined) <= 0) continue;
        /* Read the fitted quad the way the decoder would, and ask the same question of what it sees. */
        soft_candidate probe;
        napa_detection unused;
        memset(&probe, 0, sizeof probe);
        det->grid_probe = &probe;
        decode_quad(det, view, refined, params, 0, &unused, NULL, NULL, NULL);
        det->grid_probe = NULL;
        if (!probe.order) continue;
        for (int k = 0; k < 4; k++) refined[k].x = probe.quad[2 * k], refined[k].y = probe.quad[2 * k + 1];
        if (blocked_code(det, &probe, &x0, &x1, &y0, &y1) != code || convex_area(refined) <= 0 || overlaps_found(out, n, refined)) continue;
        const float mid = 0.5f * (probe.black + probe.white);
        double white_sum = 0, black_sum = 0;
        int white_cells = 0, black_cells = 0;
        for (int r = 0; r < 6; r++) {
            for (int c = 0; c < 6; c++) {
                if (r >= y0 && r <= y1 && c >= x0 && c <= x1) continue;
                const float v = probe.grid[(r + 1) * 8 + c + 1];
                if (det->blocked_codes[code] >> (r * 6 + c) & 1) white_sum += v - mid, white_cells++;
                else black_sum += mid - v, black_cells++;
            }
        }
        soft_detection(L, code, refined, white_cells ? white_sum / white_cells : 0,
                       black_cells ? black_sum / black_cells : 0, &out[n++]);
    }
    return n;
}
