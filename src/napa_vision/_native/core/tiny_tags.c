/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * reading tiny (about a pixel per cell) and compact 8-cell tags. */

/* Near one pixel per cell, bilinear interpolation suppresses alternating bits. Cubic
 * interpolation retains more contrast. Apply the requested sharpening on the pixel
 * lattice as well, before the samples are unevenly spaced on the projected tag. */
static double tiny_cubic(double a, double b, double c, double d, double t, double gain) {
    double cubic = b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
    double left = 2 * b - a - c, right = 2 * c - b - d;
    return cubic + gain * (left + t * (right - left));
}

static double sample_tiny_cell(const image_view *im, vec2 p, double gain) {
    if (!(p.x >= 1 && p.x < im->w - 2 && p.y >= 1 && p.y < im->h - 2))
        return sample_bilinear(im, p.x, p.y);
    int x = (int)p.x, y = (int)p.y;
    double rows[4];
    for (int i = 0; i < 4; i++) {
        const uint8_t *row = im->p + (size_t)(y + i - 1) * im->stride + x - 1;
        rows[i] = tiny_cubic(row[0], row[1], row[2], row[3], p.x - x, gain);
    }
    double value = tiny_cubic(rows[0], rows[1], rows[2], rows[3], p.y - y, gain);
    return im->invert ? 255 - value : value;
}

/* Area divided by the longest edge estimates the least-resolved dimension of a
 * tilted print. If both diagonal midpoints are within a pixel, the perspective
 * term is poorly determined. Project the four corners onto a parallelogram for
 * sampling only, preserving the fitted corners for reporting and refinement.
 * With `sampling`, q must be positively wound. */
static int tiny_sampling_quad(const vec2 q[4], vec2 sample[4], int *oblique, int initial, int sampling) {
    double area = signed_area(q), longest2 = 0;
    for (int k = 0; k < 4; k++) {
        double dx = q[k].x - q[(k + 1) & 3].x, dy = q[k].y - q[(k + 1) & 3].y;
        double length2 = dx * dx + dy * dy;
        if (length2 > longest2) longest2 = length2;
    }
    const double narrow = 8 * NAPA_SMALL_CELL_PX;
    if (!(area * area < narrow * narrow * longest2)) return 0;
    double dx = q[0].x - q[1].x + q[2].x - q[3].x, dy = q[0].y - q[1].y + q[2].y - q[3].y;
    *oblique = longest2 > 2 * fabs(area);
    /* A foreshortened cell whose narrow span covers a native pixel can be
     * sampled directly on its fitted grid. Reserve the anisotropic pixel
     * reconstruction for subpixel pitches with at least fourfold elongation. */
    if (sampling && *oblique && (area * area >= 64 * longest2 || longest2 < 4 * area)) {
        *oblique = 0;
        return 0;
    }
    /* On the preliminary fit, all four sides can have less than a pixel
     * of measurable tilt. Pool both endpoints of each such side to keep
     * a noisy slope estimate from shifting an entire row of payload bits. */
    if (initial && !*oblique) {
        int vertical[4], aligned = 1;
        double edge[4];
        for (int k = 0; k < 4; k++) {
            vec2 a = q[k], b = q[(k + 1) & 3];
            if (fmin(fabs(b.x - a.x), fabs(b.y - a.y)) >= 1) aligned = 0;
            vertical[k] = fabs(b.x - a.x) < fabs(b.y - a.y);
            edge[k] = 0.5 * (vertical[k] ? a.x + b.x : a.y + b.y);
        }
        if (aligned && vertical[0] == vertical[2] && vertical[1] == vertical[3] && vertical[0] != vertical[1]) {
            for (int k = 0; k < 4; k++) {
                int j = (k + 3) & 3;
                sample[k] = vertical[k] ? (vec2){edge[k], edge[j]} : (vec2){edge[j], edge[k]};
            }
            return 1;
        }
    }
    /* If an edge stays within one pixel row or column, keep the measured
     * projective grid: averaging its corners can move a whole row of bits
     * across a pixel boundary. */
    int independent = 1;
    for (int k = 0; k < 4; k++) {
        vec2 a = q[k], b = q[(k + 1) & 3];
        if (fmin(fabs(a.x - b.x), fabs(a.y - b.y)) <= 1) independent = 0;
    }
    if (!*oblique && independent && dx * dx + dy * dy < 4) {
        for (int k = 0; k < 4; k++) {
            double fraction = (k & 1) ? 0.25 : -0.25;
            sample[k].x = q[k].x + fraction * dx;
            sample[k].y = q[k].y + fraction * dy;
        }
    } else {
        memcpy(sample, q, 4 * sizeof *q);
    }
    return 1;
}

/* The quiet ring is often brighter than a white bit surrounded by dark neighbours.
 * Estimate the two payload levels from the same samples, seeded by the rim midpoint. */
static double payload_midpoint(const family_layout *family, const double *grid, double midpoint, int compact) {
    double black = 0, white = 0;
    int dark = 0, light = 0;
    for (int k = 0; k < family->nbits; k++) {
        double v = grid[family->cell[k]];
        /* A sharpened compact cell can overshoot the sensor range. Keep the
         * class means physical without clipping the actual bit margins. */
        if (compact) v = fmin(255, fmax(0, v));
        if (v > midpoint) white += v, light++;
        else black += v, dark++;
    }
    return dark && light ? 0.5 * (black / dark + white / light) : midpoint;
}

/* Measure the outer black rim where it crosses native rows or columns. Across
 * a white-to-black transition the intensity sum estimates the white coverage
 * of two adjacent pixels. Fit a line per side before intersecting the four
 * lines. Very acute intersections amplify small normal errors. */
static int measured_tiny_rim(const image_view *im, const vec2 quad[4], vec2 measured[4], int reporting) {
    double nx[4], ny[4], intercept[4], confidence[4];
    for (int side = 0; side < 4; side++) {
        const vec2 a = quad[side], b = quad[(side + 1) & 3];
        int vertical = fabs(b.y - a.y) > fabs(b.x - a.x);
        double t0 = vertical ? a.y : a.x, t1 = vertical ? b.y : b.x;
        double z0 = vertical ? a.x : a.y, z1 = vertical ? b.x : b.y;
        double span = t1 - t0;
        int along_limit = vertical ? im->h : im->w, across_limit = vertical ? im->w : im->h;
        /* The side's length along its major axis, in pixels: 4 to 256. */
        if (!(fabs(span) >= 4 && fabs(span) <= 256 &&
              (reporting || (t0 >= 0 && t1 >= 0 && t0 < along_limit && t1 < along_limit)))) return 0;
        int direction = ((span > 0) != vertical) ? 1 : -1;
        int step = direction * (vertical ? 1 : im->stride);
        double sum_t = 0, sum_z = 0, sum_tt = 0, sum_tz = 0;
        double clearance0 = 0, clearance1 = 0, strength = 0;
        if (reporting) {
            vec2 prev = quad[(side + 3) & 3], next = quad[(side + 2) & 3];
            double px = prev.x - a.x, py = prev.y - a.y, qx = next.x - b.x, qy = next.y - b.y;
            clearance0 = fabs((b.y - a.y) * px - (b.x - a.x) * py) / (fabs(span) * vec_length(px, py));
            clearance1 = fabs((b.y - a.y) * qx - (b.x - a.x) * qy) / (fabs(span) * vec_length(qx, qy));
        }
        int first = (int)fmax(0, ceil(fmin(t0, t1) + 1));
        int last = (int)fmin(along_limit - 1, floor(fmax(t0, t1) - 1));
        int count = 0;
        double sum_w = 0;
        for (int t = first; t <= last; t++) {
            double weight = 1;
            if (reporting) {
                /* A pixel within half a pixel of an adjoining side can straddle
                 * both edges. Its full three-pixel profile is clear at distance 3. */
                double clearance = fmin(fabs(t - t0) * clearance0, fabs(t - t1) * clearance1);
                if (clearance <= 0.5) continue;
                double fraction = fmin(1, (clearance - 0.5) / 2.5);
                weight = fraction * fraction;
            }
            double z = z0 + (t - t0) * (z1 - z0) / span;
            if (!(z >= 2.5 && z < across_limit - 3.5)) {
                if (reporting) continue;
                return 0;
            }
            int center = (int)floor(z + 0.5);
            const uint8_t *p = im->p + (size_t)(vertical ? t : center) * im->stride + (vertical ? center : t);
            int v[7];
            for (int k = 0; k < 7; k++) v[k] = p[(int64_t)(k - 3) * step] ^ (im->invert ? 255 : 0);
            double white = fmax(v[0], fmax(v[1], v[2])), black = fmin(v[3], fmin(v[4], v[5]));
            if (white - black < 20) continue; /* grey levels: too flat a step to locate */
            double mid = 0.5 * (white + black);
            int k = 1;
            while (k < 5 && v[k + 1] > mid) k++;
            if (v[k] < mid || v[k + 1] > mid || v[k] == v[k + 1]) continue;
            if (reporting) {
                /* Coverage divides by contrast, so the inverse variance of the
                 * crossing position is proportional to squared contrast. */
                weight *= (white - black) * (white - black);
                strength += weight * (v[k] - v[k + 1]) / (white - black);
            }
            double coverage = (v[k] + v[k + 1] - 2 * black) / (white - black);
            double offset = k - 3.5 + coverage;
            double along = t - t0, across = center + direction * offset - z0;
            sum_w += weight;
            sum_t += weight * along, sum_z += weight * across;
            sum_tt += weight * along * along, sum_tz += weight * along * across;
            count++;
        }
        if (count < 3) return 0;
        confidence[side] = strength / sum_w;
        double spread = sum_w * sum_tt - sum_t * sum_t;
        if (!(spread > 0)) return 0;
        double slope = (sum_w * sum_tz - sum_t * sum_z) / spread;
        nx[side] = vertical ? 1 : -slope;
        ny[side] = vertical ? -slope : 1;
        intercept[side] = z0 - slope * t0 + (sum_z - slope * sum_t) / sum_w;
    }
    for (int i = 0; i < 4; i++) {
        int j = (i + 3) & 3;
        double det = nx[i] * ny[j] - nx[j] * ny[i];
        /* det is the sine of the angle between the two lines times the lengths of their normals (each 1 or more). */
        if (fabs(det) < 0.1) return 0;
        measured[i].x = (intercept[i] * ny[j] - intercept[j] * ny[i]) / det;
        measured[i].y = (nx[i] * intercept[j] - nx[j] * intercept[i]) / det;
        /* At a projected corner the two lines extrapolate from inside the
         * frame; allow the full profile width in the normal direction: the
         * profile reaches 3 pixels either side of the rim. */
        double reach = reporting && !sample_is_observed(im, quad[i].x, quad[i].y) ? 3.0 : 1.5;
        if (!(hypot(measured[i].x - quad[i].x, measured[i].y - quad[i].y) * fabs(det) <= reach)) return 0;
        if (reporting) {
            /* Spread-out transitions carry less information about the crossing.
             * Attenuate the corner displacement using the less certain side. */
            double w = sqrt(fmin(1, fmin(confidence[i], confidence[j])));
            measured[i].x = quad[i].x + w * (measured[i].x - quad[i].x);
            measured[i].y = quad[i].y + w * (measured[i].y - quad[i].y);
        }
    }
    return 1;
}

/* When the border is narrower than two pixels, the payload bleeds into the
 * inner edge samples. A nearly axis-aligned side still covers a common
 * fraction of the outer pixel along its length. Measure that coverage
 * only if the exterior row is light and the border row is uniform. */
static int compact_raster_quad(const image_view *im, const vec2 prior[4], vec2 out[4],
                               double black, double white) {
    const double contrast = white - black;
    if (contrast < 20) return 0; /* grey levels */
    memcpy(out, prior, 4 * sizeof *out);
    int axes = 0;
    for (int k = 0; k < 4; k++) {
        int next = (k + 1) & 3;
        vec2 a = prior[k], b = prior[next];
        int vertical = fabs(a.y - b.y) > fabs(a.x - b.x);
        axes |= vertical << k;
        double t0 = vertical ? a.y : a.x, t1 = vertical ? b.y : b.x;
        double z0 = vertical ? a.x : a.y, z1 = vertical ? b.x : b.y;
        if (fabs(z1 - z0) > 2 || fabs(t1 - t0) < 6) return 0;
        int first = (int)ceil(fmin(t0, t1) + 2), last = (int)floor(fmax(t0, t1) - 2);
        int z = (int)floor(0.5 * (z0 + z1) + 0.5);
        int dir = ((t1 > t0) != vertical) ? 1 : -1;
        if (first < 0 || last >= (vertical ? im->h : im->w) || last - first < 2 ||
            z < 3 || z >= (vertical ? im->w : im->h) - 3) return 0;
        int step = dir * (vertical ? 1 : im->stride);
        double side = 0;
        /* The outermost substantially inked row can be either neighbour of
         * the rounded prior. Its adjacent exterior must be a quiet zone. */
        int found = 0;
        for (int i = -1; i <= 1 && !found; i++) {
            int pos = z + i * dir;
            int lo = 255, hi = 0, outside = 255, inside = 255;
            for (int t = first; t <= last; t++) {
                const uint8_t *p = im->p + (size_t)(vertical ? t : pos) * im->stride + (vertical ? pos : t);
                int mask = im->invert ? 255 : 0, v = *p ^ mask;
                if (v < lo) lo = v;
                if (v > hi) hi = v;
                int o = p[-step] ^ mask, n = p[step] ^ mask;
                if (o < outside) outside = o;
                if (n < inside) inside = n;
            }
            /* As fractions of the contrast: the exterior within 0.1 of white, the row uniform within 0.1 with its
             * darkest pixel at least 0.1 below white, and the interior within 0.2 of black. */
            if (outside < white - 0.1 * contrast || hi - lo > 0.1 * contrast ||
                lo > white - 0.1 * contrast || inside > black + 0.2 * contrast) continue;
            side = pos + dir * (fmin(1, fmax(0, (lo - black) / contrast)) - 0.5);
            found = 1;
        }
        if (!found) return 0;
        if (vertical) out[k].x = out[next].x = side;
        else out[k].y = out[next].y = side;
    }
    return axes == 5 || axes == 10;
}

/* Recover cell levels from the original pixels of an under-resolved grid. A pixel
 * sees a bilinear mixture of four cell centres. Accumulate its least-squares
 * normal equations locally: each centre couples only to its eight neighbours.
 * The ordinary interpolated read seeds cells without enough native support. */
static NAPA_NOINLINE void unmix_tiny_payload(const image_view *im, const double H[9], double grid[64],
                                             int compact, double black, double white, const family_layout *family,
                                             const uint64_t *measured_code, double *binary_threshold) {
    vec2 a = project(H, 0.5, 0), b = project(H, 0.5, 1);
    vec2 c = project(H, 0, 0.5), d = project(H, 1, 0.5);
    double dv = (b.x-a.x)*(b.x-a.x) + (b.y-a.y)*(b.y-a.y);
    double du = (d.x-c.x)*(d.x-c.x) + (d.y-c.y)*(d.y-c.y);
    /* du and dv are squared: unless compact, one cell axis must be at least twice the other. */
    if (!compact && fmax(du, dv) < 4 * fmin(du, dv)) return;
    double x0 = im->w, y0 = im->h, x1 = 0, y1 = 0;
    for (int k = 0; k < 4; k++) {
        vec2 p = project(H, k == 1 || k == 2, k >= 2);
        x0 = fmin(x0, p.x), x1 = fmax(x1, p.x);
        y0 = fmin(y0, p.y), y1 = fmax(y1, p.y);
    }
    /* The bounding box must be inside the image and under 8192 pixels. */
    if (!(x0 >= 0 && x1 < im->w && y0 >= 0 && y1 < im->h &&
          (x1 - x0 + 1) * (y1 - y0 + 1) < 8192)) return;
    double normal[64][9] = {{0}}, observations[64] = {0};
    int xmin = (int)ceil(x0), xmax = (int)x1, ymin = (int)ceil(y0), ymax = (int)y1;
    for (int y = ymin; y <= ymax; y++) {
        for (int x = xmin; x <= xmax; x++) {
            double ax = H[0] - x * H[6], bx = H[1] - x * H[7];
            double ay = H[3] - y * H[6], by = H[4] - y * H[7];
            double dx = x - H[2], dy = y - H[5], det = ax * by - bx * ay;
            if (fabs(det) <= 1e-10) continue;
            double u = 8 * (by * dx - bx * dy) / det - 0.5, v = 8 * (ax * dy - ay * dx) / det - 0.5;
            if (!(u >= 0 && u < 7 && v >= 0 && v < 7)) continue;
            int col = (int)u, row = (int)v;
            u -= col, v -= row;
            double weight[4] = {(1-u)*(1-v), u*(1-v), (1-u)*v, u*v};
            double level = im->p[(size_t)y * im->stride + x] ^ (im->invert ? 255 : 0);
            for (int i = 0; i < 4; i++) {
                int cell = (row + (i >> 1)) * 8 + col + (i & 1);
                observations[cell] += weight[i] * level;
                for (int j = 0; j < 4; j++) {
                    int neighbour = 4 + 3 * ((j >> 1) - (i >> 1)) + (j & 1) - (i & 1);
                    normal[cell][neighbour] += weight[i] * weight[j];
                }
            }
        }
    }
    /* The four interpolation weights sum to one, so summing a normal-matrix
     * row gives the fractional number of pixels supporting that cell. Fill
     * only a missing fraction of one native sample with the measured rim ink. */
    if (compact) {
        for (int cell = 0; cell < 64; cell++) {
            if (cell >= 8 && cell < 56 && cell % 8 != 0 && cell % 8 != 7) continue;
            double support = 0;
            for (int k = 0; k < 9; k++) support += normal[cell][k];
            double missing = fmax(0, 1 - support);
            normal[cell][4] += missing;
            observations[cell] += missing * black;
        }
    }
    /* Alternate sweep directions so the solution propagates across the grid
     * from both ends. Nonzero off-diagonals always refer to in-grid neighbours. */
    for (int pass = 0; pass < 4; pass++) {
        for (int n = 0; n < 64; n++) {
            int cell = (pass & 1) ? 63 - n : n;
            /* The diagonal sums the squared weights of this cell's pixels, plus any filled rim: below 0.01 the
             * cell has almost no support. */
            if (normal[cell][4] < 0.01) continue;
            double rhs = observations[cell];
            for (int k = 0; k < 9; k++)
                if (k != 4 && normal[cell][k] != 0)
                    rhs -= normal[cell][k] * grid[cell + 8 * (k / 3 - 1) + k % 3 - 1];
            /* Constrain this radiance estimate before it contributes to adjacent cells. */
            grid[cell] = fmin(255, fmax(0, rhs / normal[cell][4]));
        }
    }
    if (binary_threshold != NULL) {
        /* Weak preliminary labels cannot supply the final ink pattern. With
         * native pixel weights fixed, minimize the residual for each cell over
         * the two measured levels, keeping its neighbours at their last bit. */
        double ink = 255, paper = 0, measured[64];
        memcpy(measured, grid, sizeof measured);
        for (int k = 0; k < 64; k++) {
            ink = fmin(ink, grid[k]);
            paper = fmax(paper, grid[k]);
        }
        /* A single unmixed cell can overshoot the paper brightness. When raw
         * preliminary bits are available, use the brighter of the quiet ring
         * and the mean radiance of the cells originally read as white. */
        if (measured_code != NULL) {
            double sum = 0;
            int count = 0;
            for (int k = 0; k < family->nbits; k++) {
                if ((*measured_code >> (family->nbits - 1 - k)) & 1u) {
                    sum += grid[family->cell[k]];
                    count++;
                }
            }
            if (count > 0) paper = fmax(white, sum / count);
        }
        *binary_threshold = 0.5 * (ink + paper);
        for (int k = 0; k < 64; k++) grid[k] = grid[k] > *binary_threshold ? paper : ink;
        for (int pass = 0; pass < 4; pass++) {
            int changed = 0;
            for (int n = 0; n < 36; n++) {
                int k = pass & 1 ? 35 - n : n;
                int cell = (1 + k / 6) * 8 + 1 + k % 6;
                if (normal[cell][4] < 0.01) continue;
                double rhs = observations[cell];
                for (int j = 0; j < 9; j++)
                    if (j != 4 && normal[cell][j] != 0)
                        rhs -= normal[cell][j] * grid[cell + 8 * (j / 3 - 1) + j % 3 - 1];
                measured[cell] = fmin(paper, fmax(ink, rhs / normal[cell][4]));
                double bit_level = measured[cell] > *binary_threshold ? paper : ink;
                changed |= grid[cell] != bit_level;
                grid[cell] = bit_level;
            }
            if (!changed) break;
        }
        /* Report photometric margins from the measurements that chose each bit. */
        memcpy(grid, measured, sizeof measured);
    }
}

/* A compact cell spans at most two native pixels in area. Model its sampled
 * intensity as background + gain * bit + spill * sum(neighbouring bits).
 * The first fit supplies the provisional print orientation. Only neighbours
 * are subtracted from a final sample; the centre bit is measured anew. */
static NAPA_NOINLINE double compact_threshold(const family_layout *family, uint64_t prior, uint64_t uncertain,
                                              const double samples[64], double grid[64],
                                              double black, double white, int min_contrast) {
    int light[64] = {0};
    double estimate[64] = {0};
    /* An uncertain label supplies neither a calibration point nor a known
     * neighbour level. Its expected contribution is half of a light cell. */
    for (int k = 0; k < 36; k++) {
        int i = family->cell[k];
        light[i] = (int)((prior >> (35 - k)) & 1);
        estimate[i] = uncertain >> (35 - k) & 1 ? 0.5 : light[i];
    }
    double neighbours[36];
    double normal[3][4] = {{0}}, coeff[3];
    for (int k = 0; k < 36; k++) {
        const int i = family->cell[k];
        neighbours[k] = estimate[i - 8] + estimate[i + 8] + estimate[i - 1] + estimate[i + 1];
        if (uncertain >> (35 - k) & 1) continue;
        const double row[4] = {1, light[i], neighbours[k], samples[i]};
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 4; c++) normal[r][c] += row[r] * row[c];
    }
    double center = 0.5 * (black + white);
    /* A physical 2D separable blur has non-negative dark radiance (allowing two
     * grey levels of quantization), white radiance at most ten grey levels above
     * 255 (allowing illumination slope across a bright tag), and cardinal neighbour
     * spill at most half the centre cell gain (3-tap kernel b <= 1/4). Require at
     * least 12 certain payload cells and mean squared residual below half the
     * squared bit-decision margin (0.5 * coeff[1])^2; a quad pulled onto an inner
     * border fails this fit and keeps the unbiased rim midpoint instead of fitting
     * a split to the prior. */
    if (!(solve_linear((double *)normal, 3, coeff) && coeff[0] >= -2 && coeff[1] > min_contrast &&
          coeff[0] + coeff[1] <= 265 && coeff[2] >= 0 && 2 * coeff[2] <= coeff[1]))
        return center;
    double sse = 0;
    int n_fit = 0;
    for (int k = 0; k < 36; k++) {
        if (uncertain >> (35 - k) & 1) continue;
        const int i = family->cell[k];
        const double residual = samples[i] - (coeff[0] + coeff[1] * light[i] + coeff[2] * neighbours[k]);
        sse += residual * residual;
        n_fit++;
    }
    if (!(n_fit >= 12 && 8 * sse <= n_fit * coeff[1] * coeff[1])) return center;
    center = coeff[0] + 0.5 * coeff[1];
    for (int k = 0; k < 36; k++) {
        const int i = family->cell[k];
        grid[i] = samples[i] - coeff[2] * neighbours[k];
    }

    /* Only move the threshold into a measured gap if it better separates the
     * two provisional classes. Bound the adjustment by half the distance
     * from the rim midpoint to either class. Keep the nominal threshold on ties. */
    struct { double value; int light; } ordered[36];
    int errors = 0, best = 0, count = 0;
    for (int k = 0; k < 36; k++) {
        const int i = family->cell[k];
        const double value = grid[i];
        if (uncertain >> (35 - k) & 1) continue;
        best += (value > center) != light[i];
        errors += !light[i]; /* every cell is light with the threshold below all samples */
        int j = count++;
        while (j > 0 && ordered[j - 1].value > value) {
            ordered[j] = ordered[j - 1];
            j--;
        }
        ordered[j].value = value;
        ordered[j].light = light[i];
    }
    double threshold = center;
    for (int k = 0; k + 1 < count; k++) {
        errors += ordered[k].light ? 1 : -1;
        if (errors > best || ordered[k].value == ordered[k + 1].value) continue;
        double split = 0.5 * (ordered[k].value + ordered[k + 1].value);
        double distance = fabs(split - center);
        if (distance <= 0.25 * (white - black) && (errors < best || distance < fabs(threshold - center))) {
            best = errors;
            threshold = split;
        }
    }
    return threshold;
}

/* Along a compact print aligned with the sensor axes, all pixels in a column
 * mix the same two cell columns. The same holds for rows. Estimate the two
 * separable mixtures from the pixels before looking up any dictionary word. */
enum { COMPACT_SAMPLES = 24 };
typedef struct {
    int count, first, cell[COMPACT_SAMPLES];
    double fraction[COMPACT_SAMPLES];
} compact_axis;

static int compact_axis_samples(double start, double end, int extent, compact_axis *axis) {
    double pitch = (end - start) / 8;
    if (fabs(end - start) < 6 || fabs(end - start) > COMPACT_SAMPLES) return 0;
    double first_center = start + 0.5 * pitch, last_center = end - 0.5 * pitch;
    double low = fmin(first_center, last_center), high = fmax(first_center, last_center);
    if (low < 0 || high >= extent - 1) return 0;
    axis->first = (int)ceil(low);
    axis->count = (int)ceil(high) - axis->first;
    for (int i = 0; i < axis->count; i++) {
        double offset = (axis->first + i - start) / pitch - 0.5;
        int cell = (int)floor(offset);
        if (cell < 0 || cell > 6) return 0;
        axis->cell[i] = cell;
        axis->fraction[i] = offset - cell;
    }
    return axis->count >= 6;
}

/* With the opposite axis and ink pattern fixed, the least-squares mixture for
 * a column (or row) is a single projection. Flat profiles provide no slope. */
static void estimate_axis_fractions(compact_axis *along, const compact_axis *across, int column,
                                    const double bits[64], double pixels[][COMPACT_SAMPLES]) {
    int step = column ? 1 : 8, other_step = column ? 8 : 1;
    for (int i = 0; i < along->count; i++) {
        double numerator = 0, denominator = 0;
        for (int j = 0; j < across->count; j++) {
            int k = along->cell[i] * step + across->cell[j] * other_step;
            double f = across->fraction[j];
            double a = bits[k] + f * (bits[k + other_step] - bits[k]);
            double b = bits[k + step] + f * (bits[k + step + other_step] - bits[k + step]);
            double observed = column ? pixels[j][i] : pixels[i][j];
            numerator += (observed - a) * (b - a);
            denominator += (b - a) * (b - a);
        }
        if (denominator > 0) {
            const double fraction = numerator / denominator;
            along->fraction[i] = fraction > 0 ? (fraction < 1 ? fraction : 1) : 0;
        }
    }
}

/* Native pixels between the payload cell centres of an axis-aligned compact
 * grid, scaled from the darkest sample to paper, with the two cells that each
 * pixel column and row mixes. */
typedef struct {
    compact_axis cols, rows;
    double pixels[COMPACT_SAMPLES][COMPACT_SAMPLES], black, white, upper_midpoint;
} aligned_mixture;

static int aligned_mixture_samples(const image_view *im, const vec2 q[4], double rim_ink, double white,
                                   int min_contrast, aligned_mixture *m) {
    int vertical = q[0].x == q[1].x;
    if (vertical ? (q[0].y != q[3].y || q[2].x != q[3].x || q[1].y != q[2].y)
                 : (q[0].y != q[1].y || q[0].x != q[3].x || q[2].y != q[3].y || q[1].x != q[2].x)) return 0;
    compact_axis *cols = &m->cols, *rows = &m->rows;
    if (!compact_axis_samples(vertical ? q[0].y : q[0].x, vertical ? q[1].y : q[1].x,
                              vertical ? im->h : im->w, cols) ||
        !compact_axis_samples(vertical ? q[0].x : q[0].y, vertical ? q[3].x : q[3].y,
                              vertical ? im->w : im->h, rows)) return 0;

    double black = 255, paper = 0;
    for (int y = 0; y < rows->count; y++) {
        for (int x = 0; x < cols->count; x++) {
            int u = cols->first + x, v = rows->first + y;
            const uint8_t *row = im->p + (size_t)(vertical ? u : v) * im->stride;
            double value = row[vertical ? v : u] ^ (im->invert ? 255 : 0);
            if (value < black) black = value;
            if (value > paper) paper = value;
            m->pixels[y][x] = value;
        }
    }
    if (paper <= black) return 0;
    white = fmax(white, paper);
    /* Shared-fraction estimation needs actual mixed pixels. A digital crop
     * with ambiguous rim geometry cannot supply subpixel fractions. */
    const double band = fmin(min_contrast, 0.25 * (paper - black));
    int mixed = 0;
    for (int y = 0; y < rows->count; y++) {
        for (int x = 0; x < cols->count; x++) {
            double value = m->pixels[y][x];
            mixed |= value > black + band && value < paper - band;
            m->pixels[y][x] = (value - black) / (white - black);
        }
    }
    if (!mixed) return 0;
    m->black = black, m->white = white;
    /* Pooling a tilted rim can erase a change of pixel phase along an edge.
     * Trust that approximation only if the payload threshold is consistent
     * with a half-ink mixture: allow one mixed-pixel band above the interior
     * midpoint, or the higher ink estimate from a rim contaminated by paper. */
    m->upper_midpoint = 0.5 * (white + fmax(black + 2 * band, rim_ink));
    return 1;
}

/* A threshold above the half-ink midpoint is consistent with the shared
 * mixtures only when no measured side changes pixel phase along its length. */
static int aligned_mixture_refused(double upper_midpoint, double threshold, const vec2 measured[4]) {
    if (!(threshold > upper_midpoint)) return 0;
    for (int i = 0; i < 4; i++) {
        vec2 a = measured[i], b = measured[(i + 1) % 4];
        if (fmin(fabs(a.x - b.x), fabs(a.y - b.y)) > 0.5) return 1;
    }
    return 0;
}

/* Classify the payload from first-pass bits. Returns the cells that the
 * samples support, with their levels between ink (0) and paper (1). */
static uint64_t solve_aligned_mixture(aligned_mixture *m, double bits[64], double level_out[64]) {
    compact_axis *cols = &m->cols, *rows = &m->rows;
    uint64_t solved = 0;
    for (int pass = 0; pass < 4; pass++) {
        estimate_axis_fractions(cols, rows, 1, bits, m->pixels);
        estimate_axis_fractions(rows, cols, 0, bits, m->pixels);
        double correction[64] = {0}, normal[64][9] = {{0}};
        for (int y = 0; y < rows->count; y++) {
            for (int x = 0; x < cols->count; x++) {
                int k = 8 * rows->cell[y] + cols->cell[x];
                int at[4] = {k, k + 1, k + 8, k + 9};
                double u = cols->fraction[x], v = rows->fraction[y];
                double weights[4] = {(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v};
                double residual = m->pixels[y][x];
                for (int j = 0; j < 4; j++) residual -= weights[j] * bits[at[j]];
                for (int j = 0; j < 4; j++) {
                    correction[at[j]] += weights[j] * residual;
                    for (int b = 0; b < 4; b++) {
                        int offset = 4 + 3 * ((b >> 1) - (j >> 1)) + (b & 1) - (j & 1);
                        normal[at[j]][offset] += weights[j] * weights[b];
                    }
                }
            }
        }
        /* Classify each cell using its own measured residual with its three
         * neighbours held fixed. Unsupported cells keep the original read. */
        int changed = 0;
        for (int y = 1; y < 7; y++) {
            for (int x = 1; x < 7; x++) {
                int k = 8 * y + x;
                if (normal[k][4] <= 0) continue;
                double level = bits[k] + correction[k] / normal[k][4];
                double bit = level > 0.5;
                if (bit != bits[k]) {
                    /* Pixels shared with the next cell must see this decision. */
                    for (int n = 0; n < 9; n++) {
                        int neighbor = k + 8 * (n / 3 - 1) + n % 3 - 1;
                        correction[neighbor] -= normal[k][n] * (bit - bits[k]);
                    }
                    changed = 1;
                }
                bits[k] = bit;
                level_out[k] = level;
                solved |= UINT64_C(1) << k;
            }
        }
        if (!changed) break;
    }
    return solved;
}

/* First-pass payload bits only, on compact axis-aligned grids with mixed pixels.
 * Corners stay fixed. */
static NAPA_NOINLINE int aligned_payload(const image_view *im, const vec2 q[4], const vec2 measured[4],
                                         double grid[64], double threshold, double rim_ink, double white,
                                         int min_contrast) {
    aligned_mixture m;
    if (!aligned_mixture_samples(im, q, rim_ink, white, min_contrast, &m) ||
        aligned_mixture_refused(m.upper_midpoint, threshold, measured)) return 0;
    double bits[64] = {0}, level[64]; /* the eight-cell print has a one-cell black border */
    for (int y = 1; y < 7; y++)
        for (int x = 1; x < 7; x++) bits[8 * y + x] = grid[8 * y + x] > threshold;
    const uint64_t solved = solve_aligned_mixture(&m, bits, level);
    for (int y = 1; y < 7; y++)
        for (int x = 1; x < 7; x++) {
            const int k = 8 * y + x;
            if (solved >> k & 1) grid[k] = threshold + (level[k] - 0.5) * (m.white - m.black);
        }
    return 1;
}

enum { COMPACT_GRID_SHARED = 1, COMPACT_GRID_RASTER, COMPACT_GRID_FILTERED_RASTER, COMPACT_GRID_INTEGRATED,
       COMPACT_GRID_UNVERIFIED_RASTER };

/* A straight printed rim provides a one-dimensional step on the native sensor.
 * Store its coverage and the fraction of its signal that reaches either neighbor. */
typedef struct {
    double position, blur, coverage, exterior, variation;
} compact_step;

static int measure_compact_step(const image_view *im, int vertical, int center, int first, int last,
                                int inward, double ink, double span, compact_step *step) {
    const int count = last - first + 1;
    const int extent = vertical ? im->w : im->h;
    if (count < 3 || count > COMPACT_SAMPLES || first < 0 || last >= (vertical ? im->h : im->w) ||
        center < 2 || center >= extent - 2) return 0;

    /* Six strips parallel to the edge, from three pixels outside the expected
     * transition to two inside. Only the outer four need their median and
     * range; the inner two contribute their darkest sample. */
    int strips[6][COMPACT_SAMPLES];
    double low[6], middle[4], spread[4];
    const int mask = im->invert ? 255 : 0;
    for (int k = 0; k < 6; k++) {
        int at = center + (k - 3) * inward;
        if (at < 0) at = 0;
        if (at >= extent) at = extent - 1;
        const uint8_t *p = im->p + (vertical ? (size_t)first * im->stride + at : (size_t)at * im->stride + first);
        const ptrdiff_t stride = vertical ? im->stride : 1;
        int minimum = 255;
        for (int i = 0; i < count; i++) {
            const int value = p[i * stride] ^ mask;
            strips[k][i] = value;
            if (value < minimum) minimum = value;
        }
        low[k] = (minimum - ink) / span;
        if (k >= 4) continue;
        int sorted[COMPACT_SAMPLES];
        for (int i = 0; i < count; i++) {
            const int value = strips[k][i];
            int j = i;
            while (j > 0 && sorted[j - 1] > value) {
                sorted[j] = sorted[j - 1];
                j--;
            }
            sorted[j] = value;
        }
        middle[k] = (.5 * (sorted[(count - 1) / 2] + sorted[count / 2]) - ink) / span;
        spread[k] = (sorted[count - 1] - sorted[0]) / span;
    }

    /* Choose the pixel containing the transition from the three native edge
     * samples. For a blur [a, 1-2a, a] and paper coverage p, the outside,
     * center and inside intensities are 1-a(1-p), a+(1-2a)p and ap.
     * When another dark border clips the quiet strip, the last two samples
     * give p+a and pa independently of that exterior. Three taps hold a
     * blur whose two standard deviations fit their 1.5 pixel half-width:
     * its variance 2a is at most 9/16. Outside and inside then differ by
     * 1-a > 2/3 across the transition: require half of that step. */
    int peak = -1;
    double best = 2;
    for (int k = 2; k <= 4; k++) {
        const double outside = middle[k - 1], edge = low[k], inside = low[k + 1];
        if (fmax(outside - inside, low[k - 1] - edge) < 1.0 / 3) continue;
        const int clipped = low[k - 2] < outside;
        double blur = 1 - outside + inside;
        if (clipped) {
            const double sum = edge + 2 * inside;
            blur = sum - .5 * (sum + sqrt(fmax(0, sum * sum - 4 * inside)));
        }
        blur = fmin(9.0 / 32, fmax(0, blur));
        const double coverage = fmin(1, fmax(0, (edge - blur) / (1 - 2 * blur)));
        const double d0 = outside - (1 - blur * (1 - coverage));
        const double d1 = edge - (blur + (1 - 2 * blur) * coverage), d2 = inside - blur * coverage;
        /* A clipped exterior can only darken the outside sample. */
        const double error = (clipped && d0 < 0 ? 0 : d0 * d0) + d1 * d1 + d2 * d2;
        if (error < best) {
            peak = k;
            best = error;
            step->blur = blur;
            step->position = center + inward * (k - 3 + coverage - .5);
        }
    }
    /* Along a straight rim the outside strip is constant up to two grey
     * levels of quantization and the payload it sees through two blur taps. */
    if (peak < 0 || spread[peak - 1] > 2 / span + step->blur * step->blur) return 0;
    step->coverage = (step->position - center) * inward - peak + 3.5;
    step->exterior = middle[peak - 2];

    /* On a straight rim, the adjacent payload can brighten the same locations
     * in the edge profile, by no more than it brightens the inner strip.
     * Measure the remaining variation along the edge. */
    double sx = 0, sy = 0, sxx = 0, sxy = 0, inner[COMPACT_SAMPLES], edge[COMPACT_SAMPLES];
    const double per_span = 1 / span;
    for (int i = 0; i < count; i++) {
        const double x = inner[i] = (strips[peak + 1][i] - ink) * per_span;
        const double y = edge[i] = (strips[peak][i] - ink) * per_span;
        sx += x; sy += y; sxx += x * x; sxy += x * y;
    }
    const double denominator = count * sxx - sx * sx;
    const double slope = denominator > 1e-6 ? fmin(1, fmax(0, (count * sxy - sx * sy) / denominator)) : 0;
    double minimum = 2, maximum = -2;
    for (int i = 0; i < count; i++) {
        const double value = edge[i] - slope * inner[i];
        if (value < minimum) minimum = value;
        if (value > maximum) maximum = value;
    }
    step->variation = maximum - minimum;
    return 1;
}

/* Each native pixel integrates a known fraction of the adjacent cell intervals.
 * Least squares over one sensor profile recovers the six payload cells of that
 * axis: `inverse` is the inverse of the normal matrix of those weights. Its
 * diagonal is the variance gain of independent sensor noise in each cell. */
typedef struct {
    int first, count;
    double weight[COMPACT_SAMPLES][6], quiet[COMPACT_SAMPLES], inverse[6][6];
} compact_aperture;

static int measure_compact_aperture(compact_step a, compact_step b, compact_aperture *axis) {
    axis->first = (int)ceil(a.position + .5);
    axis->count = (int)floor(b.position - .5) - axis->first + 1;
    const double pitch = (b.position - a.position) / 8, blur = .5 * (a.blur + b.blur);
    if (axis->count < 6 || axis->count > COMPACT_SAMPLES) return 0; /* six cells need six samples */
    /* Area of each of the eight cell intervals inside the pixels from one
     * before the first profile sample to one after the last. */
    double overlap[COMPACT_SAMPLES + 2][8];
    for (int i = 0; i < axis->count + 2; i++) {
        const int at = axis->first + i - 1;
        for (int j = 0; j < 8; j++) {
            const double lo = a.position + j * pitch, hi = lo + pitch;
            const double left = at - .5 > lo ? at - .5 : lo, right = at + .5 < hi ? at + .5 : hi;
            overlap[i][j] = right > left ? right - left : 0;
        }
    }
    for (int i = 0; i < axis->count; i++) {
        double covered = 0;
        for (int j = 0; j < 8; j++) {
            const double weight = blur * overlap[i][j] + (1 - 2 * blur) * overlap[i + 1][j] + blur * overlap[i + 2][j];
            if (j > 0 && j < 7) axis->weight[i][j - 1] = weight;
            covered += weight;
        }
        axis->quiet[i] = 1 - covered;
    }
    /* Cholesky factor of the normal matrix. The square of each diagonal entry
     * is the support left to that cell once the preceding cells are solved. */
    double lower[6][6], reduced[6][6];
    for (int j = 0; j < 6; j++)
        for (int i = j; i < 6; i++) {
            double sum = 0;
            for (int n = 0; n < axis->count; n++) sum += axis->weight[n][i] * axis->weight[n][j];
            for (int k = 0; k < j; k++) sum -= lower[i][k] * lower[j][k];
            if (i > j) lower[i][j] = sum / lower[j][j];
            else if (sum < 1e-9) return 0; /* no sample holds this cell */
            else lower[j][j] = sqrt(sum);
        }
    for (int j = 0; j < 6; j++)
        for (int i = j; i < 6; i++) {
            double sum = i == j;
            for (int k = j; k < i; k++) sum -= lower[i][k] * reduced[k][j];
            reduced[i][j] = sum / lower[i][i];
        }
    for (int i = 0; i < 6; i++)
        for (int j = 0; j <= i; j++) {
            double sum = 0;
            for (int k = i; k < 6; k++) sum += reduced[k][i] * reduced[k][j];
            axis->inverse[i][j] = axis->inverse[j][i] = sum;
        }
    return 1;
}

/* A rigid translation of an integer raster gives every native pixel the same
 * four mixing weights. Keep the digital sampling policy when those weights
 * account for the measured ink and paper to within two grey levels: half a
 * level of rounding in the sample and in the ink level, and one in the span. */
static int translated_binary_raster(const image_view *im, const compact_step rim[4], int ink, double span) {
    double fx = rim[0].position + .5 - floor(rim[0].position + .5);
    double fy = rim[2].position + .5 - floor(rim[2].position + .5);
    const int reverse_x = fx > .5, reverse_y = fy > .5;
    fx = fmin(fx, 1 - fx); fy = fmin(fy, 1 - fy);
    const int x0 = (int)ceil(rim[0].position + .5), x1 = (int)floor(rim[1].position - .5);
    const int y0 = (int)ceil(rim[2].position + .5), y1 = (int)floor(rim[3].position - .5);
    const int width = x1 - x0 + 1, height = y1 - y0 + 1;
    if (width < 6 || height < 6 || width > COMPACT_SAMPLES || height > COMPACT_SAMPLES) return 0;
    const double dominant = (1 - fx) * (1 - fy) * span;
    uint8_t previous[COMPACT_SAMPLES + 1] = {0};
    for (int j = 0; j < height; j++) {
        const int y = reverse_y ? y1 - j : y0 + j;
        int left = 0, diagonal = 0;
        for (int i = 1; i <= width; i++) {
            const int x = reverse_x ? x1 - i + 1 : x0 + i - 1;
            const double sample = (im->p[(size_t)y * im->stride + x] ^ (im->invert ? 255 : 0)) - ink;
            const double neighbors = span * (fx * (1 - fy) * left + (1 - fx) * fy * previous[i] + fx * fy * diagonal);
            const int bit = sample - neighbors > .5 * dominant;
            if (fabs(sample - neighbors - dominant * bit) > 2) return 0;
            diagonal = previous[i];
            previous[i] = (uint8_t)bit;
            left = bit;
        }
    }
    return 1;
}

/* Select the native pixels of a compact rim. The step of each side is sought
 * in the three pixels around its rounded midpoint, with two more strips
 * outside: both ends of a side must lie within a pixel of the midpoint, and
 * the midpoint two pixels inside the frame. */
static int select_compact_frame(const image_view *im, const vec2 q[4], int min_contrast, int sharpening,
                                compact_frame *frame) {
    double x[2] = {im->w, 0}, y[2] = {im->h, 0};
    for (int i = 0; i < 4; i++) {
        const vec2 a = q[i], b = q[(i + 1) & 3];
        const double dx = fabs(a.x - b.x), dy = fabs(a.y - b.y);
        if (fmin(dx, dy) >= 2) return 0;
        double *edges = dx < dy ? x : y;
        const double at = dx < dy ? .5 * (a.x + b.x) : .5 * (a.y + b.y);
        edges[0] = fmin(edges[0], at); edges[1] = fmax(edges[1], at);
    }
    if (x[0] < 2 || y[0] < 2 || x[1] >= im->w - 2 || y[1] >= im->h - 2 ||
        x[1] - x[0] > COMPACT_SAMPLES || y[1] - y[0] > COMPACT_SAMPLES) return 0;
    /* Reading order: the axis of the first side, the direction of both axes
     * and the half of the print that holds each corner. */
    const int vertical = fabs(q[1].y - q[0].y) > fabs(q[1].x - q[0].x);
    int order = (im->invert != 0) | vertical << 1 | ((vertical ? q[3].x : q[1].x) < q[0].x) << 2 |
                ((vertical ? q[1].y : q[3].y) < q[0].y) << 3;
    for (int i = 0; i < 4; i++)
        order |= (q[i].x < .5 * (x[0] + x[1])) << (4 + 2 * i) | (q[i].y < .5 * (y[0] + y[1])) << (5 + 2 * i);
    frame->pixels = im->p;
    frame->width = im->w, frame->height = im->h, frame->stride = im->stride;
    frame->order = order, frame->min_contrast = min_contrast, frame->sharpening = sharpening;
    frame->centre[0] = (int)floor(x[0] + .5), frame->centre[1] = (int)floor(x[1] + .5);
    frame->centre[2] = (int)floor(y[0] + .5), frame->centre[3] = (int)floor(y[1] + .5);
    frame->first[0] = (int)ceil(y[0] + 1.5), frame->last[0] = (int)floor(y[1] - 1.5);
    frame->first[1] = (int)ceil(x[0] + 1.5), frame->last[1] = (int)floor(x[1] - 1.5);
    frame->box[0] = (int)floor(x[0]) - 1, frame->box[1] = (int)ceil(x[1]) + 1;
    frame->box[2] = (int)floor(y[0]) - 1, frame->box[3] = (int)ceil(y[1]) + 1;
    return 1;
}

static int measure_compact_rim(const image_view *im, const compact_frame *frame, compact_step rim[4],
                               int *ink_out, int *paper_out, double *exterior_out) {
    const uint8_t mask = im->invert ? 255 : 0;
    const int width = frame->box[1] - frame->box[0] + 1;
    uint8_t darkest = 255, lightest = 0;
    for (int j = frame->box[2]; j <= frame->box[3]; j++) {
        const uint8_t *row = im->p + (size_t)j * im->stride + frame->box[0];
        for (int i = 0; i < width; i++) {
            const uint8_t value = row[i] ^ mask;
            if (value < darkest) darkest = value;
            if (value > lightest) lightest = value;
        }
    }
    const int ink = darkest, paper = lightest;
    const double span = paper - ink;
    if (span < frame->min_contrast || span == 0) return 0;
    if (!measure_compact_step(im, 1, frame->centre[0], frame->first[0], frame->last[0], 1, ink, span, &rim[0]) ||
        !measure_compact_step(im, 1, frame->centre[1], frame->first[0], frame->last[0], -1, ink, span, &rim[1]) ||
        !measure_compact_step(im, 0, frame->centre[2], frame->first[1], frame->last[1], 1, ink, span, &rim[2]) ||
        !measure_compact_step(im, 0, frame->centre[3], frame->first[1], frame->last[1], -1, ink, span, &rim[3]))
        return 0;
    const double pitch_x = (rim[1].position - rim[0].position) / 8;
    const double pitch_y = (rim[3].position - rim[2].position) / 8;
    const double blur = fmax(fmax(rim[0].blur, rim[1].blur), fmax(rim[2].blur, rim[3].blur));
    double exterior = 0;
    for (int k = 0; k < 4; k++) {
        /* At the edge bin only the inward blur tap can reach beyond the black
         * border, by the part of the next pixel that the border cell leaves
         * to the payload. Two grey levels of quantization and a second blur
         * tap, or one tap of a clipped exterior, account for the rest. An
         * oblique contour also varies along the unexposed samples. */
        const double pitch = k < 2 ? pitch_x : pitch_y;
        const double leakage = blur * fmin(1, fmax(0, 2 - rim[k].coverage - pitch));
        const double noise = 2 / span + blur * fmax(blur, 1 - rim[k].exterior);
        if (rim[k].variation > leakage + noise) return 0;
        exterior = fmax(exterior, rim[k].exterior);
    }
    *ink_out = ink; *paper_out = paper; *exterior_out = exterior;
    return 1;
}

/* The corners of the measured rim in the quad's own order. */
static void compact_rim_corners(const compact_cells *m, vec2 corner[4]) {
    for (int i = 0; i < 4; i++) {
        corner[i].x = m->edge[m->frame.order >> (4 + 2 * i) & 1 ? 0 : 1];
        corner[i].y = m->edge[m->frame.order >> (5 + 2 * i) & 1 ? 2 : 3];
    }
}

/* Classify the measured cells with the pixel mixtures shared along the rim's
 * own rows and columns. A mixture attenuates a cell toward the threshold:
 * only a cell measured below the mean level of the read is classified.
 * Unsupported cells keep their measured level as well. */
static void refine_compact_cells(aligned_mixture *mixture, const float measured[36], float refined[36]) {
    double bits[64] = {0}, level[64], mean = 0;
    for (int k = 0; k < 36; k++) bits[8 * (k / 6) + k % 6 + 9] = measured[k] > 0, mean += fabs(measured[k]) / 36;
    const uint64_t solved = solve_aligned_mixture(mixture, bits, level);
    for (int k = 0; k < 36; k++) {
        const int cell = 8 * (k / 6) + k % 6 + 9;
        refined[k] = (solved >> cell & 1) && fabs(measured[k]) < mean
            ? (float)((level[cell] - 0.5) * (mixture->white - mixture->black)) : measured[k];
    }
}

/* Measure the rim that the frame selects, and whether a translated integer
 * raster explains the pixels inside it. */
static NAPA_NOINLINE void measure_compact_edges(const image_view *im, const compact_frame *frame, compact_cells *m,
                                                compact_step rim[4], double *exterior) {
    m->frame = *frame;
    m->rim = m->cells = m->mixture = 0;
    if (!measure_compact_rim(im, frame, rim, &m->ink, &m->paper, exterior)) return;
    for (int k = 0; k < 4; k++) m->edge[k] = rim[k].position;
    m->rim = translated_binary_raster(im, rim, m->ink, m->paper - m->ink) ? COMPACT_GRID_FILTERED_RASTER
                                                                           : COMPACT_GRID_INTEGRATED;
}

/* Estimate cell levels from the exterior edge response. Each level is stored
 * relative to the decision threshold, so that it holds for any quad that
 * selects the same native pixels. `measured` gives the sides of the quad
 * being read: its threshold must be consistent with the shared mixtures
 * before they refine the cells. */
static NAPA_NOINLINE void measure_compact_cells(const image_view *im, compact_cells *m, const compact_step rim[4],
                                                double exterior, double threshold, const vec2 measured[4]) {
    const compact_frame *frame = &m->frame;
    m->cells = 1;
    compact_aperture col_aperture, row_aperture;
    if (!measure_compact_aperture(rim[0], rim[1], &col_aperture) ||
        !measure_compact_aperture(rim[2], rim[3], &row_aperture))
        return;
    const compact_aperture *cols = &col_aperture, *rows = &row_aperture;
    const int mask = im->invert ? 255 : 0, ink = m->ink;
    const double span = m->paper - ink;
    const double pitch_x = (rim[1].position - rim[0].position) / 8;
    const double pitch_y = (rim[3].position - rim[2].position) / 8;
    /* Solve the column cells of each sensor row, then accumulate the row
     * weights of those six levels for the solve along the other axis. */
    double weighted[6][6] = {{0}};
    for (int j = 0; j < rows->count; j++) {
        const uint8_t *line = im->p + (size_t)(j + rows->first) * im->stride + cols->first;
        double projected[6] = {0};
        for (int i = 0; i < cols->count; i++) {
            const double level = (line[i] ^ mask) - ink - cols->quiet[i] * span;
            for (int k = 0; k < 6; k++) projected[k] += cols->weight[i][k] * level;
        }
        for (int k = 0; k < 6; k++) {
            double solved = -rows->quiet[j] * span;
            for (int n = 0; n < 6; n++) solved += cols->inverse[k][n] * projected[n];
            for (int n = 0; n < 6; n++) weighted[n][k] += rows->weight[j][n] * solved;
        }
    }
    const int vertical = frame->order >> 1 & 1, reverse_x = frame->order >> 2 & 1, reverse_y = frame->order >> 3 & 1;
    /* The inverse of each axis amplifies independent sensor noise by the
     * square root of its diagonal. */
    double col_gain[6], row_gain[6];
    for (int k = 0; k < 6; k++) {
        col_gain[k] = 1 / sqrt(cols->inverse[k][k]);
        row_gain[k] = 1 / sqrt(rows->inverse[k][k]);
    }
    const double per_span = 1 / span;
    double deviation = 0;
    for (int r = 1; r < 7; r++)
        for (int c = 1; c < 7; c++) {
            int ix = vertical ? r : c, iy = vertical ? c : r;
            if (reverse_x) ix = 7 - ix;
            if (reverse_y) iy = 7 - iy;
            double level = 0;
            for (int n = 0; n < 6; n++) level += rows->inverse[iy - 1][n] * weighted[n][ix - 1];
            /* Bound the high-frequency correction by the inverse filter's
             * noise gain, using the local interpolant as the reference. */
            const double gain = col_gain[ix - 1] * row_gain[iy - 1];
            if (gain < 1) {
                const vec2 p = {rim[0].position + (ix + .5) * pitch_x, rim[2].position + (iy + .5) * pitch_y};
                const double local = sample_tiny_cell(im, p, frame->sharpening / 100.0) - ink;
                level = local + (level - local) * gain;
            }
            const float above = (float)(level - .5 * span);
            m->measured[6 * (r - 1) + c - 1] = above;
            const double fraction = above * per_span + .5;
            deviation += fabs(fraction - (fraction > .5));
        }
    /* A two-level print leaves each cell at ink or at paper. Allow the
     * caller's contrast floor, its bound on a level's noise, at each of the
     * two levels. A narrow quiet strip may also attenuate the estimate of
     * paper. */
    if (deviation / 36 > 2 * frame->min_contrast / span + fmax(0, 1 - exterior)) return;
    m->cells = 2;
    vec2 corner[4];
    compact_rim_corners(m, corner);
    aligned_mixture mixture;
    if (!aligned_mixture_samples(im, corner, ink, m->paper, frame->min_contrast, &mixture)) return;
    m->upper_midpoint = mixture.upper_midpoint;
    m->mixture = 1;
    if (aligned_mixture_refused(m->upper_midpoint, threshold, measured)) return;
    refine_compact_cells(&mixture, m->measured, m->refined);
    m->mixture = 2;
}

/* Whether every corner of the quad lies within half a pixel of the measured
 * rim: both then round to the same native pixels. */
static int on_compact_rim(const compact_cells *m, const vec2 q[4]) {
    vec2 corner[4];
    compact_rim_corners(m, corner);
    for (int i = 0; i < 4; i++)
        if (fabs(q[i].x - corner[i].x) > .5 || fabs(q[i].y - corner[i].y) > .5) return 0;
    return 1;
}

/* Read integrated native cells before the dictionary lookup. Only sample
 * coordinates use the measured rim. The caller retains its fitted quad for
 * refinement and for the reported corners. An earlier measurement of the
 * same print is reused: one that selected the same native pixels, or whose
 * rim the final quad lies on in the same reading order. */
static NAPA_NOINLINE int read_integrated_cells(const image_view *im, const vec2 q[4], double grid[64],
                                               double threshold, int min_contrast, int sharpening, int rough,
                                               int cells, const compact_cells *early, compact_cells *measurement) {
    compact_frame frame;
    if (!select_compact_frame(im, q, min_contrast, sharpening, &frame)) return 0;
    compact_cells local;
    compact_cells *fresh = measurement != NULL ? measurement : &local;
    const compact_cells *m = early;
    compact_step rim[4];
    double exterior = 0;
    const int reused = early != NULL && early->rim && (early->cells || !cells) &&
                       memcmp(&early->frame, &frame, offsetof(compact_frame, centre)) == 0 &&
                       (memcmp(&early->frame, &frame, sizeof frame) == 0 || (!rough && on_compact_rim(early, q)));
    if (!reused) {
        measure_compact_edges(im, &frame, fresh, rim, &exterior);
        m = fresh;
    } else if (measurement != NULL) {
        *measurement = *early; /* later reads of nearby quads share it in turn */
    }
    if (m->rim == COMPACT_GRID_FILTERED_RASTER) return COMPACT_GRID_FILTERED_RASTER;
    if (m->rim != COMPACT_GRID_INTEGRATED || !cells) return 0;
    /* Fitted samples read a rim of two native pixels per cell in area. */
    if ((m->edge[1] - m->edge[0]) * (m->edge[3] - m->edge[2]) >= 2 * 64) return 0;
    /* The reported corners remain those of the fitted quad. After
     * refinement, cells measured from the rim describe that quad only
     * where it lies on the rim. */
    if (!rough && !on_compact_rim(m, q)) return 0;
    vec2 corner[4];
    compact_rim_corners(m, corner);
    if (!reused) measure_compact_cells(im, fresh, rim, exterior, threshold, q);
    if (m->cells != 2) return 0;
    const float *above = m->measured;
    float refined[36];
    if (m->mixture && !aligned_mixture_refused(m->upper_midpoint, threshold, q)) {
        above = m->refined;
        if (m->mixture != 2) {
            /* The preliminary threshold did not admit the shared mixtures. */
            aligned_mixture mixture;
            if (aligned_mixture_samples(im, corner, m->ink, m->paper, min_contrast, &mixture)) {
                refine_compact_cells(&mixture, m->measured, refined);
                above = refined;
            } else {
                above = m->measured;
            }
        }
    }
    for (int k = 0; k < 36; k++) grid[8 * (k / 6) + k % 6 + 9] = threshold + above[k];
    return COMPACT_GRID_INTEGRATED;
}

/* For a pixel-aligned, two-level raster, adjacent pixel rows and columns
 * change only at cell boundaries. Find integer cell centres consistent with
 * every observed transition. If two compatible raster phases place a centre
 * on different sides of a transition, the samples are ambiguous. */
static int raster_centres(int size, uint32_t changes, int centres[8]) {
    int found = 0;
    for (int phase = 0; phase < 8; phase++) {
        int edge[9];
        uint32_t allowed = 0;
        for (int k = 0; k <= 8; k++) {
            edge[k] = (k * size + phase) / 8;
            allowed |= 1u << edge[k];
        }
        if (changes & ~allowed) continue;
        for (int k = 0; k < 8; k++) {
            int x = (edge[k] + edge[k + 1] - 1) / 2;
            if (found) {
                uint32_t before = (1u << (centres[k] + 1)) - 1;
                uint32_t after = (1u << (x + 1)) - 1;
                if (changes & (before ^ after)) return 0;
            }
            centres[k] = x;
        }
        found = 1;
    }
    return found;
}

static NAPA_NOINLINE int read_compact_raster(const image_view *im, const vec2 q[4], double grid[64],
                                             double threshold, vec2 bounds[4], int min_contrast) {
    int x0 = im->w, y0 = im->h, x1 = -1, y1 = -1;
    for (int i = 0; i < 4; i++) {
        vec2 a = q[i], b = q[(i + 1) & 3];
        if (!(a.x >= 0 && a.x < im->w && a.y >= 0 && a.y < im->h) ||
            fmin(fabs(a.x - b.x), fabs(a.y - b.y)) >= 1) return 0;
        if (fabs(a.x - b.x) < fabs(a.y - b.y)) {
            int edge = (int)ceil(.5 * (a.x + b.x));
            if (b.y > a.y) x1 = edge - 1;
            else x0 = edge;
        } else {
            int edge = (int)ceil(.5 * (a.y + b.y));
            if (b.x > a.x) y0 = edge;
            else y1 = edge - 1;
        }
    }
    int w = x1 - x0 + 1, h = y1 - y0 + 1;
    if (w < 8 || h < 8 || w > 24 || h > 24 || x0 < 1 || y0 < 1 || x1 >= im->w - 1 || y1 >= im->h - 1) return 0;
    uint32_t rows[24], columns_changed = 0, rows_changed = 0;
    const uint8_t *p = im->p + (size_t)y0 * im->stride + x0;
    const int mask = im->invert ? 255 : 0;
    int ink_min = 255, ink_max = 0, paper_min = 256, paper_max = 0;
    int quiet_min = 255;
    const int cutoff = (int)threshold;
    for (int y = 0; y < h; y++, p += im->stride) {
        if ((p[0] ^ mask) > cutoff || (p[w - 1] ^ mask) > cutoff) return 0;
        int left = p[-1] ^ mask, right = p[w] ^ mask;
        if (left < quiet_min) quiet_min = left;
        if (right < quiet_min) quiet_min = right;
        if (quiet_min - (p[0] ^ mask) < min_contrast) return 0;
        uint32_t row = 0;
        for (int x = 0; x < w; x++) {
            int v = p[x] ^ mask;
            if (v <= cutoff) {
                if (v < ink_min) ink_min = v;
                if (v > ink_max) ink_max = v;
            } else {
                if (v < paper_min) paper_min = v;
                if (v > paper_max) paper_max = v;
                row |= 1u << x;
            }
        }
        rows[y] = row;
        if (y && row != rows[y - 1]) rows_changed |= 1u << y;
        columns_changed |= row ^ (row << 1);
    }
    if (rows[0] || rows[h - 1] || paper_min > 255 || quiet_min - ink_max < min_contrast) return 0;
    const int ink_spread = ink_max - ink_min, paper_spread = paper_max - paper_min;
    const int gap = paper_min - ink_max;
    const int flat = ink_spread <= min_contrast && paper_spread <= min_contrast && gap > ink_spread + paper_spread;
    /* Filtering can broaden both levels while preserving all transitions. Require the
     * native ink/paper midpoint and the rim threshold to fall in the same empty gap.
     * The gap must exceed the contrast floor and the radius of each observed class. */
    const int twice_midpoint = ink_min + paper_max;
    if (!flat && (twice_midpoint <= 2 * ink_max || twice_midpoint >= 2 * paper_min ||
                  gap <= min_contrast || 2 * gap <= ink_spread || 2 * gap <= paper_spread)) return 0;
    const uint8_t *top = im->p + (size_t)(y0 - 1) * im->stride + x0;
    const uint8_t *bottom = im->p + (size_t)(y1 + 1) * im->stride + x0;
    for (int x = 0; x < w; x++)
        if ((top[x] ^ mask) - ink_max < min_contrast || (bottom[x] ^ mask) - ink_max < min_contrast) return 0;
    for (int i = 0; i < 4; i++) {
        bounds[i].x = q[i].x < 0.5 * (x0 + x1) ? x0 - 0.5 : x1 + 0.5;
        bounds[i].y = q[i].y < 0.5 * (y0 + y1) ? y0 - 0.5 : y1 + 0.5;
    }
    int xs[8], ys[8];
    if (!raster_centres(w, columns_changed, xs) || !raster_centres(h, rows_changed, ys)) return 0;
    int vertical = fabs(q[1].y - q[0].y) > fabs(q[1].x - q[0].x);
    for (int r = 1; r < 7; r++) for (int c = 1; c < 7; c++) {
        int x = vertical ? r : c, y = vertical ? c : r;
        if ((vertical ? q[3].x : q[1].x) < q[0].x) x = 7 - x;
        if ((vertical ? q[1].y : q[3].y) < q[0].y) y = 7 - y;
        grid[8 * r + c] = im->p[(size_t)(y0 + ys[y]) * im->stride + x0 + xs[x]] ^ mask;
    }
    /* With a whole number of native pixels per cell, every pixel has one
     * dominant cell. Other broadened rasters still need a mixing model. */
    return flat ? COMPACT_GRID_RASTER : w % 8 == 0 && h % 8 == 0 ? COMPACT_GRID_FILTERED_RASTER
                                                                   : COMPACT_GRID_UNVERIFIED_RASTER;
}
