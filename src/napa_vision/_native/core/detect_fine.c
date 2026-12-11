/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

/* Fine search: where the stride-2 level saw a blob it could not read, look again at stride 1. The blobs' tiles are
   marked on the frame, connected groups of marked tiles become windows, and the windows are packed into one small
   image (the "atlas") that is thresholded and labelled like any stride-1 level. Cost follows the marked area. */

static int fine_begin(napa_detector *det, int width, int height) {
    fine_search *f = &det->fine;
    const int tw = (width + TILE - 1) / TILE, th = (height + TILE - 1) / TILE;
    const size_t tiles = (size_t)tw * th;
    int stale = tw != f->tw || th != f->th;
    if (tiles > f->tile_capacity) {
        uint8_t *p = (uint8_t *)grown(f->tiles, &f->tile_capacity, tiles, 1);
        if (p == NULL) return -2;
        f->tiles = p, stale = 1;
    }
    if ((size_t)th > f->row_capacity) {
        uint64_t *p = (uint64_t *)grown(f->rows, &f->row_capacity, (size_t)th, sizeof(uint64_t));
        if (p == NULL) return -2;
        f->rows = p, stale = 1;
    }
    if (stale) {
        memset(f->tiles, 0, tiles);
        memset(f->rows, 0, (size_t)th * sizeof(uint64_t));
    } else for (int ty = 0; ty < th; ty++) {
        if (!f->rows[ty]) continue;
        memset(f->tiles + (size_t)ty * tw, 0, (size_t)tw);
        f->rows[ty] = 0;
    }
    f->tw = tw, f->th = th, f->notes = 0;
    return 0;
}

/* Tiles per bit of a row's mark summary. */
static int fine_chunk(int tw) { return (tw + 63) / 64; }

/* A stride-2 blob [x0, x1] x [y0, y1] worth a second look: mark its tiles, with a margin. */
static void fine_note(napa_detector *det, int width, int height, int x0, int x1, int y0, int y1) {
    fine_search *f = &det->fine;
    x0 = 2 * x0 - NAPA_FINE_MARGIN_PX, x1 = 2 * x1 + 1 + NAPA_FINE_MARGIN_PX;
    y0 = 2 * y0 - NAPA_FINE_MARGIN_PX, y1 = 2 * y1 + 1 + NAPA_FINE_MARGIN_PX;
    x0 = (x0 < 0 ? 0 : x0) / TILE, y0 = (y0 < 0 ? 0 : y0) / TILE;
    x1 = (x1 >= width ? width - 1 : x1) / TILE, y1 = (y1 >= height ? height - 1 : y1) / TILE;
    const int chunk = fine_chunk(f->tw), c0 = x0 / chunk, c1 = x1 / chunk;
    const uint64_t bits = (~(uint64_t)0 >> (63 - (c1 - c0))) << c0;
    for (int ty = y0; ty <= y1; ty++) {
        memset(f->tiles + (size_t)ty * f->tw + x0, 0xff, (size_t)(x1 - x0 + 1));
        f->rows[ty] |= bits;
    }
    f->notes++;
}

/* First tile in [x, end) that is marked (flip 0) or unmarked (flip ~0), or end; tiles are 0 or 0xff. */
static int fine_scan(const uint8_t *row, int x, int end, uint64_t flip) {
    uint64_t word;
    for (; x + 8 <= end; x += 8) {
        memcpy(&word, row + x, 8);
        if (word ^ flip) break;
    }
    while (x < end && row[x] == (uint8_t)flip) x++;
    return x;
}

static int32_t fine_root(fine_run *runs, int32_t i) {
    while (runs[i].link != i) i = runs[i].link = runs[runs[i].link].link;
    return i;
}

/* Unmark the tiles whose centre lies inside a tag already read. */
static void fine_clear_read(fine_search *f, const napa_detection *out, int found) {
    const int tw = f->tw, th = f->th;
    const double width = tw * TILE, height = th * TILE;
    for (int k = 0; k < found; k++) {
        const double *c = out[k].corners;
        double top = c[1], bottom = c[1];
        for (int j = 1; j < 4; j++) top = c[2 * j + 1] < top ? c[2 * j + 1] : top, bottom = c[2 * j + 1] > bottom ? c[2 * j + 1] : bottom;
        top = top < 0 ? 0 : top, bottom = bottom > height ? height : bottom;
        int ty0 = (int)ceil((top - 1.5) / TILE), ty1 = (int)floor((bottom - 1.5) / TILE);
        ty0 = ty0 < 0 ? 0 : ty0, ty1 = ty1 >= th ? th - 1 : ty1;
        for (int ty = ty0; ty <= ty1; ty++) {
            if (!f->rows[ty]) continue;
            const double y = ty * TILE + 1.5;
            double left = width, right = 0;
            for (int j = 0; j < 4; j++) {
                const double ax = c[2 * j], ay = c[2 * j + 1], bx = c[2 * ((j + 1) & 3)], by = c[2 * ((j + 1) & 3) + 1];
                if ((ay <= y) == (by <= y)) continue;
                const double x = ax + (y - ay) * (bx - ax) / (by - ay);
                left = x < left ? x : left, right = x > right ? x : right;
            }
            left = left < 0 ? 0 : left, right = right > width ? width : right;
            int tx0 = (int)ceil((left - 1.5) / TILE), tx1 = (int)floor((right - 1.5) / TILE);
            tx0 = tx0 < 0 ? 0 : tx0, tx1 = tx1 >= tw ? tw - 1 : tx1;
            if (tx0 <= tx1) memset(f->tiles + (size_t)ty * tw + tx0, 0, (size_t)(tx1 - tx0 + 1));
        }
    }
}

/* Runs of marked tiles, joined to the row above where they touch, corners included. Returns the count, 0 once the
   marked tiles alone pass the budget, or -1. */
static int32_t fine_label_tiles(fine_search *f) {
    const int tw = f->tw, th = f->th, chunk = fine_chunk(tw);
    const size_t budget = (size_t)tw * th / NAPA_FINE_BUDGET;
    size_t marked = 0;
    int32_t n = 0, above = 0, above_end = 0;
    for (int ty = 0; ty < th; ty++) {
        const int32_t first = n;
        const uint8_t *row = f->tiles + (size_t)ty * tw;
        int32_t up = above;
        for (uint64_t bits = f->rows[ty]; bits;) {
            const int c0 = napa_ctz64(bits);
            const uint64_t rest = ~(bits >> c0);
            const int span = rest ? napa_ctz64(rest) : 64 - c0;
            bits &= ~((~(uint64_t)0 >> (64 - span)) << c0);
            const int end = (c0 + span) * chunk < tw ? (c0 + span) * chunk : tw;
            for (int x = c0 * chunk; x < end;) {
                const int x0 = fine_scan(row, x, end, 0);
                if (x0 == end) break;
                const int x1 = fine_scan(row, x0, end, ~(uint64_t)0) - 1;
                if ((marked += (size_t)(x1 - x0 + 1)) > budget) return 0;
                if ((size_t)n == f->run_capacity) {
                    size_t cap = f->run_capacity ? 2 * f->run_capacity : 256;
                    fine_run *p = cap <= INT32_MAX ? (fine_run *)grown(f->runs, &f->run_capacity, cap, sizeof(fine_run)) : NULL;
                    if (p == NULL) return -1;
                    f->runs = p;
                }
                fine_run *runs = f->runs;
                runs[n].x0 = (uint16_t)x0, runs[n].x1 = (uint16_t)x1, runs[n].y = (uint16_t)ty, runs[n].link = n;
                while (up < above_end && runs[up].x1 + 1 < x0) up++;
                for (int32_t u = up; u < above_end && runs[u].x0 <= x1 + 1; u++) {
                    const int32_t a = fine_root(runs, u), b = fine_root(runs, n);
                    if (a < b) runs[b].link = a;
                    else runs[a].link = b;
                }
                n++, x = x1 + 1;
            }
        }
        above = first, above_end = n;
    }
    return n;
}

/* Lay the marked tiles out as the atlas. Each connected group becomes a window with a one-tile apron of real pixels,
   so its tile thresholds match the full frame's; windows go tallest first along shelves. Leaves fine.slot_n at 0
   when there is nothing to look at or the windows pass the budget. */
static int fine_layout(napa_detector *det, const napa_detection *out, int found) {
    fine_search *f = &det->fine;
    f->slot_n = 0;
    fine_clear_read(f, out, found);
    const int32_t n = fine_label_tiles(f);
    if (n < 0) return -2;
    if (!n) return 0;
    if (2 * (size_t)n > f->slot_capacity) {
        fine_slot *p = (fine_slot *)grown(f->slots, &f->slot_capacity, 2 * (size_t)n, sizeof(fine_slot));
        if (p == NULL) return -2;
        f->slots = p;
    }
    fine_run *runs = f->runs;
    fine_slot *S = f->slots, *placed = S + n;
    int32_t m = 0;
    /* A root is its group's first run in raster order, so its link holds the window before any member asks. */
    for (int32_t i = 0; i < n; i++) runs[i].link = fine_root(runs, i);
    for (int32_t i = 0; i < n; i++) {
        const int32_t r = runs[i].link;
        if (r == i) {
            const fine_slot s = {runs[i].x0, runs[i].x1, runs[i].y, runs[i].y, 0, 0};
            S[m] = s, runs[i].link = -m - 1, m++;
            continue;
        }
        fine_slot *s = &S[-runs[r].link - 1];
        s->tx0 = runs[i].x0 < s->tx0 ? runs[i].x0 : s->tx0, s->tx1 = runs[i].x1 > s->tx1 ? runs[i].x1 : s->tx1;
        s->ty1 = runs[i].y;
        runs[i].link = runs[r].link;
    }
    size_t total = 0;
    int widest = 0;
    int32_t count[66] = {0};
    for (int32_t k = 0; k < m; k++) {
        const int w = S[k].tx1 - S[k].tx0 + 3, h = S[k].ty1 - S[k].ty0 + 3;
        total += (size_t)w * h, widest = w > widest ? w : widest;
        count[64 - (h < 64 ? h : 64) + 1]++;
    }
    if (total * NAPA_FINE_BUDGET > (size_t)f->tw * f->th || m > UINT16_MAX) return 0;
    for (int b = 0; b < 65; b++) count[b + 1] += count[b];
    for (int32_t k = 0; k < m; k++) {
        const int h = S[k].ty1 - S[k].ty0 + 3;
        const int32_t at = count[64 - (h < 64 ? h : 64)]++;
        placed[at] = S[k], S[k].ax = (uint16_t)at;
    }
    int aw = (int)sqrt((double)total) + 1, x = 0, y = 0, shelf = 0;
    aw = aw < widest ? widest : aw;
    for (int32_t k = 0; k < m; k++) {
        const int w = placed[k].tx1 - placed[k].tx0 + 3, h = placed[k].ty1 - placed[k].ty0 + 3;
        if (x + w > aw) y += shelf, x = 0, shelf = 0;
        placed[k].ax = (uint16_t)x, placed[k].ay = (uint16_t)y;
        x += w, shelf = h > shelf ? h : shelf;
    }
    const int ah = y + shelf;
    if (aw > NAPA_MAX_SIDE / TILE || ah > NAPA_MAX_SIDE / TILE) return 0;
    const size_t cells = (size_t)aw * ah;
    if (cells > f->atlas_capacity) {
        size_t room;
        uint8_t *p = (uint8_t *)grown(f->mask, &room, cells, 1);
        if (p == NULL) return -2;
        f->mask = p;
        uint16_t *q = (uint16_t *)grown(f->owner, &f->atlas_capacity, cells, sizeof(uint16_t));
        if (q == NULL) return -2;
        f->owner = q;
    }
    memset(f->mask, 0, cells);
    for (int32_t k = 0; k < m; k++) {
        const fine_slot *s = &placed[k];
        const int w = s->tx1 - s->tx0 + 3, h = s->ty1 - s->ty0 + 3;
        for (int r = 0; r < h; r++) {
            uint16_t *own = f->owner + (size_t)(s->ay + r) * aw + s->ax;
            for (int i = 0; i < w; i++) own[i] = (uint16_t)k;
        }
    }
    for (int32_t i = 0; i < n; i++) {
        const fine_slot *s = &placed[S[-runs[i].link - 1].ax];
        memset(f->mask + (size_t)(s->ay + 1 + runs[i].y - s->ty0) * aw + s->ax + 1 + runs[i].x0 - s->tx0, 0xff,
               (size_t)(runs[i].x1 - runs[i].x0 + 1));
    }
    f->placed = placed, f->slot_n = (size_t)m, f->aw = aw, f->ah = ah;
    return 0;
}

/* Atlas-to-frame shift of the window holding atlas pixel (x, y). */
static void fine_shift(const fine_search *f, int x, int y, int *dx, int *dy) {
    const fine_slot *s = &f->placed[f->owner[(size_t)(y / TILE) * f->aw + x / TILE]];
    *dx = (s->tx0 - 1 - s->ax) * TILE, *dy = (s->ty0 - 1 - s->ay) * TILE;
}

/* Moves a blob's box (box set) or extrema (box clear) by (dx, dy) to frame coordinates; pixels repeated past the
   frame edge fold back onto it. */
static void fine_to_frame(component *c, int dx, int dy, int box, int width, int height) {
    const int right = width - 1, bottom = height - 1;
    if (box) {
        c->minx = c->minx + dx < 0 ? 0 : c->minx + dx, c->maxx = c->maxx + dx > right ? right : c->maxx + dx;
        c->miny = c->miny + dy < 0 ? 0 : c->miny + dy, c->maxy = c->maxy + dy > bottom ? bottom : c->maxy + dy;
        return;
    }
    for (int k = 0; k < 16; k++) {
        const int ex = c->ext[k][0] + dx, ey = c->ext[k][1] + dy;
        c->ext[k][0] = (uint16_t)(ex < 0 ? 0 : ex > right ? right : ex);
        c->ext[k][1] = (uint16_t)(ey < 0 ? 0 : ey > bottom ? bottom : ey);
    }
}

/* The shift of a blob whose extrema the workers find, from its first run. */
static void fine_run_shift(const fine_search *f, const napa_run *head, int *dx, int *dy) {
    fine_shift(f, head->x0, head->y + !(head->rows & 1), dx, dy);
}
