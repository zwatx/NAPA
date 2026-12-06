/* Part E review repro: allocation failure in the soft/blocked passes, then a clean call on the same detector. */
#include "../../../tests/native_allocation_failures.c"
#include <stdio.h>
static int same_det(const napa_detection *a, const napa_detection *b, int n) {
    for (int i = 0; i < n; i++) {
        if (a[i].id != b[i].id || a[i].hamming != b[i].hamming || memcmp(&a[i].decision_margin, &b[i].decision_margin, sizeof(float))) return 0;
        if (memcmp(a[i].corners, b[i].corners, sizeof a[i].corners)) return 0;
    }
    return 1;
}

static void draw(uint8_t *img, int w, int stride, uint64_t code, int x0, int y0, int cell) {
    const family_layout *L = NULL;
    (void)L;
    napa_family_layout F;
    napa_family_info("tag36h11", &F);
    for (int cy = 0; cy < F.total_width; cy++)
        for (int cx = 0; cx < F.total_width; cx++) {
            int sx = cx - 1, sy = cy - 1, white = sx < 0 || sy < 0 || sx >= F.width || sy >= F.width;
            if (!white && !(sx == 0 || sy == 0 || sx == F.width - 1 || sy == F.width - 1))
                for (int k = 0; k < F.nbits; k++)
                    if (F.x[k] == sx && F.y[k] == sy) white = (int)((code >> (F.nbits - 1 - k)) & 1);
            for (int py = 0; py < cell; py++)
                for (int px = 0; px < cell; px++) img[(size_t)(y0 + cy * cell + py) * stride + x0 + cx * cell + px] = white ? 220 : 30;
        }
    (void)w;
}

int main(void) {
    const int W = 320, H = 120;
    uint8_t *raw = malloc((size_t)W * H), *img = malloc((size_t)W * H);
    memset(raw, 220, (size_t)W * H);
    for (int t = 0; t < 8; t++) {
        uint64_t code;
        napa_tag36h11_code(10 + 37 * t, &code);
        (void)code;
        napa_family_code("tag36h11", 10 + 37 * t, &code);
        draw(raw, W, W, code, 6 + 38 * t, 10 + (t & 1) * 50, 2 + (t % 3 == 0));
    }
    /* 3x3 box blur so tiny tags fail the ordinary decode and leave soft candidates */
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int s = 0, n = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    int yy = y + dy, xx = x + dx;
                    if (yy >= 0 && xx >= 0 && yy < H && xx < W) s += raw[yy * W + xx], n++;
                }
            img[y * W + x] = (uint8_t)(s / n);
        }
    napa_params p = {8, 2, 20, 22, 25, 0};
    napa_detection ref[32], out[32];
    napa_detector *fresh = napa_create();
    int nr = napa_detect_soft(fresh, img, W, H, W, &p, ref, 32, 0, 0);
    printf("fresh soft: %d soft_count %zu blocked_count %zu\n", nr, fresh->soft_count, fresh->blocked_count);
    for (int i = 0; i < nr; i++) printf("  id %d h%d\n", ref[i].id, ref[i].hamming);
    {
        napa_detection second[32];
        int n2 = napa_detect_soft(fresh, img, W, H, W, &p, second, 32, 0, 0);
        printf("fresh second call: %d identical %d\n", n2, n2 == nr && same_det(second, ref, nr));
        for (int i = 0; i < n2; i++) if (!same_det(&second[i], &ref[i], 1)) {
            printf("  diff at %d: id %d/%d h %d/%d m %.6f/%.6f\n", i, second[i].id, ref[i].id, second[i].hamming, ref[i].hamming, second[i].decision_margin, ref[i].decision_margin);
            for (int k = 0; k < 8; k++) printf("    %.9f %.9f\n", second[i].corners[k], ref[i].corners[k]);
        }
        napa_detector *f2 = napa_create();
        napa_detection plain[32];
        int a = napa_detect(f2, img, W, H, W, &p, plain, 32);
        int b = napa_detect(f2, img, W, H, W, &p, second, 32);
        printf("plain detect twice: %d %d identical %d\n", a, b, a == b && same_det(plain, second, a));
        napa_destroy(f2);
    }
    const char *stages[] = {"soft_prepare", "soft_prepare_fit", "soft_pass", "blocked_prepare"};
    for (int s = 0; s < 4; s++) {
        napa_detector *det = napa_create();
        napa_test_fail_allocation(stages[s], 0);
        int n = napa_detect_soft(det, img, W, H, W, &p, out, 32, 0, 0);
        int hits = napa_test_allocation_hits();
        napa_test_fail_allocation(NULL, 0);
        int again = napa_detect_soft(det, img, W, H, W, &p, out, 32, 0, 0);
        int same = again == nr && same_det(out, ref, nr);
        printf("%-18s failing call %d (hits %d), next call %d, identical to fresh: %d\n", stages[s], n, hits, again, same);
        napa_destroy(det);
    }
    napa_destroy(fresh);
    free(raw), free(img);
    return 0;
}
