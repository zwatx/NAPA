/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Detect tag36h11 tags in a binary PGM (P5) image and print one line per tag.
 *
 *   napa_detect_pgm frame.pgm
 *   id 7 hamming 0 margin 201.3 corners 120.52,80.31 220.47,80.12 220.66,180.40 120.71,180.58
 *
 * Corners are in Napa's order: on the official tag artwork, its bottom-right, bottom-left, top-left, and
 * top-right corners (OpenCV's order for its own tag drawings, which are turned 180 degrees). Coordinates
 * put (0, 0) at the centre of the top-left pixel. */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "napa_core.h"

#define MAX_TAGS 64

static int read_pgm_int(FILE *f, int *out) {
    int c;
    do {
        c = fgetc(f);
        if (c == '#') {
            while ((c = fgetc(f)) != EOF && c != '\n') {}
        }
    } while (c != EOF && isspace(c));
    if (c == EOF || !isdigit(c)) return 0;
    long value = 0;
    while (c != EOF && isdigit(c)) {
        value = value * 10 + (c - '0');
        if (value > NAPA_MAX_SIDE) return 0;
        c = fgetc(f);
    }
    if (c != EOF) ungetc(c, f);
    *out = (int)value;
    return 1;
}

static unsigned char *read_pgm(const char *path, int *width, int *height) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    int maxval = 0;
    unsigned char *pixels = NULL;
    int magic0 = fgetc(f), magic1 = fgetc(f), magic_sep = fgetc(f);
    if (magic_sep != EOF) ungetc(magic_sep, f);
    if (magic0 == 'P' && magic1 == '5' && magic_sep != EOF && (isspace(magic_sep) || magic_sep == '#') &&
        read_pgm_int(f, width) && read_pgm_int(f, height) &&
        read_pgm_int(f, &maxval) && maxval == 255 && *width > 0 && *height > 0 &&
        *width <= NAPA_MAX_SIDE && *height <= NAPA_MAX_SIDE) {
        int sep = fgetc(f);
        while (sep == '#') {
            do {
                sep = fgetc(f);
            } while (sep != EOF && sep != '\n');
            if (sep == '\n') break;
        }
        if (sep != EOF && isspace(sep)) {
            size_t size = (size_t)*width * (size_t)*height;
            pixels = (unsigned char *)malloc(size + 1);
            if (pixels != NULL) {
                size_t got = fread(pixels, 1, size + 1, f);
                if (sep == '\r' && got == size + 1 && pixels[0] == '\n') {
                    memmove(pixels, pixels + 1, size);
                } else if (got < size) {
                    free(pixels);
                    pixels = NULL;
                }
            }
        }
    }
    fclose(f);
    return pixels;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s image.pgm\n", argv[0]);
        return 2;
    }
    int width = 0, height = 0;
    unsigned char *image = read_pgm(argv[1], &width, &height);
    if (image == NULL) {
        fprintf(stderr, "%s: not an 8-bit binary PGM\n", argv[1]);
        return 2;
    }
    /* The values NapaDetector defaults to in Python, except split_touching: Python's
     * "auto" default sends 2; this example leaves it off. */
    napa_params params = {.min_tag_px = 22, .max_hamming = 3, .min_contrast = 20, .min_border_cells = 22,
                          .sharpening_x100 = 25, .split_touching = 0};
    napa_detection found[MAX_TAGS];
    napa_detector *detector = napa_create();
    int count = detector ? napa_detect(detector, image, width, height, width, &params, found, MAX_TAGS) : -2;
    for (int i = 0; i < count; i++) {
        const double *c = found[i].corners;
        printf("id %d hamming %d margin %.1f corners %.2f,%.2f %.2f,%.2f %.2f,%.2f %.2f,%.2f\n", found[i].id,
               found[i].hamming, found[i].decision_margin, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
    }
    if (count == MAX_TAGS) {
        fprintf(stderr, "warning: detection buffer full (%d tags); additional tags may have been dropped\n", MAX_TAGS);
    }
    napa_destroy(detector);
    free(image);
    if (count < 0) {
        fprintf(stderr, "napa_detect failed with status %d\n", count);
        return 1;
    }
    return 0;
}
