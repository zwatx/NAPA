#ifndef NAPA_FAMILIES_H
#define NAPA_FAMILIES_H

#include <stdint.h>

typedef struct {
    const char *name;
    int width;
    int total_width;
    int reversed;
    int min_distance;
    int nbits;
    int ncodes;
    const int8_t *x, *y;
    const uint64_t *codes; /* set bit = white cell */
} napa_family;

#include "families/tag16h5.h"
#include "families/tag25h9.h"
#include "families/tag36h10.h"
#include "families/tag36h11.h"
#include "families/tagCircle21h7.h"
#include "families/tagCircle49h12.h"
#include "families/tagCustom48h12.h"
#include "families/tagStandard41h12.h"
#include "families/tagStandard52h13.h"

/* tag36h11 first: default family. */
static const napa_family napa_families[] = {
    NAPA_TAG36H11_FAMILY,         NAPA_TAG16H5_FAMILY,           NAPA_TAG25H9_FAMILY,
    NAPA_TAG36H10_FAMILY,         NAPA_TAGSTANDARD41H12_FAMILY,  NAPA_TAGSTANDARD52H13_FAMILY,
    NAPA_TAGCIRCLE21H7_FAMILY,    NAPA_TAGCIRCLE49H12_FAMILY,    NAPA_TAGCUSTOM48H12_FAMILY,
};
#define NAPA_FAMILY_COUNT ((int)(sizeof napa_families / sizeof napa_families[0]))

#endif
