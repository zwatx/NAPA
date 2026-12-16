# How NAPA works

Upstream AprilTag processes the whole frame first: threshold every pixel, segment, fit quads everywhere. NAPA works
the other way round. It finds likely tags on a sparse grid, then spends full-resolution work only on them.

![NAPA on one frame, stage by stage: it samples a sparse grid, skips flat tiles, groups dark samples into blobs, drops shapes that cannot be tags, then fits edges and decodes only the tags, at full resolution.](napa-pipeline.webp)

*One synthetic frame, stage by stage, at `min_tag_px=32`.*

## 1. Sample a sparse grid

A tag36h11 tag is 8 cells across, border one cell wide. Sampling every ¾ cell guarantees a sample lands in the
border's dark core, even with blur. At the default `min_tag_px=22` that is every other pixel (1 in 4). At 32, every
third (1 in 9).

Bigger tags are caught on coarser grids (2x, 4x, 8x…), each built from the last. Bands overlap, so a tilted or blurred
tag can surface on several grids. Your pixels are never modified.

## 2. Skip flat regions

The grid is tiled. Tiles without enough dark-to-bright range cannot contain a tag edge, so they are skipped whole.
The bar rises with measured sensor noise, region by region, so one noisy patch does not blind the rest of the frame.
The finest grids need 2.4x `min_contrast` of range, which keeps faint texture off them. On underexposed frames, where
a sparse look at the frame finds almost nothing brighter than grey level 72, the finest grid needs 1.8x instead.
On noisy frames samples average their neighbours, except on the finest grid, where that would erase tiny borders.

A sample is dark when it falls below the midpoint of its neighbourhood, 3x3 tiles of 4x4 samples (24 px on a grid of
every other pixel). On that grid, a sample in the brightest part of its half-tile neighbourhood (12 px) also stays
light. That keeps a grey quiet zone light beside the black border even when a brighter scene lies just beyond it.

## 3. Group dark samples into blobs

Rows are processed with SIMD: one instruction compares 16 samples against their thresholds. Runs of dark samples are
extracted from bitmasks and joined by union-find. Cost follows the number of runs, not dark pixels.

Diagonal-only contacts get checked before joining, which separates most calibration-board tags that touch at a corner
for free. The harder contacts are what [`split_touching`](detection.md#calibration-boards) handles.

## 4. Reject non-tags early, then measure

Each blob gets a rough quad from its extreme points. Impossible shapes die fast: wrong size, wrong aspect, too dark
overall (every tag36h11 code has at least 10 white cells).

Survivors are decoded once with a loose fit. Text, texture, and checkerboards die here, cheaply. Only then does NAPA
refine: each side is measured every 1.5 px at full resolution, fitted as a line (outliers dropped, so short
obstructions do not drag corners), and corners come from intersecting the four lines. Sharp edges are located by their
gradient centre, blurred ones by their midpoint crossing.

A few shapes need repairs. Each is kept only if the tag still decodes to the same ID:

- **Bowed sides** (wide lenses): corners re-fit from short edge runs, or sides fit as curves.
- **Sides cut by the frame**: use the frame boundary as a temporary side, then locate the missing outer side from
  the border's inner edge beside decoded white cells. Keep it only if the other sides agree and the ID still matches.
  Fully visible sides can supply a bow estimate; corners outside the frame are never locally re-fit.
- **Small fragmented tags**, with `regrow_small_tags=True`: follow the fragment's connected dark pixels at full
  resolution and try its outline again, within a fixed attempt budget.
- **Blobs the grid could not read**, with `fine_search=True`: after the ordinary pass, the pixels around each such
  blob are packed into one small image, thresholded and grouped at full resolution, and what forms there is fitted
  and read under the rules of the finest search. Cost follows the area looked at again, and frames that would need
  more than a quarter of it looked at are left alone.
- **Grey quiet zone**: if the outline was really the margin, retry at its inner eight tenths.
- **Side one cell out (or in)**: move it in a cell and re-fit, unless one end still lies on the border (such a side
  pivoted out from that end, and the next repair moves only the corner that left). If the quiet zone outside a bad side
  reads dark, the side was fitted one cell inward onto the payload and steps outward a cell instead.
- **One corner out**: a speck of a grey margin can pull a corner onto the margin's edge, along one side or both. If
  the border reads white there, step that corner in a cell at a time and re-fit. Keep it only if the ID, the
  corrected bits and a dark border all hold.
- **Clipped exposure**: the border must be exactly one cell wide; measure the shrink on the tag and undo it.
- **Blur and tone curves**: blur on gamma-encoded cameras reads tags a few percent small. NAPA measures blur and tone
  per tag after decoding. On blurred tag36h11 tags it estimates the curve from the tag and re-fits the sides in linear
  light. It keeps that fit only if the tag, drawn at the new corners and blurred, matches the view better than after
  simply shifting the sides back. A candidate that decodes but cannot be refined, nearly always a blurred tag, is
  retried once assuming a gamma of 2.2 if no other ordinary pass reads it (tag36h11, tag36h10 and tag25h9). Like the
  wider fit below, the re-fit only changes what NAPA returns, the corners and the `hamming` and `decision_margin` read
  at them: every other step still uses the ordinary ones, so it never costs a tag.
  [`camera_gamma`](detection.md#camera-gamma) replaces the estimate with a value you supply.
- **Long motion streaks**: when a blurred side of a tag36h11 tag fills the fitting window, fit once more with a wider
  one, and keep it if the tag matches the view better. On a Raspberry Pi 5 this adds about 0.25 ms per streaked tag, or
  about 0.7 ms together with the linear-light re-fit.
- **Board-lattice recovery**: when at least three decoded tags form a regular grid pitch (and `split_touching` is not
  `False`, or at compact `min_tag_px < 16`), NAPA predicts missing neighbouring grid sites along each tag's axes,
  screens their quiet zones, fits and reads them (in parallel when `threads > 1`), and keeps in-frame reads that match
  the predicted size and position.

Duplicates across grids are removed by centre distance, then by outline containment. Two real copies of the same ID
both survive.

### Tag edge fit

With [`fit_tag_edges=True`](detection.md#tag-edge-fit), each read tag's corners are fitted once more, to every outer and
interior cell edge.

On sharp edges each point carries an error that repeats with the pixel grid, up to about 0.1 px where the light side
clips. Points spaced evenly along a side can all err the same way, which shifts the side unnoticed, so the fit averages
or pairs points half a cycle of that error apart.

It keeps the ordinary corners when any of these holds:

- **Not a clean, flat tag**: cut by or touching the frame, curved, an uncertain read, or cells under 3 px.
- **Blurred**: edges wide for the cell. On rendered tags the fit stopped acting once the blur's standard deviation
  passed 0.45 px on a 40 px tag, 0.9 px at 65 px, 1.5 px at 100 px and 2.7 px at 180 px, about a tenth of a cell. A
  motion streak blurs fewer edges: the fit still took two in five rendered tags under a streak of half a cell.
- **Large correction**: it would move a corner more than 0.5 px, or needs a shift over half an edge width.
- **Bent or unevenly clipped**: beyond their noise, the edge points of each quarter of an outer side must sit on the
  fitted tag to within 0.04 px and those of each interior line to within 0.1 px (stretches with fewer than four points
  are not judged). This catches bowed sides (an uncalibrated lens), creased paper, uneven cell sizes (tags scaled to a
  non-integer cell size) and clipping that varies across a tag.
- **Border and cells disagree**: the points of each outer side must, on their own, put both of its corners where the
  fit does, to within four of their standard errors. On a warped plate, or where clipping moves the cells' edges
  differently from the border's, the interior lines would pull the corners off the border.
- **Too few points**: more than half of those planned on each outer side, and on the interior lines across each axis,
  must be measured and agree with the fit. With fewer, as beside an occluded or cluttered edge, nothing is left to
  contradict a wrong one.
- **Interior lines want other corners**: one more solver step using them alone must move no corner by more than 0.14
  px. A narrow quiet zone over clutter, or clipping that changes along one side, moves the outer edges but not the
  interior ones.
- **Interior lines cannot tell**: they must locate each corner on their own to a standard error of 0.5 px. On a small
  tag, the few interior edges across one axis can all face the same way.

A first fit on one edge point in eight turns many of these tags away before the rest are measured.

## 5. Look up the ID

36 payload bits against 587 codes in 4 rotations, allowing 3 errors. Any code within 3 bits shares one of the
payload's four 9-bit blocks exactly, so a table lookup narrows 2,348 candidates to a handful. The first, rough read
allows 5: any such code is within one bit of one of three 12-bit blocks, and each block's table lists every code under
its one-bit neighbours too, so it is still one lookup per block.

## Threads

With `threads` above 1, one `detect` call shares its work and returns exactly what one thread returns.

Each level's blobs are labelled in horizontal bands that are joined exactly afterwards, taller bands first so the threads
finish together. On the finest level one thread reads the frame a strip at a time while the others measure the noise
floors and label each band once the strips around it are read. On a Raspberry Pi 5 one thread reads a frame from memory
about as fast as several, so labelling runs alongside the reading instead of after it.

Each candidate's extremes, decode and refinement run ahead on every thread, and the results are then taken in the usual
order, so a frame with several tags refines them in parallel. A level with another after it also decodes ahead the
blobs it sets aside to try last. While a level is fitted, the next is sampled and labelled, and when that is the
coarsest level its candidates are found and fitted too. Once the current level's tags are known, the candidates they
cover are dropped and the rest are decoded across the threads.

## Obstructions

NAPA corrects up to 3 wrong bits, but a third bit counts only when the wrong cells touch, as under a finger or glare
spot. Random patterns have scattered errors, so chance matches stay out. In the obstruction sweep (864 tags, up to 40%
covered) NAPA found 357, WPILib's AprilTag 330.

When every final read of a tag36h11 tag whose 28 border cells all read dark has failed, NAPA reads it once more and
weighs how wrong each cell is. That read may correct up to 3 bits, scattered or not, when the wrong cells' distances
from the threshold, each capped at the tag's contrast, add up to at most three quarters of the contrast, and at most
1,000 sets of up to 5 cells read that close. Blur, noise and a grey patch leave a few such cells. A blurred random
pattern leaves many grey cells, so thousands of sets qualify and it is refused. Clutter that reaches this read passes
about a thousandth as often as it passes the 3-bit rule. Coming last, a weighed read never displaces a plain one, or
the corners a plain read leads to. A tag smaller than `min_tag_px`, otherwise read only as an exact code, may be
weighed from the first wrong bit (up to 3), with at most 100 sets. Pieces of touching boards and shadow passes keep the
plain bit count, and `max_hamming` below 3 turns weighing off. Corrected bits never exceed `max_hamming`.

A third touching bit beside more than five light border cells must also read near the threshold (within 1.75 contrasts
in total), which more than pays for weighing: the chance of a false ID per read ends about 7% below the 3-bit rule's.

An obstruction that hides a whole side or corner can prevent the border search from finding the tag. A tag cut by
the image boundary is a special case: NAPA can use the visible inner border beside decoded white cells to measure
its missing side. If too much of the border or payload is outside the frame, it is still missed. With a
calibrated lens, a tag the frame cuts is fitted with straight sides in pixels, as without the lens, so its corners
get no lens correction.

## Limits

- Tags under `min_tag_px` on their narrowest side may be missed.
- Tags need their white quiet zone. Merged into dark texture, they disappear. Steep tilt narrows the margin and makes
  this likelier.
- Tags under `min_contrast` grey levels of contrast are skipped.
- Motion blur longer than one cell (⅛ of the tag) is the worst case for corners. Across every tag in the
  [2026-12-08 synthetic comparison](../benchmarks/results/2026-12-08_cpu_comparison/report.md) at the default
  `min_tag_px=22`, the worst corner is 0.764 px off on the main corpus and 1.587 px on the stress set. A successful
  decode is not proof of good geometry. Check on your camera.
