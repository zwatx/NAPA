# How NAPA works

Upstream AprilTag processes the whole frame first: threshold every pixel, segment, fit quads everywhere. NAPA works
the other way round. It finds likely tags on a sparse grid, then spends full-resolution work only on them.

![NAPA on one frame, stage by stage: it samples a sparse grid, skips flat tiles, groups dark samples into blobs, drops shapes that cannot be tags, then fits edges and decodes only the tags, at full resolution.](https://raw.githubusercontent.com/zwatx/NAPA/master/docs/napa-pipeline.webp)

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
  and read under the rules of the finest search. The same windows are then thresholded once more, nearer white, for
  thin borders that blur or overexposure has lightened past halfway. Cost follows the area looked at again, and
  frames that would need more than a quarter of it looked at are left alone.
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

With [`fit_tag_edges=True`](detection.md#tag-edge-fit), each eligible decoded tag's corners are fitted once more, to
every outer and interior cell edge the decoded code predicts, or to the decoded tag's whole picture when edges are
wide, the cells are small or the white margin is cluttered.

Width probes across the outer sides first measure the edge blur per direction. When the probes succeed, the widest edge
is at most 0.5 cell and the cells are 3 px or more, an edge-by-edge fit runs. Along each predicted outer and interior
cell edge, stations join a few pixel rows across the edge (up to 32 stations per outer side and 2 per cell of an
interior edge), and each station moves the edge's predicted place by a matched-filter step against what a square pixel
under Gaussian blur reads on the raw pixels. Between passes the same rows estimate the blur variance across each tag
axis and, when the light clips (white level 254 or more), how far true white lies above the clip. The fit solves for
one homography and one shift per tag axis toward the dark side, which takes up what the blur model misses. Up to four
passes run on a subset of rows (about 12 rows per side, or 24 when the light clips), followed by one pass on every row,
or every second or further row on outer sides over 1,024 rows and interior edges over 64 rows per cell (32 rows per
station). With `camera`, the homography lives in the lens' undistorted plane while stations are still measured in
pixels across each edge's image. A cubic fitted to the lens over the tag stands for it in both fits wherever its error
stays under about 0.004 px.

If the probes fail, edges are wider than 0.5 cell, the cells are under 3 px, or the edge fit is refused on a tag with
cells under 4 px, edges wider than 0.3 cell or clutter in the white margin, a whole-tag fit runs instead, provided the
tag was not read as curved and the outer sides did not fail the straightness check. The whole-tag fit assumes a flat tag
with straight sides and has no straightness check of its own. It fits the decoded tag's whole picture to its pixels by
Gauss-Newton for the homography, the blur covariance (including a motion streak), the dark and light levels, a camera
tone curve (power 1/2.2 encoding with a fitted range) and how the light slopes across the tag. Light taken for even
would put every edge too far toward its darker side: on small tags by several tenths of a pixel. A shadow's edge or a
glare spot is not a slope, and can still pull the corners. A pixel that clips (reads 254 or more) counts only where the
fit has it darker than that. Cells under 4 px have too few pixels to sample along every edge, so there each pixel within
0.7 px of an edge or at a cell's centre is read once. With `camera`, each pixel is taken to the lens' undistorted plane
first; pixels where the lens nearly folds are left out.

The ordinary corners stay when the tag is not eligible, or when each fit that runs is refused. A tag the edge fit
refuses can still go to the whole-tag fit, as described above: tags with cells under 3 px go straight to it, and those
with cells under 4 px whenever the edge fit refuses them for anything but bowed sides. The checks:

- **Not eligible**: cut by or touching the frame, an uncertain read, read only after NAPA assumed a gamma for it, cells
  under 1.5 px, or ordinary side edges wider than 3 cells. Tags read as curved get the edge fit only, which refuses
  bowed sides below.
- **Cluttered white margin**: more than a quarter of the rows of any outer segment meet clutter in the white margin
  (which hands a tag not read as curved to the whole-tag fit).
- **Bowed outer sides**: the outer sides bow past 0.035 px and 2.3 standard errors, added in quadrature, checked early
  on the coarse rows at 1.2 times that limit and again on the full pass's rows. This turns away an uncalibrated lens
  without trying the whole-tag fit. A tag the edge fit does not take (failed probes, edges over 0.5 cell), or refuses
  for another reason with edges over 0.3 cell or a cluttered margin, reaches the whole-tag fit with no bow check.
- **Large correction**: in the edge fit, any corner moves more than 1 px, or, unless the light clips or a lens bends the
  tag, more than 0.4 of the widest edge's width; or an axis shifts by more than half an edge width across that axis.
  A move over 1.2 times its limit already refuses the tag after a coarse pass: after any of them when no whole-tag fit
  can follow, else after the last one, whose straightness check comes first.
- **Too few stations**: fewer than half of the planned stations are kept on any outer side, or on the interior lines
  across either axis.
- **No solution**: the edge fit has fewer than 10 stations, or the whole-tag fit fewer than 150 pixels, or hardly any
  that are not clipped; or a solve step cannot be taken, or puts a corner behind the camera.
- **Residual misfit**: over half the stations of a quarter of an outer side lie more than 0.08 px off to one side, or
  over half an interior line's stations of one polarity more than 0.1 px, beyond 2.7 standard errors of their median
  (a piece of one station is not judged). Also checked early, at 1.5 times those limits: after the last coarse pass,
  and under clipped light from the second one on when no whole-tag fit can follow. A dirty or misprinted cell moves too
  few of them to count.
- **Border and cells disagree**: a corner lies further from an outer side's own line than 0.08 px plus four of their
  standard errors.
- **Interior lines cannot tell or disagree**: the interior lines alone cannot locate each corner to a standard error of
  0.5 px, or the corners they imply lie more than 0.14 px from the fit, widened in quadrature by three of their standard
  errors.
- **Whole-tag fit does not settle or misfits**: a full round still moves a corner over 0.2 px, the rms residual exceeds
  8.5% of the tag's contrast, any line strays more than 0.2 px (or 2% of the blur's rms radius, if that is more)
  beyond three of its standard errors, or any corner moves more than 1.5 px. The residual and stray are measured at the
  start of the last full round, before its final step (under 0.2 px at every corner): measuring them again after it
  would cost blurred tags about 40% more fitting time. Most fits that would end this way are given up sooner: after the
  last coarse round, if it moved a corner more than 1 px, or moved none more than 0.3 px with the residual over 1.1
  times its limit; and in any full round with the residual over 1.3 times its limit.
- **Decode worsens**: the fitted corners no longer decode to the same ID with the same or lower `hamming` distance.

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
  [2026-12-08 synthetic comparison](https://github.com/zwatx/NAPA/blob/master/benchmarks/results/2026-12-08_cpu_comparison/report.md) at the default
  `min_tag_px=22`, the worst corner is 0.764 px off on the main corpus and 1.587 px on the stress set. A successful
  decode is not proof of good geometry. Check on your camera.
