# Detection

```python
from napa_vision import NapaDetector

detector = NapaDetector()
for tag in detector.detect(frame):  # uint8 greyscale, BGR, or BGRA; strided views are fine
    print(tag.tag_id, tag.corners)  # corners: 4x2 float64
```

Detection needs only NumPy. Poses and calibration need OpenCV.

Greyscale frames are cheapest. Colour frames are converted in the native core, with exactly OpenCV's `BGR2GRAY`
values, which on one Raspberry Pi 5 core costs about 0.6 ms for a 1280x800 frame. For a YUYV camera, pass the luma
plane as a view, `frame[..., 0]` (`frame[..., 1]` for UYVY): it is copied natively in a fraction of that.

Use one detector per camera stream. Do not call the same one from two threads at once. Separate detectors run in
parallel. `close()` frees the buffers early.

## What a detection holds

- `tag_id`, `family`: the ID within its family.
- `corners`: the four sub-pixel corners, OpenCV AprilTag order, pixel-centre coordinates. The centre of the top-left
  pixel is (0, 0). Upstream AprilTag uses that pixel's top-left corner, so its values are 0.5 px larger.
- `hamming`: payload bits corrected. 0 is a perfect read. `None` for a [soft-decoded](#soft-decoding) tag.
- `soft_decoded`: true for a soft-decoded tag.
- `decision_margin`: how far the payload bits sit from the black/white threshold, in grey levels.
- `center`, `homography`: the tag centre, and the map from tag coordinates ([-1, 1] across the tag square) to pixels.

`hamming` and `decision_margin` match upstream AprilTag, so filters written for it carry over. Exact definitions are
in the [API reference](api.md#fiducialimageobservation).

## Choosing settings

Start with the default. It fits most cameras.

```python
detector = NapaDetector()  # min_tag_px=22, no recovery passes
```

On a Raspberry Pi 5, one core, that takes 1.05 ms per 1280x960 robot-camera frame at the median, 1.68 ms at p99.

| You want | Use |
| --- | --- |
| Most cameras | `NapaDetector()` |
| More small and distant tags for about 45% more time | `NapaDetector(fine_search=True)` |
| Only large tags, at about NAPA 0.5.1's speed | `NapaDetector(min_tag_px=32)` |
| Tags in shade or against a bright window | `NapaDetector(recover_shadows=True, shadow_min_tag_px=64)` |
| Calibration boards, tags touching other tags | `NapaDetector(min_tag_px=16, split_touching=True, max_detections=256)` |
| The most tags per frame | The preset below |

Two things the default gives up. It misses 1-3.5% of the 22-37 px tags `min_tag_px=32` finds (the finer grid falls on
them differently), though it still finds more tags overall on every set measured. And it misses more tags whose border
merges into a dim background. That is what the shadow pass in the table is for.

Every setting corrects blurred and motion-streaked tag36h11 tags by itself, which takes 0.25 to 0.7 ms per streaked tag
on a Raspberry Pi 5. It also reads a few more blurred tags, whose corners can be several pixels off; see [Camera
gamma](#camera-gamma).

### High-accuracy preset

```python
detector = NapaDetector(
    min_tag_px=16,
    split_touching=True,
    recover_shadows=True,
    shadow_min_tag_px=24,
    max_detections=256,
)
```

Finds tags down to about 16 px, touching tags, and tags merged into dim backgrounds. Costs about 5.5x the default
(5.9 ms per Pi 5 frame above), more on dense boards. Found up to 17 points more tags than `min_tag_px=16` alone on boards and
real footage. Dropping `shadow_min_tag_px` finds ~2 points more for 1.2-1.8x more time.

Cheaper near-equivalents: drop `split_touching` and use `shadow_min_tag_px=22` (10% faster, equal except on boards),
or add `tag_shape="tall"` instead (30% faster for side-turned tags; see below).

Recovered tags can have looser corners, especially through distorted lenses. Check on your camera before using them
for poses.

## Tuning

| Parameter | Default | Effect |
| --- | ---: | --- |
| `min_tag_px` | 22 | Smallest tag square the ordinary scan is guaranteed to sample. The guarantee does not apply with `fast_lens_guide=True`. Lower for distant tags. Cost grows ~1/`min_tag_px`². |
| `max_hamming` | Family's (3) | Bits the decoder may correct, 0-3. A third bit needs the three wrong cells to touch, except at 3 on a tag36h11 tag with an all-dark border whose 3 wrong cells read near the threshold. |
| `min_contrast` | 20 | Smallest black-to-white grey gap. NAPA raises it in noise. Lowering finds fainter tags, slower. |
| `min_border_cells` | 22 | Of 28 border cells (tag36h11), how many must read dark before decoding. |
| `sharpening` | 0.25 | Cell sharpening before decoding. |
| `max_detections` | 64 | Cap per frame. Overflow warns and drops the rest. |
| `split_touching` | `"auto"` | Split frames where an ordinary tag reveals touching shapes; `True` splits every frame. See [Calibration boards](#calibration-boards). |
| `recover_shadows` | `False` | Second low-threshold search for tags in dim backgrounds. Experimental. |
| `shadow_min_tag_px` | `None` | Sampling floor for that search only. Bigger = faster, less sensitive. |
| `soft_decode` | `False` | Read tiny or patched-over tags as whole pictures. tag36h11, experimental. |
| `align_corners` | `False` | Re-fit blurred tags' corners onto their picture. tag36h11, experimental. |
| `recover_small_tags` | `False` | Retry undersized fits and append guarded tag36h11 detections. Experimental. |
| `fit_tag_edges` | `False` | Re-fit corners to every outer and interior edge, or the whole tag when small, blurred or cluttered. tag36h11, experimental. See [Tag edge fit](#tag-edge-fit). |
| `camera_gamma` | `None` | Fit corners in linear light for gamma-encoded cameras. tag36h11, experimental. |
| `tag_shape` | `None` | `"tall"`/`"wide"`: halve sampled rows/columns for turned tags. Needs `min_tag_px` ≤ 31. |
| `fast_lens_guide` | `False` | Crop large, sparse frames to a contrast-guided search rectangle. Can miss tags. Experimental. See [Fast lens guide](#fast-lens-guide). |
| `regrow_small_tags` | `False` | Regrow small fragmented candidates at full resolution and try them again. Bounded to 32 attempts per pass. |
| `fine_search` | `False` | Look again at full resolution where the grid saw a blob it could not read. Needs `min_tag_px` 22 to 31; not for tag16h5 or tagCircle21h7. See [Fine search](#fine-search). |
| `work_budget` | `None` | Stop each search level after this many failed fits and decodes, most tag-like candidates first: 128 bounds a cluttered frame's time. Can miss a tag that clutter outranks. See [Work budget](#work-budget). |
| `camera` | `None` | The lens, from the camera's calibration: corners follow distortion. See [Lens distortion](#lens-distortion). |
| `threads` | 1 | Threads per `detect` call, for lower latency. Same results. See [Threads](#threads). |

`min_tag_px` sets the proposal sampling step. For tag36h11 and tag36h10, values from 8 through 15 also
use cubic interpolation to read prints with fewer than 1.8 pixels per cell across their narrower dimension.
For strongly foreshortened tags in that band, the detector can measure the border on native scanlines
and use pixels along the longer dimension to resolve neighbouring payload cells.
Values in each band (8-15, 16-21, 22-31, 32-42, ...) behave identically for these families. Detection still
depends on contrast, blur and perspective. Smaller tags can be detected, and changing bands can change which
tags are found.

Tag size always means the square whose corners are reported: the black square on classic families, the white square
inside the frame on tagStandard, tagCircle, and tagCustom. That side is also what pose solvers take.

## Calibration boards

On AprilGrid boards a black square touches each tag at its corners, so tag and neighbours form one blob and the
ordinary search drops it. Simple point contacts are separated automatically. The default, `split_touching="auto"`,
runs the ordinary pass first and repeats with splitting when a found tag shows dark shapes beyond three of its
corners. A board where every tag merges has no such cue. To split every frame, including those boards:

```python
detector = NapaDetector(min_tag_px=16, split_touching=True, max_detections=256)
```

Split tags come after ordinary ones. tag16h5 and tagCircle21h7 never split (their codes match random pieces too often).
With `True`, cost is +15-30% on frames with no touching tags and 2.5-3x on boards at `min_tag_px=16`. Auto keeps the
ordinary results when no splitting cue is found, and both `"auto"` and `True` also run board-lattice recovery on
eligible eight-cell families without `tag_shape` or `camera_gamma` (predicting and reading missing tags up to 256 px
whenever at least three decoded tags form a regular pitch). `False` turns splitting off, and board-lattice recovery off
from `min_tag_px=16` up; below 16 it still runs for eligible configurations up to a 24 px tag side. With `True` and a
`min_tag_px` of 22 or more, split pieces are tried down to the size of the smallest ordinary candidate, so merged board
tags below the default's band (11-13 px) are read too (adding 857 labelled tags on ICRA forward boards in isolation,
before board-lattice recovery).

On the [Locus AprilGrid renders](https://github.com/zwatx/NAPA/blob/master/benchmarks/results/2026-10-31_split_touching/report.md) (single-threaded on a
12th-generation laptop CPU, `min_tag_px=16`, `split_touching=True`), this found 96.9% of tags (AprilTag full
resolution: 98.0%), 96.2% vs 96.1% under Brown-Conrady distortion at a fifth of the time (15.2 vs 76 ms median), and
80.5% vs 94.1% on fisheye. Use `True` when auto misses a board; otherwise leave the default.

## Lens distortion

A lens bends a tag's straight sides, most for large tags far from the image centre. Without a calibration, NAPA fits
each side in pixels and corrects the bend afterwards, which leaves a few tenths of a pixel of error on strongly
distorted tags. Given the calibration, it fits each side as a straight line through the lens instead and returns the
corners in the frame's own pixels. The image is never remapped.

```python
detector = NapaDetector(camera=calibration)  # a CameraCalibration
detector = NapaDetector(camera=(camera_matrix, distortion))  # OpenCV's standard model
detector = NapaDetector(camera=(camera_matrix, distortion, "fisheye"))  # cv2.fisheye's model
```

Use the calibration made at the frame's resolution; a `CameraCalibration` that records it rejects frames of any other
size. `VisionProcessor` gives its calibration to the detector it creates.

On rendered frames with exact truth, a fisheye lens's worst-corner error fell from 0.17 to 0.04 px (median) and from
0.59 to 0.16 px (95th percentile), and multi-tag camera positions came out about three times closer, through both a
fisheye and a strong standard lens. A calibration with 20% error in `k1`, or 10% in focal length, kept most of the gain;
a badly wrong one was about as good as none. Tags the lens leaves straight to within 0.02 px get the same ordinary
corners as without a camera. Bowed tags cost a little more to fit (about 4% of frame time on frames full of large tags
through a strong standard lens); through a fisheye lens, where the after-the-fact corrections it replaces ran on most
tags, detection got faster.

## Threads

`NapaDetector(threads=4)` lets one `detect` call use four threads, the caller's included, for lower latency on each
frame. The detections are identical at every thread count. [How NAPA works](how-it-works.md#threads) describes how the
work is shared.

On a Raspberry Pi 5 across 500 mixed-resolution FRC frames (mostly 1920x1080, with 640x360 to 1280x720 clips), four
threads took the default (`min_tag_px=22`) from 1.43 to 0.71 ms per frame (mean) and `min_tag_px=8` from 2.86 to
1.49 ms. Labelling runs on one thread in the `split_touching` pass.
It also runs on one thread below about 50,000 samples on 64-bit ARM Linux and 100,000 samples on other builds.
Decoding ahead is off with `camera_gamma` or `soft_decode`, and with `regrow_small_tags` until the frame's regrowth
budget is spent. With several cameras already keeping the cores busy, leave it at 1 and run one detector per camera instead.

## Work budget

A frame full of texture, text, noise or compression blocks proposes hundreds of candidates for a handful of tags, and
every one that passes the quick screens is fitted and decoded: the slowest 1% of 1920x1080 frames take about ten times
the median. `NapaDetector(work_budget=128)` bounds that. Each search level scores its candidates from what is known
before the first fit (the quiet zone's contrast on all four sides and its weakest side, how full the outline is, how
square it is), tries them best first, and stops once 128 fits and decodes have failed since its last decoded tag. Every
decoded tag allows 16 more, so a board of tags is read to the end. A level where fewer than 128 candidates pass the
quick screens is also read to the end.

Before a level gives up a candidate, it reads the 36 payload cells at the rough outline, and still tries the candidate
if they are close to a codeword. Only the least tag-like and those under 10 pixels a side go without this read.
Detections are still reported in the usual order, and they are identical at every thread count.

A frame where no level stops gives exactly the results it gives without the budget. After each call
`detector.work_budget_cut` is the number of candidates left untried: 0 means nothing was skipped. When it is not 0, a
tag that scored below that much clutter on its level, and whose rough payload could not be read, is missing unless
another level read it. On the benchmark's 29,074 labelled frames, 128 changed no detection at `min_tag_px` 22 or 8,
though about 200 and 800 of them stopped early. On 276 frames built to defeat it, 128 lost 13 detections at
`min_tag_px=22` and 9 at 8. The tags at risk are mostly 11 to 21 pixels wide, inside a page of dense text or among a
hundred other tags. Larger ones are at risk when very dim among hundreds of black squares, or when shaded, with a light
margin that touches dark clutter on a bright background. Lower budgets lose more. Check `work_budget_cut` where a
missed tag matters, and call again without the budget if it is not 0.

On the 48 slowest-scene frames of the latency pack (1280x720 and 1920x1080 texture, noise, JPEG and blur), one thread
and the same detections, 128 cut the total time by 12% and the 95th-percentile frame by 23% on an i7-12700H, and by 9%
and 17% on a Raspberry Pi 5 with `fit_tag_edges`. With four threads the totals fell by 4% and 3%. It shortens only
frames whose time goes to clutter: a frame of several megapixels or a board of a hundred tags takes as long as before.
Ordinary footage takes as long with the budget on, or about 1% longer with four threads.

The budget covers tag36h11's ordinary pass only. These settings turn it off for the whole frame, so every candidate
is verified and `work_budget_cut` stays 0: `split_touching=True`, `tag_shape`, `camera_gamma`, `soft_decode`, and
`regrow_small_tags` on every frame that does not use up its 32 regrowth attempts, which is nearly every frame. With
the default `split_touching`, a frame that needs the pass that splits touching tags is read again in full by that
pass, and `recover_shadows` adds a shadow pass that verifies everything: neither frame is bounded. The splitting pass
runs only if the board is tried before the budget runs out, so in clutter a low budget can lose a whole board of
touching tags. Pass `split_touching=True` for such boards. `fine_search`'s second look verifies every blob it takes, but
it takes only blobs the ordinary pass tried, so a candidate the budget left untried gets no second look. The one
[gamma 2.2](#camera-gamma) retry of a candidate that decoded but could not be refined is not counted, and a candidate
left untried gets none.

## Tag families

One detector reads one family: `NapaDetector(family="tagStandard41h12")`. `napa_vision.families()` lists all nine.
Use one detector per family to read several. Families with close-together codes correct fewer bits outright and the rest only
where they read nearest the threshold, so correcting adds few false IDs. Sizes and defaults:
[API reference](api.md#tag-families).

## Fine search

`min_tag_px=8` looks at every pixel and takes about twice the default's time. Much of what it adds sits at blobs the
default's grid already saw and could not read. `fine_search=True` looks again only there:

```python
detector = NapaDetector(fine_search=True)
```

After the ordinary pass, the pixels around each blob of 8 to 64 px that failed to fit or decode, was set aside as too
small, or was one sample too small to propose are thresholded and grouped at full resolution, and what forms there
is read under the rules of `min_tag_px=8`. The same windows are then looked at once more with a threshold nearer
white, which reads small tags whose thin black border blur or overexposure has turned grey; `min_tag_px=8` alone
misses those. This runs last, after shadow recovery, `soft_decode` and
`recover_small_tags`, and new tags are appended: everything the detector finds without the setting, with the same
other options, stays exactly as it was and in the same order, so this setting cannot lose a tag.

| Footage | Default | `fine_search=True` | `min_tag_px=8` |
| --- | ---: | ---: | ---: |
| GoPro hallway video, 1,040 frames, sightings of the wall's tags | 5,216 | 6,212 | 6,550 |
| VI-Sensor, 993 frames | 695 | 948 | 1,044 |
| Tango fisheye, top camera, 521 frames | 244 | 340 | 430 |
| ICRA forward, 15,400 labelled tags | 9,612 | 11,215 | 13,851 |
| Roboflow FRC boxes, 2,108 labelled | 833 | 1,011 | 1,009 |
| Time on real footage, one core: 12th-generation laptop, Pi 5 | 1x | 1.44x, 1.43x | 1.98x, 1.84x |

On one core of a Raspberry Pi 5, `fine_search=True` adds about 43% over the default (1.43x across six paired runs of
real footage). The laptop and `min_tag_px=8` ratios in the table are comparable single-core ratios on the same pack.

Across 59 labelled and reference sets it lost no tag, and it added no read on 1,888 tag-free frames. On frames with
nothing to find it still costs its share: budget for the time whether or not small tags are in view. With
`threads=4` the share is somewhat larger (1.56x on the laptop, 1.49x on the Pi): the second look's windows are
copied, thresholded and read on the worker threads, but finding the windows runs on the calling thread. With
`fit_tag_edges=True` as well, a Pi frame takes 1.38x on one core. `regrow_small_tags` adds little on top of it
(about 0.5% more sightings on the hallway video, for about 3% more time).

What it does not find: a tag whose quiet zone is narrower than the default's two-pixel step, beside another dark
shape. The coarser grid merges the two, and only a search of every pixel separates them. That is about a quarter of
what `min_tag_px=8` adds on the hallway video and most of what it adds on boards whose tags touch.

It is skipped on a frame where the blobs to look at again would cover more than a quarter of it (text, dense
texture, heavy noise), since that would cost as much as looking at every pixel. It needs a `min_tag_px` that samples
every other pixel (22 to 31 for tag36h11), does not combine with `tag_shape`, is skipped where `fast_lens_guide`
crops the search, and does nothing for tag16h5 and tagCircle21h7, whose codes random patterns match too easily.

## Tall or wide tags

Tags turned about the vertical axis look narrow and tall but keep their height, so the search can sample half as many
rows:

```python
detector = NapaDetector(min_tag_px=16, tag_shape="tall")
```

`"wide"` is the same idea for a camera on its side. Fitting and decoding still read the whole frame.

On a Pi 5 (99 robot-camera frames, 1280x960, with the coarse shadow pass): `min_tag_px=16, "tall"` found 231 tags in
2.20 ms/frame, vs 232 in 4.24 ms plain and 226 in 1.73 ms at the default. At `min_tag_px=22`, `"tall"` roughly matches
`min_tag_px=32` cost and finds more narrow tags, fewer overall.

Warnings: the wrong direction is worse than unset (6-11% fewer tags on rotated footage, and slower). A 45° rolled
camera loses little either way. Steeply pitched cameras are untested. The smallest tags suffer: 60% found at 12-16 px
vs 100% at plain `min_tag_px=16`.

## Experimental options

All seven are off by default. `soft_decode`, `recover_small_tags`, `align_corners`, `fit_tag_edges`, and
`camera_gamma` are calibrated for tag36h11 only; `recover_shadows` runs on all families except tag16h5 and
tagCircle21h7, and `fast_lens_guide` runs on any family. The three recovery options (`recover_shadows`, `soft_decode`,
`recover_small_tags`) append detections after ordinary ones, leaving ordinary detections first and unchanged (below
`min_tag_px=16`, `soft_decode` can move the corners of an ordinary read it reads again; see Soft decoding);
`align_corners` refits blurred tags' corners, `fit_tag_edges` refits corners to the whole tag, `camera_gamma` fits
corners in linear light, and `fast_lens_guide` crops the ordinary scan so it can miss or change detections. Each can
also go wrong in ways ordinary detection cannot. Test on your footage before relying on one.

### Shadow recovery

`recover_shadows=True` repeats the search with a lower threshold so a black border can separate from a dim background.
Fitting and decode checks do not change, and added tags must match a code exactly.

- `shadow_min_tag_px=64`: cheap pass for larger tags, ~1.2-1.5x total time. Start here.
- No `shadow_min_tag_px`: full sensitivity, roughly 2-3x total time.
- tag16h5 and tagCircle21h7 skip the pass. Recovered corners can be worse (one sweep: worst 0.80 → 2.54 px at
  recovery floor 24). Not a false-positive guarantee.

Evidence is mostly synthetic (64% → 78% of boxes found on rendered backlit frames). On real footage the gain at
default size was small: a handful of tags across ~1,800 FRC and robot frames, ~3% more sightings in window-lit rooms.

Real scenes where it pays: a tag's grey margin against a busy background can join the background at every search
level, so the ordinary pass never sees the tag. Most of the tags missed in the benchmark's Drive splits die this way,
and there the default finds 75.0% / 74.5% of the labelled tags (test / valid). `recover_shadows=True` raises that to
88.0% / 85.9%, `shadow_min_tag_px=32` to 85.5% / 83.9%, and `shadow_min_tag_px=64` to 81.2% / 79.8%. On ordinary
footage the pass at 32 takes about 1.6x the default's time against about 1.9x with no floor (paired runs on one Mac),
so 32 keeps most of the gain for about two thirds of the extra time. Start at 64 and go down to 32 if tags are still
missed.

### Soft decoding

`soft_decode=True` reads tags as whole pictures when blur leaves too few pixels per cell to call bits one by one. It
targets 8-19 px tags, so use it near `min_tag_px=16`. Results have `soft_decoded=True`, `hamming=None`. Below
`min_tag_px=16`, when it reads a tag the ordinary pass read without refined corners (a first-fit or board-predicted
read), it moves that read's corners onto its own aligned ones; the read keeps its ID, `hamming` and
`soft_decoded=False`.

Gains measured (with split and shadow recovery on): rendered small tags 2,231 → 2,435 of 3,080; photo composites 521 →
565 of 783; one real test 514 → 523 of 1,039, another unchanged. No wrong IDs in those runs.

But it can invent tags: 1 and 4 false reports across two sets of ~70,000 random-pattern squares (ordinary decoding:
2 each). Do not act on a soft detection without a cross-check, e.g. expected IDs or a stable position over frames.

It also reads tags with a flat patch over part of the payload, at any size (43% → 62% found on patched renders; a
pattern built to fool it still produced ~7 false tags per 100,000 squares). Real-camera corner accuracy is unmeasured.
Typical cost under 0.1 ms/frame, up to ~56 ms on frames full of tiny tags.

### Fast lens guide

`fast_lens_guide=True` speeds up large, mostly empty frames such as lens-calibration shots. On frames of at least two
megapixels with `min_tag_px` 22 to 31 (for tag36h11) and no `tag_shape`, the ordinary pass samples every eighth column
on every sixteenth row for contrast and searches only a padded rectangle around the edges found. Tags between those
samples can be missed, including every tag in a frame, and cropping can shift adaptive thresholds and pyramid depth.
Fitting and decoding still read the full image, and `recover_shadows` still runs over the whole frame.

### Recover undersized tags

`recover_small_tags=True` retries undersized tag36h11 candidates that reached a first fit in the ordinary search.
It leaves the detections from the other enabled modes intact and appends non-overlapping recoveries.
For a corrected read, at least one of four sharpening and threshold combinations must match, and every matching
combination must return the same ID and orientation. Corrected reads also need a strong dark border. Strongly slanted
corrected reads require two nearby detections of similar size and aspect, not counting tags read only at gamma 2.2.
Exact reads skip these extra checks. The retry runs only when `max_hamming` allows at least two corrections, and it may
add incorrect IDs.

### Corner alignment

`align_corners=True` re-fits blurred tags' corners after decoding, using each tag's own blur and tone. Counts do not
change. It mainly helps motion blur, and adds less now that NAPA estimates a tone curve per blurred tag by itself: on
rendered motion blur at gamma 1.8 to 2.2, the median worst-corner error fell from 0.22-0.25 to 0.19-0.21 px and the p95
from 0.9-1.6 to 0.7-0.9 px. Almost no change on linear images. Cost ~4% on typical FRC frames.

Real-camera accuracy is unmeasured. On 637 real tags it moved 8 by up to 0.5 px, with no truth to judge by.

### Tag edge fit

Experimental and off by default. Try `fit_tag_edges=True` when corner precision matters more than time, especially on
overexposed, blurred or motion-streaked tags. Leave it off with an uncalibrated lens, or when about 0.2 ms per decoded
tag on a Raspberry Pi 5 is too much. Gains on real footage are not established, because there is no ground truth.

`fit_tag_edges=True` re-fits each eligible decoded tag's corners after ordinary refinement. Width probes across the
outer sides measure edge blur per direction. When the widest edge is at most 0.5 cell, an edge-by-edge fit measures
stations along every outer and interior cell edge the decoded code predicts (up to 32 per outer side and 2 per cell of
an interior edge), estimates blur per axis and the clipped white level between passes, and fits one homography plus one
shift per tag axis toward the dark side to absorb what the blur model misses. Where the edge fit does not hold, or
cannot run because the probes fail, the edges are too wide or the cells are under 3 px, a whole-tag fit can take over:
for cells under 4 px, edges wider than 0.3 cell or a cluttered white margin. It fits the decoded tag's whole picture to
its pixels by Gauss-Newton for the homography, blur covariance (including a motion streak), dark and light levels, a
camera tone curve and how the light slopes across the tag. With `camera`, both fits run in the lens' undistorted plane
while the picture is still read in pixels. Without `camera`, the edge fit refuses bowed sides from an uncalibrated lens.
The whole-tag fit assumes a flat tag with straight sides and has no such check: it skips tags read as curved, but a
blurred tag the edge fit does not take, or refuses for a reason other than bowed sides, can still reach it and take some
of the lens' bend into its corners. The fitted corners replace the ordinary ones only when `detect` returns, so which
tags are reported never changes, IDs never change, `hamming` never rises and leaving the option off does not change any
result. `decision_margin` is measured again at the fitted corners and can move slightly either way, so a filter on it
can keep or drop a different tag.

It keeps the ordinary corners for tags cut by or touching the frame, uncertain reads, tags read only after NAPA assumed
a gamma for them, cells under 1.5 px, ordinary side edges wider than 3 cells, and whenever the fit fails its checks
(tags read as curved get the edge fit only, which refuses bowed sides). [How it works](how-it-works.md#tag-edge-fit)
lists the checks. Because the edge fit uses one shift per axis across border and interior edges alike, even ink spread
is absorbed into that shift, so corners land on the square as designed rather than on the slightly larger black square
as printed. If you measure the printed square for `tag_size_m`, the ordinary corners match it better.

Across 17 rendered scenarios (including blur, motion blur, overexposure, underexposure, noise, JPEG, uneven light, steep
angle and small tags) at 640x480, 1280x720 and 1920x1080 (50 frames each, `min_tag_px=16`), the fit improved both median
and 95th-percentile corner error in every scenario. Against exact truth on a 16x16 supersampled renderer, overall corner
error (median / p95 / max) fell from 0.0079 / 0.0498 / 0.851 px to 0.0025 / 0.0140 / 0.094 px; on a 4x4 supersampled
renderer, whose corner truth carries quarter-pixel steps, it fell from 0.0098 / 0.0549 / 0.873 px to 0.0044 / 0.0204 /
0.216 px. On the fine renderer, p95 fell from 0.236 to 0.0098 px on overexposed tags, 0.0735 to 0.0270 px on motion blur
(max 0.851 to 0.069 px), 0.0307 to 0.0140 px on blur, 0.0474 to 0.0081 px on small tags, 0.0563 to 0.0254 px on noise,
0.0574 to 0.0241 px on underexposed tags and 0.0176 to 0.0016 px on noise-free frames. Through a calibrated barrel lens
(`k1` -0.02 to -0.22), rendered tags landed with worst corner errors of 0.004 to 0.026 px; without `camera`, the
straightness check refused all 6 rendered tags whose sides bow about 0.16 px and all 6 at about 0.28 px; its limit
widens with image noise. Dirty or misprinted cells cost some of the gain: over 351 rendered tags read with one to three
wrong payload cells, the fit was kept on seven in ten, and the median worst corner fell from 0.0129 to 0.0093 px.
Artwork whose cells are all uneven makes it worse: on 2,785 rendered reads of the ICRA 2020 tags (cells 4% narrow to 12%
wide), the checks refused all but 23, and those 23 went from a median worst corner of 0.06 to 0.30 px.

On real footage there is no ground truth. Across 671 reads over 14 sets of frames (FRC, robot cameras, GoPro, printed
boards, public datasets and two sets of rendered tag artwork), the fit moved 74 reads (11%). It moved 35 of 38 (median
0.03, max 0.29 px) and 12 of 12 (median 0.016, max 0.036 px) on two printed-board sets, 4 of 19 (median 0.22, max 0.36
px) and 4 of 16 (median 0.36, max 0.44 px) on two FRC sets, 8 of 50 on GoPro footage (median 0.37, max 0.52 px), 6 of 6
(median 0.04 px) and 5 of 19 (median 0.06 px) on two other sets, and none on the other 7.

As a check that needs no truth, real FRC competition frames were shrunk to half and a third of their size and each tag's
corners compared with those found at full size. Of the tags fitted at both sizes, 133 agreed at half size to a median
worst corner of 0.033 px (p95 0.104 px), compared with 0.091 px (p95 0.285 px) for ordinary corners; at a third of the
size (48 tags), 0.040 px (p95 0.100 px) against 0.094 px (p95 0.254 px). Agreement does not rule out an error both sizes
share, and tags fitted at one size only are not in it. At full size the fit moved corners outward by a median 0.07 px.
This suggests, but does not prove, that fitted corners are closer to the truth on real footage.

The figures above were measured when only tags with cells of 3 px or more were fitted, and mostly in light that is even
over each tag. Smaller cells and uneven light were measured apart, on 17,924 tags in rendered 1280x800 views of an FRC
field: sharp, out of focus, streaked by motion, noisy, dim, gamma-encoded and through a fisheye lens. Uneven means that
each tag had a slope of light, the soft edge of a shadow or a spot of glare across it. Corner error, median / p95, px:

| Cell size | Even light: ordinary | Fitted | Uneven light: ordinary | Fitted |
| --- | --- | --- | --- | --- |
| 1.5 to 2 px | 0.187 / 0.37 | 0.042 / 0.31 | 0.196 / 0.46 | 0.121 / 0.38 |
| 2 to 2.5 px | 0.098 / 0.37 | 0.023 / 0.15 | 0.158 / 0.48 | 0.053 / 0.31 |
| 2.5 to 3 px | 0.080 / 0.38 | 0.019 / 0.12 | 0.154 / 0.52 | 0.046 / 0.32 |
| 3 to 4 px | 0.064 / 0.31 | 0.016 / 0.09 | 0.124 / 0.56 | 0.042 / 0.34 |
| 4 to 6 px | 0.052 / 0.21 | 0.018 / 0.09 | 0.098 / 0.50 | 0.044 / 0.33 |
| Over 6 px | 0.025 / 0.12 | 0.013 / 0.06 | 0.050 / 0.31 | 0.030 / 0.22 |

A slope of light is part of the whole-tag fit, and costs it little. A shadow's edge or glare is not, and can leave
fitted corners several tenths of a pixel off.

On a real global-shutter camera (497 reads from two PennCOSYVIO walks, most of them small tags), 68% of the tags were
fitted. How far the four corners were from any view of a flat square, a check that needs no tag map, fell from a median
of 0.18 to 0.11 px (90th percentile 0.48 to 0.36 px). On that set's phone-like camera, which sharpens its picture, only
3% were fitted.

Every eligible decoded tag pays the fitting cost whether kept or refused. On one core of a Raspberry Pi 5 that added
0.17 to 0.19 ms per decoded tag on rendered 1280x800 field views, sharp, noisy, blurred or unevenly lit: frame time rose
from 1.18 to 1.37 ms with one near tag and from 1.89 to 3.23 ms with eight. On real 752x480 frames with one small tag it
added about 0.2 ms (0.57 to 0.79 ms). The worst case seen, before small cells were fitted, was busy benchmark frames
full of tags whose white clips: frame time about 5.8 times as long on one core (3.7 times with four threads), with
nearly every one of those tags refused. A plate warped too little for the checks to notice still biases the corners.
Test on your footage before relying on it.

### Corner noise

With `fit_tag_edges=True`, every detection also has `corner_noise_px`: the standard deviation of its corner coordinates,
in pixels. For a fitted tag it follows from how well the fit explains the tag's pixels and each of its lines, so a
shadow across the tag raises it. A tag that kept its ordinary corners gets a typical 0.2 px. Without `fit_tag_edges` it
is `None`.

Give it to a pose solver that weighs tags, such as [napa-solver](https://github.com/zwatx/napa-solver), so that a near,
sharp tag counts for more than a far or blurred one:

```python
import numpy as np

tags = detector.detect(frame)
noise = np.hypot([tag.corner_noise_px for tag in tags], 0.1)
pose = solver.solve([tag.tag_id for tag in tags], from_opencv([tag.corners for tag in tags]), noise)
```

The 0.1 px is for what the fit cannot see: errors the whole tag shares, such as an inexact lens calibration, a tag that
is not flat, or glare. Without it the noise is too small for a good part of tags in uneven light: in the rendered views
above, the corners of 7% of the fitted tags under a slope of light, and of 17 to 18% under a shadow or glare, were more
than twice as far off as stated, and of 0.2% in even light. With it, at most 1.2% were. Fitted corners on the real
global-shutter camera above needed about as much. A phone that sharpens its picture needed about 0.2 px, and its tags
are seldom fitted. With one tag in view the noise does not move the pose, but it does set its uncertainty.

### Camera gamma

Webcams and phones store brightness on a curve (~2.2), so blur makes black borders read narrow and every tag reads a
few percent small: a direct range error. `NapaDetector(camera_gamma=2.2)` fits corners in linear light instead.

Without it, NAPA still corrects what it can, tag by tag:

- **Linear-light re-fit**: NAPA estimates a curve for each clearly blurred tag36h11 tag and re-fits that tag in linear
  light. Overexposed, blurred tags from a linear camera are re-fitted too, since clipping bends their edges much as a
  curve does. The new corners are kept only if they explain the tag's picture better than the ordinary ones.
- **Retry at gamma 2.2**: a tag36h11, tag36h10 or tag25h9 candidate that decodes but that the ordinary passes cannot
  refine, nearly always a blurred tag, is tried once more at gamma 2.2, so more such tags are read. They are ordinary
  reads: when `max_detections` is full, one can take the place of a tag that only `fine_search` or a recovery option
  finds.
- **Wider fit**: a tag36h11 tag whose streak fills the fitting window is fitted once more with a wider one, kept only if
  the tag matches the view better than with the first fit, both compared before any gamma correction. This one runs with
  a set gamma too.

The estimate is noisy, so a known camera gamma is still more accurate. `camera_gamma=1.0` is the same as leaving it
unset; a higher value replaces the estimate and the retry. What to expect without one:

- Some large tags (over about 150 px) under a streak longer than a cell stay several pixels off.
- Something covering part of a blurred tag's border can still pull its corners by a pixel or more.
- A few other blurred tags get slightly worse: of 6,042 rendered defocused tags, 1,605 ended more than 0.1 px closer to
  the truth and 36 more than 0.1 px farther, the worst by 2 px.
- Under a long streak or overexposure, the corners of a tag read only by the retry can be several pixels off.
- A re-fitted tag's `hamming` and `decision_margin` are read again at its new corners: `hamming` never rises and can
  fall. A tag read at gamma 2.2 has its margin measured with that curve undone, so a fixed limit on `decision_margin`
  treats it differently from other tags.
- On a Raspberry Pi 5 a streaked tag takes about 0.25 ms longer for the wider fit, or about 0.7 ms with the
  linear-light re-fit, whether it is 40 or 500 px wide.

Only set this for a gamma-encoded camera. On a linear (machine-vision) camera it makes corners much worse. Unsure?
Measure:

```python
from napa_vision import NapaDetector, estimate_camera_gamma

estimate = estimate_camera_gamma(frames)  # 30+ frames with a tag36h11 tag; a little blur helps
if estimate.gamma is not None and estimate.gamma > 1.0:
    detector = NapaDetector(camera_gamma=round(estimate.gamma, 1))
```

The estimate is rough: within 0.04 on renders, about 10% low on real optics, and unable to tell a steep curve from
compression or in-camera sharpening. Treat it as a range of a few tenths. `gamma` 1.0 means linear: leave the option
unset.

Payoff, worst-corner error on rendered motion-blurred tags at gamma 1.8 to 2.2: median 0.22-0.25 px unset →
0.05-0.08 px at the true gamma, p95 0.9-1.6 → 0.6-0.7 px. A value half a point too high is worse than leaving it unset
for most tags (median 0.3-0.5 px); half a point too low is about the same. Dark tags and strongly lens-bowed tags
benefit less, and bowed tags occasionally get worse. Cost is small (±10% of frame time).

## Switching from pupil_apriltags

```python
from napa_vision.compat import Detector  # was: from pupil_apriltags import Detector

detector = Detector(families="tag36h11")
detections = detector.detect(gray, estimate_tag_pose=True, camera_params=(fx, fy, cx, cy), tag_size=0.1651)
```

Same constructor, same `Detection` attributes, upstream conventions (corner order, +0.5 px origin, `pose_R/t/err`).
`decode_sharpening` works, and `nthreads` sets the worker count (1 to 16). `quad_decimate`, `quad_sigma`, `refine_edges`,
`debug`, and `searchpath` are accepted and ignored. Extra keyword arguments go to `NapaDetector`; an explicit `threads`
overrides `nthreads`. Poses need OpenCV and ignore lens distortion, as upstream does.

## Printing tags

```bash
napa-tag 0-7 --size-mm 165.1 --output tags/   # SVG, exact print size (165.1 mm = FRC)
napa-tag 1,4,9 --format png --cell-px 40
napa-tag 0-3 --family tagStandard41h12 --size-mm 100
```

`--size-mm` is the tag-size square. Print at 100% and measure what came out.

From Python: `napa_vision.tags.tag_image()`, `tag_svg()`, `tag_cells()`. Artwork follows the official orientation.
OpenCV's `DICT_APRILTAG_36h11` draws tags turned 180°.
