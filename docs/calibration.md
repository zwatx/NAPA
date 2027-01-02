# Camera calibration

Poses are only as good as the calibration behind them. Calibrate each camera at the resolution, focus, and zoom you
will run it at. Changing any of those afterwards changes the numbers.

Photograph a checkerboard from varied positions and angles. Fill the frame, tilt the board, and cover the corners
of the image, where distortion is strongest. Then run:

```bash
napa-calibrate calibration-images/ \
  --output camera.json \
  --columns 9 --rows 6 --square-size-m 0.024 \
  --minimum-views 12
```

`--columns` and `--rows` count inner corners, not squares. `--square-size-m` is the side of one square in metres.
Measure the printed board. Do not trust the file you printed it from.

The output file records the camera matrix, distortion coefficients, image size, reprojection error, number of views
used, and which images were rejected. `VisionProcessor` refuses frames at any other resolution.

## Wide fisheye lenses

A lens that sees close to 90 degrees from its centre or past it, such as either half of a 360 camera, needs the fisheye
model: `cv2.fisheye`'s, also called Kannala-Brandt or KB4. `napa-calibrate` does not measure it, so bring the numbers
from another calibration tool and save them once:

```python
from napa_vision import ArtifactProvenance, CameraCalibration, ProvenanceKind, save_calibration_data

calibration = CameraCalibration(
    camera_matrix=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
    distortion_coefficients=[k1, k2, k3, k4],
    image_size=(1440, 1440),
    lens_model="fisheye",
    provenance=ArtifactProvenance(ProvenanceKind.IMPORTED, "my calibration tool"),
)
save_calibration_data("front-lens.json", calibration)
```

A file that holds `k1` to `k4` without `"lens_model": "fisheye"` loads as OpenCV's standard model, whose first four
numbers mean something else, and gives wrong poses. Loading one warns when its picture is much wider than that model
usually covers. If the numbers really are the standard model's, `"lens_model": "brown_conrady"` silences the warning.

Each lens is a camera of its own. For a picture with two circles side by side, cut out each lens's square, give each its
own calibration, whose `cx` and `cy` are counted from that square's corner, and its own `VisionProcessor`.

Poses hold across the whole lens, for tags at and past 90 degrees too. What differs from an ordinary lens:

- A tag with a corner past the angle where the polynomial first turns back gets no pose. The others keep theirs.
- A polynomial whose slope touches zero there without turning back is cut off at that angle too.
- The uncertainty stated for a pose is less reliable when a corner is within about a degree of that angle.
- `TagAngleObservation` angles are NaN for a corner at 90 degrees or more, and for the centre of a tag with one. Use the
  tag's `camera_to_tag_translation` instead.
- OpenCV's RANSAC search is not used for a camera pose. When the tags disagree, the solve starts from the pose most of
  them agree on, and the others are removed one by one. It takes three tags or more to tell which one is wrong.
- Stereo rigs and `estimate_rolling_shutter` refuse a fisheye calibration.
- A very near tag toward the rim can bend too much to be read at all.

## Provenance

Every calibration file records where it came from:

| Kind | Meaning |
| --- | --- |
| `measured` | Produced by `napa-calibrate` or `calibrate_checkerboard_images` |
| `official` | Supplied by the camera or field vendor |
| `imported` | A file with no provenance block, loaded from elsewhere |
| `example` | A placeholder. Never run a robot on one. |

`CameraCalibration.require_production()` passes only for a `measured` calibration that also records its image size,
reprojection error, and view count. An `official` file does not pass it, even though provenance treats `official`
as production-ready in general. Calibrations are stricter: they must have been measured on the camera in question. Call it at startup if a placeholder reaching the field would be a real problem:

```python
from napa_vision import load_calibration_data

calibration = load_calibration_data("camera.json")
calibration.require_production()
```

From Python, `calibrate_checkerboard_images(paths, CheckerboardSpec(columns, rows, square_size_m))` does what the
command does, and `save_calibration_data` writes the result. The [API reference](api.md#calibration) describes the
file format.

To calibrate two cameras as one rig, see [Stereo rigs](stereo.md#calibrating-a-rig).
