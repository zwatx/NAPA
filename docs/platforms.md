# Platforms

`pip install napa-vision` installs a prebuilt wheel on:

- Linux, glibc 2.17 or newer, x86-64 and ARM64. That covers a Raspberry Pi or Orange Pi running a 64-bit glibc-based OS.
- macOS, Apple silicon (macOS 11 or newer) and Intel (macOS 10.9 or newer).
- Windows x64.
- Android, ARM64 and x86-64.

Where pip cannot find a compatible wheel, it attempts a source build with a C99 compiler. Use
`python -m pip install --only-binary=:all: napa-vision` to require wheels for NAPA and its dependencies. NumPy
and the optional OpenCV packages have their own platform requirements.

## C and C++

The whole C API is in `src/napa_vision/_native/napa_core.h`. Create a detector, call `napa_detect` on a greyscale
buffer with a stride, and destroy the detector. `napa_create()` reads tag36h11. `napa_create_family("tag25h9")`
reads another family. `napa_family_count`, `napa_family_name`, and `napa_family_info` describe the nine families,
and `napa_family_code` returns a code for drawing tags. The library uses the C standard library,
`libm`, and POSIX or Windows threads.

Use designated initialisers for `napa_params` and set at least `min_tag_px` and `min_contrast` to values in
the ranges in the header, as `examples/c/detect_pgm.c` does. Other fields start at 0 when omitted. Build against
the header shipped with the library. When you compile `napa_core.c` yourself, keep the `core/` directory beside it (the file
`#include`s its parts from there, so it is still the only file to compile), and pass `-ffp-contract=off` (as
`CMakeLists.txt` does): results are bit-identical across platforms only without fused multiply-adds. The core
computes its own exp, log, erf, atan2, sin and cos, so results do not depend on how the platform `libm` rounds.

Experimental options have separate entry points:

| Entry point | Adds |
| --- | --- |
| `napa_detect` | Ordinary detection |
| `napa_detect_shadows` | Shadow recovery at full sensitivity. Same arguments and error codes as `napa_detect`. |
| `napa_detect_shadows_configured` | A final `shadow_min_tag_px` argument. 0 keeps full sensitivity. Otherwise a value from `params->min_tag_px` to 30000 trades sensitivity for speed. |
| `napa_detect_soft`, `napa_detect_options` | Soft decoding, and with `NAPA_OPTION_ALIGN_CORNERS` corner alignment, with `NAPA_OPTION_RECOVER_SMALL_TAGS` retried undersized fits and with `NAPA_OPTION_FIT_TAG_EDGES` corners re-fitted to the whole tag. tag36h11 only. Soft-decoded tags carry `hamming == NAPA_SOFT_DECODED`. |
| `napa_corner_noise` | How well each corner of the last `NAPA_OPTION_FIT_TAG_EDGES` call is known, in pixels, for a pose solver that weighs tags. |
| `napa_set_camera_gamma` | Gamma-aware corner fitting for every later call on the detector. tag36h11 only. |
| `napa_set_tag_shape` | Tall or wide search sampling for every later call on the detector. |
| `napa_set_fast_lens_guide` | Opt-in search of only a contrast-guided rectangle on large, sparse frames. Can miss tags. |
| `napa_set_regrow_small_tags` | Opt-in full-resolution regrowth of small fragmented candidates, bounded to 32 attempts per pass. |
| `napa_set_work_budget`, `napa_work_budget_cut` | Opt-in bound on the failed fits and decodes each search level spends on clutter, and the candidates the last call left untried. tag36h11 only. |
| `napa_set_fine_search` | Opt-in second look at full resolution at blobs the every-other-pixel search could not read, appended after the ordinary results. |
| `napa_set_lens` | Corner fitting through the camera's lens (OpenCV's standard or fisheye model) for every later call on the detector. |
| `napa_set_threads` | Worker threads for every later call on the detector, 1 to 16. Results are identical at every count. |
| `napa_gray_from_pixels` | Greyscale from BGR or BGRA (OpenCV's `BGR2GRAY` values exactly) or from one byte of each interleaved pixel, such as YUYV's luma, for `napa_detect`. |
| `napa_border_bias_cells` | Measure a tag's mean border-width bias in cells, used by `estimate_camera_gamma`. |

`napa_params_size()` reports the library's parameter-struct size so callers can check header/library ABI compatibility
before detection.

Calling one of the newer symbols needs a newer library. From Python, asking for a feature an old library lacks
raises `NativeLibraryError` and tells you to rebuild. For example, a v1.1.0 library can still detect tags with
the default settings, but cannot provide corner noise or run the native pose routines. The header documents each function's return values. In short,
detect calls return the number of detections written, -1 for invalid input or parameters, and -2 when allocation
fails. A detector handle is not thread-safe: use one per thread or camera stream. With `napa_set_threads`, the
detector owns its worker threads and joins them in `napa_destroy`; the library then needs pthreads, which CMake and
`pip` link for you (`-pthread`), or Windows threads.

A detector keeps what it allocates until `napa_destroy`. A tag36h11 detector holds about 0.5 MB of code tables. Once
a frame has needed the pass that splits touching tags, it also keeps that pass's memos, about 3.4 MB of first fits
and 1.9 MB of decodes, so plan for about 6 MB per tag36h11 detector on small boards that run several.

Build and install with CMake, without Python:

```bash
cmake -S . -B build && cmake --build build && cmake --install build --prefix /usr/local
```

```cmake
find_package(napa REQUIRED)
target_link_libraries(your_app PRIVATE napa::napa)
```

The build is static by default. Pass `-DBUILD_SHARED_LIBS=ON` for a shared library; `find_package(napa)` sets the
matching Windows import macro, and projects that link the DLL without CMake define `NAPA_SHARED`. Build with
`-DNAPA_BUILD_EXAMPLES=ON` to get `examples/c/detect_pgm.c` as a runnable program that detects tags in a PGM image
and prints them. `find_package` checks the package version. The shared library has no versioned filename or ABI major.
The `napa_pose_*` and `napa_tag_angle*` symbols in the header serve the Python bindings and may change between releases.

## Android and Meta Quest

Each [GitHub release](https://github.com/zwatx/NAPA/releases) carries the core built for Android ARM64 (`arm64-v8a`,
which includes Meta Quest headsets) as `napa-<version>-android-arm64-v8a.zip`. It holds `lib/libnapa.so`,
`include/napa_core.h`, and a CMake package. It needs Android 7.0 (API 24) or newer and supports 16 KB memory pages.

- **NDK apps.** Point CMake at the unzipped folder with `-Dnapa_DIR=<folder>/lib/cmake/napa`, then
  `find_package(napa)` and link `napa::napa`. Package `libnapa.so` with the app. Gradle picks it up from
  `src/main/jniLibs/arm64-v8a/`.
- **Unity.** Put `libnapa.so` in `Assets/Plugins/Android/arm64-v8a/` and call it with `[DllImport("napa")]`,
  following `napa_core.h`.
- **Python on Android.** `pip install napa-vision` can install NAPA and NumPy from PyPI when their Android
  wheels match your Python runtime. If your runtime supplies a separate NumPy package, follow that
  distribution's installation instructions.

To build the Android library yourself, use the NDK's CMake toolchain:

```bash
cmake -S . -B build-android -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=24 -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON -DBUILD_SHARED_LIBS=ON
cmake --build build-android && cmake --install build-android --prefix napa-android --strip
```

## Using your own build of the core

Set `NAPA_CORE_LIBRARY` to the path of a core library you built, and the Python package loads it instead of the
bundled one. An explicit path that fails to load raises an error. It never falls back silently, so a benchmark
cannot quietly time the wrong build.

## Building and releasing

Python loads the core with `ctypes` rather than as an extension module. Each wheel is therefore tagged
`py3-none-<platform>` and serves every supported Python version, 3.11 and newer.

```bash
python -m pip install -e '.[headless,dev,benchmark]'
ruff format --check . && ruff check .
pytest --cov=napa_vision
python -m build && python -m twine check dist/*
```

The Wheels workflow builds and tests wheels with cibuildwheel on native Linux x86-64 and ARM64, macOS ARM and Intel,
and Windows x64 runners. Android wheels are cross-compiled with the NDK, and the x86-64 one is tested on an emulator
(`tests/test_mobile.py`). Run by hand, the workflow uploads the wheels and sdist as artifacts. On a `v*` tag it also
publishes them to PyPI through trusted publishing and creates the GitHub release with the Android library attached.
Before creating a release tag, set `src/napa_vision/_version.py` to a new version on PyPI and use the matching tag.
Both the Python distribution and CMake package read that file. On a tag push, the workflow checks that the tag
matches the package version before starting the builds.

CI runs on Python 3.11 to 3.14. Its oldest tested OpenCV is 4.7.0.72 with NumPy 1.x on Python 3.11. To use
that OpenCV wheel, install `numpy>=1.24,<2` in the same environment. The other jobs resolve OpenCV from PyPI.
CI builds the C core on Linux, macOS,
and Windows, builds and installs it with CMake, links an installed `find_package(napa)` consumer, runs the C example,
runs a fresh wheel's detector (including BGR conversion) without OpenCV installed, and smoke-tests the command-line
tools. A sanitizer job compiles the core with strict C99 and GNU17 `-O2 -pedantic -Werror` warnings, fuzzes every C
entry point (`tests/fuzz/napa_fuzz.c`, with libFuzzer, as a standalone random driver under AddressSanitizer and
UndefinedBehaviorSanitizer checking bit-identity across SIMD, scalar, and ARM64-Linux paths, and under ThreadSanitizer
with worker threads), and runs detector tests on a core built with AddressSanitizer and UndefinedBehaviorSanitizer.
