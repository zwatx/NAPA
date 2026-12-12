"""Input adapters and source catalog for the master bench."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from benchmarks import cpu_comparison as cc
from benchmarks import external as ex
from benchmarks import performance_matrix as pm
from benchmarks import torture
from benchmarks.cpu_backends import sha256
from benchmarks.master_pack_import import MetadataUnpickler
from napa_vision import families
from napa_vision.benchmark import load_corpus_manifest
from napa_vision.tags import family_layout, tag_image

PACKS = Path("full-benchmark-2026-11-11/packs")
ARUCO = Path("aruco3cuda-2026-11-27/corpora")
HQ = Path("synth-hq-2026-11-20")
# Linear-light renders under five camera tone curves (python -m benchmarks.photometric).
PHOTOTONE = Path("synth-phototone-2026-12-09")
X4 = Path("x4-field-2026-11-20/bench/frames/manifest.json")
PACK_POLICIES = {
    "own": "render",
    "range": "render",
    "stress": "render",
    "basler-test": "observations",
    "basler-heldback": "observations",
    "basler-bg": "negative",
    "bd-hard": "bd",
    "bd-scenes": "bd",
    **dict.fromkeys(("drive-test", "drive-valid", "rf-test", "rf-valid"), "boxes"),
    **dict.fromkeys(("fresh", "indoor"), "negative"),
    **dict.fromkeys(("real", "frc-more"), "observations"),
    **dict.fromkeys(("gopro", "penn-tango-top", "penn-tango-bottom", "penn-visensor"), "wall-ids"),
    **dict.fromkeys(("icra", "icra-circle", "icra-random", "icra-rotation", "locus"), "corners"),
    "vk": "vk",
}
ARUCO_PACKS = (
    "corpus-36h11",
    "corpus-720-36h11",
    "tag-1080",
    "tag-2160",
    "tag-2160-balanced",
    "icra-forward",
    "icra-circle",
    "frc-video",
    "frc-small",
    "frc-events",
    "frc-large-held",
)
LEGACY_FORMATS = {"render", "bd", "boxes", "wall-ids", "corners", "vk"}


@dataclass(frozen=True)
class Source:
    group: str
    adapter: str
    path: Path | None = None
    policy: str = "observations"
    holdout: bool = False


CATALOG = {
    "generated": Source("synthetic", "matrix", policy="render"),
    "obstruction": Source("synthetic", "obstruction", policy="render"),
    "families": Source("synthetic", "families", policy="render"),
    "grid-decoys": Source("synthetic", "grid", policy="negative"),
    "torture-optical": Source("torture", "torture-optical", policy="render"),
    "torture-geometry": Source("torture", "torture-geometry", policy="render"),
    "torture-families": Source("torture", "torture-families", policy="render"),
    "torture-negatives": Source("torture", "torture-negatives", policy="negative"),
    **{
        name: Source(
            "basler" if name.startswith("basler") else "historical",
            "pack",
            PACKS / name,
            policy,
            name == "basler-heldback",
        )
        for name, policy in PACK_POLICIES.items()
    },
    "basler-test-crop": Source("basler", "basler-crop", PACKS / "basler-test"),
    "insta-field": Source("insta", "insta", X4),
    "insta-turn": Source("insta", "insta-turn", Path("x4-live-cam-2026-11-20/rec_turn/index.json")),
    "insta-field-photos": Source("insta", "directory", Path("x4-pi-live-2026-11-24/field-photos")),
    "insta-webcam-seam": Source("insta", "mjpeg", Path("x4-firmware-2026-11-25/preview/seam-webcam.mjpg")),
    "insta-webcam-dual": Source("insta", "mjpeg", Path("x4-pi-live-2026-11-24/dual_head.mjpg")),
    **{
        f"aruco3-{name}": Source(
            "aruco3",
            "aruco",
            ARUCO / name / "manifest.json",
            "reference" if name.startswith("frc") else "corners" if name.startswith("icra") else "aruco-corners",
            name == "frc-large-held",
        )
        for name in ARUCO_PACKS
    },
    **{
        f"hq-{name}": Source("photometric", "hq", HQ / name / "truth.jsonl", "hq", name.startswith("holdout"))
        for name in ("set", "set-equi", "test", "test-equi", "holdout-1124", "holdout-1124-equi")
    },
    "phototone": Source("photometric", "pack", PHOTOTONE, "render"),
    "apriltag-bench": Source("public", "apriltag-bench", Path("external/apriltag-bench/manifest.json"), "corners"),
    "apriltag-swarmathon": Source("public", "public", Path("external/apriltag-swarmathon"), "reference"),
    "ftc-print": Source("public", "public", Path("external/ftc-print"), "ids"),
    "visp": Source("public", "visp", Path("external/visp-reference/manifest.json"), "reference"),
    "locus-16h5": Source("public", "locus", Path("external/locus/locus_v1_tag16h5_1920x1080"), "corners"),
    "vk-16h5": Source("public", "vk", Path("external/vkapriltag-corpus/family16h5/gt.json"), "vk"),
    "strix-frc": Source("frc", "strix", Path("strix-bench/data/metadata.jsonl"), "reference"),
    "strix-frc-600": Source("frc", "strix-subset", Path("strix-bench/timing_frames.txt"), "reference"),
    "youtube-frc": Source("frc", "image-manifest", Path("external/youtube-frc/manifest.json"), "observations"),
    "photonvision-frc": Source(
        "frc", "image-manifest", Path("external/photonvision-frc/manifest.json"), "observations"
    ),
}


@dataclass(frozen=True)
class Frame:
    key: str
    panel: str
    family: str
    image: np.ndarray
    policy: str
    truth: object = None
    source_frame: dict | None = None


def json_lines(path: Path) -> Iterator[dict]:
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def read_image(path: Path, expected_hash: str | None = None, *, color: bool = False) -> np.ndarray:
    data = path.read_bytes()
    if expected_hash is not None and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"frame SHA-256 mismatch for {path.name}")
    mode = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    image = cv2.imdecode(np.frombuffer(data, np.uint8), mode)
    if image is None:
        raise ValueError(f"could not decode {path.name}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if color else image


def input_status(source: Source, root: Path) -> str | None:
    if source.path is None:
        return None
    path = root / source.path
    if source.adapter in {"pack", "basler-crop"}:
        path /= "master-truth.jsonl" if source.policy in LEGACY_FORMATS else "list.txt"
    elif source.adapter == "locus":
        path /= "rich_truth.json"
    elif source.adapter == "hq" and path.is_file():
        missing = [row["path"] for row in json_lines(path) if not (path.parent / row["path"]).is_file()]
        if missing:
            return f"{len(missing)} missing frame files (first: {missing[0]})"
    elif source.adapter == "public":
        assets = json.loads(PUBLIC_FILES.read_text())[path.name]
        missing = [name for name in assets if not (path / name).is_file()]
        if missing:
            return f"missing {path / missing[0]}; use fetch"
    elif source.adapter == "strix":
        if not path.is_file() or not (path.parent / "img").is_dir():
            return f"missing {path} or img directory"
        return None
    elif source.adapter == "strix-subset":
        meta = path.parent / "data/metadata.jsonl"
        if not path.is_file() or not meta.is_file() or not (path.parent / "data/img").is_dir():
            return f"missing {path} or strix data"
        return None
    elif source.adapter == "image-manifest" and path.is_file():
        rows = json.loads(path.read_text()).get("frames", [])
        missing = [row["path"] for row in rows if not (path.parent / row["path"]).is_file()]
        if missing:
            return f"{len(missing)} missing frame files (first: {missing[0]})"
    if not path.exists():
        return f"missing {path}"
    return None


def pack_frames(source: Source, path: Path) -> Iterator[Frame]:
    names = (path / "list.txt").read_text().splitlines()
    normalized = path / "master-truth.jsonl"
    rows = json_lines(normalized) if normalized.is_file() else ({"path": name} for name in names)
    if source.policy in LEGACY_FORMATS and not normalized.is_file():
        raise FileNotFoundError(normalized)
    for name, row in zip(names, rows, strict=True):
        if name != row["path"]:
            raise ValueError(f"{path.name}: frame list and normalized metadata differ at {name}")
        image = read_image(path / row["path"], row.get("file_sha256"))
        if row.get("shape") and list(image.shape) != row["shape"]:
            raise ValueError(f"wrong frame shape for {row['path']}")
        if row.get("pixel_sha256") and hashlib.sha256(image).hexdigest() != row["pixel_sha256"]:
            raise ValueError(f"pixel SHA-256 mismatch for {row['path']}")
        if source.adapter == "basler-crop":
            if image.shape[0] < 800:
                raise ValueError("Basler crop needs 800 source rows")
            start = (image.shape[0] - 800) // 2
            image = image[start : start + 800]
        yield Frame(
            row["path"],
            row.get("panel", path.name),
            row.get("family", "tag36h11"),
            image,
            source.policy,
            row.get("truth"),
            row.get("source_frame"),
        )


def convert_pack(path: Path, policy: str, *, refresh: bool = False) -> int:
    """One-time conversion of a trusted, locally generated November pack."""
    target = path / "master-truth.jsonl"
    if target.exists() and not refresh:
        raise FileExistsError(f"{target} exists; use --refresh to rebuild normalized metadata")
    fixture_policies = {
        "none": "observations",
        "background": "negative",
        "ids": "wall-ids",
        "bd": "bd",
        "vk": "vk",
        "unannotated-presence": "observations",
        "negative-finite-exposure": "negative",
        "independent-render": "render",
        "independent-corners": "corners",
        "generic-box-IoU0.25": "boxes",
    }

    # Older archives used both import spellings of the same renderer class.
    sys.modules.setdefault("performance_matrix", pm)
    with (path / "meta.pkl").open("rb") as stream:
        metadata = MetadataUnpickler(stream).load()
    names = (path / "list.txt").read_text().splitlines()
    if names != [row["file"] for row in metadata]:
        raise ValueError(f"{path.name}: metadata and frame list disagree")
    out = NamedTemporaryFile(mode="w", dir=path, prefix="master-truth-", delete=False)
    temp = Path(out.name)
    try:
        with out:
            for row in metadata:
                label_source = row.get("truth_kind") if row["kind"] == "runner" else row["kind"]
                if fixture_policies.get(label_source) != policy:
                    raise ValueError(f"{path.name}: unexpected historical annotation kind {label_source!r}")
                truth = row.get("truth")
                if policy == "render":
                    truth = [{"id": t.tag_id, "corners": t.corners.tolist()} for t in truth.tags]
                normalized = {
                    "path": row["file"],
                    "panel": row.get("config", row.get("scenario", path.name)),
                    "family": row.get("family", "tag36h11"),
                    "shape": list(row["shape"]),
                    "truth": truth,
                    "file_sha256": sha256(path / row["file"]),
                    "legacy_label_source": label_source,
                    "source_frame": {"name": row.get("image"), "sha256": row.get("source_image_sha256")},
                }
                out.write(json.dumps(normalized, allow_nan=False) + "\n")
        if refresh:
            temp.replace(target)
        else:
            # Publish the complete file without overwriting an existing conversion.
            target.hardlink_to(temp)
    finally:
        temp.unlink(missing_ok=True)
    return len(names)


def generated_frames(adapter: str, seed: int, count: int) -> Iterator[Frame]:
    resolution = (640, 480)
    if adapter == "matrix":
        for f in cc.iter_corpus(
            scenarios=pm.SCENARIO_NAMES,
            stress=cc.STRESS,
            resolutions=pm.DEFAULT_RESOLUTIONS,
            frames=count,
            stress_frames=count,
            range_cases=count,
            seed=seed,
        ):
            yield Frame(f.name, f.scenario, "tag36h11", f.image, "render", f.tags, f.details)
    elif adapter == "obstruction":
        for f in pm.iter_occlusion_frames(resolution=resolution, cases=count, seed=seed):
            panel = f"{f.details['region']}/{f.details['fraction']}/{f.details['mask_value']}"
            yield Frame(f.name, panel, "tag36h11", f.image, "render", f.tags, f.details)
    elif adapter == "grid":
        # The archived generator has the exact board artwork and seed schedule.
        import runpy

        script = Path(__file__).parent / "results/2026-10-31_split_touching/grid_decoys.py"
        path_before, threads = list(sys.path), cv2.getNumThreads()
        blas_threads = os.environ.get("OPENBLAS_NUM_THREADS")
        try:
            namespace = runpy.run_path(str(script))
        finally:
            sys.path[:] = path_before
            cv2.setNumThreads(threads)
            if blas_threads is None:
                os.environ.pop("OPENBLAS_NUM_THREADS", None)
        render = namespace["render"]
        render.__globals__["CODES"] = namespace["valid_codes"]()
        for layout in ("grid", "checker"):
            for i in range(count):
                rng = np.random.default_rng((seed, i, layout == "grid"))
                image, decoys = render(rng, layout, small=i % 2 == 1)
                yield Frame(f"{layout}-{i:03d}", layout, "tag36h11", image, "negative", source_frame={"decoys": decoys})
    elif adapter == "torture-optical":
        for key, panel, family, image, tags, details in torture.iter_optical(count, seed):
            yield Frame(key, panel, family, image, "render", tags, details)
    elif adapter == "torture-geometry":
        for key, panel, family, image, tags, details in torture.iter_geometry(count, seed):
            yield Frame(key, panel, family, image, "render", tags, details)
    elif adapter == "torture-families":
        for key, panel, family, image, tags, details in torture.iter_families(count, seed):
            yield Frame(key, panel, family, image, "render", tags, details)
    elif adapter == "torture-negatives":
        for key, panel, family, image, _, details in torture.iter_negatives(count, seed):
            yield Frame(key, panel, family, image, "negative", source_frame=details)
    else:
        for family in families():
            for i in range(count):
                for panel in ("small", "large", "rotated", "noise"):
                    yield family_frame(family, panel, i, seed)


def family_frame(family: str, panel: str, index: int, seed: int) -> Frame:
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, *family.encode()]))
    info = family_layout(family)
    cells = info.width
    tag_id = int(rng.integers(info.ncodes))
    cell = {"small": 4, "large": 16, "rotated": 8, "noise": 8}[panel]
    tag = tag_image(tag_id, family=family, cell_px=cell)
    total = tag.shape[0]
    # The raster's outer canvas may contain a quiet zone or cells outside the fitted border.
    inset = (total - cells * cell) / 2
    quad = (
        np.array([[inset, inset], [total - inset, inset], [total - inset, total - inset], [inset, total - inset]]) - 0.5
    )
    angle = float(rng.uniform(8, 82)) if panel in {"rotated", "noise"} else 0.0
    transform = cv2.getRotationMatrix2D(((total - 1) / 2,) * 2, angle, 1)
    transform[:, 2] += (320 - total / 2, 240 - total / 2)
    image = cv2.warpAffine(tag, transform, (640, 480), borderValue=255)
    if panel == "noise":
        image = np.clip(image + rng.normal(0, 8, image.shape), 0, 255).astype(np.uint8)
    return Frame(
        f"{family}-{panel}-{index:03d}",
        panel,
        family,
        image,
        "render",
        [pm.TagTruth(tag_id, cv2.transform(quad[None, :, :], transform)[0])],
    )


def manifest_frames(source: Source, path: Path) -> Iterator[Frame]:
    if source.adapter == "hq":
        rows = json_lines(path)
        for row in rows:
            yield Frame(
                row["path"],
                row["camera"],
                "tag36h11",
                read_image(path.parent / row["path"], row.get("sha256")),
                "hq",
                row["tags"],
                {"decoys": row.get("decoys", [])},
            )
        return
    data = json.loads(path.read_text())
    if source.adapter == "insta":
        for row in data["frames"]:
            image = read_image(path.parent / row["path"], row["sha256"])
            if list(image.shape[::-1]) != row["size"]:
                raise ValueError(f"wrong Insta360 frame shape for {row['path']}")
            key = f"{Path(row['source']).stem}/lens{row['lens']}"
            yield Frame(row["path"], key, "tag36h11", image, "observations", source_frame=row)
    elif source.adapter == "insta-turn":
        for timestamp, filename in data:
            image = read_image(path.parent / filename)
            yield Frame(filename, "recorded-turn", "tag36h11", image, "observations", source_frame={"t": timestamp})
    elif source.adapter == "aruco":
        family = data.get("dictionary", "tag36h11").replace("DICT_APRILTAG_", "tag")
        for row in data["scenes"]:
            image = read_image(path.parent / row["path"], row.get("sha256"))
            if source.policy == "corners":
                height, width = image.shape
                truth = []
                for tag in row["markers"]:
                    q = np.asarray(tag["corners_px"], dtype=float).reshape(4, 2) - 0.5
                    truth.append(
                        {
                            "tag_id": tag["id"],
                            "corners": q.tolist(),
                            "eval_complete": bool(((q >= -0.5) & (q < np.array([width, height]) - 0.5)).all()),
                        }
                    )
            else:
                truth = [{"id": t["id"], "corners": t["corners_px"]} for t in row.get("markers", [])]
            panel = row.get("scenario", row["name"].rsplit("_", 1)[0])
            yield Frame(row["name"], panel, family, image, source.policy, truth)
    elif source.adapter == "apriltag-bench":
        for row in data["frames"]:
            image = read_image(path.parent / row["path"], row["sha256"])
            family = row["family"]
            yield Frame(
                row["path"],
                Path(row["path"]).stem,
                family,
                image,
                "corners",
                row["truth"],
                {"revision": data["revision"]},
            )
    elif source.adapter == "vk":
        for name, row in sorted(data.items()):
            truth = [{**t, "corners": (np.asarray(t["corners"]) - 0.5).tolist()} for t in row["tags"]]
            yield Frame(name, path.parent.name, "tag16h5", read_image(path.parent / name), "vk", truth)
    elif source.adapter == "image-manifest":
        for row in data["frames"]:
            image = read_image(path.parent / row["path"], row.get("file_sha256"))
            yield Frame(
                row["path"],
                row.get("panel", path.parent.name),
                row.get("family", "tag36h11"),
                image,
                source.policy,
                row.get("truth"),
                {k: v for k, v in row.items() if k not in {"path", "panel", "family", "truth"}},
            )


def strix_frames(path: Path, *, subset: Path | None = None) -> Iterator[Frame]:
    """Stream the wt200999/apriltag-dataset FRC frames with AprilTag 3 reference corners shifted to pixel centres."""
    img_dir = path.parent / "img"
    allow = set(subset.read_text().splitlines()) if subset is not None else None
    yielded = 0
    for row in json_lines(path):
        name = row["file_name"].split("/", 1)[-1]
        if allow is not None and name not in allow:
            continue
        image_path = img_dir / name
        if not image_path.is_file():
            if allow is not None:
                raise FileNotFoundError(f"missing requested subset frame {image_path}")
            # Upstream metadata.jsonl includes rows whose image files are absent from the archive.
            continue
        image = read_image(image_path, row.get("image_sha256"))
        truth = [
            {
                "id": int(det["tag_id"]),
                "corners": (np.asarray(det["corners"], dtype=float) - 0.5).tolist(),
            }
            for det in row.get("detections", [])
            if det.get("tag_family", "tag36h11") == "tag36h11"
        ]
        res_panel = f"{image.shape[1]}x{image.shape[0]}"
        yielded += 1
        yield Frame(
            name,
            res_panel,
            "tag36h11",
            image,
            "reference",
            truth,
            {"image_sha256": row.get("image_sha256"), "num_detections": len(truth)},
        )
    if yielded == 0:
        raise FileNotFoundError(f"no strix frames found under {img_dir}")


def frames_for(source: Source, root: Path, seed: int, count: int) -> Iterator[Frame]:
    if source.path is None:
        yield from generated_frames(source.adapter, seed, count)
        return
    path = root / source.path
    if source.adapter in {"pack", "basler-crop"}:
        yield from pack_frames(source, path)
    elif source.adapter == "mjpeg":
        yield from mjpeg_frames(path)
    elif source.adapter == "corpus":
        manifest = load_corpus_manifest(path)
        for frame in manifest.frames:
            image = read_image(frame.path, frame.sha256, color=True)
            yield Frame(frame.relative_path, manifest.name, "tag36h11", image, "ids", frame.expected_tag_ids)
    elif source.adapter == "directory":
        paths = path.rglob("*") if source.group == "custom" else path.iterdir()
        for f in sorted(paths):
            if f.is_file() and f.suffix.lower() in {".png", ".pgm", ".jpeg", ".jpg"}:
                yield Frame(f.relative_to(path).as_posix(), path.name, "tag36h11", read_image(f), "observations")
    elif source.adapter == "public":
        yield from public_frames(path.name, path)
    elif source.adapter == "locus":
        for name, digest, image, truth in ex.frames(path.parent, path.name):
            yield Frame(name, path.name, "tag16h5", image, "corners", truth, {"sha256": digest})
    elif source.adapter == "visp":
        for row in json.loads(path.read_text())["inputs"]:
            image_path = path.parent / Path(row["image"]).name
            image = read_image(image_path, row["image_sha256"], color=True)
            reference = (path.parent / Path(row["reference"]).name).read_bytes()
            if hashlib.sha256(reference).hexdigest() != row["reference_sha256"]:
                raise ValueError(f"reference hash mismatch for {image_path.name}")
            values = np.asarray(reference.split(), dtype=float).reshape(-1, 9)
            truth = [{"id": int(v[0]), "corners": v[1:].reshape(4, 2).tolist()} for v in values]
            yield Frame(image_path.name, "visp", row["family"], image, "reference", truth)
    elif source.adapter == "strix":
        yield from strix_frames(path)
    elif source.adapter == "strix-subset":
        yield from strix_frames(path.parent / "data/metadata.jsonl", subset=path)
    else:
        yield from manifest_frames(source, path)


PUBLIC_FILES = Path(__file__).with_name("master_public.json")


def fetch_public(root: Path, names: list[str]) -> None:
    from urllib.request import urlopen

    assets = json.loads(PUBLIC_FILES.read_text())
    for name in names:
        path = root / "external" / name
        path.mkdir(parents=True, exist_ok=True)
        for filename, asset in assets[name].items():
            target = path / filename
            if target.is_file():
                data = target.read_bytes()
            else:
                with urlopen(asset["url"], timeout=30) as response:
                    data = response.read(5_000_001)
            if hashlib.sha256(data).hexdigest() != asset["sha256"]:
                raise ValueError(f"asset SHA-256 mismatch for {name}/{filename}")
            if not target.is_file():
                with target.open("xb") as out:
                    out.write(data)


def public_frames(name: str, path: Path) -> Iterator[Frame]:
    data = json.loads(PUBLIC_FILES.read_text())[name]
    for filename, asset in data.items():
        if filename.endswith(".txt"):
            continue
        image = read_image(path / filename, asset["sha256"])
        if name == "ftc-print":
            cell = max(image.shape) // 8
            image = cv2.copyMakeBorder(image, cell, cell, cell, cell, cv2.BORDER_CONSTANT, value=255)
            yield Frame(filename, name, "tag36h11", image, "ids", [int(filename[3:6])])
            continue
        reference_name = Path(filename).with_suffix(".txt").name
        raw = (path / reference_name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != data[reference_name]["sha256"]:
            raise ValueError(f"asset SHA-256 mismatch for {name}/{reference_name}")
        values = np.asarray(raw.translate(None, b",()").split(), dtype=float).reshape(-1, 9)
        truth = [{"id": int(v[0]), "corners": (v[1:].reshape(4, 2) - 0.5).tolist()} for v in values]
        yield Frame(filename, name, "tag36h11", image, "reference", truth)


def mjpeg_frames(path: Path) -> Iterator[Frame]:
    """Replay the camera's original concatenated JPEG packets in capture order."""
    buffer = bytearray()
    index = 0
    with path.open("rb") as stream:
        while chunk := stream.read(256 * 1024):
            buffer.extend(chunk)
            while buffer:
                if not buffer.startswith(b"\xff\xd8"):
                    if len(buffer) == 1:
                        break
                    raise ValueError(f"invalid MJPEG frame boundary at packet {index}")
                end = buffer.find(b"\xff\xd9", 2)
                if end < 0:
                    break
                data = bytes(buffer[: end + 2])
                del buffer[: end + 2]
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError(f"invalid JPEG at packet {index}")
                yield Frame(
                    f"{index:06d}",
                    path.stem,
                    "tag36h11",
                    image,
                    "observations",
                    source_frame={"packet": index, "sha256": hashlib.sha256(data).hexdigest()},
                )
                index += 1
    if buffer:
        # The exact historical dual-head capture was deliberately cut mid-packet.
        digest = "90569f5647bb960323b334808eba4018350c3730a847ede2b02f8af41e9c989d"
        if index != 21 or sha256(path) != digest:
            raise ValueError(f"incomplete MJPEG packet {index}")


APRILTAG_BENCH_REVISION = "a8db612aa8f334e8d33cfd8611154aab791b2da1"


def prepare_apriltag_bench(root: Path, executable: Path) -> None:
    """Import the pinned upstream render generator after its 25 hash checks pass."""
    import re
    import subprocess
    import tempfile

    destination = root / "external" / "apriltag-bench"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        rendered = Path(temp) / "rendered"
        rendered.mkdir()
        proc = subprocess.run(
            [str(executable.resolve()), "--check", "-o", str(rendered)], check=True, text=True, capture_output=True
        )
        check_lines = "\n".join(proc.stdout.splitlines()[:25]) + "\n"
        if hashlib.sha256(check_lines.encode()).hexdigest() != (
            "9e58db47c31e6f5aa0ff6fc1a7059d836f68d07e352aef5b9affb4ed2dd00f67"
        ):
            raise ValueError("unexpected hash list from the upstream renderer; use the pinned revision")
        expected = dict(re.findall(r"^(\w+)\s+(\d+) tags\s+hash .*\bok\s*$", proc.stdout, re.MULTILINE))
        images = sorted(rendered.glob("*.pgm"))
        if len(expected) != 25 or set(expected) != {path.stem for path in images}:
            raise ValueError("generator did not verify and export the 25 pinned render scenes")
        rows = []
        for path in images:
            lines = path.with_suffix(".txt").read_text().splitlines()
            fields = " ".join(line.split("#", 1)[0] for line in lines).split()
            values = np.asarray(fields, dtype=float).reshape(-1, 9)
            if len(values) != int(expected[path.stem]):
                raise ValueError(f"wrong annotation count for {path.name}")
            family = path.stem.split("_", 1)[0] if path.name.startswith("tag") else "tag36h11"
            truth = [
                {
                    "tag_id": int(v[0]),
                    "corners": np.roll(v[1:].reshape(4, 2) - 0.5, 2, axis=0).tolist(),
                    "eval_complete": True,
                }
                for v in values
            ]
            rows.append({"path": path.name, "family": family, "sha256": sha256(path), "truth": truth})
        receipt = {"revision": APRILTAG_BENCH_REVISION, "generator_sha256": sha256(executable), "frames": rows}
        (rendered / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
        (rendered / "verification.txt").write_text(proc.stdout)
        rendered.rename(destination)
