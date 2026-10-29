"""Manifest-free, caption-preserving Copy-Paste refinement regression tests."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tools.cp_refinement import refine_existing


def annotation_file(boxes):
    return "\n".join(
        f"{x0} {y0} {x1} {y0} {x1} {y1} {x0} {y1} {label} 0"
        for x0, y0, x1, y1, label in boxes
    ) + "\n"


def fixture(tmp_path):
    real, cp = tmp_path / "real", tmp_path / "cp"
    for parent in (real / "train/images", real / "train/annotations",
                   cp / "images", cp / "annotations"):
        parent.mkdir(parents=True)
    rng = np.random.default_rng(73)
    for i in range(4):
        image = rng.integers(20, 155, size=(64, 64, 3), dtype=np.uint8)
        if i == 1:
            recipient = image.copy()
        Image.fromarray(image).save(real / f"train/images/P000{i}_1.png")
        (real / f"train/annotations/P000{i}_1.txt").write_text(
            annotation_file([(2, 2, 9, 9, "ship")])
        )
    synthetic = recipient.copy()
    # Old donor crop contains a large rectangle around the plane.
    synthetic[22:50, 27:53] = np.array([205, 185, 130], dtype=np.uint8)
    synthetic[30:42, 35:47] = np.array([245, 205, 100], dtype=np.uint8)
    Image.fromarray(synthetic).save(cp / "images/cp2_a.png")
    (cp / "annotations/cp2_a.txt").write_text(
        annotation_file([(2, 2, 9, 9, "ship"), (35, 30, 46, 41, "plane")])
    )
    (cp / "captions.csv").write_text(
        "image,caption\ncp2_a.png,A ship and a plane are visible.\n"
    )
    return real, cp, recipient


def args(real, cp, **extra):
    fields = dict(real_root=real, cp_root=cp, out_name="imagev2", seed=42,
                  feather=2., max_color_shift=12., min_refine_side=10.,
                  poisson_strength=0.5, poisson_min_side=24.)
    fields.update(extra)
    return SimpleNamespace(**fields)


def test_refinement_removes_donor_buffer_without_changing_captions_or_bboxes(tmp_path):
    real, cp, recipient = fixture(tmp_path)
    old_image = (cp / "images/cp2_a.png").read_bytes()
    old_caption = (cp / "captions.csv").read_bytes()
    old_boxes = (cp / "annotations/cp2_a.txt").read_bytes()

    refine_existing(args(real, cp))

    out = np.asarray(Image.open(cp / "imagev2/cp2_a.png"))
    assert np.array_equal(out[23:28, 28:32], recipient[23:28, 28:32])
    assert not np.array_equal(out[32:39, 37:43], recipient[32:39, 37:43])
    assert np.array_equal(out[2:10, 2:10], recipient[2:10, 2:10])
    assert (cp / "images/cp2_a.png").read_bytes() == old_image
    assert (cp / "captions.csv").read_bytes() == old_caption
    assert (cp / "annotations/cp2_a.txt").read_bytes() == old_boxes
    assert '"objects_tight_blended": 1' in (
        cp / "imagev2/_refinement_report.json"
    ).read_text()
    with pytest.raises(FileExistsError):
        refine_existing(args(real, cp))


def test_overlap_refused_without_partial_output(tmp_path):
    real, cp, _ = fixture(tmp_path)
    (cp / "annotations/cp2_a.txt").write_text(
        annotation_file([(2, 2, 9, 9, "ship"), (5, 5, 12, 12, "plane")])
    )
    with pytest.raises(ValueError, match="overlaps"):
        refine_existing(args(real, cp))
    assert not (cp / "imagev2").exists()


def test_same_seed_and_pixels_yield_identical_images(tmp_path):
    real, cp, _ = fixture(tmp_path)
    refine_existing(args(real, cp, out_name="v2_first"))
    refine_existing(args(real, cp, out_name="v2_second"))
    assert (cp / "v2_first/cp2_a.png").read_bytes() == (
        cp / "v2_second/cp2_a.png"
    ).read_bytes()


def test_poisson_blends_medium_object_and_preserves_verified_artifacts(tmp_path):
    import json

    real, cp, recipient = fixture(tmp_path)
    composite = recipient.copy()
    composite[15:55, 15:55] = np.array([190, 173, 144], dtype=np.uint8)
    composite[21:51, 21:51] = np.array([245, 205, 100], dtype=np.uint8)
    Image.fromarray(composite).save(cp / "images/cp2_a.png")
    (cp / "annotations/cp2_a.txt").write_text(
        annotation_file([(2, 2, 9, 9, "ship"), (21, 21, 50, 50, "plane")])
    )
    before_caption = (cp / "captions.csv").read_bytes()
    before_box = (cp / "annotations/cp2_a.txt").read_bytes()
    before_composite = (cp / "images/cp2_a.png").read_bytes()

    refine_existing(args(real, cp))

    report = json.loads((cp / "imagev2/_refinement_report.json").read_text())
    assert report["objects_poisson_blended"] == 1
    output = np.asarray(Image.open(cp / "imagev2/cp2_a.png"))
    assert np.array_equal(output[16:20, 16:20], recipient[16:20, 16:20])
    assert np.array_equal(output[2:10, 2:10], recipient[2:10, 2:10])
    assert not np.array_equal(output[29:39, 29:39], recipient[29:39, 29:39])
    assert (cp / "captions.csv").read_bytes() == before_caption
    assert (cp / "annotations/cp2_a.txt").read_bytes() == before_box
    assert (cp / "images/cp2_a.png").read_bytes() == before_composite


def test_poisson_adds_real_pixel_effect_and_is_deterministic(tmp_path):
    real, cp, recipient = fixture(tmp_path)
    composite = recipient.copy()
    patch = np.random.default_rng(197).integers(30, 240, size=(30, 30, 3), dtype=np.uint8)
    composite[17:47, 17:47] = patch
    Image.fromarray(composite).save(cp / "images/cp2_a.png")
    (cp / "annotations/cp2_a.txt").write_text(
        annotation_file([(2, 2, 9, 9, "ship"), (17, 17, 46, 46, "plane")])
    )
    refine_existing(args(real, cp, out_name="with_poisson"))
    refine_existing(args(real, cp, out_name="alpha_only", poisson_strength=0.))
    refine_existing(args(real, cp, out_name="repeat"))
    poisson_bytes = (cp / "with_poisson/cp2_a.png").read_bytes()
    assert poisson_bytes == (cp / "repeat/cp2_a.png").read_bytes()
    poisson = np.asarray(Image.open(cp / "with_poisson/cp2_a.png"))
    alpha = np.asarray(Image.open(cp / "alpha_only/cp2_a.png"))
    assert np.any(poisson != alpha)
    assert np.array_equal(poisson[:12], alpha[:12])
