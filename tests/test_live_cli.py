import json
from pathlib import Path
import subprocess
import sys

import pytest

from liam_sam.live.cli import build_tracker_conf, main, parse_args


def test_default_hosted_person_and_distinct_resolutions():
    conf = build_tracker_conf(parse_args([]))
    assert conf["tracked_classes"] == [1]
    assert conf["detector_ckpt"] is None
    assert conf["detector_resolution"] == 1120
    assert conf["sam_resolution"] == 1024
    assert conf["sam2_checkpoint"].endswith("sam2.1_hiera_large.pt")


def test_small_backbones_and_resolution_alias():
    conf = build_tracker_conf(parse_args(["--sam-backbone", "s", "--detector-name", "rf-detr-s",
                                        "--resolution", "512", "--sam-resolution", "512"]))
    assert conf["detector_resolution"] == conf["sam_resolution"] == 512
    assert conf["model_cfg"].endswith("sam2.1_hiera_s.yaml")


def test_custom_head_is_independent_of_tracking_filter():
    conf = build_tracker_conf(parse_args(["--detector-ckpt", "person.pth", "--detector-num-classes", "3",
                                        "--tracked-classes", "0", "2"]))
    assert conf["detector_num_classes"] == 3
    assert conf["tracked_classes"] == [0, 2]


@pytest.mark.parametrize("args", [
    ["--sam-resolution", "510"], ["--detector-resolution", "512"],
    ["--detector-name", "rf-detr-s", "--detector-resolution", "560"],
    ["--tracked-classes", "0"], ["--tracked-classes", "1", "1"],
    ["--detector-ckpt", "person.pth"],
    ["--detector-ckpt", "person.pth", "--tracked-classes", "0"],
    ["--detector-ckpt", "person.pth", "--detector-num-classes", "1", "--tracked-classes", "1"],
    ["--detector-num-classes", "1"], ["--target-fps", "0"], ["--target-fps", "nan"],
    ["--max-frames", "0"], ["--mask-alpha", "2"], ["--camera-fourcc", "JPEG5"],
    ["--sam2-checkpoint", "custom.pt"],
    ["--sam-backbone", "s", "--sam2-checkpoint", "sam2.1_hiera_large.pt"],
    ["--sam-backbone", "s", "--model-cfg", "configs/sam2.1/sam2.1_hiera_l.yaml"],
    ["--liam-override", "made_up_option=1"], ["--liam-override", "cmem_update_freq="],
    ["--liam-override", "cmem_update_freq=[1,2]"], ["--liam-override", "cmem_update_freq=oops"],
    ["--liam-override", "cmem_update_freq=10", "--liam-override", "cmem_update_freq=20"],
])
def test_reject_invalid_options(args):
    with pytest.raises(SystemExit):
        parse_args(args)


def test_tracker_override_and_custom_sam():
    conf = build_tracker_conf(parse_args(["--sam2-checkpoint", "custom.pt", "--sam-backbone", "t",
                                        "--liam-override", "cmem_update_freq=10"]))
    assert conf["sam2_checkpoint"] == "custom.pt"
    assert conf["cmem_update_freq"] == 10


def test_print_config_does_not_import_torch(capsys):
    result = subprocess.run([sys.executable, "-c", "import sys; from liam_sam.live.cli import main; main(['--print-config']); assert 'torch' not in sys.modules"],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["tracked_classes"] == [1]


@pytest.mark.parametrize("alias", ["human/liam.yaml", "liam/human/liam.yaml",
                                    "configs/liam/human/liam.yaml",
                                    "liam_sam/configs/liam/human/liam.yaml", "human/liam"])
def test_package_recipe_alias_resolves_from_unrelated_directory(alias, monkeypatch, tmp_path):
    from liam_sam.live.cli import PACKAGE_ROOT
    from liam_sam.build_sam import resolve_liam_config
    monkeypatch.chdir(tmp_path)
    config = build_tracker_conf(parse_args(["--conf-liam", alias]))
    expected = PACKAGE_ROOT / "configs/liam/human/liam.yaml"
    assert Path(config["conf_liam"]) == expected
    assert resolve_liam_config(config["conf_liam"]) == resolve_liam_config(alias)


def test_explicit_config_file_takes_precedence_over_package_alias(monkeypatch, tmp_path):
    path = tmp_path / "human/liam.yaml"
    path.parent.mkdir()
    path.write_text("use_depth: false\ncmem_update_freq: 3\n")
    monkeypatch.chdir(tmp_path)
    config = build_tracker_conf(parse_args(["--conf-liam", "human/liam.yaml",
                                          "--liam-override", "cmem_update_freq=7"]))
    assert Path(config["conf_liam"]) == path
    assert config["cmem_update_freq"] == 7


def test_documented_depth_recipe_alias_prints_without_model_imports(tmp_path):
    code = "import sys; from liam_sam.live.cli import main; main(['--print-config','--conf-liam','human/liam_with_depth.yaml','--depth-model-path','/models/unik3d-vitl']); assert 'torch' not in sys.modules; assert 'unik3d' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                            capture_output=True, text=True, check=True)
    config = json.loads(result.stdout)
    assert config["conf_liam"].endswith("/configs/liam/human/liam_with_depth.yaml")
    assert config["depth_model_path"] == "/models/unik3d-vitl"


def test_missing_recipe_reports_cli_error(tmp_path):
    with pytest.raises(SystemExit):
        parse_args(["--conf-liam", str(tmp_path / "absent.yaml")])


@pytest.mark.parametrize("value", ["0", "-1", ".nan", ".inf", "-.inf", "true", "null"])
def test_reject_invalid_tracker_fps_override(value, tmp_path):
    recipe = tmp_path / "timed.yaml"
    recipe.write_text("use_depth: false\nfps: 20\n")
    with pytest.raises(SystemExit):
        parse_args(["--conf-liam", str(recipe), "--liam-override", f"fps={value}"])


def test_positive_tracker_fps_override_is_preserved(tmp_path):
    recipe = tmp_path / "timed.yaml"
    recipe.write_text("use_depth: false\nfps: 20\n")
    config = build_tracker_conf(parse_args(["--conf-liam", str(recipe), "--liam-override", "fps=30"]))
    assert config["fps"] == 30


@pytest.mark.parametrize("value", ["-1", "inf"])
def test_reject_invalid_capture_fps(value):
    with pytest.raises(SystemExit):
        parse_args(["--target-fps", value])
