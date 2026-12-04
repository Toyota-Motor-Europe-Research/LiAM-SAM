"""CPU model construction and strict configuration contracts."""
import builtins
import inspect
from pathlib import Path

import pytest
import torch

from liam_sam.build_sam import build_liam, build_liam_from_conf, resolve_liam_config, TRACKER_CONSTRUCTOR_KEYS


def test_default_is_motion_without_depth_or_pruning():
    cfg = resolve_liam_config()
    assert cfg["use_LiAM"] is True
    assert cfg["use_depth"] is False
    assert cfg["ca_mem_spatial_pruning"] is False
    assert cfg["occlusion_manager"] == "iou_mix"
    assert cfg["cmem_update_freq"] == 10
    assert resolve_liam_config("human/liam_with_depth.yaml")["use_depth"] is True


def test_typed_overrides_and_precedence():
    assert resolve_liam_config(detector_conf_thd=.7)["detector_conf_thd"] == .3
    assert resolve_liam_config(prefer_conf=False, detector_conf_thd=.7)["detector_conf_thd"] == .7
    assert resolve_liam_config(device="cpu")["device"] == "cpu"
    with pytest.raises(ValueError, match="Unknown tracker"):
        resolve_liam_config(detector_conf_typo=.2)
    with pytest.raises(ValueError, match="Duplicate tracker"):
        resolve_liam_config({"a":{"use_depth":False},"b":{"use_depth":True}})
    with pytest.raises(ValueError, match="positive integer"):
        resolve_liam_config(prefer_conf=False, cmem_update_freq=0)


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf"), -float("inf"), True, None, "5"])
def test_invalid_fps_fails_before_model_construction(fps):
    with pytest.raises(ValueError, match="fps must be a finite positive number"):
        resolve_liam_config(prefer_conf=False, fps=fps)
    with pytest.raises(ValueError, match="fps must be a finite positive number"):
        build_liam(config_file="unused", device="cpu", fps=fps)


@pytest.mark.parametrize("fps", [5, 20, 29.97])
def test_valid_fps_is_preserved(fps):
    assert resolve_liam_config(prefer_conf=False, fps=fps)["fps"] == fps


def test_constructor_registry_matches_all_sibling_paths():
    from liam_sam.liam_sam import LiAMSAM
    from liam_sam.liam_sam_base import LiAMSAM_Base
    from liam_sam.liam_sam_pruning import LiAMSAM_Pruning
    from liam_sam.modeling.sam2_base import SAM2Base
    keys = set()
    for cls in (LiAMSAM, LiAMSAM_Base, LiAMSAM_Pruning, SAM2Base):
        keys.update(k for k,p in inspect.signature(cls.__init__).parameters.items() if p.kind in (p.POSITIONAL_OR_KEYWORD,p.KEYWORD_ONLY))
    keys.discard("self")
    assert keys == TRACKER_CONSTRUCTOR_KEYS


def test_tiny_cpu_model_and_backbone_without_cuda_or_depth(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU construction accessed CUDA")
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(torch.cuda, "get_device_properties", forbidden)
    monkeypatch.setattr(torch.cuda, "Stream", forbidden)
    original_import = builtins.__import__
    def no_depth(name, *args, **kwargs):
        if name.startswith("unik3d"):
            raise AssertionError("No-depth tracker imported UniK3D")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_depth)
    torch.set_num_threads(1)
    model = build_liam_from_conf("human/liam.yaml", device="cpu", model_cfg="configs/sam2.1/sam2.1_hiera_t.yaml", sam_resolution=128, detector=None)
    assert model.image_size == 128 and model.use_depth is False
    assert (model.score_history_size, model.score_suspected_mean_thd,
            model.score_suspected_current_thd, model.score_drop_margin,
            model.score_gap_margin, model.trajectory_window) == (8, 3., 1., 3., 3., 18)
    with torch.inference_mode():
        result = model.forward_image(torch.zeros(1, 3, 128, 128))
    assert result["vision_features"].shape == (1, 256, 8, 8)
    assert torch.isfinite(result["vision_features"]).all()


def test_motion_without_depth_visible_and_missing_observations():
    import numpy as np
    from types import SimpleNamespace
    from liam_sam.liam_sam import LiAMSAM
    tracker = SimpleNamespace(use_depth=False)
    state = {"video_width": 100, "video_height": 80, "obj_ids_active": [3, 4],
             "detections": {"matched": {"bboxes": {0: {3: [10., 20., 30., 40.]}}}}}
    LiAMSAM._collect_3D_positions(tracker, state, 0)
    np.testing.assert_allclose(state["motion"]["positions_xyz"][3][0][:2], [.2, .375])
    assert np.isnan(state["motion"]["positions_xyz"][3][0][2])
    assert np.isnan(state["motion"]["positions_xyz"][4][0]).all()
    assert "depth_map" not in state


@pytest.mark.parametrize("resolution", [512, 1024])
def test_empty_tracked_area_matches_sam_resolution(resolution):
    from types import SimpleNamespace
    from liam_sam.liam_sam_base import LiAMSAM_Base
    tracker = SimpleNamespace(image_size=resolution)
    state = {"device": "cpu", "storage_device": "cpu", "obj_ids_active": [], "tracked_area": {}}
    for memory, divisor in ((False, 4), (True, 16)):
        LiAMSAM_Base._build_tracked_area(tracker, state, 0, resize_to_mem_dim=memory)
        assert state["tracked_area"][0].shape == (1, 1, resolution // divisor, resolution // divisor)
        assert not state["tracked_area"][0].any()


def test_reference_postprocessing_and_ranges():
    assert resolve_liam_config()["fill_hole_area"] == 0
    for options in ({"fill_hole_area": -1}, {"detector_conf_thd": 1.1}, {"use_depth": "False"}):
        with pytest.raises(ValueError):
            resolve_liam_config(prefer_conf=False, **options)


def test_offline_frame_count_counts_completed_steps():
    from types import SimpleNamespace
    from liam_sam.liam_sam_base import LiAMSAM_Base
    tracker = SimpleNamespace(clear_old_state=False, propagate_mot=lambda *a, **k: iter([None, None, None]))
    state = {}
    LiAMSAM_Base.propagate_mot_offline(tracker, state)
    assert state["processed_frame_count"] == 3


def test_no_depth_kalman_recurrent_update():
    import numpy as np
    from types import SimpleNamespace
    from liam_sam.liam_sam import LiAMSAM
    tracker = SimpleNamespace(use_depth=False, sigma_meas_xy=.006, sigma_meas_z=.05,
                              sigma_a_xy=1.3, sigma_a_z=.8, motion_trust_2d_thd=.01,
                              motion_trust_z_thd=.02)
    state = {"video_width": 100, "video_height": 80, "obj_ids_active": [3],
             "frame_dt": .05, "detections": {"matched": {"bboxes": {}}}}
    for frame in range(3):
        state["detections"]["matched"]["bboxes"][frame] = {3: [10.+frame, 20., 30.+frame, 40.]} if frame < 2 else {}
        LiAMSAM._collect_3D_positions(tracker, state, frame)
        LiAMSAM._update_movement_model(tracker, state, frame)
    assert np.isfinite(state["motion"]["pred_xyz"][3][:2]).all()
    assert state["motion"]["last_update"][3]["used_z"] is False
    assert state["motion"]["pred_ok_z"][3] is False


@pytest.mark.parametrize("use_depth", [False, True])
def test_propagation_preserves_historical_depth_guard(use_depth):
    import ast
    from contextlib import nullcontext
    import textwrap
    from liam_sam.liam_sam_base import LiAMSAM_Base
    function = ast.parse(textwrap.dedent(inspect.getsource(LiAMSAM_Base.propagate_mot)))
    guard = next(node for node in ast.walk(function) if isinstance(node, ast.If)
                 and any(isinstance(child, ast.Attribute) and child.attr == "_collect_3D_positions"
                         for child in ast.walk(ast.Module(body=node.body, type_ignores=[]))))
    calls = []
    tracker = type("LiAMSAM", (), {})()
    tracker.use_depth = use_depth
    tracker.drop_exited = False
    tracker._collect_3D_positions = lambda state, frame: calls.append(("collect", frame))
    tracker._update_movement_model = lambda state, frame: calls.append(("update", frame))
    namespace = {"self": tracker, "inference_state": {}, "frame_idx": 7,
                 "prof": None, "nullcontext": nullcontext}
    exec(compile(ast.Module(body=[guard], type_ignores=[]), "<propagation-motion-guard>", "exec"), namespace)
    assert calls == ([("collect", 7), ("update", 7)] if use_depth else [])
    assert namespace["inference_state"] == {}


def test_no_depth_trajectory_uses_bbox_and_measurement_variance_fallback():
    from types import SimpleNamespace
    from liam_sam.liam_sam import LiAMSAM
    boxes = {frame: {10: [50., 50., 60., 60.],
                     20: [80.-6*frame, 50., 90.-6*frame, 60.]} for frame in range(6)}
    state = {"video_width": 100, "video_height": 100,
             "detections": {"matched": {"bboxes": boxes}}, "motion": {}}
    args = (state, 6, 10, 20)
    options = {"window_len": 6, "min_overlap_samples": 2, "verbose": 0}
    assert LiAMSAM._check_distinct_trajectories(SimpleNamespace(sigma_meas_xy=.006), *args, **options)
    assert not LiAMSAM._check_distinct_trajectories(SimpleNamespace(sigma_meas_xy=1.), *args, **options)
    assert state["motion"] == {}


def test_dataset_preset_controls():
    sports = resolve_liam_config("sports/liam.yaml")
    assert sports["fill_hole_area"] == 0
    assert sports["conf_thd_new_tracker"] == .7
    assert sports["iou_thd_det2track_match"] == .2
    assert sports["cmem_update_freq"] == 5
    traffic = resolve_liam_config("traffic/liam.yaml")
    assert traffic["conf_thd_new_tracker"] == .5
    assert traffic["iou_thd_new_tracker"] == .9
    assert traffic["iou_thd_contrastive_nt"] == .6
    assert traffic["iou_thd_init_dupplicate"] is None
    assert traffic["cmem_update_iou_thd"] == .6
    assert traffic["supports_sep_sigma"] == 2.
    assert traffic["score_gap_margin"] == 4.
    assert traffic["score_drop_margin"] == 2.
    assert traffic["trajectory_window"] == 12
    assert traffic["fps"] == 5
    assert traffic["fill_hole_area"] == 0
    assert traffic["use_depth"] is True
    assert traffic["score_suspected_mean_thd"] == 3.
    assert traffic["score_arbitration_current_thd"] is None
    assert traffic["score_arbitration_mean_thd"] == 1.
    assert traffic["traj_chi2_close_thd"] == 5.991
    assert traffic["max_confusion_before_droping"] == 2


def test_selected_traffic_preset_reaches_model_with_benchmark_defaults(monkeypatch):
    from liam_sam import build_sam
    from liam_sam.benchmarks.common import model_config, parser_for
    args = parser_for("bdd100k").parse_args([
        "--input", "frames", "--output", "predictions",
        "--sam2-checkpoint", "sam.pt", "--detector-checkpoint", "detector.pth",
        "--depth-model-path", "depth"])
    config = model_config(args)
    assert config["conf_liam"] == "traffic/liam.yaml"
    assert config["detector_name"] == "rf-detr-l"
    assert config["detector_resolution"] == 1120
    assert config["sam_resolution"] == 1024
    assert config["tracked_classes"] == list(range(8))
    assert config["detector_num_classes"] == 8
    assert args.override == []
    observed = []
    class Model:
        def to(self, device):
            assert device == "cpu"
            return self
        def eval(self):
            return self
    def capture(model, **kwargs):
        observed.append((model, kwargs))
        return Model()
    monkeypatch.setattr(build_sam, "instantiate", capture)
    build_liam_from_conf(config["conf_liam"], device="cpu", detector=None)
    model, options = observed[0]
    assert model.fill_hole_area == 0 and model.use_depth is True
    assert model.occlusion_manager == "iou_mix"
    assert model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability is True
    assert model.binarize_mask_from_pts_for_mem_enc is True
    assert options["fps"] == 5
    assert options["score_arbitration_current_thd"] is None
    assert options["score_arbitration_mean_thd"] == 1.
    assert options["traj_chi2_close_thd"] == 5.991


def test_sports_postprocessing_reaches_model_and_allows_explicit_override(monkeypatch):
    from liam_sam import build_sam
    observed = []
    class Model:
        def to(self, device):
            assert device == "cpu"
            return self
        def eval(self):
            return self
    def capture(config, **kwargs):
        observed.append(config.fill_hole_area)
        return Model()
    monkeypatch.setattr(build_sam, "instantiate", capture)
    build_liam_from_conf("sports/liam.yaml", device="cpu", detector=None)
    build_liam_from_conf("sports/liam.yaml", device="cpu", detector=None,
                          prefer_conf=False, fill_hole_area=8)
    assert observed == [0, 8]


def _resolve_score_pair(history, current, first_frames=(0, 0), obj_ids=(0, 1),
                        real_trajectories=False, **overrides):
    """Exercise the real overlap resolver with controlled score histories."""
    from types import SimpleNamespace
    from liam_sam.liam_sam import LiAMSAM
    fields = ("score_history_size", "score_suspected_mean_thd",
              "score_suspected_current_thd", "score_drop_margin",
              "score_gap_margin", "trajectory_window")
    parameters = inspect.signature(LiAMSAM).parameters
    tracker = SimpleNamespace(**{k: parameters[k].default for k in fields})
    for key, value in overrides.items():
        setattr(tracker, key, value)
    windows, suppressed = [], []
    tracker.iou_from_mask = False
    tracker.occ_iou_thd = .8
    tracker.use_depth = False
    tracker.scores_history = {}
    tracker.lost_counter = {}
    tracker.confusion_counter = {}
    tracker.confusion_last_frame = {}
    def distinct(*args, **kwargs):
        windows.append(kwargs["window_len"])
        if real_trajectories:
            return LiAMSAM._check_distinct_trajectories(tracker, *args, **kwargs)
        return True
    tracker._check_distinct_trajectories = distinct
    tracker._set_as_unfound_in_frame = lambda state, obj, frame, **kwargs: suppressed.append(obj)
    outputs = {
        obj: {"cond_frame_outputs": {}, "non_cond_frame_outputs": {
            frame: {"object_score_logits": torch.tensor(current[obj] if frame == 8 else history[obj])}
            for frame in range(first_frames[obj], 9)}} for obj in range(2)
    }
    state = {"obj_id_to_idx": {obj_id: idx for idx, obj_id in enumerate(obj_ids)}, "output_dict_per_obj": outputs,
             "frames_tracked_per_obj": {obj: dict.fromkeys(range(first_frames[obj], 9)) for obj in range(2)},
             "detections": {"matched": {
                 "bboxes": {8: {0: [0., 0., 10., 10.], 1: [0., 0., 10., 10.]}},
                 "bboxes_from_det": {8: {0: [0., 0., 10., 10.], 1: [0., 0., 10., 10.]}},
                 "categories": {8: {0: 0, 1: 0}}, "scores": {8: {0: .9, 1: .9}}}},
             "occ_merged_objects": {"merged_obj_id_2_reference_obj_id": {}, "merged_obj_id_2_merging_frame_idx": {}}}
    for values in state["detections"]["matched"].values():
        values[8] = {obj_ids[idx]: value for idx, value in values[8].items()}
    if real_trajectories:
        state.update(video_width=100, video_height=100, motion={})
        boxes = state["detections"]["matched"]["bboxes"]
        for frame in range(8):
            boxes[frame] = {obj_ids[0]: [50., 50., 60., 60.],
                            obj_ids[1]: [92.-6*frame, 50., 102.-6*frame, 60.]}
    LiAMSAM._resolve_overlappers_mix(tracker, state, 8, verbose=0)
    return suppressed, windows


def test_resolver_drop_margin_changes_only_drop_arbitration():
    assert _resolve_score_pair((7., 6.), (4., 6.)) == ([1], [18])
    assert _resolve_score_pair((7., 6.), (4., 6.), score_drop_margin=2.) == ([0], [18])


def test_resolver_gap_margin_and_trajectory_window_are_independent():
    assert _resolve_score_pair((8., 8.), (8., 4.5), first_frames=(1, 0), score_drop_margin=10.) == ([1], [18])
    assert _resolve_score_pair((8., 8.), (8., 4.5), first_frames=(1, 0),
                               score_drop_margin=10., score_gap_margin=4., trajectory_window=12) == ([0], [12])


def test_arbitration_overrides_preserve_pre_loss_thresholds():
    for overrides in ({}, {"score_gap_margin": 4., "score_drop_margin": 2., "trajectory_window": 12}):
        # Pre-loss consumes the pair before any trajectory decision.
        assert _resolve_score_pair((2.5, 7.), (.5, 7.), **overrides) == ([0], [])
    # Changing the pre-loss threshold explicitly allows trajectory routing.
    assert _resolve_score_pair((2.5, 7.), (.5, 7.), score_suspected_mean_thd=2.)[1] == [18]


@pytest.mark.parametrize("obj_ids", [(0, 1), (10, 20), (20, 10)])
def test_motion_resolver_uses_canonical_ids_for_trajectory_history(obj_ids):
    # The older object is index1, but converging paths route arbitration to scores,
    # where index0 wins. Missing ID-keyed history would incorrectly select age.
    assert _resolve_score_pair((8., 8.), (8., 4.5), first_frames=(1, 0),
                               obj_ids=obj_ids, real_trajectories=True,
                               score_drop_margin=10.) == ([1], [18])


def test_depth_delta_uses_global_indices_with_nonconsecutive_ids():
    import ast
    from functools import partial
    import textwrap
    from types import SimpleNamespace
    from liam_sam.liam_sam import LiAMSAM
    state = {"obj_idx_to_id": {3: 10, 8: 20}, "motion": {
        "telemetry": {frame: {10: {"meas_xyz": [.2, .4, .75]},
                               20: {"meas_xyz": [.2, .4, .25]}} for frame in range(3)},
        "meas_rz": {10: .01, 20: .01}}}
    delta, reliable = LiAMSAM._last_delta_z(SimpleNamespace(), state, 3, 3, 8)
    assert delta == .5 and reliable
    # Execute the disabled branch's mapping and call without enabling depth
    # correction or constructing mask tensors. Its pair-local indices differ
    # from the global object indices expected by the real history helper.
    function = ast.parse(textwrap.dedent(inspect.getsource(LiAMSAM._resolve_bleeders)))
    branch = next(node for node in ast.walk(function) if isinstance(node, ast.If)
                  and isinstance(node.test, ast.Name) and node.test.id == "USE_DEPTH_FOR_MONO_VALID")
    statements = [node for node in branch.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "k2idx"
                          or isinstance(target, ast.Tuple) and any(isinstance(item, ast.Name) and item.id == "last_delta_z" for item in target.elts)
                          for target in node.targets)]
    namespace = {"self": SimpleNamespace(_last_delta_z=partial(LiAMSAM._last_delta_z, SimpleNamespace())),
                 "inference_state": state, "frame_idx": 3,
                 "i": 1, "j": 0, "i_idx": 8, "j_idx": 3, "k_support": 0, "k_inner": 1}
    exec(compile(ast.Module(body=statements, type_ignores=[]), "<depth-pair-call>", "exec"), namespace)
    assert namespace["last_delta_z"] == .5 and namespace["z_reliable"]


@pytest.mark.parametrize("options", [
    {"score_history_size": 0}, {"trajectory_window": 0},
    {"score_gap_margin": -1}, {"score_drop_margin": float("nan")},
    {"score_suspected_current_thd": True},
])
def test_resolver_controls_validate_types_and_ranges(options):
    with pytest.raises(ValueError):
        resolve_liam_config(prefer_conf=False, **options)
