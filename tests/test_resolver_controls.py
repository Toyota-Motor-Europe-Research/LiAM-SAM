"""Resolver controls preserve the established path when arbitration is disabled."""
import ast
from copy import deepcopy
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from liam_sam import liam_sam
from liam_sam.liam_sam import LiAMSAM

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
CANDIDATE = ROOT / 'liam_sam'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture = load_module('frozen_config_fixtures', ROOT / 'tests/test_config.py')
candidate_builder = load_module('candidate_builder', CANDIDATE / 'build_sam.py')
source = ast.parse((CANDIDATE / 'liam_sam.py').read_text())
resolver_node = next(node for node in ast.walk(source)
                     if isinstance(node, ast.FunctionDef) and node.name == '_resolve_overlappers_mix')
namespace = liam_sam.__dict__.copy()
exec(compile(ast.Module(body=[resolver_node], type_ignores=[]), str(CANDIDATE / 'liam_sam.py'), 'exec'), namespace)
candidate_resolver = namespace['_resolve_overlappers_mix']


class RemoveOptionalArbitration(ast.NodeTransformer):
    """Recover the former drop/gap/age routing for an independent comparison."""
    names = {'arb_cutoff', 'arb_mean', 'suspect_i', 'suspect_j'}

    def visit_Assign(self, node):
        if any(isinstance(target, ast.Name) and target.id in self.names for target in node.targets):
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        node = self.generic_visit(node)
        if isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id == 'suspect_i':
            assert len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)
            return node.orelse[0]
        return node


baseline_node = RemoveOptionalArbitration().visit(deepcopy(resolver_node))
exec(compile(ast.Module(body=[baseline_node], type_ignores=[]), str(CANDIDATE / 'liam_sam.py'), 'exec'), namespace)
baseline_resolver = namespace['_resolve_overlappers_mix']


def test_disabled_arbitration_preserves_all_54_baseline_cases(monkeypatch):
    cases = [(history, current, first_frames)
             for history in ((7., 6.), (.5, 2.), (8., 8.))
             for current in ((4., 6.), (1.5, 2.5), (.5, 7.), (8., 4.5), (2., 2.), (1.5, 1.5))
             for first_frames in ((0, 0), (0, 1), (1, 0))]
    monkeypatch.setattr(LiAMSAM, '_resolve_overlappers_mix', baseline_resolver)
    baseline = [fixture._resolve_score_pair(*case[:2], first_frames=case[2]) for case in cases]
    monkeypatch.setattr(LiAMSAM, '_resolve_overlappers_mix', candidate_resolver)
    candidate = [fixture._resolve_score_pair(*case[:2], first_frames=case[2]) for case in cases]
    assert baseline == candidate


def test_inner_cutoff_is_distinct_from_pre_routing_gate(monkeypatch):
    monkeypatch.setattr(LiAMSAM, '_resolve_overlappers_mix', candidate_resolver)
    values = dict(first_frames=(0, 1), score_gap_margin=4., score_drop_margin=2., trajectory_window=12)
    assert fixture._resolve_score_pair((.5, 2.), (1.5, 2.5), **values) == ([1], [12])
    values.update(score_arbitration_current_thd=2., score_arbitration_mean_thd=1.)
    assert fixture._resolve_score_pair((.5, 2.), (1.5, 2.5), **values) == ([0], [12])
    # Earlier pre-routing cutoff still removes a score below1 without consulting trajectories.
    assert fixture._resolve_score_pair((.5, 2.), (.5, 2.5), **values) == ([0], [])


def test_dual_suspects_keep_existing_age_fallback(monkeypatch):
    monkeypatch.setattr(LiAMSAM, '_resolve_overlappers_mix', candidate_resolver)
    common = dict(score_gap_margin=4., score_drop_margin=2., score_arbitration_current_thd=2.,
                  score_arbitration_mean_thd=1.)
    assert fixture._resolve_score_pair((.5, .5), (1.5, 1.5), first_frames=(0, 1), **common)[0] == [1]
    assert fixture._resolve_score_pair((.5, .5), (1.5, 1.5), first_frames=(1, 0), **common)[0] == [0]


def test_inner_cutoff_uses_strict_threshold(monkeypatch):
    monkeypatch.setattr(LiAMSAM, '_resolve_overlappers_mix', candidate_resolver)
    common = dict(first_frames=(0, 1), score_gap_margin=4., score_drop_margin=2.,
                  score_arbitration_current_thd=2., score_arbitration_mean_thd=1.)
    assert fixture._resolve_score_pair((.5, 2.), (2., 2.5), **common)[0] == [1]
    assert fixture._resolve_score_pair((.5, 2.), (1.999, 2.5), **common)[0] == [0]


def test_close_gate_exact_6_changes_only_documented_boundary():
    state = {'video_width': 1000, 'video_height': 1000,
             'motion': {'positions_xyz': {}}, 'detections': {'matched': {'bboxes': {}}}}
    sigma = .006
    for frame, distance2 in enumerate((100., 64., 36., 16., 5.995)):
        b = .3 + .01 * frame
        a = b + np.sqrt(distance2 * 2 * sigma**2)
        for obj, x in ((0, a), (1, b)):
            state['motion']['positions_xyz'].setdefault(obj, {})[frame] = np.array([x, .5, 1.])
            state['detections']['matched']['bboxes'].setdefault(frame, {})[obj] = [x*1000-100, 400, x*1000+100, 600]
    options = dict(window_len=12, min_overlap_samples=2, verbose=0)
    baseline = SimpleNamespace(sigma_meas_xy=sigma, traj_chi2_close_thd=5.991)
    candidate = SimpleNamespace(sigma_meas_xy=sigma, traj_chi2_close_thd=6.)
    assert not LiAMSAM._check_distinct_trajectories(baseline, deepcopy(state), 5, 0, 1, **options)
    assert LiAMSAM._check_distinct_trajectories(candidate, deepcopy(state), 5, 0, 1, **options)


@pytest.mark.parametrize('controls', [
    {'fps': 20}, {'fps': 5},
    {'fps': 5, 'score_arbitration_current_thd': 2., 'score_arbitration_mean_thd': 1.},
    {'fps': 5, 'traj_chi2_close_thd': 6.},
    {'fps': 5, 'score_arbitration_current_thd': 2., 'score_arbitration_mean_thd': 1., 'traj_chi2_close_thd': 6.},
])
def test_resolver_controls_resolve(controls):
    result = candidate_builder.resolve_liam_config('traffic/liam.yaml', prefer_conf=False, **controls)
    assert result['use_depth'] is True
    assert result['score_suspected_current_thd'] == 1.
    assert result.get('score_suspected_mean_thd', inspect.signature(LiAMSAM.__init__).parameters['score_suspected_mean_thd'].default) == 3.
    for key, value in controls.items():
        assert result[key] == value


@pytest.mark.parametrize('field', ['score_arbitration_current_thd', 'score_arbitration_mean_thd', 'traj_chi2_close_thd'])
def test_new_controls_validate_finite_values(field):
    for invalid in (True, -1., float('nan'), float('inf')):
        with pytest.raises(ValueError, match='finite nonnegative'):
            candidate_builder.resolve_liam_config({}, **{field: invalid})


def test_new_constructor_defaults_preserve_established_routing():
    parameters = inspect.signature(LiAMSAM.__init__).parameters
    assert parameters['score_arbitration_current_thd'].default is None
    assert parameters['score_arbitration_mean_thd'].default == 1.
    assert parameters['traj_chi2_close_thd'].default == 5.991


def test_frame_interval_reaches_state_and_changes_kalman_physics():
    from liam_sam.liam_sam_base import LiAMSAM_Base
    from liam_sam.utils.kalman import KF3DCV
    for fps in (20, 5):
        tracker = type('LiAMSAM', (), {})()
        tracker.device = torch.device('cpu')
        tracker.occlusion_manager = 'iou_mix'
        tracker.ca_mem_spatial_pruning = False
        tracker.frame_dt = 1. / fps
        tracker._get_image_feature = lambda *args, **kwargs: None
        state = LiAMSAM_Base._init_inference_state_from_frames(
            tracker, [None], {0: None}, 720, 1280)
        assert state['frame_dt'] == 1. / fps
    slow = KF3DCV(dt=.2, sigma_a_xy=1.3)
    fast = KF3DCV(dt=.05, sigma_a_xy=1.3)
    assert slow.F[0, 3] / fast.F[0, 3] == pytest.approx(4.)
    assert slow.Q[0, 0] / fast.Q[0, 0] == pytest.approx(256.)
    assert slow.Q[0, 3] / fast.Q[0, 3] == pytest.approx(64.)
    assert slow.Q[3, 3] / fast.Q[3, 3] == pytest.approx(16.)


@pytest.mark.parametrize('field', ['score_arbitration_mean_thd', 'traj_chi2_close_thd'])
def test_only_current_cutoff_allows_explicit_null(field):
    with pytest.raises(ValueError, match='finite nonnegative'):
        candidate_builder.resolve_liam_config({}, **{field: None})
    assert candidate_builder.resolve_liam_config({}, score_arbitration_current_thd=None)['score_arbitration_current_thd'] is None
