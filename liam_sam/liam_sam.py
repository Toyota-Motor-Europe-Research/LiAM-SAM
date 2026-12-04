"""
class LiAMSAM [depth & motion]

Depth and Motion modules LiAM implementation

Reminder:
----------------------------------------------------------------------
LiAMSAM(LiAMSAM_Pruning(LiAMSAM_Base))

* liam_sam_base.LiAMSAM_Base:
    - implement basic blocs of LiAM
    - CTI, ACM, Det2Track matching
    - basic age-based occlusion resolver

* liam_sam_pruning.LiAMSAM_Pruning
    - implement batching and pruning

* liam_sam.LiAMSAM:
    - implement LiAM : 
      motion-grounded occ-resolver and depth grounded bleed-resolver 

Factories:
---------------------------------------------------------------------
* build_sam.build_liam           (factory from specified parameter)
* build_sam.build_liam_from_conf (same but from yaml config)
--> handle automatically which subclass of LiAMSAM is actually used depending on conf
"""

from liam_sam.utils.vislog import FileSink, TensorBoardSink, AsyncSink, log_figure
from liam_sam.utils.vislog_html import make_viz_sinks  # --> debug and online viz


import os, matplotlib
# os.environ["MPLBACKEND"] = "WebAgg"
# os.environ["MPLWEBAGG_ADDRESS"] = "127.0.0.1"
# os.environ["MPLWEBAGG_PORT"] = "8988"   # pick a port
import matplotlib.pyplot as plt



import warnings
from collections import OrderedDict
import torch
import torch.nn.functional as F
from tqdm import tqdm
from liam_sam.modeling.sam2_base import NO_OBJ_SCORE, SAM2Base
from liam_sam.utils.misc import IntervalProfiler, concat_points, fill_holes_in_mask_scores, load_video_frames
from liam_sam.utils.mot import filter_multiple_detections, filter_classes
from liam_sam.utils.mot import bbox_iou_numpy, bbox_area_numpy, matching_hungarian
from liam_sam.utils.mot import mask2bbox_torch, mask_areas_torch, masks_iou_matrix_torch_fast, pairwise_miou_from_logits
from liam_sam.utils.mot import filter_detections_nms
from liam_sam.utils.mot import sample_points_from_mask
from liam_sam.utils.mot import bin_mask_erosion, bin_mask_dilation
from liam_sam.utils.geom import segment_depth_edges_masked, connected_components_torch
from liam_sam.utils.depth import robust_depth_stats
import numpy as np
from copy import deepcopy
import time
import torch
from hydra import compose
from hydra.utils import instantiate
from omegaconf import OmegaConf
import logging
import gc
import copy

from pathlib import Path
from hydra import compose, initialize_config_dir

from hydra import initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from contextlib import nullcontext
import math


from liam_sam.utils.viz2 import _vis_depth_regions, _vis_region_allocation, _vis_pair_masks, _vis_all_masks_overview,_vis_pair_masks_fixed_img, _vis_pair_masks_fixed

from liam_sam.liam_sam_base import MAX_CACHED_FRAMES, PROFILING_INTERVAL_FRAMES
from liam_sam.liam_sam_pruning import LiAMSAM_Pruning
from liam_sam.utils.kalman import KF3DCV, _chi2_gate


# ----------------- Debug and online Viz ------------
PRINT_OVERLAPS   = False
PRINT_ALL_FRAMES = False
START            = 1300      # 11 [80 , 100]
END              = 1300
if PRINT_OVERLAPS or PRINT_ALL_FRAMES:
    run_dir, writer, sinks = make_viz_sinks(tag="resolver-debug", port=8099)  # writer=None
    print(f"Logging to: {run_dir}")
    print("Open the URL printed above in browser (or VS Code port-forward).")
else:
    run_dir, writer, sinks = None, None, None
# ---------------------------------------------------


class LiAMSAM(LiAMSAM_Pruning):
    """The predictor class to handle user interactions and manage inference states."""

    def __init__(
        self,
        detector,
        use_depth = True, # if false , use 2D motion only (Mo), if true use Depth also (LiAM), will also behave like false by default if self.depth_module is None
        fps                     = 20,
        bleeding_iou_thd        = 0.05,
        depth_coherence_thd     = 0.6,
        supports_sep_sigma      = None,
        depth_max_iou_trust     = 0.4,
        ca_mem_spatial_pruning  = False,
        motion_filter_type      = 'kf_cv',   # best for dancers
        static_camera           = True,
        occlusion_manager       = "iou_mix", #@["iou_mix" -> motion-grounded ,"iou_simple" -> age only]
        # Depth Stat
        min_depth_pixels        = 12,
        depth_mask_erosion      = 2,
        # Measurement jitter (per frame)
        sigma_meas_xy           = 0.006,     # was 0.03; loosen a touch
        sigma_meas_z            = 0.05,     # was 0.05
        # Process (debug if NIS/dof > ~2.5 persistently turn down a bit)
        sigma_a_xy              = 1.3,       # 1.6 if still over-gating
        sigma_a_z               = 0.8,       # 0.7 if needed
        # Background / scale
        depth_scale_beta        = None, # if None default to 0.075 for static_camera ; 0.925 for moving camera
        depth_bg_dilate         = 2,
        # Adaptive r_z
        rz_trim                 = 0.10,
        rz_c                    = 0.5,
        rz_min                  = 0.03,
        rz_max                  = 0.10,      # turn up a bit for safer fusion with weak Z
        rz_beta                 = 0.28,      # # to scale with fps
        # Occlusion inflate/damp/exit
        occ_q_inflate           = 2.2,       # try little less aggressive
        occ_tau_v               = 0.7,       # velocity damps during occlusion - TODO : to be tuned
        drop_exited             = False,
        # Confusion resolution
        motion_trust_2d_thd     = 0.01,
        motion_trust_z_thd      = 0.02,
        score_history_size      = 8,
        score_suspected_mean_thd = 3.0,
        score_suspected_current_thd = 1.0,
        score_drop_margin       = 3.0,
        score_gap_margin        = 3.0,
        trajectory_window       = 18,
        score_arbitration_current_thd = None,
        score_arbitration_mean_thd = 1.0,
        traj_chi2_close_thd      = 5.991,
        **kwargs,
    ):
        super().__init__(detector,ca_mem_spatial_pruning=ca_mem_spatial_pruning,**kwargs)
        # self.depth_module = depth_module.to(self.device).eval() # moved to build_sam
        self.occlusion_manager = occlusion_manager
        self.scores = {}
        self.use_depth = use_depth
        self.depth_module = None

        self.min_depth_pixels_frac = 0.20   # adaptive VALID support = max(floor, frac*raw), capped
        self.min_depth_pixels_min  = 6
        self.min_depth_pixels_cap  = 40
        self.min_depth_pixels_lo   = 6      # very low floor used only if min_depth_eff missin

        self.bleeding_iou_thd = bleeding_iou_thd
        self.supports_sep_sigma = supports_sep_sigma
        self.depth_max_iou_trust = depth_max_iou_trust

        self.motion_filter_type = motion_filter_type

        self.sigma_meas_xy   = sigma_meas_xy
        self.sigma_meas_z    = sigma_meas_z
        self.sigma_a_xy      = sigma_a_xy 
        self.sigma_a_z       = sigma_a_z

        self.static_camera = static_camera
        if depth_scale_beta is None:
            if static_camera:
                depth_scale_beta = 0.075
            else:
                depth_scale_beta = 0.925

        self.depth_scale_beta = depth_scale_beta
        self.depth_bg_dilate  = depth_bg_dilate      

        self.rz_trim = rz_trim
        self.rz_c = rz_c
        self.rz_min = rz_min
        self.rz_max = rz_max
        self.rz_beta = rz_beta
        self.min_depth_pixels = min_depth_pixels
        self.depth_mask_erosion = depth_mask_erosion

        # occlusion inflation/damping/exit
        self.occ_q_inflate = occ_q_inflate
        self.occ_tau_v = occ_tau_v
        # self.exit_margin = exit_margin
        # self.exit_grace_frames = exit_grace_frames
        self.drop_exited = drop_exited

        self.motion_trust_2d_thd = motion_trust_2d_thd
        self.motion_trust_z_thd = motion_trust_z_thd
        self.score_history_size = score_history_size
        self.score_suspected_mean_thd = score_suspected_mean_thd
        self.score_suspected_current_thd = score_suspected_current_thd
        self.score_drop_margin = score_drop_margin
        self.score_gap_margin = score_gap_margin
        self.trajectory_window = trajectory_window
        self.score_arbitration_current_thd = score_arbitration_current_thd
        self.score_arbitration_mean_thd = score_arbitration_mean_thd
        self.traj_chi2_close_thd = traj_chi2_close_thd
        # self.z_sep_ambiguity_thd = z_sep_ambiguity_thd


        
        self.CT_OVP = 0
        self.CT_RES = 0

        self.depth_coherence_thd = depth_coherence_thd

        self.scores_history = {}

        self.fps = fps
        self.frame_dt = 1/fps

        if sinks is None:
            self.motion_debug=False
        else:
            self.motion_debug=True

        self.object_variance_window = 8 # 8 # scale with fps?

        print(  '  self.occlusion_manager             :',self.occlusion_manager) 
        print(  '  self.use_depth                     :',self.use_depth) 
        print(  '  self.motion_filter_type            :',self.motion_filter_type)  
        print(  '  self.bleeding_iou_thd              :',self.bleeding_iou_thd)   
        print(  '  self.depth_max_iou_trust           :',self.depth_max_iou_trust) 
        print(  '  self.depth_coherence_thd           :',self.depth_coherence_thd)   
        print(  '  self.supports_sep_sigma            :',self.supports_sep_sigma)   
    
    def set_depth_module(self, depth_module):
        self.use_depth = True
        self.depth_module = depth_module.to(self.device).eval()

    

    def frame_depth_background_stats(self, inference_state, frame_idx, trim=0.10, dilate=2):
        """
        Robust background-only depth stats (excludes tracked objects with small dilation).
        Returns (mean_bg_norm, sigma_bg_norm, bg_mask_bool).
        If no background, returns (None, None, full_true_mask).
        """
        depth_map = inference_state['depth_map']                # (H,W) torch tensor
        tracked_area = inference_state.get('tracked_area', {}).get(frame_idx,None)  # (H,W) bool tensor expected
        H, W = depth_map.shape[-2], depth_map.shape[-1]

        if (tracked_area is None) or (tracked_area.dtype != torch.bool) or (tracked_area.shape[-2:] != (H,W)):
            bg_mask = torch.ones_like(depth_map, dtype=torch.bool)
        else:
            bg_mask = ~F.max_pool2d(tracked_area.float(),
                                kernel_size=2*dilate+1, stride=1, padding=dilate).bool()

        # robust stats already filters invalid/<=0 depths
        staties = robust_depth_stats(depth_map, bg_mask, trim=trim)
        mean_bg, sigma_bg = staties["mean"],  staties["madsig"] # TODO : ablation madsig or sigma??
        ms = inference_state.setdefault('motion', {})
        scale_z = float(ms.get('scale_xyz', np.array([W,H,1.0], np.float32))[2])
        if not math.isfinite(mean_bg) or scale_z <= 0:
            return None, None, bg_mask
        return mean_bg/scale_z, sigma_bg/scale_z, bg_mask


    def update_depth_scale(self, inference_state, frame_idx, p=99, beta=0.05, dilate=2, min_bg_pixels=50):
        """
        EMA update of scale_xyz[2] using a background-only high percentile (e.g., P99).
        Keeps z normalization stable yet slowly tracks scene changes.

        NOTE: filters invalid depth (non-finite or <= 0) in the background set.
        """
        dm = inference_state['depth_map']
        ta = inference_state.get('tracked_area', {}).get(frame_idx,None)
        H, W = dm.shape[-2], dm.shape[-1]
        if (ta is None) or (ta.dtype != torch.bool) or (ta.shape[-2:] != (H,W)):
            bg_full = dm.float().view(-1)
        else:
            ta_d = F.max_pool2d(ta.float(),
                                kernel_size=2*dilate+1, stride=1, padding=dilate).bool()
            bg_full = dm[~ta_d].float().view(-1)

        # Filter invalid/<=0 depths before percentile
        valid = torch.isfinite(bg_full) & (bg_full > 0)
        bg = bg_full[valid]
        if bg.numel() < min_bg_pixels:
            return  # not enough background --> skip frame

        target = float(torch.quantile(bg, q=p/100.0).item())
        ms = inference_state.setdefault('motion', {})
        if 'scale_xyz' not in ms:
            # initialize if needed
            ms['scale_xyz'] = np.array([W, H, target], dtype=np.float32)
            return
        # EMA
        ms['scale_xyz'][2] = (1.0 - beta) * ms['scale_xyz'][2] + beta * target


    def _collect_3D_positions(self, inference_state, frame_idx):
        """
        Store normalized (x,y,z) per active obj; compute adaptive r_z (EMA) from robust depth spread,
        add a frame-level r_z floor from background-only stats, and keep scale via background P99 EMA.

        Records (in inference_state['motion']):
        - positions_xyz[obj_id]         : list of np.array([x,y,z])
        - meas_rz[obj_id]               : EMA of Z std (normalized)
        - depth_pixels_raw[obj_id]      : mask>0 count before erosion
        - depth_pixels[obj_id]          : VALID depth pixel count inside (adaptively) eroded mask
        - last_good_z[obj_id]           : last reliable z (normalized)  [kept for analysis]
        - last_good_z_age[obj_id]       : frames since last_good_z      [kept for analysis]
        - bg_rz_floor                   : per-frame floor for r_z
        """
        import math
        import numpy as np
        import torch
        import torch.nn.functional as F

        ms = inference_state.setdefault('motion', {})
        ms.setdefault('positions_xyz', {})
        if not self.use_depth:
            # Motion-only tracking has no depth tensor or depth uncertainty stores.
            width, height = inference_state["video_width"], inference_state["video_height"]
            ms.setdefault('scale_xyz', np.array([width, height, 1.0], dtype=np.float32))
            boxes = inference_state['detections']['matched']['bboxes'].get(frame_idx, {})
            for obj_id in inference_state['obj_ids_active']:
                box = boxes.get(obj_id)
                if box is not None and np.all(np.isfinite(box)):
                    x = (box[0] + box[2]) / (2 * width)
                    y = (box[1] + box[3]) / (2 * height)
                else:
                    x, y = float('nan'), float('nan')
                ms['positions_xyz'].setdefault(obj_id, {})[frame_idx] = np.array(
                    [x, y, float('nan')], dtype=np.float32
                )
            return

        # initializing scale if missing (bootstrap z-scale from finite depth max)
        if 'scale_xyz' not in ms:
            x = inference_state["video_width"]
            y = inference_state["video_height"]
            dm0 = inference_state['depth_map'].float().view(-1) if self.use_depth else None
            valid0 = torch.isfinite(dm0) & (dm0 > 0)
            z0 = float(dm0[valid0].max().item()) if (self.use_depth and valid0.any()) else 1.0
            ms['scale_xyz'] = np.array([x, y, z0], dtype=np.float32)
            ms['positions_xyz'] = {}

        # smoothing scale_xyz[2] from background P99 (slow EMA) # TODO : static vs moving camera case --> strong EMA for moving
        if self.use_depth:
            self.update_depth_scale(
                inference_state, frame_idx,
                p=99, beta=self.depth_scale_beta, dilate=self.depth_bg_dilate
            )

            # background-only noise floor for r_z
            bg_mean_norm, bg_sigma_norm, _ = self.frame_depth_background_stats(
                inference_state, frame_idx, trim=self.rz_trim, dilate=self.depth_bg_dilate
            )
            if bg_sigma_norm is not None:
                rz_floor = float(np.clip(self.rz_c * bg_sigma_norm, self.rz_min, self.rz_max))
            else:
                rz_floor = self.sigma_meas_z
            ms['bg_rz_floor'] = rz_floor
            
            # per-object stores
            rz_store         = ms.setdefault('meas_rz', {})
            pix_store        = ms.setdefault('depth_pixels', {})       # VALID depth count
            pix_store_raw    = ms.setdefault('depth_pixels_raw', {})
            last_good_z      = ms.setdefault('last_good_z', {})
            last_good_z_age  = ms.setdefault('last_good_z_age', {})

            depth_map = inference_state['depth_map']
            valid_depth_mask = torch.isfinite(depth_map) & (depth_map > 0)
        scale_xyz = ms['scale_xyz'].copy()

        def _adaptive_erosion_radius(area_px: int, adapt = False) -> int:
            # Gentle for small instances; cap at self.depth_mask_erosion
            if not adapt: return int(self.depth_mask_erosion)
            if self.depth_mask_erosion <= 9:
                return 0
            if area_px < 25:  return 1
            if area_px < 64: return min(2, self.depth_mask_erosion)
            return int(self.depth_mask_erosion)

        for obj_id in inference_state['obj_ids_active']:
            # bump "age since last_good_z"
            if self.use_depth:
                last_good_z_age[obj_id] = last_good_z_age.get(obj_id, 1_000_000) + 1

            xyxy = inference_state['detections']['matched']['bboxes'].get(frame_idx, {}).get(obj_id, np.nan)

            # normalized centroid from bbox
            if np.all(np.isfinite(xyxy)):
                x = (xyxy[2] + xyxy[0]) / (2 * scale_xyz[0])
                y = (xyxy[3] + xyxy[1]) / (2 * scale_xyz[1])
            else:
                x = float('nan')
                y = float('nan')

            z = float('nan')
            if not (math.isfinite(x) and math.isfinite(y)):
                # missing detection
                rz_ema = rz_store.get(obj_id, self.sigma_meas_z)
                pix_store[obj_id] = 0
                pix_store_raw[obj_id] = 0

            elif self.use_depth:
                # pull mask
                obj_idx = inference_state["obj_id_to_idx"][obj_id]
                out_nc = inference_state['output_dict_per_obj'][obj_idx]['non_cond_frame_outputs'].get(frame_idx, None)
                out = out_nc if out_nc is not None else inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'][frame_idx]

                raw_mask_bool = (out['pred_masks'] > 0)
                n_pix_raw = int(raw_mask_bool.sum().item())
                pix_store_raw[obj_id] = n_pix_raw
            
                # adaptive erosion via max-pool trick
                er = _adaptive_erosion_radius(n_pix_raw, adapt = False)
                if er > 0:
                    mask_eroded = F.max_pool2d((~raw_mask_bool).float(),
                                            kernel_size=2*er+1, stride=1, padding=er) == 0
                else:
                    mask_eroded = raw_mask_bool

                # VALID depth pixels inside the eroded mask
                mask_valid = mask_eroded & valid_depth_mask
                n_valid = int(mask_valid.sum().item())
                pix_store[obj_id] = n_valid

                # adaptive minimum support derived from raw mask size
                min_depth_eff = int(np.clip(
                    max(self.min_depth_pixels_min, self.min_depth_pixels_frac * n_pix_raw),
                    self.min_depth_pixels_min, self.min_depth_pixels_cap
                ))

                # robust per-object depth stats on VALID depths only
                staties = robust_depth_stats(depth_map, mask_valid, trim=self.rz_trim)
                d_mean, d_sigma = staties["mean"], staties["madsig"] # TODO : ablation madsig or siggma?
                if (not math.isfinite(d_mean)) or (n_valid < 1):
                    z = float('nan')
                    rz_inst = None
                else:
                    z = d_mean / scale_xyz[2]
                    rz_inst = (d_sigma / scale_xyz[2]) if math.isfinite(d_sigma) else None
                    if rz_inst is not None:
                        rz_inst = self.rz_c * rz_inst
                        # inflating when support is weak
                        if n_valid < min_depth_eff:
                            support_scale = math.sqrt(float(min_depth_eff) / max(1.0, float(n_valid)))
                            rz_inst = min(rz_inst * support_scale, self.rz_max)

                # EMA r_z with background floor; fallback to 1/sqrt(n_valid) when needed
                base_rz = self.sigma_meas_z
                if (rz_inst is None) and (n_valid > 0) and math.isfinite(z):
                    rz_inst = float(base_rz / max(1.0, math.sqrt(float(n_valid))))
                if rz_inst is None:
                    rz_ema = rz_store.get(obj_id, base_rz)
                else:
                    prev = rz_store.get(obj_id, rz_inst)
                    rz_ema = (1.0 - self.rz_beta) * prev + self.rz_beta * rz_inst
                rz_ema = float(np.clip(max(rz_ema, ms['bg_rz_floor']), self.rz_min, self.rz_max))

                # recording "good" z only when robust & enough VALID pixels (adaptive gate)
                if math.isfinite(z) and (n_valid >= min_depth_eff):
                    last_good_z[obj_id] = float(z)
                    last_good_z_age[obj_id] = 0

            rz_store[obj_id] = rz_ema
            ms['positions_xyz'].setdefault(obj_id, {})[frame_idx] = np.array([x, y, z], dtype=np.float32)
            

    def _update_movement_model(self, inference_state, frame_idx):
        """
        Minimal CV KF updater with logging + pruning + per-frame telemetry.
        - meas_xyz: current frame raw measurement [x,y,z]
        - last_z_accepted: last accepted z (fused previously)
        - used_z: whether z fused this update

        Publishes for resolver:
        motion['pred_xyz'][obj_id]       -> [x,y,z] for k+1|k
        motion['pred_sigma_xy'][obj_id]  -> (sigma_x, sigma_y) at k+1|k
        motion['pred_sigma_z'][obj_id]   -> sigma_z at k+1|k
        motion['pred_ok_xy'][obj_id]     -> bool
        motion['pred_ok_z'][obj_id]      -> bool
        motion['last_z_accepted'][obj_id]-> float (alias: motion['last_z_meas'])
        motion['last_update'][obj_id]    -> dict(accepted, nis, dof, used_z)

        Telemetry per frame:
        motion['telemetry'][frame_idx][obj_id] = {
            'dt','R_used','meas_xyz',
            'state_prior_xyzv','P_prior_diag',
            'gate_thr','update',
            'state_post_xyzv','P_post_diag',
            'pred_next_xyz','pred_sigmas'
        }
        """
        import math, numpy as np

        motion = inference_state.setdefault('motion', {})
        kalman_filters = motion.setdefault('kalman_filters', {})
        motion['filters'] = kalman_filters  # alias for compatibility

        # Motion signals
        pred_xyz        = motion.setdefault('pred_xyz', {})
        pred_sigma_xy   = motion.setdefault('pred_sigma_xy', {})
        pred_sigma_z    = motion.setdefault('pred_sigma_z', {})
        pred_ok_xy      = motion.setdefault('pred_ok_xy', {})
        pred_ok_z       = motion.setdefault('pred_ok_z', {})
        last_update     = motion.setdefault('last_update', {})
        last_z_accepted = motion.setdefault('last_z_accepted', {})  
        last_z_accepted_frame = motion.setdefault('last_z_accepted_frame', {})  
        last_z_meas2mod = motion.setdefault('last_z_meas2mod', {})  

        telemetry_all   = motion.setdefault('telemetry', {})
        telemetry_frame = telemetry_all.setdefault(frame_idx, {})

        dt   = float(inference_state.get('frame_dt', 1.0/20.0))
        r_xy = float(self.sigma_meas_xy)
        r_z  = float(self.sigma_meas_z)

        debug = bool(getattr(self, 'motion_debug', False) or inference_state.get('debug_motion', False))
        def log(msg):
            if debug: print(msg, flush=True)

        def fmt3(xyz):
            a = [float(v) for v in xyz]; return f"({a[0]: .4f}, {a[1]: .4f}, {a[2]: .4f})"
        def fmt2(xy):
            a = [float(v) for v in xy];  return f"({a[0]: .4f}, {a[1]: .4f})"

        def _predict_next_cov(kf):
            return kf.F @ kf.P @ kf.F.T + kf.Q

        for obj_id in inference_state["obj_ids_active"]:
            log("\n" + "=" * 88)
            log(f"[frame {frame_idx}] OBJ {obj_id}: update_movement_model (minimal)")

            # Current frame measurement 
            meas_xyz = np.asarray(motion['positions_xyz'].get(obj_id,{}).get(frame_idx,
                                                                             np.array([np.nan, np.nan, np.nan], np.float32)), np.float32)

            # Ensuring KF exists if XY present
            kf = kalman_filters.get(obj_id)
            if kf is None and not (np.isfinite(meas_xyz[0]) and np.isfinite(meas_xyz[1])):
                # no XY --> defering filter creation
                pred_xyz[obj_id]      = np.array([np.nan, np.nan, np.nan], np.float32)
                pred_sigma_xy[obj_id] = (float('inf'), float('inf'))
                pred_sigma_z[obj_id]  = float('inf')
                pred_ok_xy[obj_id]    = False
                pred_ok_z[obj_id]     = False
                last_update[obj_id]   = {'accepted': False, 'nis': None, 'dof': 0, 'used_z': False}
                telemetry_frame[obj_id] = dict(
                    dt=dt, R_used=(r_xy, r_z), meas_xyz=meas_xyz.tolist(),
                    state_prior_xyzv=None, P_prior_diag=None,
                    gate_thr=None, update=dict(last_update[obj_id]),
                    state_post_xyzv=None, P_post_diag=None,
                    pred_next_xyz=pred_xyz[obj_id].tolist(),
                    pred_sigmas={'sigma_x': float('inf'), 'sigma_y': float('inf'), 'sigma_z': float('inf')}
                )
                log("no XY --> defering KF creation")
                continue

            # KF init
            created_now = False
            if kf is None:
                log(f"KF: <CREATE> CV dt={dt:.6f}")
                kf = KF3DCV(dt, sigma_a_xy=self.sigma_a_xy, sigma_a_z=self.sigma_a_z, r_xy=r_xy, r_z=r_z, x0=None)
                if np.isfinite(meas_xyz[0]) and np.isfinite(meas_xyz[1]):
                    kf.x[0,0] = float(meas_xyz[0])
                    kf.x[1,0] = float(meas_xyz[1])
                    if self.use_depth:
                        z0 = float(meas_xyz[2]) if np.isfinite(meas_xyz[2]) else float(last_z_accepted.get(obj_id, 0.0))
                        kf.x[2,0] = z0
                kalman_filters[obj_id] = kf
                created_now = True
            else:
                if hasattr(kf, 'set_dt'):
                    kf.set_dt(dt)
                log(f"KF: <REUSE> CV dt={dt:.6f}")

            # Predicting
            kf.predict_inplace()
            state_prior_xyzv = np.array([
                float(kf.x[0,0]), float(kf.x[1,0]), float(kf.x[2,0]),
                float(kf.x[3,0]), float(kf.x[4,0]), float(kf.x[5,0]),
            ], np.float32)
            P_prior_diag = np.diag(kf.P).astype(np.float32)
            z_model_prior = float(kf.x[2,0])

            log(f"meas_xyz: {fmt3(meas_xyz)}")
            log(f"R override (std): r_xy={r_xy:.6f}, r_z={r_z:.6f}")

            # Updating (single chi-square gate via KF)
            rz_use = float(motion.get('meas_rz', {}).get(obj_id, r_z)) if self.use_depth else 0.0 # per-object Z std if available
            upd = kf.update_inplace(z_vec=meas_xyz, gate_chi2=None, r_override=(r_xy, r_xy, rz_use))
            used_z = self.use_depth and bool(upd['accepted'] and np.isfinite(meas_xyz[2])) 
            if used_z:
                # storing last accepted z (clean name)
                last_z_accepted[obj_id] = float(meas_xyz[2])
                last_z_accepted_frame[obj_id] = frame_idx
                last_z_meas2mod[obj_id] = last_z_accepted[obj_id] - z_model_prior
            dof_used = int(upd.get('dof', 0))
            gate_thr = _chi2_gate(dof_used) if dof_used > 0 else None
            log(f"update: accepted={upd['accepted']}, nis={upd.get('nis')}, dof={dof_used}, gate_thr={gate_thr}")

            last_update[obj_id] = {
                'accepted': bool(upd['accepted']),
                'nis': float(upd['nis']) if upd.get('nis') is not None else None,
                'dof': dof_used,
                'used_z': used_z,
            }

            # After-update state
            state_post_xyzv = np.array([
                float(kf.x[0,0]), float(kf.x[1,0]), float(kf.x[2,0]),
                float(kf.x[3,0]), float(kf.x[4,0]), float(kf.x[5,0]),
            ], np.float32)
            P_post_diag = np.diag(kf.P).astype(np.float32)

            log(f"state after: pos={fmt3(state_post_xyzv[:3])}, vel={fmt3(state_post_xyzv[3:])}")

            # Next prior + predicted sigmas
            pred_xyz[obj_id] = kf.peek_next_prediction()
            Sxy_next = kf.peek_next_Sxy(rx=r_xy, ry=r_xy)
            sigma_x = float(math.sqrt(max(1e-12, Sxy_next[0,0])))
            sigma_y = float(math.sqrt(max(1e-12, Sxy_next[1,1])))
            Pp_next = _predict_next_cov(kf)
            sigma_z = float(math.sqrt(max(1e-12, Pp_next[2,2] + rz_use**2))) if self.use_depth else 0.0

            pred_sigma_xy[obj_id] = (sigma_x, sigma_y)
            pred_sigma_z[obj_id]  = sigma_z
            pred_ok_xy[obj_id] = (max(sigma_x, sigma_y) <= self.motion_trust_2d_thd)
            pred_ok_z[obj_id]  = (sigma_z <= self.motion_trust_z_thd) if self.use_depth else False

            log(f"next prior: pred_xyz={fmt3(pred_xyz[obj_id])}")
            log(f"pred sigmas: sigma_xy={fmt2((sigma_x, sigma_y))}, sigma_z={sigma_z:.5f} "
                f"--> ok_xy={pred_ok_xy[obj_id]} ok_z={pred_ok_z[obj_id]}")

            # Telemetry
            telemetry_frame[obj_id] = dict(
                dt=float(dt),
                R_used=(float(r_xy), float(r_z)),
                meas_xyz=[float(meas_xyz[0]), float(meas_xyz[1]), float(meas_xyz[2])],
                state_prior_xyzv=state_prior_xyzv.tolist(),
                P_prior_diag=P_prior_diag.tolist(),
                gate_thr=float(gate_thr) if gate_thr is not None else None,
                update=dict(last_update[obj_id]),
                state_post_xyzv=state_post_xyzv.tolist(),
                P_post_diag=P_post_diag.tolist(),
                pred_next_xyz=pred_xyz[obj_id].astype(float).tolist(),
                pred_sigmas={'sigma_x': sigma_x, 'sigma_y': sigma_y, 'sigma_z': sigma_z},
            )

        # PRUNE (also removes both names for the same thing)
        active_ids = set(inference_state["obj_ids_active"])
        for removed_id in list(kalman_filters.keys()):
            if removed_id not in active_ids:
                if debug: print(f"PRUNE: removing KF for obj_id={removed_id}", flush=True)
                kalman_filters.pop(removed_id, None)
                if 'filters' in motion and removed_id in motion['filters']:
                    motion['filters'].pop(removed_id, None)
            if removed_id not in active_ids:
                pred_xyz.pop(removed_id, None)
                pred_sigma_xy.pop(removed_id, None)
                pred_sigma_z.pop(removed_id, None)
                pred_ok_xy.pop(removed_id, None)
                pred_ok_z.pop(removed_id, None)
                last_update.pop(removed_id, None)
                last_z_accepted.pop(removed_id, None)
                last_z_accepted_frame.pop(removed_id, None)
                last_z_meas2mod.pop(removed_id, None)

    def _mark_motion_occluded(self, inference_state, obj_id, frame_idx):
        """ DEP
        Make the overlapped/confused object look 'missed' for this frame to the motion filter.
        - Replace current-frame measurement by NaNs
        - Mark status='occluded' and bump occlusion_age
        - Ensure depth update is skipped (depth_pixels = 0)
        """
        ms = inference_state.setdefault('motion', {})
        ms['positions_xyz'][obj_id][frame_idx] = np.array([np.nan, np.nan, np.nan], dtype=np.float32)

        # marking occlusion status (will be reinforced in _update_movement_model)
        occ_age = ms.setdefault('occlusion_age', {})
        occ_age[obj_id] = occ_age.get(obj_id, 0) + 1
        ms.setdefault('status', {})[obj_id] = 'occluded'

    def _get_mask(self, inference_state,obj_idx,frame_idx,binary=False):
        mask = inference_state['output_dict_per_obj'][obj_idx]['non_cond_frame_outputs'].get(frame_idx,{}).get('pred_masks',None)
        if mask is None:
            mask = inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'].get(frame_idx,{}).get('pred_masks',None)
        if binary and mask is not None:
            mask = mask >0
        return mask

    def _pair_sigma_diff_z(
        self,
        inference_state,
        frame_idx: int,
        obj_id_a,
        obj_id_b,
        window: int = 6,
        min_samples: int = 2,
        max_samples: int = 3,
        use_kf_fallback: bool = False,
    ):
        """
        Estimate sigma_diff_z( A, B ) from recent measurement deltas dz = zA - zB.

        Uses up to the last `max_samples` frames in [frame_idx - window, frame_idx - 1]
        where BOTH objects had a fused z in telemetry (update.used_z == True).

        Returns:
            {
            'ok': bool,                  # True if we could estimate (or fallback)
            'mu': float or None,         # robust center of dz
            'sigma': float or None,      # estimated std of dz
            'n': int,                    # number of measurement samples used
            'frames': List[int],         # frames contributing to the estimate
            'source': 'meas'|'kf'|None,  # what we used
            }
        """
        import numpy as np
        import math

        ms = inference_state.setdefault('motion', {})
        telem = ms.get('telemetry', {})
        rz_store = ms.get('meas_rz', {})
        rz_min = float(getattr(self, 'rz_min', 1e-4))
        rz_max = float(getattr(self, 'rz_max', 1.0))
        sigma_meas_z = float(getattr(self, 'sigma_meas_z', 0.02))

        # ---- 1) collecting recent dz samples from telemetry ----
        dz_samples = []
        used_frames = []
        t0 = max(0, frame_idx - window)
        for t in range(frame_idx - 1, t0 - 1, -1):
            tf = telem.get(t, None)
            if not tf:
                continue
            a = tf.get(obj_id_a); b = tf.get(obj_id_b)
            if not (a and b):
                continue

            # need both measured & used this frame
            ua = bool(a.get('update', {}).get('used_z', False))
            ub = bool(b.get('update', {}).get('used_z', False))
            if not (ua and ub):
                continue

            za = float(a.get('meas_xyz', [np.nan, np.nan, np.nan])[2])
            zb = float(b.get('meas_xyz', [np.nan, np.nan, np.nan])[2])
            if not (math.isfinite(za) and math.isfinite(zb)):
                continue

            dz_samples.append(za - zb)
            used_frames.append(t)

            if len(dz_samples) >= max_samples:
                break

        # ---- 2) empirical stats (robust) ----
        def _mad_to_sigma(x):
            med = np.median(x)
            mad = np.median(np.abs(x - med))
            return 1.4826 * mad

        mu, sigma_emp, n = None, None, len(dz_samples)
        if n >= min_samples:
            dz = np.asarray(dz_samples, np.float32)
            mu = float(np.median(dz))
            if n >= 3:
                sigma_emp = float(_mad_to_sigma(dz))
            else:  # n == 2 --> sample std (ddof=1) degenerates to |d0 - d1| / sqrt(2)
                sigma_emp = float(abs(dz[0] - dz[1]) / math.sqrt(2.0))

        # ---- 3) pairwise floors from per-object rz EMAs & background floor ----
        rz_a = float(rz_store.get(obj_id_a, sigma_meas_z))
        rz_b = float(rz_store.get(obj_id_b, sigma_meas_z))
        floor_pair = math.sqrt(max(1e-12, rz_a * rz_a + rz_b * rz_b))

        bg_floor = float(ms.get('bg_rz_floor', sigma_meas_z))
        floor_pair = max(floor_pair, bg_floor * math.sqrt(2.0))

        # ---- 4) choosing final sigma ----
        if n >= min_samples:
            sigma = max(sigma_emp, floor_pair)
            sigma = float(np.clip(sigma, rz_min, rz_max))
            return {
                'ok': True, 'mu': mu, 'sigma': sigma,
                'n': n, 'frames': used_frames, 'source': 'meas'
            }

        # ---- 5) KF fallback (if not enough measurements) ----
        if use_kf_fallback:
            pred_sigma_z = ms.get('pred_sigma_z', {})
            sz_a = float(pred_sigma_z.get(obj_id_a, sigma_meas_z))
            sz_b = float(pred_sigma_z.get(obj_id_b, sigma_meas_z))
            sigma_kf = float(np.clip(math.sqrt(sz_a * sz_a + sz_b * sz_b), rz_min, rz_max))

            pred_xyz = ms.get('pred_xyz', {})
            za = float(pred_xyz.get(obj_id_a, [np.nan, np.nan, np.nan])[2])
            zb = float(pred_xyz.get(obj_id_b, [np.nan, np.nan, np.nan])[2])
            mu_kf = (za - zb) if (math.isfinite(za) and math.isfinite(zb)) else None

            return {
                'ok': True, 'mu': mu_kf, 'sigma': sigma_kf,
                'n': n, 'frames': used_frames, 'source': 'kf'
            }

        # ---- 6) rejecting (no estimate) ----
        return {'ok': False, 'mu': None, 'sigma': None, 'n': n, 'frames': used_frames, 'source': None}
    

    def miou_matrix_with_lidcs(self, inference_state, obj_locidx_2_id, frame_idx):
        masks = []
        for obj_id in obj_locidx_2_id:
            obj_idx = inference_state['obj_id_to_idx'][obj_id]
            mask = inference_state['output_dict_per_obj'][obj_idx]['non_cond_frame_outputs'].get(frame_idx,{}).get('pred_masks',None)
            if mask is None:
                mask = inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'].get(frame_idx,{}).get('pred_masks',None)
            if mask is None:
                raise Exception(f"No pred_masks found for {obj_id} @frame {frame_idx}")
            masks.append(mask[0:1])
        ious = masks_iou_matrix_torch_fast(torch.cat(masks,dim=0))
        return ious, masks
    
    def _resolve_bleeders(
            self,
            inference_state,
            frame_idx,
            verbose = 2
            ):
        """
        We keep memory clean during likely confusions
        """

        verbose = 3
        # --- 0) Get pairing overlaps -------------------------------------------------
        bboxes = inference_state['detections']["matched"]["bboxes"].get(frame_idx,{})
        n = len(bboxes)
        if n < 2:
            return
        obj_locidx_2_id = list(bboxes.keys())

        # optional depth behavior flag (default "hybrid" if missing)
        depth_resolution_mode = getattr(self, "depth_resolution_mode", "hybrid")

        # --- 6) Setup frame locals ---------------------------------------------------
        depth_map = inference_state['depth_map']

        # MIOU INIT
        self.__ious , self.__masks = self.miou_matrix_with_lidcs(inference_state, obj_locidx_2_id, frame_idx)
        
        NEW_NEG_LOGITS    = -5 # 5 # tried values 2, 5, 10 / huge sensitivity
        RELSPEAD_THD      = 0.5
        MIN_SIZE_ELEMENTS = 9
        MIN_DEPTH_COVERAGE = self.depth_coherence_thd # 0.6

        # Build candidate pairs (i<j), sort by IoU desc for determinism
        iou_gate = max(self.bleeding_iou_thd, 0.01)
        for i in range(n):
            for j in range(i): 
                iou_ij =  self.__ious[i,j]
                

                if iou_ij >= iou_gate and iou_ij <= self.depth_max_iou_trust:

                    masks = self.__masks  # they may change through resolution

                    i_id = obj_locidx_2_id[i]
                    j_id = obj_locidx_2_id[j]
                    i_idx = inference_state['obj_id_to_idx'][i_id]
                    j_idx = inference_state['obj_id_to_idx'][j_id]

                    # ONLINE VIZ AND DEBUG
                    verbose = 3 if self.motion_debug else 2
                    if sinks is not None and verbose > 2 and PRINT_OVERLAPS:
                        # fig_pair_preres = _vis_pair_masks_fixed(
                        #     depth_map,
                        #     masks[i] > 0,           # BLUE  = i_id
                        #     masks[j] > 0,           # RED   = j_id
                        #     title=f'frame {frame_idx} pair pre-res (BLUE={i_id}, RED={j_id}) | IoU {iou_ij:.2f} - dpth',   
                        #     # filename = f"preres_dph_{i_id}{j_id}_{frame_idx}.png"
                        # )
                        # log_figure(fig_pair_preres, tag=f"resolver/pre-res_{i_id}_{j_id}", step=frame_idx, sinks=sinks)
                        fig_pair_preres_rgb = _vis_pair_masks_fixed_img(
                            inference_state["images"][frame_idx],
                            masks[i],           # BLUE  = i_id
                            masks[j],           # RED   = j_id
                            title=f'frame {frame_idx} pair pre-res (BLUE={i_id}, RED={j_id}) | IoU {iou_ij:.2f} - img',
                            # filename = f"preres_rgb_{i_id}{j_id}_{frame_idx}.png"
                        )
                        log_figure(fig_pair_preres_rgb, tag=f"resolver/pre-res_rgb_{i_id}_{j_id}", step=frame_idx, sinks=sinks)
                        print('ok')
                    self.CT_OVP +=1

                    bin_mask = {}
                    depth_support = {}
                    masks_support = {}
                    area_support = {}
                    area_occlusion = {}
                    ratio_supp_2_occ = {}

                    has_support = {}
                    delta_occsupp = {}
                    occ_in_support_range = {}
                    depth_relspread = {}
                    depth_coverage = {}

                    bin_mask[i] =  masks[i] > 0
                    bin_mask[j] =  masks[j] > 0
                    mask_overlap = bin_mask[i] & bin_mask[j]
                    if mask_overlap.sum().item() < MIN_SIZE_ELEMENTS:
                        continue
                    mask_union = bin_mask[i] | bin_mask[j]



                    overlap_ccs,info_ccs = connected_components_torch(
                        mask_overlap.squeeze(),
                        connectivity     = 8,       # 8 (diagonals connect) or 4 (edges only)
                        min_size         = 0,           # drop components with area < min_size (pixels)
                        sort_by_area     = True,   # largest component first
                        output_bin_masks = True,  # True --> list[bool tensor]; False --> label map
                    )
                    overlap_ccs = [cc.unsqueeze(0).unsqueeze(0) for cc,inf in zip(overlap_ccs,info_ccs)]
                    depth_overlap = [
                        robust_depth_stats(
                            depth_map, 
                            bin_mask_erosion(cc_mask,1), 
                            # cc_mask, 
                            trim=0.02,
                    ) for cc_mask in overlap_ccs
                    ]
                    unval_reg_idcs = []
                    for lidx,d in enumerate(depth_overlap):
                        if ~np.isfinite(d["mean"]) or d["count"]<MIN_SIZE_ELEMENTS:
                            unval_reg_idcs.append(lidx)
                    for ridx in sorted(unval_reg_idcs,reverse=True):
                        overlap_ccs.pop(ridx) 
                        depth_overlap.pop(ridx)     
                    # supports & topology cues (kept same)
                    for k,k_occ,k_id in [(i,j,i_id),(j,i,j_id)]:
                        masks_support[k] = bin_mask[k] & (masks[k_occ] <= 0)
                        area_support[k] = (masks_support[k].sum() / max(bin_mask[k].sum().item() ,1e-6)).item()
                        area_occlusion[k] = (mask_overlap.sum() / max(bin_mask[k].sum().item(),1e-6)).item()
                        ratio_supp_2_occ[k] = area_support[k] / max(area_occlusion[k],1e-6)
                        if max(area_support[k],ratio_supp_2_occ[k]) < 0.05:
                            has_support[k] = False
                        else:
                            has_support[k] = True

                        depth_support[k] = robust_depth_stats(
                            depth_map, 
                            bin_mask_erosion(masks_support[k],1), 
                            # masks_support[k], 
                            trim=0.05
                            )
                        
                        if not depth_support[k]["valid"] or depth_support[k]["count"] < MIN_SIZE_ELEMENTS:
                            depth_support[k]["valid"] = False


                    # ONLINE VIZ AND DEBUG
                    verbose = 3 if self.motion_debug else 2
                    if sinks is not None and verbose > 2 and PRINT_OVERLAPS:
                        from liam_sam.utils.geom import visualize_depth_regions
                        depth_regions_bin = [
                            masks_support[i],
                            masks_support[j],
                            *overlap_ccs,

                        ]
                        depth_stats = {1:depth_support[i], 2:depth_support[j]}
                        depth_stats.update({3+l:depth_overlap[l] for l in range(len(depth_overlap))})
                        depth_labels_im = torch.zeros_like(mask_overlap).to(dtype=torch.int32)
                        for p in range(len(depth_regions_bin)):
                            depth_labels_im[depth_regions_bin[p]] = p+1
                        fig_depth, ax = visualize_depth_regions(
                            depth_map     = depth_map,
                            label_image   = depth_labels_im,
                            region_stats  = depth_stats,
                            valid_mask    = mask_union,
                            depth_unit    = "m",
                            colormap_name = "tab20",
                            region_alpha  = 0.55,
                            title         = "Depth segmentation (colors) + per-region stats",
                            show_now      = True,
                            axes          = None
                        )
                        log_figure(fig_depth, tag="depth/regions", step=frame_idx, sinks=sinks)
                        print('ok')
                    
                    def _regions_depth_coherence(
                            region_ref_stats, 
                            region_checked_stat,
                            spred_level = "wide",  # @[wide, core] -> 98 or 50 CI
                            coverage_type = "ioc", # @[ioc , iou] -> ioc how much of checked included in ref region) | iou how much in the union (more symetric)
                        ):
                        if spred_level=="wide":
                            min_key = "min"
                            max_ley = "max"
                            spread_key = "spread"
                        else:
                            min_key = "q25"
                            max_ley = "q75"
                            spread_key = "sigma"
                        left = np.max([region_ref_stats[min_key], region_checked_stat[min_key]])
                        right = np.min([region_ref_stats[max_ley], region_checked_stat[max_ley]])
                        depth_intersection = np.max([0.0,right-left])
                        if coverage_type == "ioc":
                            depth_coverage = depth_intersection / region_checked_stat[spread_key]
                        else:
                            left = np.min([region_ref_stats[min_key], region_checked_stat[min_key]])
                            right = np.max([region_ref_stats[max_ley], region_checked_stat[max_ley]])
                            depth_union = np.max([0.0,right-left])
                            depth_coverage = depth_intersection / depth_union
                        return depth_coverage

                    # UNKNOWN cases: no-res or age fallback later
                    trim = {i:False,j:False}
                    if depth_support[i]["valid"] and depth_support[j]["valid"]:
                        # BOTH HAVE RELIABLE DEPTH ESTIMATE
                        # WE USE IT HAS GT AND ALLOCATE OVERLAP TO DEPTH COHERANT ONE
                        for overlap_el, depth_overlap_el in  zip(overlap_ccs, depth_overlap):
                            if depth_overlap_el["count"]>=MIN_SIZE_ELEMENTS:
                                for k in [i,j]:
                                    delta_occsupp[k] = depth_overlap_el["mean"] - depth_support[k]["mean"] 
                                    depth_coverage[k] = _regions_depth_coherence(
                                        depth_support[k], # REFERENCE
                                        depth_overlap_el, # HOW MUCH OF IT IS COVERED BY REF
                                        spred_level   = "wide",
                                        coverage_type = "ioc",
                                    )
                                    occ_in_support_range[k] = depth_coverage[k] > MIN_DEPTH_COVERAGE
                                    # occ_in_support_range[k] = depth_overlap > depth_support[k]["q25"] and depth_overlap < depth_support[k]["q75"] 
                                    depth_relspread[k] = depth_support[k]["spread"]  / depth_support[k]["mean"]  

                                objects_separated = True
                                if self.supports_sep_sigma is not None:
                                    local_scale = (depth_support[i]["mean"] + depth_support[j]["mean"])/2
                                    sigma = np.max([depth_support[i]["sigma"],depth_support[j]["sigma"]]) / local_scale
                                    objs_distance = np.abs(depth_support[i]["mean"] - depth_support[j]["mean"]) / local_scale
                                    sef_factor = self.supports_sep_sigma
                                    # if iou_ij>0.4 and iou_ij <= 0.5:
                                    #     sef_factor = 2
                                    # elif iou_ij>0.5:
                                    #     sef_factor = 3
                                    # else:
                                    #     sef_factor = self.supports_sep_sigma

                                    objects_separated = objs_distance > sef_factor * sigma


                                if (occ_in_support_range[i]) ^ (occ_in_support_range[j]) and objects_separated:
                                    if occ_in_support_range[i]:
                                        k_clean = j
                                        idx_clean = j_idx
                                    else:
                                        k_clean = i
                                        idx_clean = i_idx
                                    if depth_relspread[k_clean] < RELSPEAD_THD:
                                        bin_mask[k_clean] = bin_mask[k_clean] & (~overlap_el)
                                        trim[k_clean] = True
                        resolve=0
                        for k,k_idx in [(i,i_idx),(j,j_idx)]:
                            if trim[k]:
                                resolve+=1
                                # TODO : re-include:
                                print("\n\nBLEED_SOLVE\n\nBLEED_SOLVE\n\nBLEED_SOLVE\n\nBLEED_SOLVE\n\n")
                                if bin_mask[k].sum() < MIN_SIZE_ELEMENTS:
                                    k_id = inference_state["obj_idx_to_id"][k_idx]
                                    self._set_as_unfound_in_frame(
                                                inference_state,
                                                k_idx,
                                                frame_idx,
                                                use_obj_score_for_pix=False, # TODO check reg true
                                                reencode_memory=True,
                                                score_logits=-10
                                    )
                                    self.lost_counter[k_id] = self.lost_counter.get(k_id, 0) + 1
                                    last = self.confusion_last_frame.get(k_id, None)
                                    # consecutive confusion counter
                                    if last is not None and frame_idx == last + 1:
                                        self.confusion_counter[k_id] = self.confusion_counter.get(k_id, 0) + 1
                                    else:
                                        self.confusion_counter[k_id] = 1
                                    self.confusion_last_frame[k_id] = frame_idx
                                else:
                                    self._update_object_memory(
                                        inference_state,
                                        frame_idx,
                                        k_idx,
                                        bin_mask[k],
                                        new_negs_logit_val = NEW_NEG_LOGITS,
                                    )
                        if resolve>0:
                            self.CT_RES += 1
                        self.__ious , self.__masks = self.miou_matrix_with_lidcs(inference_state, obj_locidx_2_id, frame_idx)

                        # ONLINE VIZ AND DEBUG
                        verbose = 3 if self.motion_debug else 2
                        if sinks is not None and verbose > 2 and PRINT_OVERLAPS:
                            if resolve>0:
                                iou_ij = self.__ious[i,j]
                                # fig_pair_preres = _vis_pair_masks_fixed(
                                #     depth_map,
                                #     self.__masks[i] > 0,           # BLUE  = i_id
                                #     self.__masks[j] > 0,           # RED   = j_id
                                #     title=f'frame {frame_idx} pair POST-res (BLUE={i_id}, RED={j_id}) | IoU {iou_ij:.2f} - dpth',   
                                #     # filename = f"preres_dph_{i_id}{j_id}_{frame_idx}.png"
                                # )
                                # log_figure(fig_pair_preres, tag=f"resolver/POST-res_{i_id}_{j_id}", step=frame_idx, sinks=sinks)
                                fig_pair_preres_rgb = _vis_pair_masks_fixed_img(
                                    inference_state["images"][frame_idx],
                                    self.__masks[i],           # BLUE  = i_id
                                    self.__masks[j],           # RED   = j_id
                                    title=f'frame {frame_idx} pair POST-res (BLUE={i_id}, RED={j_id}) | IoU {iou_ij:.2f} - img',
                                    # filename = f"preres_rgb_{i_id}{j_id}_{frame_idx}.png"
                                )
                                log_figure(fig_pair_preres_rgb, tag=f"resolver/POST-res_rgb_{i_id}_{j_id}", step=frame_idx, sinks=sinks)
                                print('ok')

                            
                    elif  depth_support[i]["valid"] or depth_support[j]["valid"]:
                        # IF Deflat(Occ-valid) support smaller that previous object spread ==> occ 2 `has-support`
                        # IF Delta(Occ-Valid_support) MATCH PREVIOUS MEASURED DELTA-Z ==> occ 2 `no-support`
                        USE_DEPTH_FOR_MONO_VALID = False
                        # TODO: re-test
                        if USE_DEPTH_FOR_MONO_VALID:
                            k_support = int(np.array([i,j])[np.array([depth_support[i]["valid"],depth_support[j]["valid"]])][0])
                            k_inner = [l for l in [i,j] if l!=k_support][0]
                            k2idx = {i:i_idx,j:j_idx}
                            last_delta_z, z_reliable = self._last_delta_z(
                                inference_state,
                                frame_idx,
                                k2idx[k_support],
                                k2idx[k_inner],
                                window               = 3,     # * int(round(self.fps / 20)),     # lookback length (frames)
                                max_pairs            = 3,     # max co-temporal pairs to aggregate (most recent first)
                                ema_beta             = 0.5,   # EMA smoothing for delta (recent frames weigh more)
                                strong_sigma_k_meas  = 0.5,   # reliability gate in sigmas (measurements only)
                            )
                            if z_reliable and np.abs(last_delta_z)>=0.03:
                                for overlap_el, depth_overlap_el in  zip(overlap_ccs, depth_overlap):
                                    last_delta_z = last_delta_z * inference_state["motion"]['scale_xyz'][2]
                                    if depth_overlap_el["count"]>=MIN_SIZE_ELEMENTS:
                                        delta_occ_supp = depth_support[k_support]["mean"] - depth_overlap_el["mean"]
                                        delta_ratio =   delta_occ_supp / last_delta_z
                                        eps_tolerance = 0.1
                                        if np.abs(1 -delta_ratio) <= eps_tolerance:
                                            # Cureent delta consistant with previous objs delta
                                            # oclusion is `no-support``
                                            if depth_relspread[k_support] < RELSPEAD_THD:
                                                bin_mask[k_support] = bin_mask[k_support] & (~overlap_el)
                                                self._update_object_memory(
                                                    inference_state,
                                                    frame_idx,
                                                    k2idx[k_support],
                                                    bin_mask[k_support],
                                                    new_negs_logit_val = NEW_NEG_LOGITS,
                                                )
                                        elif np.abs(delta_ratio) <= eps_tolerance:
                                            # oclusion is `support` --> full removal of `no support`
                                            k_inner_id = inference_state["obj_idx_to_id"][k2idx[k_inner]]
                                            self._set_as_unfound_in_frame(
                                                inference_state,
                                                k2idx[k_inner],
                                                frame_idx,
                                                use_obj_score_for_pix=False, # TODO check reg true
                                                reencode_memory=True,
                                                score_logits=-10
                                            )
                                            self.lost_counter[k_inner_id] = self.lost_counter.get(k_inner_id, 0) + 1
                                            last = self.confusion_last_frame.get(k_inner_id, None)
                                            # consecutive confusion counter
                                            if last is not None and frame_idx == last + 1:
                                                self.confusion_counter[k_inner_id] = self.confusion_counter.get(k_inner_id, 0) + 1
                                            else:
                                                self.confusion_counter[k_inner_id] = 1
                                            self.confusion_last_frame[k_inner_id] = frame_idx
                                self.__ious , self.__masks = self.miou_matrix_with_lidcs(inference_state, obj_locidx_2_id, frame_idx)
                    else:
                        # DO NOTHING
                        pass
                    
    def _resolve_overlappers_mix(
        self,
        inference_state,
        frame_idx,
        verbose = 2
    ):
        """
        We keep memory clean during likely confusions
        """
        # get pairing overlaps
        bboxes = inference_state['detections']["matched"]["bboxes"].get(frame_idx,{})
        n = len(bboxes)
        if n < 2:
            return
        obj_locidx_2_id = list(bboxes.keys())
        if self.iou_from_mask:
            masks = []
            for obj_id in obj_locidx_2_id:
                obj_idx = inference_state['obj_id_to_idx'][obj_id]
                mask = inference_state['output_dict_per_obj'][obj_idx]['non_cond_frame_outputs'].get(frame_idx,{}).get('pred_masks',None)
                if mask is None:
                    mask = inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'].get(frame_idx,{}).get('pred_masks',None)
                if mask is None:
                    raise Exception(f"No pred_masks found for {obj_id} @frame {frame_idx}")
                masks.append(mask[0:1])
            ious = masks_iou_matrix_torch_fast(torch.cat(masks,dim=0))
        else:
            ious = bbox_iou_numpy(np.array(list(bboxes.values())))
        
        HISTORY_SIZE = self.score_history_size
        REMOVE_SUSPECTED_LOSS = True
        merges = []
        for i in range(n):
            for j in range(i):
                    if ious[i,j]>=self.occ_iou_thd:
                        # checking who is the oldest object
                        i_id = obj_locidx_2_id[i]
                        j_id = obj_locidx_2_id[j]
                        i_idx = inference_state['obj_id_to_idx'][i_id]
                        j_idx = inference_state['obj_id_to_idx'][j_id]

                        for k_id in [i_id,j_id]:
                            # if k_id not in score_collected:
                            k_idx = inference_state['obj_id_to_idx'][k_id]
                            score_history = self.scores_history.setdefault(k_id,{})
                            first_frame =  min(inference_state['frames_tracked_per_obj'][k_idx].keys())
                            start_frame_idx = max(first_frame, frame_idx - HISTORY_SIZE + 1) # len(score_history) + frame_idx-self.object_variance_window+1
                            for past_frame in list(score_history.keys()):
                                if past_frame < start_frame_idx:
                                    score_history.pop(past_frame)
                            for past_frame in range(start_frame_idx,frame_idx+1):
                                if past_frame not in score_history:
                                    score = inference_state['output_dict_per_obj'][k_idx]['non_cond_frame_outputs'].get(past_frame,{}).get('object_score_logits',None)
                                    if score is None:
                                        score = inference_state['output_dict_per_obj'][k_idx]['cond_frame_outputs'].get(past_frame,{}).get('object_score_logits',None)
                                    if score is not None:
                                        score_history[past_frame] = score.item()
                        history_excluded_ts = [frame_idx,frame_idx-1] # TOCHECK
                        ts_score_j = np.array([self.scores_history[j_id][fidx] for fidx in self.scores_history[j_id].keys() if fidx not in history_excluded_ts])
                        ts_score_i = np.array([self.scores_history[i_id][fidx] for fidx in self.scores_history[i_id].keys() if fidx not in history_excluded_ts])
                        mean_j = ts_score_j.mean() if len(ts_score_j) > 0 else np.nan
                        mean_i =  ts_score_i.mean() if len(ts_score_i) > 0 else np.nan

                        score_j =  self.scores_history[j_id][frame_idx]
                        score_i =  self.scores_history[i_id][frame_idx]
                        
                        
                        if REMOVE_SUSPECTED_LOSS:
                            ovp_removals = []
                            if np.isfinite(mean_j) and mean_j < self.score_suspected_mean_thd and score_j < self.score_suspected_current_thd:
                                ovp_removals.append([j_id,None])
                            if np.isfinite(mean_i) and mean_i < self.score_suspected_mean_thd and score_i < self.score_suspected_current_thd:
                                if len(ovp_removals)==0:
                                    ovp_removals.append([i_id,j_id])
                                else:
                                    ovp_removals.append([i_id,None])
                            if len(ovp_removals) == 1 and ovp_removals[0][0] ==j_id:  ovp_removals[0][1] = i_id
                            for ovp_id, ref_id in ovp_removals:
                                dets   = inference_state['detections']["matched"]["bboxes"][frame_idx] # we already know it exists cause of initial len check (categories and scores or always existing counterparts)
                                dets_orig = inference_state['detections']["matched"]["bboxes_from_det"].setdefault(frame_idx, {})
                                cats   = inference_state['detections']["matched"]["categories"][frame_idx]
                                scores = inference_state['detections']["matched"]["scores"][frame_idx]
                                det_ovp = dets.pop(ovp_id,None)
                                det_ovp_orig = dets_orig.pop(ovp_id,None)
                                cat_ovp = cats.pop(ovp_id,None)
                                score_ovp = scores.pop(ovp_id,None)
                                if ref_id is not None:
                                    if ref_id not in dets:
                                        if det_ovp is not None:
                                            dets[ref_id] = det_ovp
                                            dets_orig[ref_id] = det_ovp_orig
                                            cats[ref_id] = cat_ovp
                                            scores[ref_id] = score_ovp
                                            reference_updated = True
                                        # else:
                                        #     pass
                                    else:
                                        if det_ovp is not None and score_ovp>scores[ref_id] :
                                            dets[ref_id] = det_ovp
                                            dets_orig[ref_id] = det_ovp_orig
                                            cats[ref_id] = cat_ovp
                                            scores[ref_id] = score_ovp
                                            reference_updated = True
                                merges.append((ref_id, ovp_id, frame_idx))
                            if len(ovp_removals) > 0 :
                                continue
                            


                        distinct_traj = self._check_distinct_trajectories(
                            inference_state,
                            frame_idx,
                            i_id,
                            j_id,
                            window_len                    = self.trajectory_window,
                            min_overlap_samples           = 2, # 2
                            return_kf_predicted_collision = False,
                            scale_close_by_obj_size       = True,
                            verbose                       = 2
                        )
                        age_resolution = True
                        ref_is_j = False
                        if distinct_traj:    
                            # measurement based delta-z (EMA from previous 0.3 sec)
                            USE_DEPTH_OVP = False
                            if self.use_depth and USE_DEPTH_OVP:
                                last_delta_z, z_reliable = self._last_delta_z(
                                    inference_state,
                                    frame_idx,
                                    i_idx,
                                    j_idx,
                                    window               = 3,# * int(round(self.fps / 20)),     # lookback length (frames)
                                    max_pairs            = 3,     # max co-temporal pairs to aggregate (most recent first)
                                    ema_beta             = 0.5,   # EMA smoothing for delta (recent frames weigh more)
                                    strong_sigma_k_meas  = 0.5,   # reliability gate in sigmas (measurements only)
                                )
                            # FIRST GATE : DEPTH
                            if USE_DEPTH_OVP and self.use_depth and z_reliable: # and np.abs(last_delta_z) > 0.03:
                                print(f"\n\n~~ USING DeltaZ {last_delta_z} ~~\n\n")
                                if last_delta_z > 0:
                                    ref_is_j = True
                                else:
                                    ref_is_j = False
                                age_resolution = False
                            # SECOND GATE : SCORE
                            else:

                                drop_j = score_j - mean_j
                                drop_i = score_i - mean_i 

                                # Reconstructed cutoff from the earlier resolver. If both
                                # scores qualify, retain the existing drop/gap/age rules.
                                arb_cutoff = getattr(self, "score_arbitration_current_thd", None)
                                arb_mean = getattr(self, "score_arbitration_mean_thd", 1.0)
                                suspect_i = arb_cutoff is not None and mean_i < arb_mean and score_i < arb_cutoff
                                suspect_j = arb_cutoff is not None and mean_j < arb_mean and score_j < arb_cutoff
                                if suspect_i != suspect_j:
                                    age_resolution = False
                                    ref_is_j = bool(suspect_i)
                                elif len(self.scores_history[i_id]) > len(history_excluded_ts) \
                                    and len(self.scores_history[j_id]) > len(history_excluded_ts) \
                                    and min(drop_j,drop_i) < -self.score_drop_margin:
                                    
                                    age_resolution = False
                                    print("\n\n~~~~~ DROP RES ~~~~ \n\n")
                                    if drop_i < drop_j : # i.e. i biggest neg drop
                                        ref_is_j = True
                                    else:
                                        ref_is_j = False

                                elif np.abs(score_i - score_j) >= self.score_gap_margin:
                                    age_resolution = False
                                    if score_i < score_j:
                                        ref_is_j = True
                                    else:
                                        ref_is_j = False
                                
                                
                        # THIRD GATE : AGE
                        if age_resolution:
                            i_first_frame = min(inference_state['frames_tracked_per_obj'][i_idx].keys())
                            j_first_frame = min(inference_state['frames_tracked_per_obj'][j_idx].keys())
                            if i_first_frame < j_first_frame:
                                ref_is_j = False
                            else:
                                ref_is_j = True

                        if not ref_is_j:
                            ref_idx = i_idx
                            ref_id = i_id
                            ovp_idx = j_idx
                            ovp_id = j_id
                        else:
                            ref_idx = j_idx
                            ref_id = j_id
                            ovp_idx = i_idx
                            ovp_id = i_id
                        # detections containers merging
                        dets   = inference_state['detections']["matched"]["bboxes"][frame_idx] # we already know it exists cause of initial len check (categories and scores or always existing counterparts)
                        dets_orig = inference_state['detections']["matched"]["bboxes_from_det"].setdefault(frame_idx, {})
                        cats   = inference_state['detections']["matched"]["categories"][frame_idx]
                        scores = inference_state['detections']["matched"]["scores"][frame_idx]
                        det_ovp = dets.pop(ovp_id,None)
                        det_ovp_orig = dets_orig.pop(ovp_id,None)
                        cat_ovp = cats.pop(ovp_id,None)
                        score_ovp = scores.pop(ovp_id,None)
                        reference_updated = False
                        if ref_id not in dets:
                            if det_ovp is not None:
                                dets[ref_id] = det_ovp
                                dets_orig[ref_id] = det_ovp_orig
                                cats[ref_id] = cat_ovp
                                scores[ref_id] = score_ovp
                                reference_updated = True
                            # else:
                            #     pass
                        else:
                            if det_ovp is not None and score_ovp>scores[ref_id] :
                                dets[ref_id] = det_ovp
                                dets_orig[ref_id] = det_ovp_orig
                                cats[ref_id] = cat_ovp
                                scores[ref_id] = score_ovp
                                reference_updated = True
                        merges.append((ref_id, ovp_id, frame_idx))
                        if verbose > 1:
                            print(f'\nOVERLAPING : cleaned {ref_id}<--{ovp_id} @{frame_idx}')
        # overlappers removal 
        # we do these all at once at the end to ensure no mistmatche with the object indices (which get updated after this) and the loop indices
        rmvd = []
        
        for ref_id, ovp_id, frame_idx in merges:
            if ovp_id not in rmvd:
                ovp_idx = inference_state['obj_id_to_idx'][ovp_id]
                # self.remove_object(inference_state, ovp_id, strict=True, need_output=False)  # this remove the object and update dictionaries indexing as needed
                self._set_as_unfound_in_frame(
                    inference_state,
                    ovp_idx,
                    frame_idx,
                    use_obj_score_for_pix=False, # TODO check reg true
                    reencode_memory=True,
                    score_logits=-10
                )
                self.lost_counter[ovp_id] = self.lost_counter.get(ovp_id, 0) + 1
                last = self.confusion_last_frame.get(ovp_id, None)
                # consecutive confusion counter
                if last is not None and frame_idx == last + 1:
                    self.confusion_counter[ovp_id] = self.confusion_counter.get(ovp_id, 0) + 1
                else:
                    self.confusion_counter[ovp_id] = 1
                self.confusion_last_frame[ovp_id] = frame_idx
                inference_state['occ_merged_objects']['merged_obj_id_2_reference_obj_id'][ovp_id] = ref_id
                inference_state['occ_merged_objects']['merged_obj_id_2_merging_frame_idx'][ovp_id] = frame_idx
                rmvd.append(ovp_id)

    def _check_distinct_trajectories(
        self,
        inference_state,
        frame_idx: int,
        obj_id_a,
        obj_id_b,
        window_len: int = 12,
        min_overlap_samples : int = 4,
        return_kf_predicted_collision: bool = False,
        scale_close_by_obj_size: bool = True,
        verbose: int = 2,
    ):
        """
        Mahalanobis-based decision on whether two overlapping objects followed
        clearly distinct 2D trajectories that converged (collision) vs. being a duplicate.
        Expects motion['positions_xyz'][obj_id] to be a dict keyed by frame_idx
        -> np.array([x,y,z]) with normalized coordinates. Z is ignored.
        Returns:
            bool                                                   # distinct trajectories?
            (bool, bool) if return_kf_predicted_collision == True  # (distinct, kf_predicted_collision)
        """
        import numpy as np, math

        # ----------------------- configuration & thresholds -----------------------
        video_w = float(inference_state.get("video_width", 1920))
        video_h = float(inference_state.get("video_height", 1080))
        motion = inference_state.setdefault('motion', {})
        scale_xy = np.asarray(motion.get('scale_xyz', np.array([video_w, video_h, 1.0], np.float32))[:2], np.float32)

        # Mahalanobis chi-square thresholds (2 dof)
        chi2_close_threshold = float(getattr(self, 'traj_chi2_close_thd', 5.991))  # ~95%
        chi2_far_threshold   = float(getattr(self, 'traj_chi2_far_thd',   9.210))  # ~99%
        approach_ratio_threshold = float(getattr(self, 'traj_approach_ratio_thd', 2.5))

        # duplicate guard in chi-square space -> MAHALANOBIS 
        duplicate_p80_threshold    = float(getattr(self, 'traj_duplicate_p80_chi2', 6.0))
        duplicate_median_threshold = float(getattr(self, 'traj_duplicate_median_chi2', 1.5))

        # Euclidean size-aware closeness -> optional TODO: switch to always on??
        base_close_distance_norm = float(getattr(self, 'traj_close_distance', 0.015))
        enable_size_close_gate   = bool(scale_close_by_obj_size and getattr(self, 'traj_enable_size_close_gate', True))
        close_size_coeff         = float(getattr(self, 'traj_close_size_coeff', 0.5))   # fraction of avg bbox diagonal
        close_size_floor         = float(getattr(self, 'traj_close_size_floor', base_close_distance_norm))

        # static-both veto (fallback to age rule)
        min_speed_norm            = float(getattr(self, 'traj_min_speed_norm', 0.0015))
        static_speed_threshold    = float(getattr(self, 'traj_static_speed_norm', min_speed_norm))
        static_fraction_threshold = float(getattr(self, 'traj_static_fraction_thd', 0.85))

        # predictive (optional return flag)
        use_kf_predictive         = bool(getattr(self, 'traj_use_kf_predictive_check', True)) # 

        # numerical floor for variances
        variance_floor = float(getattr(self, 'traj_variance_floor', 1e-6))

        # ----------------------- time window -----------------------
        t_start = max(0, frame_idx - window_len)
        t_end   = frame_idx - 1
        if t_end <= t_start:
            return (False, False) if return_kf_predicted_collision else False

        time_indices_full = list(range(t_start, t_end + 1))
        num_full = len(time_indices_full)

        telemetry = motion.get('telemetry', {})
        detections_bboxes = inference_state.get('detections', {}).get('matched', {}).get('bboxes', {})
        positions_xyz = motion.get('positions_xyz', {})  # dict[obj_id][frame_idx] -> np.array([x,y,z])

        # ----------------------- helperz -----------------------
        def _xy_from_sources(t, obj_id):
            """
            Prefer motion['positions_xyz'][obj_id][t] (measurement dict).
            Fallback to telemetry post-state, then telemetry meas, then bbox centroid.
            All are normalized to [0..1].
            """
            pos_dict = positions_xyz.get(obj_id, None)
            if pos_dict is not None:
                p = pos_dict.get(t, None)
                if p is not None:
                    x, y = float(p[0]), float(p[1])
                    if math.isfinite(x) and math.isfinite(y):
                        return x, y

            tf = telemetry.get(t, {}).get(obj_id, None)
            if tf is not None:
                state_post = tf.get('state_post_xyzv', None)
                if state_post and len(state_post) >= 2:
                    x, y = float(state_post[0]), float(state_post[1])
                    if math.isfinite(x) and math.isfinite(y):
                        return x, y
                meas = tf.get('meas_xyz', None)
                if meas and len(meas) >= 2:
                    x, y = float(meas[0]), float(meas[1])
                    if math.isfinite(x) and math.isfinite(y):
                        return x, y

            bb = detections_bboxes.get(t, {}).get(obj_id, None)
            if bb is not None:
                x1, y1, x2, y2 = [float(v) for v in bb]
                cx = (x1 + x2) / (2.0 * max(1.0, scale_xy[0]))
                cy = (y1 + y2) / (2.0 * max(1.0, scale_xy[1]))
                if math.isfinite(cx) and math.isfinite(cy):
                    return cx, cy
            return float('nan'), float('nan')

        def _bbox_diagonal_norm(t, obj_id):
            """Normalized bbox diagonal length."""
            bb = detections_bboxes.get(t, {}).get(obj_id, None)
            if bb is None:
                return float('nan')
            x1, y1, x2, y2 = [float(v) for v in bb]
            w = (x2 - x1) / max(1.0, scale_xy[0])
            h = (y2 - y1) / max(1.0, scale_xy[1])
            if not (math.isfinite(w) and math.isfinite(h)):
                return float('nan')
            return float(math.sqrt(max(0.0, w*w + h*h)))

        def _interp_internal(arr):
            """Linear interpolation for internal NaNs only; leaves leading/trailing NaNs."""
            arr = np.asarray(arr, np.float32).copy()
            idx = np.arange(arr.size, dtype=np.float32)
            valid = np.isfinite(arr)
            if valid.sum() >= 2:
                first, last = np.where(valid)[0][[0, -1]]
                interior = (~valid)
                interior[:first] = False
                interior[last+1:] = False
                if interior.any():
                    arr[interior] = np.interp(idx[interior], idx[valid], arr[valid])
            return arr

        def _post_variance_xy(t, obj_id):
            """
            Return (var_x, var_y) at frame t for obj_id from KF post-state covariance if available,
            else from predicted sigmas, else fallback to a small floor.
            """
            tf = telemetry.get(t, {}).get(obj_id, None)
            if tf is not None:
                P_post_diag = tf.get('P_post_diag', None)
                if P_post_diag and len(P_post_diag) >= 2:
                    vx = float(P_post_diag[0]); vy = float(P_post_diag[1])
                    if math.isfinite(vx) and math.isfinite(vy):
                        vx = max(vx, variance_floor)
                        vy = max(vy, variance_floor)
                        return vx, vy

            pred_sigma_xy = motion.get('pred_sigma_xy', {})
            sigs = pred_sigma_xy.get(obj_id, None)
            if sigs is not None and len(sigs) == 2:
                vx = max(float(sigs[0]) ** 2, variance_floor)
                vy = max(float(sigs[1]) ** 2, variance_floor)
                return vx, vy

            sigma_meas_xy = float(getattr(self, 'sigma_meas_xy', 0.005))
            return max(sigma_meas_xy**2, variance_floor), max(sigma_meas_xy**2, variance_floor)

        # ----------------------- gathering aligned XY series ---------------------------
        pos_a_x = np.full(num_full, np.nan, np.float32); pos_a_y = np.full(num_full, np.nan, np.float32)
        pos_b_x = np.full(num_full, np.nan, np.float32); pos_b_y = np.full(num_full, np.nan, np.float32)
        for k, t in enumerate(time_indices_full):
            pos_a_x[k], pos_a_y[k] = _xy_from_sources(t, obj_id_a)
            pos_b_x[k], pos_b_y[k] = _xy_from_sources(t, obj_id_b)

        both_known_mask = np.isfinite(pos_a_x) & np.isfinite(pos_a_y) & np.isfinite(pos_b_x) & np.isfinite(pos_b_y)
        if not both_known_mask.any():
            return (False, False) if return_kf_predicted_collision else False

        first_both_index = int(np.where(both_known_mask)[0][0])

        pos_a_x = pos_a_x[first_both_index:]; pos_a_y = pos_a_y[first_both_index:]
        pos_b_x = pos_b_x[first_both_index:]; pos_b_y = pos_b_y[first_both_index:]
        time_indices_eff = time_indices_full[first_both_index:]
        if pos_a_x.size < min_overlap_samples:
            return (False, False) if return_kf_predicted_collision else False

        pos_a_x = _interp_internal(pos_a_x); pos_a_y = _interp_internal(pos_a_y)
        pos_b_x = _interp_internal(pos_b_x); pos_b_y = _interp_internal(pos_b_y)

        valid_pair_mask = np.isfinite(pos_a_x) & np.isfinite(pos_a_y) & np.isfinite(pos_b_x) & np.isfinite(pos_b_y)
        if valid_pair_mask.sum() < min_overlap_samples:
            return (False, False) if return_kf_predicted_collision else False

        pos_a_x = pos_a_x[valid_pair_mask]; pos_a_y = pos_a_y[valid_pair_mask]
        pos_b_x = pos_b_x[valid_pair_mask]; pos_b_y = pos_b_y[valid_pair_mask]
        time_indices_eff = [t for (t, v) in zip(time_indices_eff, valid_pair_mask) if v]

        num_samples = pos_a_x.size
        if num_samples < min_overlap_samples:
            return (False, False) if return_kf_predicted_collision else False

        # ----------------------- per-frame Mahalanobis d^2 --------------------------
        delta_x = (pos_a_x - pos_b_x).astype(np.float32)
        delta_y = (pos_a_y - pos_b_y).astype(np.float32)

        variance_a_x = np.empty(num_samples, np.float32); variance_a_y = np.empty(num_samples, np.float32)
        variance_b_x = np.empty(num_samples, np.float32); variance_b_y = np.empty(num_samples, np.float32)
        for k, t in enumerate(time_indices_eff):
            va_x, va_y = _post_variance_xy(t, obj_id_a)
            vb_x, vb_y = _post_variance_xy(t, obj_id_b)
            variance_a_x[k], variance_a_y[k] = va_x, va_y
            variance_b_x[k], variance_b_y[k] = vb_x, vb_y

        combined_variance_x = np.maximum(variance_a_x + variance_b_x, variance_floor)
        combined_variance_y = np.maximum(variance_a_y + variance_b_y, variance_floor)

        mahalanobis_d2_series = (delta_x * delta_x) / combined_variance_x + (delta_y * delta_y) / combined_variance_y

        # ----------------------- duplicate guard (Mahalanobis) ----------------------
        d2_p80    = float(np.nanpercentile(mahalanobis_d2_series, 80.0))
        d2_median = float(np.nanmedian(mahalanobis_d2_series))
        if (d2_p80 <= duplicate_p80_threshold) and (d2_median <= duplicate_median_threshold):
            if verbose > 2:
                print(f"[distinct_traj] duplicate guard fired: p80(d2)={d2_p80:.3f}, median(d2)={d2_median:.3f}")
            return (False, False) if return_kf_predicted_collision else False

        # ----------------------- pre vs now (Mahalanobis) ---------------------------
        split_index = max(1, int(0.6 * num_samples))  # first 60% is "pre"
        pre_median_d2 = float(np.nanmedian(mahalanobis_d2_series[:split_index]))
        last_d2       = float(mahalanobis_d2_series[-1])
        approach_ratio_d2 = pre_median_d2 / max(1e-9, last_d2)

        close_now_mahal        = (last_d2 <= chi2_close_threshold)
        separate_before_mahal  = (pre_median_d2 >= chi2_far_threshold)
        strong_approach_mahal  = (approach_ratio_d2 >= approach_ratio_threshold)

        # ----------------------- size-aware Euclidean close gate ----------
        euclidean_distance_series = np.sqrt(delta_x * delta_x + delta_y * delta_y).astype(np.float32)
        last_euclidean = float(euclidean_distance_series[-1])
        if enable_size_close_gate:
            tail_start = max(0, int(round(0.6 * len(time_indices_eff))))
            diagonals_a = [ _bbox_diagonal_norm(t, obj_id_a) for t in time_indices_eff[tail_start:] ]
            diagonals_b = [ _bbox_diagonal_norm(t, obj_id_b) for t in time_indices_eff[tail_start:] ]
            mean_diag_a = float(np.nanmean(diagonals_a)) if np.isfinite(diagonals_a).any() else float('nan')
            mean_diag_b = float(np.nanmean(diagonals_b)) if np.isfinite(diagonals_b).any() else float('nan')
            avg_diag_norm = float(np.nanmean([mean_diag_a, mean_diag_b])) if any(np.isfinite([mean_diag_a, mean_diag_b])) else float('nan')
            if math.isfinite(avg_diag_norm):
                close_distance_norm_effective = max(base_close_distance_norm, close_size_coeff * avg_diag_norm, close_size_floor)
            else:
                close_distance_norm_effective = base_close_distance_norm
        else:
            close_distance_norm_effective = base_close_distance_norm

        # # few point cases
        if num_samples <= 3:
            # --- strict small-sample logic 
            pre_d2  = float(mahalanobis_d2_series[0])
            last_d2 = float(np.median(mahalanobis_d2_series[-2:])) if num_samples == 3 else float(mahalanobis_d2_series[-1])
            ratio   = pre_d2 / max(1e-9, last_d2)

            close_now_mahal  = (last_d2 <= chi2_close_threshold * 0.85)    
            separate_before  = (pre_d2  >= chi2_far_threshold   * 1.15)    
            strong_approach  = (ratio   >= max(approach_ratio_threshold, 3)) 

            # Size gate: use last min(2, n) frames
            last_euclid_stat = float(np.median(euclidean_distance_series[-min(2, num_samples):]))
            close_now_euclid = (last_euclid_stat <= close_distance_norm_effective * 0.9)

            # Duplicate guard: avoiding percentiles on tiny n
            if (np.max(mahalanobis_d2_series) <= duplicate_p80_threshold and
                np.mean(mahalanobis_d2_series) <= duplicate_median_threshold):
                return (False, False) if return_kf_predicted_collision else False

            # Static-both veto: disable for n<=3 OR require very small total displacement
            distinct = bool(close_now_mahal and separate_before and strong_approach and close_now_euclid)

            # with prediction
            if return_kf_predicted_collision and use_kf_predictive:
                # TODO predictive checks
                pass
            return (distinct, kf_predicted_collision) if return_kf_predicted_collision else distinct

        elif num_samples == 4:
            # --- hybrid tweaks while keeping the main pipeline ---
            # split explicit (2 pre, 2 now) and smooth "last"
            split_index = 2
            pre_median_d2 = float(np.median(mahalanobis_d2_series[:split_index]))
            last_d2       = float(np.median(mahalanobis_d2_series[-2:]))  # less jittery than last sample
            approach_ratio_d2 = pre_median_d2 / max(1e-9, last_d2)

            # tightening thresholds to offset the small window
            close_now_mahal       = (last_d2 <= chi2_close_threshold * 0.9)
            separate_before_mahal = (pre_median_d2 >= chi2_far_threshold * 1.05)
            strong_approach_mahal = (approach_ratio_d2 >= max(approach_ratio_threshold, 2.8))

            # Duplicate guard
            d2_max, d2_mean = float(np.max(mahalanobis_d2_series)), float(np.mean(mahalanobis_d2_series))
            if (d2_max <= duplicate_p80_threshold) and (d2_mean <= duplicate_median_threshold):
                return (False, False) if return_kf_predicted_collision else False

            # size-aware Euclid: median of last 2
            last_euclidean = float(np.median(euclidean_distance_series[-2:]))
            close_now_euclid = (last_euclidean <= close_distance_norm_effective)

            # Static-both veto: require len(speed)>=3; with n=4 you have 3 diffs --> OK
            # keeping existing veto
            distinct = bool(close_now_mahal and separate_before_mahal and strong_approach_mahal and close_now_euclid)
            if return_kf_predicted_collision and use_kf_predictive:
                # TODO predictive checks
                pass
            return (distinct, kf_predicted_collision) if return_kf_predicted_collision else distinct

        # else: fall through to original logic  (n>=5)


        # normal case
        close_now_euclid = (last_euclidean <= close_distance_norm_effective)

        # ----------------------- static-both veto ----------------------------------
        velocity_a = np.stack([np.diff(pos_a_x), np.diff(pos_a_y)], axis=1)
        velocity_b = np.stack([np.diff(pos_b_x), np.diff(pos_b_y)], axis=1)
        speed_a = np.linalg.norm(velocity_a, axis=1) if velocity_a.size else np.array([], np.float32)
        speed_b = np.linalg.norm(velocity_b, axis=1) if velocity_b.size else np.array([], np.float32)

        if (speed_a.size > 0) and (speed_b.size > 0):
            slow_fraction_a = float((speed_a <= static_speed_threshold).mean())
            slow_fraction_b = float((speed_b <= static_speed_threshold).mean())
            if (slow_fraction_a >= static_fraction_threshold) and (slow_fraction_b >= static_fraction_threshold):
                if verbose > 2:
                    print(f"[distinct_traj] both nearly static (slow_a={slow_fraction_a:.2f}, slow_b={slow_fraction_b:.2f}) --> non-distinct")
                return (False, False) if return_kf_predicted_collision else False

        # ----------------------- final decision ------------------------------------
        # Mahalanobis (whitened) evidence is primary; Euclidean close gate is a safety complement.
        distinct = bool(close_now_mahal and separate_before_mahal and strong_approach_mahal and close_now_euclid)

        # ----------------------- optional KF predictive check ----------------------
        kf_predicted_collision = False
        if return_kf_predicted_collision and use_kf_predictive:
            pred_positions = motion.get('pred_xyz', {})
            pred_ok_xy = motion.get('pred_ok_xy', {})
            pred_a = pred_positions.get(obj_id_a, [np.nan, np.nan, np.nan])
            pred_b = pred_positions.get(obj_id_b, [np.nan, np.nan, np.nan])
            if pred_ok_xy.get(obj_id_a, False) and pred_ok_xy.get(obj_id_b, False):
                dx = float(pred_a[0]) - float(pred_b[0])
                dy = float(pred_a[1]) - float(pred_b[1])
                predicted_euclidean = math.sqrt(dx*dx + dy*dy)
                predicted_close_threshold = max(base_close_distance_norm * 1.2, close_distance_norm_effective * 1.2)
                kf_predicted_collision = bool(math.isfinite(predicted_euclidean) and (predicted_euclidean <= predicted_close_threshold))
            else:
                kf_predicted_collision = False

        if verbose > 3:
            print(
                f"[distinct_traj:Maha] n={num_samples} "
                f"last_d2={last_d2:.3f} pre_med_d2={pre_median_d2:.3f} "
                f"ratio_d2={approach_ratio_d2:.2f} close_now={close_now_mahal} "
                f"sep_before={separate_before_mahal} euclid_close={close_now_euclid}"
                + (f" kf_pred={kf_predicted_collision}" if return_kf_predicted_collision else "")
            )

        if return_kf_predicted_collision:
            return distinct, kf_predicted_collision
        return distinct

    def _last_delta_z(
        self,
        inference_state,
        frame_idx: int,
        obj_idx_a: int,
        obj_idx_b: int,
        window: int = 6,                # lookback length (frames)
        max_pairs: int = 3,             # max co-temporal pairs to aggregate (most recent first)
        ema_beta: float = 0.6,          # EMA smoothing for delta (recent frames weigh more)
        strong_sigma_k_meas: float = 3.5,  # reliability gate in sigmas (measurements only)
        use_kf_fallback: bool = False,  # keep OFF: KF-Z not trusted here
        strong_sigma_k_kf: float = 6.0, # only used if KF enabled
    ):
        """
        Return (delta_ema, is_reliable), with:
        delta_ema = EMA over recent co-temporal deltas dz = z_a(t) - z_b(t) in normalized units.
        Positive delta_ema --> obj_a is farther than obj_b.
        is_reliable        -->True only when |delta_ema| clearly exceeds noise.
        - Sigma is max(empirical MAD-sima over gathered dz, pair floor from meas_rz).
        """
        import math
        import numpy as np

        obj_id_a = inference_state['obj_idx_to_id'][obj_idx_a]
        obj_id_b = inference_state['obj_idx_to_id'][obj_idx_b]
        motion   = inference_state['motion']
        telemetry = motion['telemetry']

        # ---------- gathering co-temporal measurement pairs (most recent first) ----------
        dz_samples = []         # list[float], dz = z_a(t) - z_b(t)
        t_start = max(0, frame_idx - window)
        for prev_frame_idx in range(frame_idx - 1, t_start - 1, -1):
            za = float(telemetry.get(prev_frame_idx, {}).get(obj_id_a,{'meas_xyz':[np.nan]})['meas_xyz'][-1])
            zb = float(telemetry.get(prev_frame_idx, {}).get(obj_id_b,{'meas_xyz':[np.nan]})['meas_xyz'][-1])
            if np.isfinite(za) and np.isfinite(zb):
                dz_samples.append(za - zb)
                if len(dz_samples) >= max_pairs:
                    break

        if len(dz_samples) == 0:
            # strict KF fallback
            if use_kf_fallback:
                pred_ok_z  = motion['pred_ok_z']
                if pred_ok_z.get(obj_id_a, False) and pred_ok_z.get(obj_id_b, False):
                    pred_xyz   = motion['pred_xyz']
                    pred_sigma = motion['pred_sigma_z']
                    za_kf = float(pred_xyz[obj_id_a][2]); zb_kf = float(pred_xyz[obj_id_b][2])
                    if math.isfinite(za_kf) and math.isfinite(zb_kf):
                        sigma_kf = float((pred_sigma[obj_id_a]**2 + pred_sigma[obj_id_b]**2) ** 0.5)
                        delta_kf = za_kf - zb_kf
                        if abs(delta_kf) >= strong_sigma_k_kf * sigma_kf:
                            return float(delta_kf), True
            return float('nan'), False

        # ---------- EMA of co-temporal delta-z --> more weight to recent ----------
        # Processing in reverse-chronological order
        beta = float(ema_beta)
        delta_ema = float(dz_samples[0])
        for dz in dz_samples[1:]:
            delta_ema = beta * float(dz) + (1.0 - beta) * delta_ema

        # ---------- sigma estimate: empirical spread ∨ per-object noise floor ----------
        # Empirical sigma from samples: MAD-sigma (or 2-sample surrogate).
        if len(dz_samples) >= 3:
            mu_med = float(np.median(np.asarray(dz_samples, np.float32)))
            mad    = float(np.median(np.abs(np.asarray(dz_samples, np.float32) - mu_med)))
            sigma_emp = 1.4826 * mad
        elif len(dz_samples) == 2:
            sigma_emp = abs(dz_samples[0] - dz_samples[1]) / math.sqrt(2.0)
        else:
            sigma_emp = 0.0  # single sample --> rely on floor below

        # Pairwise floor from per-object EMA of r_z (independent noises).
        rz_a = float(motion['meas_rz'][obj_id_a])
        rz_b = float(motion['meas_rz'][obj_id_b])
        sigma_pair_floor = math.sqrt(max(1e-12, rz_a*rz_a + rz_b*rz_b))

        sigma_effective = max(float(sigma_emp), float(sigma_pair_floor))
        print(f"\nSIGMA EFF {sigma_effective:.3f} | DELTA {delta_ema:.3f}")

        # ---------- reliability decision ----------
        is_reliable = (np.abs(delta_ema) >= strong_sigma_k_meas * sigma_effective)

        return float(delta_ema), bool(is_reliable)
