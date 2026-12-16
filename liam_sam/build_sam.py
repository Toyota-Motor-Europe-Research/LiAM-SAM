# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional, Union
import inspect
import importlib
import importlib.resources as ir
import logging

import torch
from hydra import compose, initialize_config_dir, initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
import yaml

import liam_sam

HF_MODEL_ID_TO_FILENAMES = {'facebook/sam2-hiera-tiny': ('configs/sam2/sam2_hiera_t.yaml', 'sam2_hiera_tiny.pt'), 'facebook/sam2-hiera-small': ('configs/sam2/sam2_hiera_s.yaml', 'sam2_hiera_small.pt'), 'facebook/sam2-hiera-base-plus': ('configs/sam2/sam2_hiera_b+.yaml', 'sam2_hiera_base_plus.pt'), 'facebook/sam2-hiera-large': ('configs/sam2/sam2_hiera_l.yaml', 'sam2_hiera_large.pt'), 'facebook/sam2.1-hiera-tiny': ('configs/sam2.1/sam2.1_hiera_t.yaml', 'sam2.1_hiera_tiny.pt'), 'facebook/sam2.1-hiera-small': ('configs/sam2.1/sam2.1_hiera_s.yaml', 'sam2.1_hiera_small.pt'), 'facebook/sam2.1-hiera-base-plus': ('configs/sam2.1/sam2.1_hiera_b+.yaml', 'sam2.1_hiera_base_plus.pt'), 'facebook/sam2.1-hiera-large': ('configs/sam2.1/sam2.1_hiera_l.yaml', 'sam2.1_hiera_large.pt')}

TRACKER_CONSTRUCTOR_KEYS = frozenset({
    'add_all_frames_to_correct_as_cond',
    'add_tpos_enc_to_obj_ptrs',
    'backbone_stride',
    'binarize_mask_from_pts_for_mem_enc',
    'bleeding_iou_thd',
    'ca_mem_pruning_keep_neg_obj',
    'ca_mem_spatial_pruning',
    'clear_non_cond_mem_around_input',
    'clear_old_state',
    'cmem_max_frame_in_att',
    'cmem_update_freq',
    'cmem_update_iou_thd',
    'cmem_update_match_thd',
    'compile_image_encoder',
    'conf_thd_new_tracker',
    'cos_adative_decay',
    'cos_pruning',
    'cos_thd',
    'cos_thd_adaptive',
    'debug',
    'depth_bg_dilate',
    'depth_coherence_thd',
    'depth_mask_erosion',
    'depth_max_iou_trust',
    'depth_scale_beta',
    'detector',
    'detector_conf_thd',
    'directly_add_no_mem_embed',
    'distractor_aware_pruning',
    'distractor_dil_size',
    'distractor_logit_thd',
    'drop_exited',
    'fill_hole_area',
    'fixed_no_obj_ptr',
    'fn_res_score_thd',
    'fps',
    'image_encoder',
    'image_size',
    'image_size_detector',
    'iou_from_mask',
    'iou_prediction_use_sigmoid',
    'iou_thd_contrastive_nt',
    'iou_thd_det2track_match',
    'iou_thd_det_nms',
    'iou_thd_init_dupplicate',
    'iou_thd_new_tracker',
    'keep_det_boxes',
    'keep_lowres_pred',
    'lost_score_thd',
    'max_active_tracking',
    'max_confusion_before_droping',
    'max_contrastive_obj',
    'max_num_lost_frame',
    'max_obj_ptrs_in_encoder',
    'max_obj_track',
    'memory_attention',
    'memory_encoder',
    'memory_temporal_stride_for_eval',
    'min_depth_pixels',
    'motion_filter_type',
    'motion_trust_2d_thd',
    'motion_trust_z_thd',
    'multi_det_filter_tol',
    'multimask_max_pt_num',
    'multimask_min_pt_num',
    'multimask_output_for_tracking',
    'multimask_output_in_sam',
    'neg_object_dil_size',
    'no_init_from_uncertainty',
    'no_obj_embed_spatial',
    'non_overlap_masks',
    'non_overlap_masks_for_mem_enc',
    'num_maskmem',
    'occ_iou_thd',
    'occ_q_inflate',
    'occ_tau_v',
    'occlusion_manager',
    'only_obj_ptrs_in_the_past_for_eval',
    'pred_obj_scores',
    'pred_obj_scores_mlp',
    'proj_tpos_enc_in_obj_ptrs',
    'prune_distracless_frame',
    'prune_lost_frames',
    'pruning_mask_dil_size',
    'rz_beta',
    'rz_c',
    'rz_max',
    'rz_min',
    'rz_trim',
    'score_history_size',
    'score_suspected_mean_thd',
    'score_suspected_current_thd',
    'score_drop_margin',
    'score_gap_margin',
    'trajectory_window',
    'score_arbitration_current_thd',
    'score_arbitration_mean_thd',
    'traj_chi2_close_thd',
    'sam_mask_decoder_extra_args',
    'sigma_a_xy',
    'sigma_a_z',
    'sigma_meas_xy',
    'sigma_meas_z',
    'sigmoid_bias_for_mem_enc',
    'sigmoid_scale_for_mem_enc',
    'soft_no_obj_ptr',
    'static_camera',
    'store_lowres_pred_as_bool',
    'subobj_score_thd',
    'supports_sep_sigma',
    'tracked_classes',
    'uncertainty_classes',
    'use_depth',
    'use_high_res_features_in_sam',
    'use_mask_input_as_output_without_sam',
    'use_mlp_for_obj_ptr_proj',
    'use_multimask_token_for_obj_ptr',
    'use_obj_ptrs_in_encoder',
    'use_signed_tpos_enc_to_obj_ptrs',
})


def _validate_fps(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
        raise ValueError("fps must be a finite positive number")


def build_liam(
    # SAM2
    config_file              , 
    ckpt_path                = None,
    # GENREAL
    iou_thd_det2track_match  = 0.3,  # HIGHER -> MORE CONSERVATIVE threshold under which we don't consider track/det overlapp as potential map
    max_num_lost_frame       = 25, # stop object tracking if lost for more than that
    lost_score_thd           = 0.0,
    fn_res_score_thd         = None,
    max_obj_track            = None, # an absolute limit of number of object to track (oldest lost object are accordingly removed)
    max_active_tracking      = None, # a limit of object to track per step (alternate lost obj search accordingly then)
    # DETECTOR
    detector                 = None, # can be set manually later
    image_size_detector      = 1120,
    detector_conf_thd        = 0.3,
    multi_det_filter_tol     = 1.0, # strict duplicates removal: cKDTree query tolerance to consider an object the same
    iou_thd_det_nms          = 0.9, # looser NMS
    tracked_classes          = None, # e.g. [0] ; if none track all objects found by detector
    # CTI (TRACKER INITIALIZER)
    iou_thd_contrastive_nt   = None,
    conf_thd_new_tracker     = None,
    iou_thd_new_tracker      = None, # LOWER  -> MORE CONSERVATIVE occlusion threshold above which we don't initiate trackers (clear shots")
    iou_thd_init_dupplicate  = None,
    subobj_score_thd         = None,
    uncertainty_classes      = None, # [4,6]
    no_init_from_uncertainty = True, # used only if uncertainty_classes not empty
    # ACM (CONDITIONAL MEMORY UPDATE)
    cmem_update_freq         = None,
    cmem_max_frame_in_att    = 3,
    cmem_update_iou_thd      = None, # LOWER -> MORE CONSERVATIVE occlusion threshold above which we don't consider new result for com_mem update
    # DEMO
    occ_iou_thd              = 0.8, 
    bleeding_iou_thd         = 0.05,
    depth_coherence_thd      = 0.6,
    depth_max_iou_trust      = 0.45,
    supports_sep_sigma       = 0.5,
    occlusion_manager        = None, # def to mix for LiAM simple otherwise
    use_LiAM                 = False,
    use_depth                = False, # if false and use_LiAM True then Mo only
    depth_module             = None,
    # BATCHING AND PRUNING
    ca_mem_spatial_pruning      = False, 
    pruning_mask_dil_size       = None,
    ca_mem_pruning_keep_neg_obj = False,
    neg_object_dil_size         = None,
    distractor_aware_pruning    = False,
    distractor_dil_size         = None,
    distractor_logit_thd        = 0.0,
    prune_lost_frames           = False,
    prune_distracless_frame     = False,
    cos_pruning                 = False, # SASP
    cos_thd                     = 0.45,
    cos_thd_adaptive            = False,
    cos_adative_decay           = 0.95,
    max_contrastive_obj         = None,
    # PERFORMANCES
    apply_postprocessing     = True,
    fill_hole_area           = 8,
    vos_optimized            = True, 
    device                   = "cuda",
    clear_old_state          = True, # for better memor management : reduce inference_state by x50 ()
    keep_lowres_pred         = True, # to not clear them when clearing old state
    store_lowres_pred_as_bool= False,# when clear_old_state and keep_lowres_pred  WARNING : lower final mask quality / only used if clear_old_state
    # MISC
    mode                     = "eval",
    hydra_overrides_extra    = None,
    **kwargs,
):
    unknown = set(kwargs) - TRACKER_CONSTRUCTOR_KEYS
    if unknown:
        raise ValueError(f"Unknown tracker option(s): {sorted(unknown)}")
    if "fps" in kwargs:
        _validate_fps(kwargs["fps"])
    from liam_sam.liam_sam_base import configure_inference_device
    configure_inference_device(device)
    config_dir = str(Path(__file__).absolute().parent)
    # config_dir =  str(Path('liam_sam/liam_sam').absolute()) #str(Path(f'liam_sam/{config_file}').absolute().parent.parent) # str(Path(__file__).resolve().parent / "configs")
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        GlobalHydra.instance().clear()
        initialize_config_module("liam_sam", version_base="1.2")

    if depth_module is not None or use_LiAM:
        hydra_overrides = [
            "++model._target_=liam_sam.liam_sam.LiAMSAM",
        ]
    elif ca_mem_spatial_pruning:
        hydra_overrides = [
            "++model._target_=liam_sam.liam_sam_pruning.LiAMSAM_Pruning",
        ]
        if occlusion_manager == "iou_mix":
            print("\nWARNING : motion-grounded resolver [iou_mix] only available with use_LiAM")
            print("              using age-based resolver instead ")
    else:  
        hydra_overrides = [
            "++model._target_=liam_sam.liam_sam_base.LiAMSAM_Base",
        ]
        if occlusion_manager == "iou_mix":
            print("\nWARNING : motion-grounded resolver [iou_mix] only available with use_LiAM")
            print("              using age-based resolver instead ")

    if vos_optimized:
        logging.debug('vos_optimized has no effect on the tracker')
    # if vos_optimized:
    #     if torch.cuda.get_device_properties(0).major < 8:
    #         print('\n\nWARNING : gpu architecture not compatible for efficient compilation')
    #         print('          sam2 wont be compiled will be used\n\n')
    #     else:
    #         if compile_im_enc_only:
    #             hydra_overrides = [
    #                 "++model._target_=liam_sam.liam_sam_base.LiAMSAM_Base",
    #                 "++model.compile_image_encoder=True",  # Let sam2_base handle this
    #             ]

    #         else:
    #             hydra_overrides = [
    #                 "++model._target_=liam_sam.liam_sam_base.LiAMSAM_Base_C",
    #                 "++model.compile_image_encoder=True",  # Let sam2_base handle this
    #             ]



    hydra_overrides_extra = list(hydra_overrides_extra or [])
    if apply_postprocessing:
        hydra_overrides_extra += [
            # dynamically fall back to multi-mask if the single mask is not stable
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
            # the sigmoid mask logits on interacted frames with clicks in the memory encoder so that the encoded masks are exactly as what users see from clicking
            "++model.binarize_mask_from_pts_for_mem_enc=true",
            # fill small holes in the low-res masks up to `fill_hole_area` (before resizing them to the original video resolution)
            f"++model.fill_hole_area={fill_hole_area}",
        ]
    if occlusion_manager is None:
        occlusion_manager = 'null'
    if max_obj_track is None:
        max_obj_track = 'null'
    if max_active_tracking is None:
        max_active_tracking = 'null'
    if iou_thd_new_tracker is None:
        iou_thd_new_tracker = 'null'
    if uncertainty_classes is None:
        uncertainty_classes = 'null'
    if max_num_lost_frame is None:
        max_num_lost_frame = 'null'
    if cmem_update_freq is None:
        cmem_update_freq = 'null'
    if cmem_update_iou_thd is None:
        cmem_update_iou_thd = 'null'
    if occlusion_manager is None:
        occlusion_manager = 'null' 
    if tracked_classes is None:
        tracked_classes = 'null'  
    if conf_thd_new_tracker is None:
        conf_thd_new_tracker = 'null'
    if iou_thd_det_nms is None:
        iou_thd_det_nms = 'null'  
    # if lost_score_thd is None:
    #     lost_score_thd = 'null'  
    if fn_res_score_thd is None:
        fn_res_score_thd = 'null'  

    if iou_thd_contrastive_nt is None:
        iou_thd_contrastive_nt = 'null'  

    if pruning_mask_dil_size is None:
        pruning_mask_dil_size = 'null'

    
    if neg_object_dil_size is None:
        neg_object_dil_size = 'null'
    
    if distractor_dil_size is None:
        distractor_dil_size = 'null'
    
    if iou_thd_init_dupplicate is None:
        iou_thd_init_dupplicate = 'null' 
        
    if subobj_score_thd is None:
        subobj_score_thd = 'null' 

    hydra_overrides_extra += [
            f"++model.max_obj_track={max_obj_track}",
            f"++model.max_active_tracking={max_active_tracking}",
            f"++model.detector_conf_thd={detector_conf_thd}",
            f"++model.multi_det_filter_tol={multi_det_filter_tol}",
            f"++model.image_size_detector={image_size_detector}",
            f"++model.iou_thd_det2track_match={iou_thd_det2track_match}",
            f"++model.iou_thd_new_tracker={iou_thd_new_tracker}",
            f"++model.uncertainty_classes={uncertainty_classes}",
            f"++model.no_init_from_uncertainty={no_init_from_uncertainty}",
            f"++model.clear_old_state={clear_old_state}",
            f"++model.max_num_lost_frame={max_num_lost_frame}",
            f"++model.cmem_update_freq={cmem_update_freq}",
            f"++model.cmem_update_iou_thd={cmem_update_iou_thd}",
            f"++model.store_lowres_pred_as_bool={store_lowres_pred_as_bool}",
            f"++model.keep_lowres_pred={keep_lowres_pred}",
            f"++model.cmem_max_frame_in_att={cmem_max_frame_in_att}", 
            f"++model.occ_iou_thd={occ_iou_thd}", 
            f"++model.tracked_classes={tracked_classes}",  
            f"++model.conf_thd_new_tracker={conf_thd_new_tracker}",
            f"++model.iou_thd_det_nms={iou_thd_det_nms}",  
            f"++model.lost_score_thd={lost_score_thd}",  
            f"++model.fn_res_score_thd={fn_res_score_thd}",  
            f"++model.iou_thd_contrastive_nt={iou_thd_contrastive_nt}",  
            f"++model.iou_thd_init_dupplicate={iou_thd_init_dupplicate}",  
            f"++model.subobj_score_thd={subobj_score_thd}",  
        ] 
    # PRUNED-BATCHS-SPECIFIC PARAMETERS
    if ca_mem_spatial_pruning:
        if pruning_mask_dil_size is None:
            pruning_mask_dil_size = 'null'  
        if max_contrastive_obj is None:
            max_contrastive_obj = 'null'  
        hydra_overrides_extra += [
                f"++model.ca_mem_spatial_pruning={ca_mem_spatial_pruning}",
                f"++model.pruning_mask_dil_size={pruning_mask_dil_size}",
                f"++model.ca_mem_pruning_keep_neg_obj={ca_mem_pruning_keep_neg_obj}",
                f"++model.neg_object_dil_size={neg_object_dil_size}",
                f"++model.distractor_aware_pruning={distractor_aware_pruning}",
                f"++model.distractor_dil_size={distractor_dil_size}",
                f"++model.distractor_logit_thd={distractor_logit_thd}",
                f"++model.prune_lost_frames={prune_lost_frames}",
                f"++model.prune_distracless_frame={prune_distracless_frame}",
                f"++model.max_contrastive_obj={max_contrastive_obj}",
                f"++model.cos_pruning={cos_pruning}",
                f"++model.cos_thd={cos_thd}",
                f"++model.cos_thd_adaptive={cos_thd_adaptive}",
                f"++model.cos_adative_decay={cos_adative_decay}",
        ]
    if depth_module is not None or use_LiAM:
        if depth_module is not None: use_depth = True
        if supports_sep_sigma is None:
            supports_sep_sigma = 'null'  
        hydra_overrides_extra += [
                f"++model.bleeding_iou_thd={bleeding_iou_thd}",
                f"++model.depth_max_iou_trust={depth_max_iou_trust}",
                f"++model.supports_sep_sigma={supports_sep_sigma}", 
                f"++model.depth_coherence_thd={depth_coherence_thd}", 
                f"++model.use_depth={use_depth}", 
                f"++model.occlusion_manager={occlusion_manager}", 
                
        ]

    hydra_overrides.extend(hydra_overrides_extra) 

    # Read config and init model
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        pass
        cfg = compose(config_name=config_file, overrides=hydra_overrides)
        OmegaConf.resolve(cfg)
    # if depth_module is None:
    model = instantiate(cfg.model, detector = detector,_recursive_=True, **kwargs)
    # else:
    #     model = instantiate(cfg.model, detector = detector, depth_module = depth_module,_recursive_=True, **kwargs)
    def _load_checkpoint(model, ckpt_path):
        if ckpt_path is not None:
            if model.debug:
                print("[debug] ckpt_path =", ckpt_path)   # add this
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
            missing_keys, unexpected_keys = model.load_state_dict(sd)
            if missing_keys:
                logging.error(missing_keys)
                raise RuntimeError()
            if unexpected_keys:
                logging.error(unexpected_keys)
                raise RuntimeError()
            logging.info("Loaded checkpoint sucessfully")

    _load_checkpoint(model, ckpt_path)
    model = model.to(device)
    if mode == "eval":
        model.eval()
    if depth_module is not None:
        model.set_depth_module(depth_module)
    return model



def resolve_liam_config(conf_liam="human/liam.yaml", *, prefer_conf=True, **kwargs):
    """Resolve tracker YAML and typed keyword overrides without constructing a model.

    YAML keys are grouped for readability and flattened to constructor names.
    Duplicate leaf names and unsupported options fail before any checkpoint load.
    Explicit device, backbone, checkpoint and image sizes always take precedence.
    Other keyword values win when ``prefer_conf=False``.
    """
    flat = {}
    _flatten_dict(_load_conf_any(conf_liam), flat)
    aliases = {"model_cfg": "config_file", "resolution": "image_size_detector",
               "detector_resolution": "image_size_detector", "sam_resolution": "image_size",
               "resolver": "occlusion_manager", "sam2_checkpoint": "ckpt_path"}
    def normalize(values):
        normalized = {}
        for key, value in values.items():
            target = aliases.get(key, key)
            if target in normalized and normalized[target] != value:
                raise ValueError(f"Conflicting aliases for {target}")
            normalized[target] = value
        return normalized
    flat, explicit = normalize(flat), normalize(kwargs)
    resolved = {**explicit, **flat} if prefer_conf else {**flat, **explicit}
    if "fps" in resolved:
        _validate_fps(resolved["fps"])
    for key in ("device", "config_file", "ckpt_path", "image_size_detector", "image_size"):
        if key in explicit:
            resolved[key] = explicit[key]
    known = set(inspect.signature(build_liam).parameters) | TRACKER_CONSTRUCTOR_KEYS
    unknown = set(resolved) - known
    if unknown:
        raise ValueError(f"Unknown tracker option(s): {sorted(unknown)}")
    resolver = resolved.get("occlusion_manager")
    resolved["occlusion_manager"] = {"age": "iou_simple", "motion": "iou_mix"}.get(resolver, resolver)
    if resolved.get("use_depth"):
        resolved["use_LiAM"] = True
    for key in ("tracked_classes", "uncertainty_classes"):
        if isinstance(resolved.get(key), int):
            resolved[key] = [resolved[key]]
    for key in ("use_depth", "use_LiAM", "ca_mem_spatial_pruning", "clear_old_state",
                "keep_lowres_pred", "store_lowres_pred_as_bool", "drop_exited", "no_init_from_uncertainty"):
        if key in resolved and not isinstance(resolved[key], bool):
            raise ValueError(f"{key} must be a boolean")
    if resolved.get("occlusion_manager") not in {None, "iou_simple", "iou_mix", "iou_score"}:
        raise ValueError("Unsupported occlusion resolver")
    area = resolved.get("fill_hole_area", 8)
    if isinstance(area, bool) or not isinstance(area, int) or area < 0:
        raise ValueError("fill_hole_area must be a nonnegative integer")
    for key in ("image_size", "image_size_detector", "num_maskmem", "cmem_update_freq",
                "score_history_size", "trajectory_window"):
        value = resolved.get(key)
        if value is not None and (isinstance(value, bool) or int(value) != value or value <= 0):
            raise ValueError(f"{key} must be a positive integer")
    if "image_size" in resolved and resolved["image_size"] % 32:
        raise ValueError("SAM resolution must be divisible by 32")
    for key in ("score_suspected_mean_thd", "score_suspected_current_thd", "score_drop_margin", "score_gap_margin",
                "score_arbitration_current_thd", "score_arbitration_mean_thd", "traj_chi2_close_thd"):
        value = resolved.get(key)
        if key in {"score_arbitration_mean_thd", "traj_chi2_close_thd"} and key in resolved and value is None:
            raise ValueError(f"{key} must be a finite nonnegative number")
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < float("inf")):
            raise ValueError(f"{key} must be a finite nonnegative number")
    for key in ("detector_conf_thd", "conf_thd_new_tracker", "iou_thd_det2track_match",
                "iou_thd_new_tracker", "iou_thd_det_nms", "iou_thd_contrastive_nt",
                "iou_thd_init_dupplicate", "cmem_update_iou_thd", "occ_iou_thd"):
        value = resolved.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1):
            raise ValueError(f"{key} must be between 0 and 1")
    return resolved


def build_liam_from_conf(conf_liam="human/liam.yaml", *, prefer_conf=True, **kwargs):
    """Build a tracker from a packaged YAML or mapping and validated overrides."""
    resolved = resolve_liam_config(conf_liam, prefer_conf=prefer_conf, **kwargs)
    missing = [key for key in ("config_file", "detector") if key not in resolved]
    if missing:
        raise TypeError(f"Missing required tracker arguments: {missing}")
    return build_liam(**resolved)


# config loading
# -------------------------
def _load_conf_any(conf_liam: Union[str, Path, Mapping[str, Any], Any]) -> Mapping[str, Any]:
    # YAML path
    if isinstance(conf_liam, (str, Path)):
        p = Path(conf_liam)

        # If absolute or exists relative to CWD: use directly
        if p.is_absolute() and p.exists():
            return _load_yaml_from_filesystem(p)

        if not p.is_absolute():
            cand = (Path.cwd() / p)
            if cand.exists():
                return _load_yaml_from_filesystem(cand)

        # Otherwise resolve relative to installed liam_sam (works from any CWD)
        resolved, tried = _resolve_liam_sam_config_path(p)
        if resolved is not None:
            return _load_yaml_from_filesystem(resolved)

        # Fallback: try importlib.resources (if configs are packaged as resources)
        data = _try_load_yaml_from_liam_sam_resources(p)
        if data is not None:
            return data

        # Not found
        tried_lines = "\n    - ".join(str(x) for x in tried)
        raise FileNotFoundError(
            "Config file not found.\n"
            f"  Provided: {p}\n"
            f"  Tried:\n    - {tried_lines}"
        )

    # OmegaConf DictConfig
    if OmegaConf is not None and isinstance(conf_liam, DictConfig):
        data = OmegaConf.to_container(conf_liam, resolve=True)
        return data or {}

    # already parsed dict
    if isinstance(conf_liam, Mapping):
        return conf_liam

    raise TypeError(
        "conf_liam must be a YAML path, a dict-like Mapping, or an OmegaConf DictConfig. "
        f"Got: {type(conf_liam)}"
    )


def _resolve_liam_sam_config_path(rel: Path) -> tuple[Optional[Path], list[Path]]:
    """
    Resolve a relative config path against liam_sam install/source tree.

    Accepts:
      - "human/liam.yaml"
      - "liam/human/liam.yaml"
      - "configs/liam/human/liam.yaml"

    Tries roots derived from `liam_sam.__file__`, so it works from any current working directory.
    """
    tried: list[Path] = []

    # if user passed absolute, just return it (even if missing, so error message includes it)
    if rel.is_absolute():
        tried.append(rel)
        return (rel if rel.exists() else None), tried

    # candidates for the "relative inside repo" part
    rel_variants = _relative_variants(rel)

    # locate liam_sam module path
    try:
        pkg = importlib.import_module("liam_sam")
        pkg_dir = Path(pkg.__file__).resolve().parent  # e.g. .../liam_sam/liam_sam
    except Exception:
        pkg_dir = None

    roots: list[Path] = []
    if pkg_dir is not None:
        # common layouts:
        #   - repo: liam_sam/liam_sam (pkg_dir) and configs in liam_sam/configs (pkg_dir.parent)
        #   - installed: site-packages/liam_sam (pkg_dir) with configs possibly included alongside
        roots = [pkg_dir, pkg_dir.parent, pkg_dir.parent.parent]

    # also try CWD as a last convenience
    roots.append(Path.cwd())

    # probe
    for root in roots:
        for rv in rel_variants:
            cand = root / rv
            tried.append(cand)
            if cand.exists():
                return cand, tried

    return None, tried


def _relative_variants(rel: Path) -> list[Path]:
    """
    Build a small set of likely relative locations under a root.
    """
    variants: list[Path] = []

    # as given
    variants.append(rel)

    # if user passed "human/xxx.yaml" assume it's under configs/liam/
    variants.append(Path("configs") / "liam" / rel)

    # if they passed "liam/..." assume it's under configs/
    variants.append(Path("configs") / rel)

    # also accept if they passed "configs/liam/..." already (covered by "as given")
    # add extension variants if missing suffix
    if rel.suffix == "":
        base = rel
        variants.extend([
            base.with_suffix(".yaml"),
            base.with_suffix(".yml"),
            (Path("configs") / "liam" / base).with_suffix(".yaml"),
            (Path("configs") / "liam" / base).with_suffix(".yml"),
            (Path("configs") / base).with_suffix(".yaml"),
            (Path("configs") / base).with_suffix(".yml"),
        ])

    # de-dup while preserving order
    seen = set()
    out = []
    for v in variants:
        s = v.as_posix()
        if s not in seen:
            seen.add(s)
            out.append(v)
    return out


def _load_yaml_from_filesystem(p: Path) -> Mapping[str, Any]:
    if OmegaConf is not None:
        cfg = OmegaConf.load(str(p))
        OmegaConf.resolve(cfg)
        data = OmegaConf.to_container(cfg, resolve=True)
        return data or {}

    if yaml is None:
        raise RuntimeError("Need either OmegaConf or PyYAML to load YAML configs.")
    with p.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, Mapping):
        raise ValueError(f"YAML root must be a mapping/dict. Got: {type(loaded)}")
    return loaded


def _try_load_yaml_from_liam_sam_resources(rel: Path) -> Optional[Mapping[str, Any]]:
    """
    Optional fallback if configs are shipped as package resources.
    """
    try:
        base = ir.files("liam_sam")
    except Exception:
        return None

    for rv in _relative_variants(rel):
        trav = base
        for part in rv.parts:
            trav = trav / part
        try:
            text = trav.read_text(encoding="utf-8")
        except Exception:
            continue

        # parse
        if yaml is not None:
            try:
                loaded = yaml.safe_load(text) or {}
                if isinstance(loaded, Mapping):
                    if OmegaConf is not None:
                        cfg = OmegaConf.create(loaded)
                        OmegaConf.resolve(cfg)
                        return OmegaConf.to_container(cfg, resolve=True) or {}
                    return loaded
            except Exception:
                pass


    return None


def _flatten_dict(obj: Any, out: MutableMapping[str, Any]) -> None:
    """
    Recursively flatten nested dicts into leaf_key -> value.
    Parent keys are ignored.
    """
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(v, Mapping):
                _flatten_dict(v, out)
            else:
                if str(k) in out:
                    raise ValueError(f"Duplicate tracker config leaf: {k}")
                out[str(k)] = v


def build_sam2(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    hydra_overrides_extra=[],
    apply_postprocessing=True,
    **kwargs,
):

    if apply_postprocessing:
        hydra_overrides_extra = hydra_overrides_extra.copy()
        hydra_overrides_extra += [
            # dynamically fall back to multi-mask if the single mask is not stable
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
        ]
    # Read config and init model
    cfg = compose(config_name=config_file, overrides=hydra_overrides_extra)
    OmegaConf.resolve(cfg)
    model = instantiate(cfg.model, _recursive_=True)
    _load_checkpoint(model, ckpt_path)
    model = model.to(device)
    if mode == "eval":
        model.eval()
    return model


def _hf_download(model_id):
    from huggingface_hub import hf_hub_download

    config_name, checkpoint_name = HF_MODEL_ID_TO_FILENAMES[model_id]
    ckpt_path = hf_hub_download(repo_id=model_id, filename=checkpoint_name)
    return config_name, ckpt_path


def build_sam2_hf(model_id, **kwargs):
    config_name, ckpt_path = _hf_download(model_id)
    return build_sam2(config_file=config_name, ckpt_path=ckpt_path, **kwargs)


def _load_checkpoint(model, ckpt_path):
    if ckpt_path is not None:
        
        print("[debug] ckpt_path =", ckpt_path)   # add this
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
        missing_keys, unexpected_keys = model.load_state_dict(sd)
        if missing_keys:
            logging.error(missing_keys)
            raise RuntimeError()
        if unexpected_keys:
            logging.error(unexpected_keys)
            raise RuntimeError()
        logging.info("Loaded checkpoint sucessfully")
