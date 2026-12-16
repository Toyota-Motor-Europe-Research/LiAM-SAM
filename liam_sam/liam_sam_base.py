"""
class LiAMSAM_Base 

Basic LiAM implementation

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

import warnings
from collections import OrderedDict
import torch
import torch.nn.functional as F
from tqdm import tqdm
from liam_sam.modeling.sam2_base import NO_OBJ_SCORE, SAM2Base
from liam_sam.utils.misc import IntervalProfiler, concat_points, fill_holes_in_mask_scores, load_stream_frame, load_video_frames, wait_for_frame
from liam_sam.utils.mot import filter_multiple_detections, filter_classes
from liam_sam.utils.mot import bbox_iou_numpy, bbox_area_numpy, matching_hungarian, bbox_ior_numpy
from liam_sam.utils.mot import mask2bbox_torch, mask_areas_torch, masks_iou_matrix_torch_fast, pairwise_miou_from_logits
from liam_sam.utils.mot import filter_detections_nms
from liam_sam.utils.mot import sample_points_from_mask
from liam_sam.utils.mot import bin_mask_dilation, bin_mask_erosion
from liam_sam.utils.mot import mask_convex_center, iou_bbox_mask, intersec_bbox_mask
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


from contextlib import nullcontext

MAX_ASYNC_LOAD_TRIAL = 2000 # async loading wait if tracking too fast, e.g. i/o-bound or bandwith bottleneck (0.01s sleep after each trial)
MAX_CACHED_FRAMES    = 600  # async cache frame limit -- used only when clear_old_state=True (if False everything is cached and kept)

CUDA_CACHE_THRESHOLD = 16 * 1024 * 1024 * 1024  # only empty cache if idle cache > 16GB -- lower down for small gpus
GC_INTERVAL_FRAMES  = 128 # gc-0 every x frames

PROFILING_INTERVAL_FRAMES = 20 # 20 # None to turn off

# GPU setup belongs to an explicit build request, never package import.
_bg_stream = None
_precision_context = None
_precision_device = None


def configure_inference_device(device):
    """Retain the reference AMP/TF32 policy when a CUDA tracker is requested."""
    global _bg_stream, _precision_context, _precision_device
    device = torch.device(device)
    if device.type != "cuda":
        return
    if _precision_device == device:
        return
    if _precision_context is not None:
        _precision_context.__exit__(None, None, None)
    modern_gpu = torch.cuda.get_device_properties(device).major >= 8
    dtype = torch.bfloat16 if modern_gpu else torch.float16
    _precision_context = torch.autocast("cuda", dtype=dtype)
    _precision_context.__enter__()
    if modern_gpu:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    _bg_stream = torch.cuda.Stream(device=device, priority=1)
    _precision_device = device


class LiAMSAM_Base(SAM2Base):
    """The predictor class to handle user interactions and manage inference states."""

    def __init__(
        self,
        detector,
        # General
        max_num_lost_frame       = 25, # stop object tracking if lost for more than that
        max_confusion_before_droping = 2,
        max_obj_track            = None, # an absolute limit of number of object to track (oldest lost object are accordingly removed)
        max_active_tracking      = None, # a limit of object to track per step (alternate lost obj search accordingly then)
        lost_score_thd           = 0.0, 
        fn_res_score_thd         = None,
        # Detector
        detector_conf_thd        = 0.3,
        conf_thd_new_tracker     = 0.6,
        multi_det_filter_tol     = 1.0, # cKDTree query tolerance to consider an object the same (based on bbox coord comparisons)
        iou_thd_det_nms          = 0.9,
        image_size_detector      = 1120,
        tracked_classes          = None, # e.g. [0] ; if none track all objects found by detector
        # CTI
        iou_thd_det2track_match  = 0.3,  # HIGHER -> MORE CONSERVATIVE threshold under which we don't consider track/det overlapp as potential map
        iou_thd_new_tracker      = None, # LOWER  -> MORE CONSERVATIVE occlusion threshold above which we don't initiate trackers (clear shots")
        iou_thd_contrastive_nt   = None,
        iou_thd_init_dupplicate  = None,
        subobj_score_thd         = None,
        uncertainty_classes      = None, # [4,6]
        no_init_from_uncertainty = True, # used only if uncertainty_classes not empty
        # ACM
        cmem_update_freq         = None, # update the conditional memory with new prompt every num_frame
        cmem_update_iou_thd      = None, # LOWER -> MORE CONSERVATIVE occlusion threshold above which we don't consider new result for com_mem update
        cmem_update_match_thd    = None, # DEP
        # LiAM
        occ_iou_thd              = 0.8,
        # Perf
        clear_old_state          = True, # for better memor management
        keep_lowres_pred         = True, # to not clear them when clearing old state
        store_lowres_pred_as_bool= False,# when clear_old_state and keep_lowres_pred WARNING : lower final mask quality / only used if clear_old_state
        # Misc
        fill_hole_area           = 0,
        # whether to apply non-overlapping constraints on the output object masks
        non_overlap_masks=False,
        # whether to clear non-conditioning memory of the surrounding frames (which may contain outdated information) after adding correction clicks;
        # note that this would only apply to *single-object tracking* unless `clear_non_cond_mem_for_multi_obj` is also set to True)
        clear_non_cond_mem_around_input=False,
        # if `add_all_frames_to_correct_as_cond` is True, we also append to the conditioning frame list any frame that receives a later correction click
        # if `add_all_frames_to_correct_as_cond` is False, we conditioning frame list to only use those initial conditioning frames
        add_all_frames_to_correct_as_cond=False,
        iou_from_mask = True,
        keep_det_boxes = True,
        debug = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        occlusion_manager = "iou_simple"
        self.debug = debug
        # self.max_cached_frames = max_cached_frames
        if self.debug:
            print('SAM2Base args:')
            print(kwargs)
        self.subobj_score_thd = subobj_score_thd
        self.iou_thd_init_dupplicate = iou_thd_init_dupplicate
        self.occ_iou_thd = occ_iou_thd
        self.iou_thd_det2track_match = iou_thd_det2track_match
        self.max_obj_track = max_obj_track
        self.max_active_tracking = max_active_tracking
        self.iou_thd_new_tracker = iou_thd_new_tracker
        self.iou_thd_contrastive_nt = iou_thd_contrastive_nt
        self.uncertainty_classes = uncertainty_classes
        self.no_init_from_uncertainty = no_init_from_uncertainty
        self.clear_old_state = clear_old_state
        self.store_lowres_pred_as_bool = store_lowres_pred_as_bool
        self.keep_lowres_pred = keep_lowres_pred

        self.cmem_update_freq = cmem_update_freq
        self.cmem_update_iou_thd = cmem_update_iou_thd
        self.max_num_lost_frame = max_num_lost_frame
        self.conf_thd_new_tracker = conf_thd_new_tracker
        self.tracked_classes = tracked_classes
        self.iou_thd_det_nms = iou_thd_det_nms
        self.detector = detector
        self.keep_det_boxes = keep_det_boxes
        # TODO: MOVE IN DETECTOR INSTANCIATION
        # with torch.autocast("cuda", enabled=False):
        #     self.detector.optimize_for_inference()
        self.detector_conf_thd = detector_conf_thd
        self.multi_det_filter_tol = multi_det_filter_tol
        self.image_size_detector = image_size_detector
        self.fill_hole_area = fill_hole_area
        self.non_overlap_masks = non_overlap_masks
        self.clear_non_cond_mem_around_input = clear_non_cond_mem_around_input
        self.add_all_frames_to_correct_as_cond = add_all_frames_to_correct_as_cond
        self.occlusion_manager = occlusion_manager
        self.max_confusion_before_droping = max_confusion_before_droping
        self.confusion_counter = {}
        self.confusion_last_frame = {}

    
        if self.max_obj_track:
           self.old_objects = {}
        if self.max_obj_track or self.max_active_tracking or self.max_num_lost_frame:
            self.lost_counter = {} # obj_id : counter_unseen_frames 
        else:
            self.lost_counter = None
            
        self.iou_from_mask = iou_from_mask

        self.lost_score_thd = lost_score_thd
        self.fn_res_score_thd = fn_res_score_thd
        self.cmem_update_match_thd = cmem_update_match_thd

        

        print('\nINNER PARAMRS')
        print(  '  self.cmem_max_frame_in_att         :',self.cmem_max_frame_in_att) 
        print(  '  self.cmem_update_freq              :',self.cmem_update_freq) 
        print(  '  self.cmem_update_iou_thd           :',self.cmem_update_iou_thd) 
        print(  '  self.conf_thd_new_tracker          :',self.conf_thd_new_tracker) 

        print(  '  self.detector_conf_thd             :',self.detector_conf_thd)
        print(  '  self.fn_res_score_thd              :',self.fn_res_score_thd)
        print(  '  self.iou_thd_contrastive_nt        :',self.iou_thd_contrastive_nt)  
        print(  '  self.iou_thd_det_nms               :',self.iou_thd_det_nms)
        print(  '  self.iou_from_mask                 :',self.iou_from_mask)
        print(  '  self.iou_thd_init_dupplicate       :',self.iou_thd_init_dupplicate)  
        print(  '  self.iou_thd_new_tracker           :',self.iou_thd_new_tracker)  
        print(  '  self.subobj_score_thd              :',self.subobj_score_thd)  
        print(  '  self.keep_det_boxes                :',self.keep_det_boxes)
        print(  '  self.lost_score_thd                :',self.lost_score_thd)
        print(  '  self.max_num_lost_frame            :',self.max_num_lost_frame)
        print(  '  self.occ_iou_thd                   :',self.occ_iou_thd)
        
    @torch.inference_mode()
    def _init_inference_state_from_frames(
        self, images, images_detector, video_height, video_width,
        offload_video_to_cpu=False, offload_state_to_cpu=False,
        offload_yield_to_cpu=True, batched_inference=False, max_obj_on_gpu=None,
        max_obj_before_cache_safety=40, frame_dt=None, stream_mode=False,
    ):
        """Create shared file and live-stream state without changing tracking rules."""
        compute_device = self.device
        inference_state = {}
        inference_state["images_detector"] = images_detector
        inference_state["images"] = images
        inference_state["num_frames"] = len(images)
        # whether to offload the video frames to CPU memory
        # turning on this option saves the GPU memory with only a very small overhead
        inference_state["offload_video_to_cpu"] = offload_video_to_cpu
        # whether to offload the inference state to CPU memory
        # turning on this option saves the GPU memory at the cost of a lower tracking fps
        # (e.g. in a test case of 768x768 model, fps dropped from 27 to 24 when tracking one object
        # and from 24 to 21 when tracking two objects)
        inference_state["offload_state_to_cpu"] = offload_state_to_cpu
        inference_state["offload_yield_to_cpu"] = offload_yield_to_cpu
        # the original video height and width, used for resizing final output scores
        inference_state["video_height"] = video_height
        inference_state["video_width"] = video_width
        self.im_area = video_width*video_height
        inference_state["device"] = compute_device
        if offload_state_to_cpu:
            inference_state["storage_device"] = torch.device("cpu")
        else:
            inference_state["storage_device"] = compute_device
        inference_state["stream_mode"] = bool(stream_mode)
        inference_state["stream_has_ended"] = False
        # inputs on each frame
        inference_state["point_inputs_per_obj"] = {}
        inference_state["mask_inputs_per_obj"] = {}
        # visual features on a small number of recently visited frames for quick interactions
        inference_state["cached_features"] = {}
        # values that don't change across frames (so we only need to hold one copy of them)
        inference_state["constants"] = {}
        # mapping between client-side object id and model-side object index
        inference_state["obj_id_to_idx"] = OrderedDict()
        inference_state["obj_idx_to_id"] = OrderedDict()
        inference_state["obj_ids"] = []
        inference_state["obj_ids_active"] = []
        inference_state["obj_ids_2_clear_cmem"] = []
        # Slice (view) of each object tracking results, sharing the same memory with "output_dict"
        inference_state["output_dict_per_obj"] = {}
        # A temporary storage to hold new outputs when user interact with a frame
        # to add clicks or mask (it's merged into "output_dict" before propagation starts)
        inference_state["temp_output_dict_per_obj"] = {}
        # Frames that already holds consolidated outputs from click or mask inputs
        # (we directly use their consolidated outputs during tracking)
        # metadata for each tracking frame (e.g. which direction it's tracked)
        inference_state["frames_tracked_per_obj"] = {}

        # !! Here we index by obj_ID (in matched and current_bbox_from_segs)
        # but inference_state other keys typically index by obj_idx !!
        # TODO : create a detections class and detection-list class to make manipulations, updates and popping cleaner
        inference_state['detections'] = {
            'matched'    : {'bboxes':{}, 'categories':{}, 'scores':{}, 'bboxes_from_det':{}}, # {bboxes/category/scores: {frame_idx : {obj_id : bboxes/category/scores}}},
            'unresolved' : {'bboxes':{}, 'categories':{}, 'scores':{}}, 
            'current_bbox_from_segs' : {}
        }
        
        if self.occlusion_manager is not None:
            # Dep, TODO remove
            inference_state['occ_merged_objects'] = {
                'merged_obj_id_2_reference_obj_id' : {},
                'merged_obj_id_2_merging_frame_idx' : {},
            }
            inference_state['occ_confusions'] = {}

        inference_state['tracked_area'] = {}
        inference_state['frames_with_active_references'] = {} # to allow optimal memory management of tracked_area
        
        if getattr(self,"ca_mem_pruning_keep_neg_obj",False):
            inference_state['ta_for_pruning'] = {}

        if self.__class__.__name__ in ["LiAMSAM", "LiAMSAM_Pruning"]: 
            inference_state['ta_for_pruning'] = {}
            inference_state["max_obj_before_cache_safety"] = max_obj_before_cache_safety
            inference_state["max_obj_on_gpu"]  = max_obj_on_gpu
            if self.ca_mem_spatial_pruning:
                print("\nWARNING: Forcing batched propagation for pruning")
                batched_inference = True                     
            inference_state["batched_inference"] = batched_inference

        if self.__class__.__name__=="LiAMSAM": 
            inference_state['motion'] = {}     
            if frame_dt is None:
                print(f'\nWARNING : NO frame_dt WAS SET, USE 1/video_fps FOR BEST PERF, DEFAULT TO {self.frame_dt}')
                frame_dt = self.frame_dt 
            else:
                self.frame_dt = frame_dt
                self.fps = int(1/frame_dt)
            inference_state['frame_dt'] = frame_dt
        # Warm up the visual backbone and cache the image feature on frame 0
        self._get_image_feature(inference_state, frame_idx=0, batch_size=1)
        return inference_state
    
    @torch.inference_mode()
    def init_state(
        self,
        video_path,
        offload_video_to_cpu        = False,
        offload_state_to_cpu        = False,
        async_loading_frames        = False,
        offload_yield_to_cpu        = True, # yield = mask outputs in online mode
        # LiAMSAM_Pruning and LiAMSAM specific (ignored in LiAMSAM_Base):
        batched_inference           = False,
        max_obj_on_gpu              = None,
        max_obj_before_cache_safety = 40,
        # LiAMSAM specific (ignored in LiAMSAM_Base and LiAMSAM_Pruning):
        frame_dt                    = None, # CAREFUL --> OVERRIDES INIT PARAM
    ):
        """Initialize an inference state."""
        compute_device = self.device  # device of the model
        if self.clear_old_state:
            max_cached_frames = MAX_CACHED_FRAMES
        else:
            max_cached_frames = None
        images, video_height, video_width, images_full_res = load_video_frames(
            video_path=video_path,
            image_size=self.image_size,
            offload_video_to_cpu=offload_video_to_cpu,
            async_loading_frames=async_loading_frames,
            compute_device=compute_device,
            return_full_res = True,
            max_cached_frames = max_cached_frames
        )
        return self._init_inference_state_from_frames(
            images, images_full_res, video_height, video_width,
            offload_video_to_cpu, offload_state_to_cpu, offload_yield_to_cpu,
            batched_inference, max_obj_on_gpu, max_obj_before_cache_safety, frame_dt,
        )

    @torch.inference_mode()
    def init_stream_state(
        self,
        first_frame_rgb,
        offload_video_to_cpu=False,
        offload_state_to_cpu=False,
        offload_yield_to_cpu=True,
        batched_inference=False,
        max_obj_on_gpu=None,
        max_obj_before_cache_safety=40,
        frame_dt=None,
    ):
        """Initialize tracking from one RGB frame; frame_dt is seconds per tracked frame."""
        img, video_height, video_width, img_full_res = load_stream_frame(
            frame_rgb=first_frame_rgb,
            image_size=self.image_size,
            offload_video_to_cpu=offload_video_to_cpu,
            compute_device=self.device,
            return_full_res=True,
        )
        return self._init_inference_state_from_frames(
            images=[img],
            images_detector={0: img_full_res},
            video_height=video_height,
            video_width=video_width,
            offload_video_to_cpu=offload_video_to_cpu,
            offload_state_to_cpu=offload_state_to_cpu,
            offload_yield_to_cpu=offload_yield_to_cpu,
            batched_inference=batched_inference,
            max_obj_on_gpu=max_obj_on_gpu,
            max_obj_before_cache_safety=max_obj_before_cache_safety,
            frame_dt=frame_dt,
            stream_mode=True,
        )

    @torch.inference_mode()
    def append_stream_frame(self, inference_state, frame_rgb):
        if not inference_state.get("stream_mode", False):
            raise RuntimeError("append_stream_frame requires a state created by init_stream_state")

        img, video_height, video_width, img_full_res = load_stream_frame(
            frame_rgb=frame_rgb,
            image_size=self.image_size,
            offload_video_to_cpu=inference_state["offload_video_to_cpu"],
            compute_device=inference_state["device"],
            return_full_res=True,
        )
        if (
            video_height != inference_state["video_height"]
            or video_width != inference_state["video_width"]
        ):
            raise ValueError(
                "All stream frames must use the same resolution. "
                f"Expected {(inference_state['video_height'], inference_state['video_width'])}, "
                f"got {(video_height, video_width)}"
            )

        images = inference_state.get("images")
        if not isinstance(images, list):
            raise TypeError(
                f"Stream mode expects inference_state['images'] to be a list, got {type(images)}"
            )

        frame_idx = len(images)
        images.append(img)
        inference_state["images_detector"][frame_idx] = img_full_res
        inference_state["num_frames"] = len(images)
        inference_state["stream_has_ended"] = False
        return frame_idx

    @torch.inference_mode()
    def process_stream_frame(self, inference_state, frame_idx=None, verbose=0):
        if not inference_state.get("stream_mode", False):
            raise RuntimeError("process_stream_frame requires a state created by init_stream_state")
        if frame_idx is None:
            frame_idx = inference_state["num_frames"] - 1
        if not 0 <= frame_idx < inference_state["num_frames"]:
            raise IndexError("Stream frame index is outside the buffered stream")
        self.propagate_mot_offline(
            inference_state,
            start_frame_idx=frame_idx,
            max_frame_num_to_track=0,
            verbose=verbose,
        )
        return frame_idx

    @torch.inference_mode()
    def track_stream_frame(self, inference_state, frame_rgb, verbose=0):
        frame_idx = self.append_stream_frame(inference_state, frame_rgb)
        self.process_stream_frame(inference_state, frame_idx=frame_idx, verbose=verbose)
        return frame_idx

    def set_detector(self, detector):
        self.detector = detector
    
    # LiAM
    def _resolve_overlappers_mix( self, inference_state, frame_idx, verbose ):
        print("_resolve_overlappers_mix implemented in liam_sam.LiAMSAM")
        pass
    def _resolve_bleeders( self, inference_state, frame_idx, verbose ):
        print("_resolve_bleeders implemented in liam_sam.LiAMSAM")
        pass
    # Pruning
    def _prune_memory(self, inference_state,frame_idx):
        print("_prune_memory implemented in liam_sam_pruning.LiAMSAM_Pruning")
        pass
    def _prune_memory_batched(self, inference_state,frame_idx):
        print("_prune_memory implemented in liam_sam_pruning.LiAMSAM_Pruning")
        pass
    def _propagate_masks_batched(self, obj_idxs, inference_state, pred_masks_per_obj, frame_idx, yield_online_results, prof):
        print("_propagate_masks_batched implemented in liam_sam_pruning.LiAMSAM_Pruning")
        pass


    def _build_tracked_area(self, inference_state,frame_idx, r_dilation = None, r_erosion = None, dilation_first = True, resize_to_mem_dim = False):
        device = inference_state["device"]
        storage_device = inference_state["storage_device"]
        # r_dilation = 1
        def _untracked_case(inference_state,frame_idx,resize_to_mem_dim):
            if resize_to_mem_dim:
                inference_state['tracked_area'][frame_idx] = torch.zeros((1, 1, self.image_size // 16, self.image_size // 16),dtype=torch.bool,device=storage_device)
            else:
                inference_state['tracked_area'][frame_idx] = torch.zeros((1, 1, self.image_size // 4, self.image_size // 4),dtype=torch.bool,device=storage_device)
        if len(inference_state['obj_ids_active'])==0:
            _untracked_case(inference_state,frame_idx,resize_to_mem_dim)
            return
        masks = []
        for obj_id in inference_state['obj_ids_active']:
            obj_idx = inference_state['obj_id_to_idx'][obj_id]
            out = inference_state['output_dict_per_obj'][obj_idx]['non_cond_frame_outputs'].get(frame_idx,None)
            if out is None:
                out = inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'][frame_idx]
            if out['object_score_logits'].item() > 0:
                masks.append(out['pred_masks'])
        # downsampling to mem res
        if len(masks)==0:
            _untracked_case(inference_state,frame_idx,resize_to_mem_dim)
            return
        masks = torch.cat(masks,dim=0).to(device=device, non_blocking=True)
        if resize_to_mem_dim:
            masks = F.interpolate(
                masks.float(),
                size=(masks.size(-2) // 4, masks.size(-1) // 4),
                align_corners=False,
                mode="bilinear",
                antialias=True,  # use antialias for downsampling
            ) > 0 
        else:
            masks = masks>0
            
        tracked_area = masks.any(dim=0, keepdim=True)
        if r_dilation is not None and r_erosion is not None:
            if dilation_first:
                # morphological OPENING
                tracked_area = bin_mask_dilation(tracked_area, r_dilation)
                tracked_area = bin_mask_erosion(tracked_area, r_erosion)
            else:
                # morphological CLOSING
                tracked_area = bin_mask_erosion(tracked_area, r_erosion)
                tracked_area = bin_mask_dilation(tracked_area, r_dilation)
        elif r_dilation is not None:
            # morphological dilation via max-pool on a binary mask
            tracked_area = bin_mask_dilation(tracked_area, r_dilation)
        elif r_erosion is not None:
            # morphological erosion via max-pool on a binary mask
            tracked_area = bin_mask_erosion(tracked_area, r_erosion)
        inference_state['tracked_area'][frame_idx] = tracked_area.to(device=storage_device, non_blocking=True)

    def _update_tracked_area(self, inference_state, frame_idx, new_masks, r_dilation = None, r_erosion = None, dilation_first = True, resize_to_mem_dim = True):
        device = inference_state["device"]
        storage_device = inference_state["storage_device"]
        tracked_area = inference_state['tracked_area'].get(frame_idx,None)
        if tracked_area is None:
            if resize_to_mem_dim:
                size = (1, 1, self.image_size // 16, self.image_size // 16)
            else:
                size = (1, 1, self.image_size // 4, self.image_size // 4)
            tracked_area = torch.zeros(size,dtype=bool,device=device)
        size = tracked_area.shape[-2:]
        tracked_area=tracked_area.to(device=device, non_blocking=True)
        if size!=new_masks.shape[-2:]:
            new_masks = F.interpolate(
                new_masks.float(),
                size=size,
                align_corners=False,
                mode="bilinear",
                antialias=True,  # use antialias for downsampling
            ) > 0
        else:
            new_masks = new_masks > 0 
        if r_dilation is not None and r_erosion is not None:
            if dilation_first:
                # morphological OPENING
                new_masks = bin_mask_dilation(new_masks, r_dilation)
                new_masks = bin_mask_erosion(new_masks, r_erosion)
            else:
                # morphological CLOSING
                new_masks = bin_mask_erosion(new_masks, r_erosion)
                new_masks = bin_mask_dilation(new_masks, r_dilation)
        elif r_dilation is not None:
            # morphological dilation via max-pool on a binary mask
            new_masks = bin_mask_dilation(new_masks, r_dilation)
        elif r_erosion is not None:
            # morphological erosion via max-pool on a binary mask
            new_masks = bin_mask_erosion(new_masks, r_erosion)
        tracked_area = torch.cat([tracked_area,new_masks],dim=0)
        tracked_area = tracked_area.any(dim=0, keepdim=True)
        inference_state['tracked_area'][frame_idx] = tracked_area.to(device=device, non_blocking=True)
        return tracked_area





    def _obj_id_to_idx(self, inference_state, obj_id):
        """Map client-side object id to model-side object index."""
        obj_idx = inference_state["obj_id_to_idx"].get(obj_id, None)
        if obj_idx is not None:
            return obj_idx

        # We always allow adding new objects (including after tracking starts).
        allow_new_object = True
        if allow_new_object:
            # get the next object slot
            obj_idx = len(inference_state["obj_id_to_idx"])
            inference_state["obj_id_to_idx"][obj_id] = obj_idx
            inference_state["obj_idx_to_id"][obj_idx] = obj_id
            inference_state["obj_ids"] = list(inference_state["obj_id_to_idx"])
            # set up input and output structures for this object
            inference_state["point_inputs_per_obj"][obj_idx] = {}
            inference_state["mask_inputs_per_obj"][obj_idx] = {}
            inference_state["output_dict_per_obj"][obj_idx] = {
                "cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
                "non_cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
            }
            inference_state["temp_output_dict_per_obj"][obj_idx] = {
                "cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
                "non_cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
            }
            inference_state["frames_tracked_per_obj"][obj_idx] = {}
            return obj_idx
        else:
            raise RuntimeError(
                f"Cannot add new object id {obj_id} after tracking starts. "
                f"All existing object ids: {inference_state['obj_ids']}. "
                f"Please call 'reset_state' to restart from scratch."
            )

    def _obj_idx_to_id(self, inference_state, obj_idx):
        """Map model-side object index to client-side object id."""
        return inference_state["obj_idx_to_id"][obj_idx]

    def _get_obj_num(self, inference_state):
        """Get the total number of unique object ids received so far in this session."""
        return len(inference_state["obj_idx_to_id"])

    @torch.inference_mode()
    def add_new_points_or_box(
        self,
        inference_state,
        frame_idx,
        obj_id,
        points=None,
        labels=None,
        clear_old_points=True,
        normalize_coords=True,
        box=None,
        return_mask=True,
        return_high_res=True
    ):
        """Add new points to a frame."""
        obj_idx = self._obj_id_to_idx(inference_state, obj_id)
        point_inputs_per_frame = inference_state["point_inputs_per_obj"][obj_idx]
        mask_inputs_per_frame = inference_state["mask_inputs_per_obj"][obj_idx]

        if (points is not None) != (labels is not None):
            raise ValueError("points and labels must be provided together")
        if points is None and box is None:
            raise ValueError("at least one of points or box must be provided as input")

        if points is None:
            points = torch.zeros(0, 2, dtype=torch.float32)
        elif not isinstance(points, torch.Tensor):
            points = torch.tensor(points, dtype=torch.float32)
        if labels is None:
            labels = torch.zeros(0, dtype=torch.int32)
        elif not isinstance(labels, torch.Tensor):
            labels = torch.tensor(labels, dtype=torch.int32)
        if points.dim() == 2:
            points = points.unsqueeze(0)  # add batch dimension
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)  # add batch dimension

        # If `box` is provided, we add it as the first two points with labels 2 and 3
        # along with the user-provided points (consistent with how SAM 2 is trained).
        if box is not None:
            if not clear_old_points:
                raise ValueError(
                    "cannot add box without clearing old points, since "
                    "box prompt must be provided before any point prompt "
                    "(please use clear_old_points=True instead)"
                )
            if not isinstance(box, torch.Tensor):
                box = torch.tensor(box, dtype=torch.float32, device=points.device)
            box_coords = box.reshape(1, 2, 2)
            box_labels = torch.tensor([2, 3], dtype=torch.int32, device=labels.device)
            box_labels = box_labels.reshape(1, 2)
            points = torch.cat([box_coords, points], dim=1)
            labels = torch.cat([box_labels, labels], dim=1)

        if normalize_coords:
            video_H = inference_state["video_height"]
            video_W = inference_state["video_width"]
            points = points / torch.tensor([video_W, video_H]).to(points.device)
        # scale the (normalized) coordinates by the model's internal image size
        points = points * self.image_size
        points = points.to(inference_state["device"])
        labels = labels.to(inference_state["device"])

        if self.debug:
            if box is not None:
                x0, y0 = points[0,0].tolist()
                x1, y1 = points[0,1].tolist()
                print(f"[debug] frame={frame_idx}"
                    f"  box_px=({x0:.1f},{y0:.1f}) to ({x1:.1f},{y1:.1f})"
                    f"  size=({x1-x0:.1f},{y1-y0:.1f})")

        if not clear_old_points:
            point_inputs = point_inputs_per_frame.get(frame_idx, None)
        else:
            point_inputs = None
        point_inputs = concat_points(point_inputs, points, labels)

        point_inputs_per_frame[frame_idx] = point_inputs
        mask_inputs_per_frame.pop(frame_idx, None)
        # If this frame hasn't been tracked before, we treat it as an initial conditioning
        # frame, meaning that the inputs points are to generate segments on this frame without
        # using any memory from other frames, like in SAM. Otherwise (if it has been tracked),
        # the input points will be used to correct the already tracked masks.
        obj_frames_tracked = inference_state["frames_tracked_per_obj"][obj_idx]
        is_init_cond_frame = frame_idx not in obj_frames_tracked
        # whether to track in reverse time order
        if is_init_cond_frame:
            reverse = False
        else:
            reverse = obj_frames_tracked[frame_idx]["reverse"]
        obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
        obj_temp_output_dict = inference_state["temp_output_dict_per_obj"][obj_idx]
        # Add a frame to conditioning output if it's an initial conditioning frame or
        # if the model sees all frames receiving clicks/mask as conditioning frames.
        is_cond = is_init_cond_frame or self.add_all_frames_to_correct_as_cond
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"

        # Get any previously predicted mask logits on this object and feed it along with
        # the new clicks into the SAM mask decoder.
        prev_sam_mask_logits = None
        # lookup temporary output dict first, which contains the most recent output
        # (if not found, then lookup conditioning and non-conditioning frame output)
        prev_out = obj_temp_output_dict[storage_key].get(frame_idx)
        output_tag='temp_'
        if prev_out is None:
            output_tag = ''
            prev_out = obj_output_dict["cond_frame_outputs"].get(frame_idx)
            if prev_out is None:
                prev_out = obj_output_dict["non_cond_frame_outputs"].get(frame_idx)

        if prev_out is not None and prev_out["pred_masks"] is not None:
            device = inference_state["device"]
            prev_sam_mask_logits = prev_out["pred_masks"].to(device, non_blocking=True)
            # Clamp the scale of prev_sam_mask_logits to avoid rare numerical issues.
            prev_sam_mask_logits = torch.clamp(prev_sam_mask_logits, -32.0, 32.0)
        current_out, _ = self._run_single_frame_inference(
            inference_state=inference_state,
            output_dict=obj_output_dict,  # run on the slice of a single object
            frame_idx=frame_idx,
            batch_size=1,  # run on the slice of a single object
            is_init_cond_frame=is_init_cond_frame,
            point_inputs=point_inputs,
            mask_inputs=None,
            reverse=reverse,
            # Skip the memory encoder when adding clicks or mask. We execute the memory encoder
            # at the beginning of `propagate_in_video` (after user finalize their clicks). This
            # allows us to enforce non-overlapping constraints on all objects before encoding
            # them into memory.
            run_mem_encoder = False,
            prev_sam_mask_logits=prev_sam_mask_logits,
        )
        # Add the output to the output dict (to be used as future memory)
        obj_temp_output_dict[storage_key][frame_idx] = current_out

        # Resize the output mask to the original video resolution
        # TODO : SKIP WHEN OFFLINE PROPAGATION
        obj_ids = inference_state["obj_ids"]
        if return_mask:
            if return_high_res:
                consolidated_out = self._consolidate_temp_output_across_obj(
                    inference_state,
                    frame_idx,
                    is_cond=is_cond,
                    consolidate_at_video_res=True,
                )
                _, video_res_masks = self._get_orig_video_res_output(
                    inference_state, consolidated_out["pred_masks_video_res"]
                )
            else:
                video_res_masks = obj_temp_output_dict[storage_key][frame_idx]["pred_masks"]
        else:
            video_res_masks = None
        return frame_idx, obj_ids, video_res_masks

    def add_new_points(self, *args, **kwargs):
        """Deprecated method. Please use `add_new_points_or_box` instead."""
        return self.add_new_points_or_box(*args, **kwargs)

    @torch.inference_mode()
    def add_new_mask(
        self,
        inference_state,
        frame_idx,
        obj_id,
        mask,
    ):
        """Add new mask to a frame."""
        obj_idx = self._obj_id_to_idx(inference_state, obj_id)
        point_inputs_per_frame = inference_state["point_inputs_per_obj"][obj_idx]
        mask_inputs_per_frame = inference_state["mask_inputs_per_obj"][obj_idx]

        if not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.bool)
        assert mask.dim() == 2
        mask_H, mask_W = mask.shape
        mask_inputs_orig = mask[None, None]  # add batch and channel dimension
        mask_inputs_orig = mask_inputs_orig.float().to(inference_state["device"])

        # resize the mask if it doesn't match the model's image size
        if mask_H != self.image_size or mask_W != self.image_size:
            mask_inputs = torch.nn.functional.interpolate(
                mask_inputs_orig,
                size=(self.image_size, self.image_size),
                align_corners=False,
                mode="bilinear",
                antialias=True,  # use antialias for downsampling
            )
            mask_inputs = (mask_inputs >= 0.5).float()
        else:
            mask_inputs = mask_inputs_orig

        mask_inputs_per_frame[frame_idx] = mask_inputs
        point_inputs_per_frame.pop(frame_idx, None)
        # If this frame hasn't been tracked before, we treat it as an initial conditioning
        # frame, meaning that the inputs points are to generate segments on this frame without
        # using any memory from other frames, like in SAM. Otherwise (if it has been tracked),
        # the input points will be used to correct the already tracked masks.
        obj_frames_tracked = inference_state["frames_tracked_per_obj"][obj_idx]
        is_init_cond_frame = frame_idx not in obj_frames_tracked
        # whether to track in reverse time order
        if is_init_cond_frame:
            reverse = False
        else:
            reverse = obj_frames_tracked[frame_idx]["reverse"]
        obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
        obj_temp_output_dict = inference_state["temp_output_dict_per_obj"][obj_idx]
        # Add a frame to conditioning output if it's an initial conditioning frame or
        # if the model sees all frames receiving clicks/mask as conditioning frames.
        is_cond = is_init_cond_frame or self.add_all_frames_to_correct_as_cond
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"

        current_out, _ = self._run_single_frame_inference(
            inference_state=inference_state,
            output_dict=obj_output_dict,  # run on the slice of a single object
            frame_idx=frame_idx,
            batch_size=1,  # run on the slice of a single object
            is_init_cond_frame=is_init_cond_frame,
            point_inputs=None,
            mask_inputs=mask_inputs,
            reverse=reverse,
            # Skip the memory encoder when adding clicks or mask. We execute the memory encoder
            # at the beginning of `propagate_in_video` (after user finalize their clicks). This
            # allows us to enforce non-overlapping constraints on all objects before encoding
            # them into memory.
            run_mem_encoder=False,
        )
        # Add the output to the output dict (to be used as future memory)
        obj_temp_output_dict[storage_key][frame_idx] = current_out

        # Resize the output mask to the original video resolution
        obj_ids = inference_state["obj_ids"]
        consolidated_out = self._consolidate_temp_output_across_obj(
            inference_state,
            frame_idx,
            is_cond=is_cond,
            consolidate_at_video_res=True,
        )
        _, video_res_masks = self._get_orig_video_res_output(
            inference_state, consolidated_out["pred_masks_video_res"]
        )
        return frame_idx, obj_ids, video_res_masks

    def _get_orig_video_res_output(self, inference_state, any_res_masks):
        """
        Resize the object scores to the original video resolution (video_res_masks)
        and apply non-overlapping constraints for final output.
        """
        device = inference_state["device"]
        video_H = inference_state["video_height"]
        video_W = inference_state["video_width"]
        any_res_masks = any_res_masks.to(device, non_blocking=True)
        if any_res_masks.shape[-2:] == (video_H, video_W):
            video_res_masks = any_res_masks
        else:
            video_res_masks = torch.nn.functional.interpolate(
                any_res_masks,
                size=(video_H, video_W),
                mode="bilinear",
                align_corners=False,
            )
        if self.non_overlap_masks:
            video_res_masks = self._apply_non_overlapping_constraints(video_res_masks)
        return any_res_masks, video_res_masks

    def _consolidate_temp_output_across_obj(
        self,
        inference_state,
        frame_idx,
        is_cond,
        consolidate_at_video_res=False,
    ):
        """
        Consolidate the per-object temporary outputs in `temp_output_dict_per_obj` on
        a frame into a single output for all objects, including
        1) fill any missing objects either from `output_dict_per_obj` (if they exist in
           `output_dict_per_obj` for this frame) or leave them as placeholder values
           (if they don't exist in `output_dict_per_obj` for this frame);
        2) if specified, rerun memory encoder after apply non-overlapping constraints
           on the object scores.
        """
        batch_size = self._get_obj_num(inference_state)
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"
        # Optionally, we allow consolidating the temporary outputs at the original
        # video resolution (to provide a better editing experience for mask prompts).
        if consolidate_at_video_res:
            consolidated_H = inference_state["video_height"]
            consolidated_W = inference_state["video_width"]
            consolidated_mask_key = "pred_masks_video_res"
        else:
            consolidated_H = consolidated_W = self.image_size // 4
            consolidated_mask_key = "pred_masks"

        # Initialize `consolidated_out`. Its "maskmem_features" and "maskmem_pos_enc"
        # will be added when rerunning the memory encoder after applying non-overlapping
        # constraints to object scores. Its "pred_masks" are prefilled with a large
        # negative value (NO_OBJ_SCORE) to represent missing objects.
        consolidated_out = {
            consolidated_mask_key: torch.full(
                size=(batch_size, 1, consolidated_H, consolidated_W),
                fill_value=NO_OBJ_SCORE,
                dtype=torch.float32,
                device=inference_state["storage_device"],
            ),
        }
        for obj_idx in range(batch_size):
            obj_temp_output_dict = inference_state["temp_output_dict_per_obj"][obj_idx]
            obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
            out = obj_temp_output_dict[storage_key].get(frame_idx, None)
            # If the object doesn't appear in "temp_output_dict_per_obj" on this frame,
            # we fall back and look up its previous output in "output_dict_per_obj".
            # We look up both "cond_frame_outputs" and "non_cond_frame_outputs" in
            # "output_dict_per_obj" to find a previous output for this object.
            if out is None:
                out = obj_output_dict["cond_frame_outputs"].get(frame_idx, None)
            if out is None:
                out = obj_output_dict["non_cond_frame_outputs"].get(frame_idx, None)
            # If the object doesn't appear in "output_dict_per_obj" either, we skip it
            # and leave its mask scores to the default scores (i.e. the NO_OBJ_SCORE
            # placeholder above) and set its object pointer to be a dummy pointer.
            if out is None:
                continue
            # Add the temporary object output mask to consolidated output mask
            obj_mask = out["pred_masks"]
            consolidated_pred_masks = consolidated_out[consolidated_mask_key]
            if obj_mask.shape[-2:] == consolidated_pred_masks.shape[-2:]:
                consolidated_pred_masks[obj_idx : obj_idx + 1] = obj_mask
            else:
                # Resize first if temporary object mask has a different resolution
                resized_obj_mask = torch.nn.functional.interpolate(
                    obj_mask,
                    size=consolidated_pred_masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                consolidated_pred_masks[obj_idx : obj_idx + 1] = resized_obj_mask

        return consolidated_out
    

    def _clear_old_state(self, frame_idx, inference_state, extra_safe = True):
        if not self.clear_old_state:
            return

        r = self.memory_temporal_stride_for_eval
        assert r > 0, "memory_temporal_stride_for_eval must be ≥1"
        last_idx = inference_state["num_frames"] - 1
        final_frame = frame_idx == last_idx and (
            not inference_state.get("stream_mode", False)
            or inference_state.get("stream_has_ended", False)
        )

        clear_frame_idx = frame_idx - r * self.num_maskmem - r
        if final_frame:
            clear_frame_idxs = range(clear_frame_idx, frame_idx + 1)
        else:
            clear_frame_idxs = (clear_frame_idx,)

        # keys we keep per frame
        if self.keep_lowres_pred:
            keys_to_keep = ("obj_ptr", "object_score_logits", "pred_masks")
        else:
            keys_to_keep = ("obj_ptr", "object_score_logits")

        out_per_obj = inference_state['output_dict_per_obj']

        if extra_safe:
            # removing everything when old enough
            for obj_idx, obj_pack in out_per_obj.items():
                non_cond = obj_pack['non_cond_frame_outputs']
                ncmem_frames_clean = list(non_cond.keys())[:-self.max_obj_ptrs_in_encoder-1]
                for cidx in ncmem_frames_clean:
                    non_cond.pop(cidx, None)
                cond = obj_pack['cond_frame_outputs']
                cmem_frames_clean = list(cond.keys())[:-self.cmem_max_frame_in_att-1]
                for cidx in cmem_frames_clean:
                    cond.pop(cidx, None)

        for cidx in clear_frame_idxs:
            if cidx < 0:
                continue

            # Drop image ref quickly
            imgs = inference_state.get('images', None)
            if isinstance(imgs, list) and cidx < len(imgs):
                imgs[cidx] = None
            if final_frame and cidx == last_idx and 'images' in inference_state:
                # final cleanup only once
                inference_state.pop('images', None)

            for obj_idx, obj_pack in out_per_obj.items():
                non_cond = obj_pack['non_cond_frame_outputs']
                out = non_cond.get(cidx, None)
                if out is not None:
                    # Rebuild dict with only kept keys in one shot (fast drop of the rest)
                    kept = {k: out[k] for k in keys_to_keep if k in out}

                    # Optional boolean compression on low-priority stream
                    if self.keep_lowres_pred and self.store_lowres_pred_as_bool and ('pred_masks' in kept):
                        pm = kept['pred_masks']
                        # do it on GPU asynchronously if tensor is cuda
                        if torch.is_tensor(pm) and pm.is_cuda and _bg_stream is not None:
                            with torch.cuda.stream(_bg_stream):
                                kept['pred_masks'] = (pm > 0)
                            # no sync; we won't use these masks again on the main stream
                        else:
                            kept['pred_masks'] = (pm > 0)

                    # Replace the whole frame entry (dropping references to everything else)
                    non_cond[cidx] = kept
        

                    # # Prune obj_ptr only if we exceed the cap; avoid O(window) scan
                    # # Maintain a running count in state to make this O(1)
                    # counter_key = ('_ptr_count', obj_idx)
                    # ptr_count = obj_pack.get(counter_key, 0)
                    # # Update running count for frames in (cidx+1 ... frame_idx-1)
                    # # (If you already update this elsewhere when you add frames, you can drop this.)
                    # if 'obj_ptr' in kept:
                    #     # we keep current frame; nothing to add
                    #     pass
                    # # If count is high, drop ptr now
                    # if ptr_count >= self.max_obj_ptrs_in_encoder and 'obj_ptr' in kept:
                    #     kept.pop('obj_ptr', None)

                # full conditional cleaning at the end
                if final_frame and cidx == last_idx:
                    cond = obj_pack['cond_frame_outputs']
                    # Build new (smaller) dict instead of deleting per-key
                    new_cond = {}
                    for pfidx, pout in cond.items():
                        kept2 = {k: pout[k] for k in keys_to_keep[1:] if k in pout}  # keep score (+ masks if enabled)
                        if self.keep_lowres_pred and self.store_lowres_pred_as_bool and ('pred_masks' in kept2):
                            pm2 = kept2['pred_masks']
                            if torch.is_tensor(pm2) and pm2.is_cuda and _bg_stream is not None:
                                with torch.cuda.stream(_bg_stream):
                                    kept2['pred_masks'] = (pm2 > 0)
                            else:
                                kept2['pred_masks'] = (pm2 > 0)
                        if kept2:
                            new_cond[pfidx] = kept2
                    obj_pack['cond_frame_outputs'] = new_cond

        if hasattr(self, "scores_history"):
            clear_before = frame_idx - self.object_variance_window - 1
            for oid, hist in list(self.scores_history.items()):
                for t in list(hist.keys()):
                    if t < clear_before:
                        hist.pop(t, None)

        


        # Conditional memory cleaning of objects not tracked anymore
        obj_ids_2_clear_cmem = inference_state['obj_ids_2_clear_cmem']
        for i in range(len(obj_ids_2_clear_cmem) - 1, -1, -1):
            obj_id = obj_ids_2_clear_cmem[i]
            if hasattr(self, "cmem_matched_quality"):
                inference_state['cmem_matched_quality']['current'].pop(obj_id,None)
                inference_state['cmem_matched_quality']['previous'].pop(obj_id,None) 
                inference_state['cmem_occ_status']['previous'].pop(obj_id,None) 
            obj_idx = inference_state['obj_id_to_idx'][obj_id]
            cond = out_per_obj[obj_idx]['cond_frame_outputs']
            # Replace with filtered dict in one shot
            clear_cond = {}
            for pfidx, pout in cond.items():
                kept2 = {k: pout[k] for k in keys_to_keep[1:] if k in pout}
                if self.keep_lowres_pred and self.store_lowres_pred_as_bool and ('pred_masks' in kept2):
                    pm2 = kept2['pred_masks']
                    if torch.is_tensor(pm2) and pm2.is_cuda and _bg_stream is not None:
                        with torch.cuda.stream(_bg_stream):
                            kept2['pred_masks'] = (pm2 > 0)
                    else:
                        kept2['pred_masks'] = (pm2 > 0)
                if kept2:
                    clear_cond[pfidx] = kept2
                if 'frames_with_active_references' in inference_state:
                    inference_state['frames_with_active_references'][pfidx].pop(obj_id,None)
                    if len(inference_state['frames_with_active_references'][pfidx])==0:
                        inference_state['frames_with_active_references'].pop(pfidx,None)
            out_per_obj[obj_idx]['cond_frame_outputs'] = clear_cond
            obj_ids_2_clear_cmem.pop(i)

        if 'tracked_area' in inference_state:
            safe_horizon_idx = frame_idx - (1+self.num_maskmem)
            for pfidx in list(inference_state['tracked_area'].keys()):
                if pfidx < safe_horizon_idx and pfidx not in inference_state['frames_with_active_references']:
                    inference_state['tracked_area'].pop(pfidx)
                    if hasattr(self,"cos_pruning") and self.cos_pruning:
                        if isinstance(self._cosim_map,dict):
                            self._cosim_map.pop(pfidx,None)

        if 'ta_for_pruning' in inference_state:
            safe_horizon_idx = frame_idx - (1+self.num_maskmem)
            for pfidx in list(inference_state['ta_for_pruning'].keys()):
                if pfidx < safe_horizon_idx and pfidx not in inference_state['frames_with_active_references']:
                    inference_state['ta_for_pruning'].pop(pfidx)
                    if hasattr(self,"cos_pruning") and self.cos_pruning:
                        if isinstance(self._cosim_map,dict):
                            self._cosim_map.pop(pfidx,None)

        # if hasattr(self,"cos_pruning") and self.cos_pruning:
        #     safe_horizon_idx = frame_idx - (1+self.num_maskmem) - 6*self.cmem_max_frame_in_att * self.cmem_update_freq
        #     for pfidx in list(self._cosim_map.keys()):
        #         if pfidx < safe_horizon_idx:
        #             self._cosim_map.pop(pfidx,None)


        # ---- collectors (throttled) ----
        # Cheap gen-0 collection sometimes; full GC very rarely or at the very end.
        if (frame_idx % GC_INTERVAL_FRAMES == 0) or final_frame:
            try:
                gc.collect(0)  # gen-0 only (fast)
            except TypeError:
                gc.collect()

        # Return CUDA cache to driver only if it has grown a lot; avoid per-frame syncs
        if torch.device(inference_state["device"]).type == "cuda":
            reserved = torch.cuda.memory_reserved()
            allocated = torch.cuda.memory_allocated()
            idle = reserved - allocated
            if (idle > CUDA_CACHE_THRESHOLD) or final_frame:
                torch.cuda.empty_cache()

    def _set_as_unfound_in_frame(
            self,
            inference_state,
            obj_idx,
            frame_idx,
            storage_key = 'all',
            score_logits = -10, # corresponds to the artificial negative pixel score used in NOC
            reencode_memory = True,
            hard_no_obj_ptr = False,
            use_obj_score_for_pix = True,
    ):  
        if use_obj_score_for_pix:
            pixel_fill_value = score_logits # less strong no obj score to account for the confusioness of the found feature
        else:
            pixel_fill_value = NO_OBJ_SCORE
        with torch.no_grad():
            if storage_key == 'all':
                storage_keys = ['cond_frame_outputs','non_cond_frame_outputs']
            else:
                storage_keys = [storage_key]
            for storage_key in storage_keys:
                out = inference_state['output_dict_per_obj'].get(obj_idx,{}).get(storage_key,{}).get(frame_idx,None)
                if out is not None:
                    targ_device = self.no_obj_ptr.device
                    src_device = out['object_score_logits'].device
                    if src_device != targ_device:
                        out['object_score_logits'] = out['object_score_logits'].to(targ_device, non_blocking=True)
                        out['obj_ptr'] = out['obj_ptr'].to(targ_device, non_blocking=True)
                    out['object_score_logits'].fill_(score_logits)
                    out['pred_masks'].fill_(pixel_fill_value)
                    is_obj_appearing = out['object_score_logits']>self.lost_score_thd
                    if self.soft_no_obj_ptr and not hard_no_obj_ptr:
                        lambda_is_obj_appearing = out['object_score_logits'].sigmoid()
                    else:
                        lambda_is_obj_appearing = is_obj_appearing.float()
                    obj_ptr = out['obj_ptr'] 
                    if self.fixed_no_obj_ptr:
                        obj_ptr = lambda_is_obj_appearing * obj_ptr
                    out['obj_ptr'] = obj_ptr + (1 - lambda_is_obj_appearing) * self.no_obj_ptr

                    # out['object_score_logits'].fill_(score_logits)
                    # out['pred_masks'].fill_(pixel_fill_value)
                    if src_device != targ_device:
                        out['object_score_logits'] = out['object_score_logits'].to(src_device, non_blocking=True)
                        out['obj_ptr'] = out['obj_ptr'].to(src_device, non_blocking=True)
                    if reencode_memory:
                        shp =  out['pred_masks'].shape
                        hres_shape = (*shp[:-2], self.image_size, self.image_size)
                        high_res_masks = torch.full(
                            size = hres_shape,
                            fill_value = pixel_fill_value,
                            device = inference_state["device"],
                            dtype = out['pred_masks'].dtype
                        )
                        maskmem_features, maskmem_pos_enc = self._run_memory_encoder(
                            inference_state=inference_state,
                            frame_idx=frame_idx,
                            batch_size=1,  # run on the slice of a single object
                            high_res_masks=high_res_masks,
                            object_score_logits=out["object_score_logits"],
                            # these frames are what the user interacted with
                            is_mask_from_pts=False,
                        )
                        out["maskmem_features"] = maskmem_features
                        out["maskmem_pos_enc"] = maskmem_pos_enc
                        
    def _update_conditional_memory(
            self,
            inference_state,
            frame_idx,
            rerun_encoding = False
    ):
        boxes = inference_state['detections']["matched"]["bboxes"].get(frame_idx,None)
        if boxes is None:
            # if no active trackers there is no potention cond mem to update
            # note that even a tracking result without detection matched is stored in ['detections']["matched"] with class = -1
            return
        obj_ids = list(boxes.keys())
        if self.cmem_update_iou_thd is not None:
            
            obj_id_to_iou_idx = {obj_ids[det_idx]: det_idx for det_idx in range(len(obj_ids))}
            # if self.iou_from_mask:
            #     masks = []
            #     for obj_id in obj_ids:
            #         obj_idx = inference_state['obj_id_to_idx'][obj_id]
            #         mask = inference_state['output_dict_per_obj'][obj_idx]['non_cond_frame_outputs'].get(frame_idx,{}).get('pred_masks',None)
            #         if mask is None:
            #             mask = inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'].get(frame_idx,{}).get('pred_masks',None)
            #         if mask is None:
            #             raise Exception(f"No pred_masks found for {obj_id} @frame {frame_idx}")
            #         masks.append(mask[0:1])
            #     iou = masks_iou_matrix_torch_fast(torch.cat(masks,dim=0))
            # else:
            # # orig bug
            # all_bboxes = deepcopy(boxes)
            all_bboxes = list(boxes.values())
            masks = []
            for obj_id in boxes.keys():
                obj_idx = inference_state['obj_id_to_idx'][obj_id]
                mask = inference_state['output_dict_per_obj'][obj_idx]['non_cond_frame_outputs'].get(frame_idx,{}).get('pred_masks',None)
                if mask is None:
                    mask = inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'].get(frame_idx,{}).get('pred_masks',None)
                masks.append(mask)
            if len(inference_state['detections']["unresolved"]["bboxes"].get(frame_idx,[])) > 0:
                # # orig bug
                # unmatched_boxes = inference_state['detections']["unresolved"]["bboxes"][frame_idx]
                # all_bboxes.update(unmatched_boxes)
                # # fix
                unmatched_boxes = inference_state['detections']["unresolved"]["bboxes"][frame_idx]
                all_bboxes += list(unmatched_boxes.values())
            all_bboxes = np.array(all_bboxes)
            # here oreder is ; det_lidx ; seg_lidx ; and we have obj_id_to_iou_idx [ obj_id --> det_lidx]
            # obj_locidx_2_id 
            # in miou case, there are not umatched element to take into account
            iou = bbox_iou_numpy(all_bboxes, all_bboxes)   
            miou = masks_iou_matrix_torch_fast(torch.cat(masks,dim=0))

        MIOU_THD = 0.03
            
        for obj_id in obj_ids:#inference_state['obj_idx_to_id'].keys():
            try:
                obj_idx = inference_state['obj_id_to_idx'][obj_id]
            except Exception as e:
                print('---------------------------------------------------------------------------')
                print(e)
                print(f'\nFRAME INDEX : {frame_idx}')
                if obj_id in inference_state["obj_ids_active"]:
                    print(f'\nobj_id {obj_id} in inference_state["obj_ids_active"]')
                if obj_id in inference_state["obj_ids_2_clear_cmem"]:
                    print(f'\nobj_id {obj_id} in inference_state["obj_ids_2_clear_cmem"]')
                if obj_id in inference_state["detections"]['matched']["bboxes"][frame_idx]:
                    print(f'\ninference_state["detections"][{obj_id}](categorie,score) = ({inference_state["detections"]["matched"]["categories"][frame_idx][obj_id]},{inference_state["detections"]["matched"]["scores"][frame_idx][obj_id]})')
                if obj_id in inference_state["occ_merged_objects"]['merged_obj_id_2_reference_obj_id']:
                    print(f"\ninference_state['occ_merged_objects']['merged_obj_id_2_reference_obj_id'] : {inference_state['occ_merged_objects']['merged_obj_id_2_reference_obj_id'][obj_id]}")
                    print(f"\ninference_state['occ_merged_objects']['merged_obj_id_2_merging_frame_idx'] : {inference_state['occ_merged_objects']['merged_obj_id_2_merging_frame_idx'][obj_id]}")
                raise Exception(e)
            nc_outputs = inference_state['output_dict_per_obj'][obj_idx]['non_cond_frame_outputs'].get(frame_idx,None)
            if nc_outputs is not None:
                last_cond_frame = max(inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'].keys())
                update_mem = False
                if (frame_idx - last_cond_frame) > self.cmem_update_freq:   
                    if self.cmem_update_iou_thd is None:
                        update_mem = True
                    else:
                        obj_iou_idx = obj_id_to_iou_idx[obj_id]
                        iou[obj_iou_idx, obj_iou_idx] = 0
                        if iou[obj_iou_idx].max() <= self.cmem_update_iou_thd:# and miou[obj_iou_idx].max() <= MIOU_THD:
                            update_mem = True
                if update_mem:
                    if 'frames_with_active_references' in inference_state:
                        inference_state['frames_with_active_references'].setdefault(frame_idx,{})[obj_id] = True
                    # if not rerun_encoding:
                    inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'][frame_idx] = copy.deepcopy(nc_outputs)
                        # remove from nc_outputs ? Check if should make a diff or no (if cond and non_cond mem are processed differently --> only token order but should make no difference?)
            #

    def _resolve_overlappers_simple(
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
        
        merges = []
        for i in range(n):
            for j in range(i):
                    
                    i_id = obj_locidx_2_id[i]
                    j_id = obj_locidx_2_id[j]
                    i_idx = inference_state['obj_id_to_idx'][i_id]
                    j_idx = inference_state['obj_id_to_idx'][j_id]


                    if ious[i,j]>=self.occ_iou_thd:
                        # checking who is the oldest object
                        i_id = obj_locidx_2_id[i]
                        j_id = obj_locidx_2_id[j]
                        i_idx = inference_state['obj_id_to_idx'][i_id]
                        j_idx = inference_state['obj_id_to_idx'][j_id]
                        i_first_frame = min(inference_state['frames_tracked_per_obj'][i_idx].keys())
                        j_first_frame = min(inference_state['frames_tracked_per_obj'][j_idx].keys())
                        if i_first_frame < j_first_frame:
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

    def _clear_detector_img_cache(self, inference_state, frame_idx):
        inference_state['images_detector'].pop(frame_idx, None)

    def run_detector(self, frame_idx, inference_state, clear_im_from_cache=True):
        """
        Run detector and store results in inference_state
        Detector and detection results expect same API as RFDETR
        """
        # TODO: 
        # inference_state['cached_features'][frame_idx][0] stores an already downsampled version of the image
        # add a full-size / detector-im-size frame-image storage for the detector if we want to use higher resolution for it
        # in our use case we use almost same res for sam2 and detector so doesnt really impact (1024 vs 1120)
        image_detector = wait_for_frame(
            inference_state['images_detector'], frame_idx,
            error_source=inference_state.get('images'),
            max_trials=MAX_ASYNC_LOAD_TRIAL,
        )
        
        with torch.autocast("cuda", enabled=True):
            detections = self.detector.predict(image_detector, threshold=self.detector_conf_thd)
            # detections = sv.Detection(proc(detections)) # for other detectors
            # --> to do so you can reimplement/override run_detector() directly on instantiated object
        if clear_im_from_cache:
            self._clear_detector_img_cache(inference_state, frame_idx)
        if self.tracked_classes is not None:
            detections = filter_classes(detections, self.tracked_classes)

        if self.iou_thd_det_nms is not None:
            # CLASS "DUPLICATE" FILTERING
            detections = filter_detections_nms(
                detections,
                iou_thd=self.iou_thd_det_nms,          
                class_agnostic=False, 
            )

        if self.multi_det_filter_tol is not None: # use None to not filter
            # TRUE "DUPLICATE" POSSIBLE CLASS FILTERING -> keep most confident
            detections = filter_multiple_detections(detections, self.multi_det_filter_tol)
        for det_id in range(len(detections.confidence)):
            inference_state['detections']["unresolved"]["bboxes"].setdefault(frame_idx,{})[det_id] =  detections.xyxy[det_id]
            inference_state['detections']["unresolved"]["categories"].setdefault(frame_idx,{})[det_id] =  detections.class_id[det_id]
            inference_state['detections']["unresolved"]["scores"].setdefault(frame_idx,{})[det_id] =  detections.confidence[det_id]

    def _match_det2track(self, frame_idx, inference_state, keep_det_boxes = False):
        """
        Matching between detection and tracked objects
        """
        UNDETECTED_CLASS = -1
        UNDETECTED_SCORE = -1
        # # # retrieving bbox from presently tracked objects (segments)
        # if keep_det_boxes:
        #     inference_state['detections']["current_bbox_from_segs"] = {}
        #     for obj_id in inference_state['obj_ids_active']:
        #         obj_idx = inference_state["obj_id_to_idx"][obj_id]
        #         for storage_key in ['cond_frame_outputs','non_cond_frame_outputs']:
        #             if frame_idx in inference_state['output_dict_per_obj'][obj_idx][storage_key]:
        #                 mask = inference_state['output_dict_per_obj'][obj_idx][storage_key][frame_idx]['pred_masks'][0] # we asumme single-mask pred
        #                 is_obj_appearing = torch.any(mask.flatten().float() > 0.0).item()
        #                 # faster alt: is_obj_appearing = object_score_logits > 0 but less gen (score not always computed)
        #                 if is_obj_appearing:
        #                     inference_state['detections']["current_bbox_from_segs"][obj_id] = mask2bbox_torch(
        #                         masks = mask,
        #                         actual_im_size = (inference_state['video_width'],inference_state['video_height']) # scaling bbox to original im-size
        #                     )
        #                     break
        if len(inference_state['detections']["unresolved"]["bboxes"].get(frame_idx, {})) == 0:
            # no det cases
            det_boxes = np.array([])
        else:
            det_boxes = np.array(list(inference_state['detections']["unresolved"]["bboxes"][frame_idx].values()))
        # seg_boxes = np.array(list(inference_state['detections']["current_bbox_from_segs"].values()))
        seg_boxes = list(inference_state['detections']["current_bbox_from_segs"].values())
        if len(seg_boxes) == 0:
            seg_boxes = np.array([])
        else:
            seg_boxes = np.stack(seg_boxes)

        # matching detections with tracked objects
        matches, unmatched_seg, unmatched_det = matching_hungarian(
            seg_boxes     = seg_boxes, 
            det_boxes     = det_boxes, 
            iou_threshold = self.iou_thd_det2track_match # under which we don't consider match,
        )
        # updating matched objects dictionaries
        # print('\nMATCHES')
        # print(matches)
        # print('')
        idx_seg_2_obj_id = list(inference_state['detections']["current_bbox_from_segs"].keys())
        idx_det_2_det_id = list(inference_state['detections']["unresolved"]["bboxes"].get(frame_idx,{}).keys())
        for idx_seg, idx_det, iou_match in matches:
            obj_id = idx_seg_2_obj_id[idx_seg]
            det_id = idx_det_2_det_id[idx_det]
            det_bboxes =  inference_state['detections']["unresolved"]["bboxes"][frame_idx].pop(det_id)
            if keep_det_boxes:
                inference_state['detections']["matched"]["bboxes"].setdefault(frame_idx,{})[obj_id] = det_bboxes
            else:
                inference_state['detections']["matched"]["bboxes"].setdefault(frame_idx,{})[obj_id] = inference_state['detections']["current_bbox_from_segs"][obj_id]  
            inference_state['detections']["matched"]["bboxes_from_det"].setdefault(frame_idx,{})[obj_id] = det_bboxes
            inference_state['detections']["matched"]["categories"].setdefault(frame_idx,{})[obj_id] = inference_state['detections']["unresolved"]["categories"][frame_idx].pop(det_id)
            inference_state['detections']["matched"]["scores"].setdefault(frame_idx,{})[obj_id] = inference_state['detections']["unresolved"]["scores"][frame_idx].pop(det_id)
            if self.cmem_update_match_thd is not None:
                inference_state.setdefault('cmem_matched_quality',{'previous':{},'current':{}})['current'][obj_id] = iou_match
        # adding object found by tracking with no detection mask (potential FN resolutions)
        for idx_seg in unmatched_seg:
            obj_id = idx_seg_2_obj_id[idx_seg]
            obj_idx = inference_state["obj_id_to_idx"][obj_id]
            storage_key = 'non_cond_frame_outputs'
            obj_score = inference_state['output_dict_per_obj'][obj_idx][storage_key].get(frame_idx,{'object_score_logits':None})['object_score_logits'] 
            if obj_score is None:
                storage_key = 'cond_frame_outputs'
                obj_score = inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'].get(frame_idx,{'object_score_logits':None})['object_score_logits'] 
            self.max_successive_unmatched = 4
            drop_mask_as_likely_duplicate = False
            # succ_unmatched = 1
            # if self.max_successive_unmatched is not None:
                
            #     first_ofidx = min([fidx for fidx in inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'].keys()])
            #     for prev_frame_idx in range(frame_idx-1,max(-1,frame_idx-self.max_successive_unmatched-1),-1):
            #         prv_class = inference_state['detections']["matched"]["categories"].get(prev_frame_idx,{obj_id:None}).get(obj_id,None)
            #         prv_score = inference_state['output_dict_per_obj'][obj_idx]['non_cond_frame_outputs'].get(prev_frame_idx,{'object_score_logits':0})['object_score_logits']
            #         if (prv_class is None and prev_frame_idx>=first_ofidx) or prv_class == UNDETECTED_CLASS or prv_score < 1:
            #             succ_unmatched+=1
            #         else:
            #             break
            #     if succ_unmatched > self.max_successive_unmatched-1:
            #         drop_mask_as_likely_duplicate = True
            if drop_mask_as_likely_duplicate or (self.fn_res_score_thd is not None and obj_score.item() < self.fn_res_score_thd):
                self._set_as_unfound_in_frame(
                    inference_state = inference_state,
                    obj_idx         = obj_idx,
                    frame_idx       = frame_idx,
                    storage_key     = 'all',
                    score_logits    = -10,
                    reencode_memory = True,
                    hard_no_obj_ptr = False,
                    use_obj_score_for_pix = True,
                )
                self.lost_counter[obj_id] = self.lost_counter.get(obj_id,0) + 1 
                
                if drop_mask_as_likely_duplicate:
                    # NEW : We also count this as a potential confuser --> dropping successive ones faster
                    last = self.confusion_last_frame.get(obj_id, None)
                    # consecutive confusion counter
                    if last is not None and frame_idx == last + 1:
                        self.confusion_counter[obj_id] = self.confusion_counter.get(obj_id, 0) + 1 # succ_unmatched
                    else:
                        self.confusion_counter[obj_id] = 1 # succ_unmatched
                    self.confusion_last_frame[obj_id] = frame_idx
            else:
                # list(inference_state['detections']["current_bbox_from_segs"].keys())[idx_seg]
                inference_state['detections']["matched"]["bboxes"].setdefault(frame_idx,{})[obj_id] = inference_state['detections']["current_bbox_from_segs"][obj_id] 
                inference_state['detections']["matched"]["bboxes_from_det"].setdefault(frame_idx,{})[obj_id] = None
                inference_state['detections']["matched"]["categories"].setdefault(frame_idx,{})[obj_id] = UNDETECTED_CLASS
                if UNDETECTED_SCORE >= 0:
                    inference_state['detections']["matched"]["scores"].setdefault(frame_idx,{})[obj_id] = UNDETECTED_SCORE
                else:
                    # we use sam2 logit score
                    inference_state['detections']["matched"]["scores"].setdefault(frame_idx,{})[obj_id] = obj_score.sigmoid().item()
                    # else:
                    #     raise(f'A segmentation results is stored in "current_bbox_from_segs" for obj {obj_id} at frame {frame_idx}\nHowever no exitsting entry could be found in "output_dict_per_obj"')
                if self.cmem_update_match_thd is not None:
                    inference_state.setdefault('cmem_matched_quality',{'previous':{},'current':{}})['current'][obj_id] = 0

    def _assign_obj_id(self,existing_ids):
        if len(existing_ids) == 0:
            new_obj_id = 0
        else:
            new_obj_id = max(existing_ids) + 1
        return new_obj_id
    
    @torch.inference_mode()
    def _add_untracked_obj_super_contrast(
            self, 
            frame_idx, 
            inference_state, 
            return_masks = False,
            consolidate = True, # encode the memory output
    ):
        """
        Adding untracked objects as new prompts
        """
        new_obj_idxs = []
        masks = {} #if return_masks else None
        if len(inference_state['detections']["unresolved"]["bboxes"].get(frame_idx,[])) == 0:
            return masks, new_obj_idxs
        
        det_bboxes = (inference_state['detections']["unresolved"]["bboxes"][frame_idx])
        det_ids = list(det_bboxes.keys())
        det_id2idx = {det_ids[det_idx]: det_idx for det_idx in range(len(det_ids))}
        
        matched_boxes = inference_state['detections']["matched"]["bboxes"].get(frame_idx,{})
        
        
        all_bboxes = list(det_bboxes.values())
        all_bboxes += list(matched_boxes.values())
        iou_idx_2_obj_id = {lidx+len(det_id2idx) : obj_id for lidx,obj_id in enumerate(matched_boxes.keys())}
        
        
        ious = bbox_iou_numpy(np.array(all_bboxes))
        
        device = inference_state["device"]
        storage_device = inference_state["storage_device"]
        obj_idx_to_det_id = {}
        tracked_area_from_prop = inference_state['tracked_area'].get(frame_idx,torch.zeros((1, 1, self.image_size // 4, self.image_size // 4),dtype=torch.bool,device=device)).clone()
        tracked_area = tracked_area_from_prop.clone().to(device, non_blocking=True)
        for det_id in det_ids:
            bbox = inference_state['detections']["unresolved"]["bboxes"][frame_idx][det_id].copy()
            # checking limiting tracking conditions : UNCERTAINTY
            if self.uncertainty_classes and self.no_init_from_uncertainty:
                if inference_state['detections']["unresolved"]["categories"][frame_idx][det_id] in self.uncertainty_classes:
                    continue
            # checking limiting tracking conditions : CONF
            if self.conf_thd_new_tracker is not None:
                if inference_state['detections']["unresolved"]["scores"][frame_idx][det_id] < self.conf_thd_new_tracker:
                    continue
            # checking limiting tracking conditions : IOU
            
            num_obj = ious.shape[1]
            det_idx = det_id2idx[det_id]
       
            contrastive_initiatiation = False
            occluders_locidx = np.arange(num_obj)[ious[det_idx] >= 0.05]
            # checking that the occluder already tracked (otherwise impossible to know which one is in front)
            occluder_ids = []
            occluder_idxs = []
            occluder_masks = []
            occlusion_mask = None
            for occluder_locidx in occluders_locidx:
                if occluder_locidx in iou_idx_2_obj_id and occluder_locidx!=det_idx:
                    occluder_id = iou_idx_2_obj_id[occluder_locidx]
                    occluder_idx = inference_state['obj_id_to_idx'][occluder_id]
                    occluder_ids.append(occluder_id)
                    occluder_idxs.append(occluder_idx)
                    
                    
                    mask = inference_state['output_dict_per_obj'][occluder_idx]['non_cond_frame_outputs'].get(frame_idx,{'pred_masks':None})['pred_masks']
                    if mask is None:
                        mask = inference_state['output_dict_per_obj'][occluder_idx]['cond_frame_outputs'].get(frame_idx,{'pred_masks':None})['pred_masks']
                    if mask is None:
                        mask = inference_state['temp_output_dict_per_obj'][occluder_idx]["cond_frame_outputs"].get(frame_idx,{'pred_masks':None})['pred_masks']
                    if mask is None:
                        print(f"\nEMPTY MASK FOR FRAME {frame_idx} OBJ {occluder_idx} NUM OCCLUSION {len(occluder_idxs)}")
                        continue
                    # at indiv level for subobj score later
                    occ_mask = intersec_bbox_mask(
                        bbox            = bbox,
                        mask            = mask.to(device, non_blocking=True) > 0, # tracked_area, # nope ta include himself so 
                        clamp_to_image  = True,
                        img_size_bbox   = (inference_state["video_height"],inference_state["video_width"])
                    )
                    occluder_masks.append(occ_mask) #mask > 0) 
                    if occlusion_mask is None:
                        occlusion_mask = occluder_masks[-1]
                    else:
                        occlusion_mask = occlusion_mask | occluder_masks[-1]
            ocluded_area = 0
            if occlusion_mask is not None:
                
                mask_res = occlusion_mask.shape[-2:] 
                box_area_mas_res =  (mask_res[1] * (bbox[2] - bbox[0]) / inference_state["video_width"]) * (mask_res[0] * (bbox[3] - bbox[1]) / inference_state["video_height"])
                if box_area_mas_res <= 1: #safeguard but normally filtered before
                    continue
                # ocluded_area = intersec_bbox_mask(
                #     bbox            = bbox,
                #     mask            = occlusion_mask, # tracked_area, # nope ta include himself so 
                #     clamp_to_image  = True,
                #     img_size_bbox   = (inference_state["video_height"],inference_state["video_width"])
                # ).sum().item() / box_area_mas_res
                ocluded_area = occlusion_mask.sum().item()  / box_area_mas_res
                
                if ocluded_area > self.iou_thd_new_tracker:
                    # alternatively or in complement we could cancel track init 
                    # from prompt who get an initia logit score too low
                    continue
            
            existing_ids = inference_state['obj_ids']
            if self.occlusion_manager is not None:
                # we ensure not reusing previously merged and removed object to allow eventual post-processing in online mode
                existing_ids += list(inference_state['occ_merged_objects']['merged_obj_id_2_reference_obj_id'].keys())
            new_obj_id = self._assign_obj_id(existing_ids)
            inference_state['obj_ids_active'].append(new_obj_id)
            # add_new_points_or_box() calls _obj_id_to_idx()
            # which handle the initialisation of a new object in inference_state
            # also performs mask frame pred and store res in 
            # temp_output_dict_per_obj --> requires conso (memo enco)
            if self.debug:
                tracker = self
                print("LiAMSAM_Base top level .training:", tracker.training)
                print("sam_prompt_encoder    .training:", tracker.sam_prompt_encoder.training)
                print("sam_mask_decoder      .training:", tracker.sam_mask_decoder.training)
                print("memory_encoder        .training:", tracker.memory_encoder.training)

            bbox = inference_state['detections']["unresolved"]["bboxes"][frame_idx][det_id].copy()
            if self.iou_thd_contrastive_nt is not None and ocluded_area > self.iou_thd_contrastive_nt:
                negative_points = []
                for lidx,occluder_idx in enumerate(occluder_idxs):
                    mask = occluder_masks[lidx]
                    mask = intersec_bbox_mask(
                        bbox           = bbox,
                        mask           = mask.to(device, non_blocking=True),
                        clamp_to_image = True,
                        rounding       = "floor_ceil",   # "floor_ceil" or "round"
                        img_size_bbox  = (inference_state["video_height"],inference_state["video_width"]),
                    ) 
                    if mask.sum().item() <= 9:
                        continue
                    # deterministic:
                    negative_points.append(
                        mask_convex_center(
                            mask                = mask,
                            return_as_numpy     = True,
                            original_image_size = (inference_state["video_height"],inference_state["video_width"]),
                            shape               = "square",   # "square" (fast) or "disk" (accurate)
                            eps                 = 1e-6, 
                    ))
                    # # faster but introduce some randomness (very small thougt)
                    # negative_points.append(sample_points_from_mask(
                    #     mask                = mask,
                    #     n                   = 3,
                    #     return_as_numpy     = True,
                    #     original_image_size = (inference_state["video_height"],inference_state["video_width"])
                    # ))
                if len(negative_points) > 0:
                    # if negative_points[0].shape[0]>1:
                    #     negative_points = np.concatenate(negative_points, axis=0)
                    # else:
                    negative_points = np.stack(negative_points, axis=0)
                    points_labels =  np.zeros(negative_points.shape[0], np.int32)
                    print(f"\nAdding {negative_points.shape[0]} contrastive points")
                else:
                    negative_points = None
                    points_labels = None
                _, _, res_masks = self.add_new_points_or_box(
                        inference_state,
                        frame_idx,
                        obj_id = new_obj_id,
                        points = negative_points,
                        labels = points_labels,
                        box = bbox,
                        normalize_coords=True, # we expect detector to give box relative to original im format
                        return_mask=return_masks,
                        return_high_res=False
                    )
            else:
                _, _, res_masks = self.add_new_points_or_box(
                    inference_state,
                    frame_idx,
                    obj_id = new_obj_id,
                    box = bbox,
                    normalize_coords=True, # we expect detector to give box relative to original im format
                    return_mask=return_masks,
                    return_high_res=False
                )
            new_obj_idx = inference_state["obj_id_to_idx"][new_obj_id]
            new_masks=inference_state['temp_output_dict_per_obj'][new_obj_idx]["cond_frame_outputs"][frame_idx]["pred_masks"].to(device, non_blocking=True)
            if self.iou_thd_init_dupplicate is not None:
                bin = new_masks>0
                mi = bin & tracked_area
                dupplicate_area = (mi.sum() / bin.sum()).item()
                if dupplicate_area > self.iou_thd_init_dupplicate:
                    self.remove_object(inference_state,new_obj_id)
                    print(f"\n ~~ REJECTING LKELY DUPPLICATE : {dupplicate_area}")
                    continue
                else:
                    print(f"\n ~~ DUPPLICATE-RISK : {dupplicate_area}")
            if self.subobj_score_thd is not None and len(occluder_masks)>0:
                mask_bbox = mask2bbox_torch(
                    masks = new_masks,
                    actual_im_size = (inference_state['video_width'],inference_state['video_height']),
                    return_array = True
                )

                miou = pairwise_miou_from_logits(
                    # torch.tensor(
                        torch.cat(
                            [new_masks , torch.stack(occluder_masks,dim=0).unsqueeze(1)],
                            dim=0
                        )
                    # )
                )
                
                num_obj_int = (miou[0,1:]>self.subobj_score_thd).sum().item()

                if num_obj_int > 1:
                    self.remove_object(inference_state,new_obj_id)
                    print(f"\n ~~ REJECTING LIKELY SUBOBJECT : {num_obj_int} overlap above {self.subobj_score_thd}")
                    continue
                else:
                    print(f"\n ~~ SUBOBJECT-RISK ")


                # # METH 1 
                # subobj_iou = 1 - bbox_iou_numpy(np.expand_dims(bbox,0),np.expand_dims(mask_bbox,0))[0][0]
                
                
                
                # # METH 2
                # #  ior --> [ 1 = mask-fit-box ; Inf=mask -null ]
                # # subobj_iou = bbox_ior_numpy(np.expand_dims(bbox,0),boxes_ref=np.expand_dims(mask_bbox,0))[0][0] - 1
                # # area_maskbox = bbox_area_numpy(np.expand_dims(mask_bbox,0))
                # # if area_maskbox == 0:
                # #     subobj_iou = np.inf
                # # else:
                # #     subobj_iou = (bbox_area_numpy(np.expand_dims(bbox,0))/area_maskbox)[0] - 1
                
                # # # METH 3
                # # ref_box = bbox
                # # w = ref_box[2] - ref_box[0]
                # # h = ref_box[3] - ref_box[1]
                # # # signed gaps: positive => bbox extends beyond mask on that side
                # # diff_edges = np.array([
                # #     mask_bbox[0] - bbox[0],   # left gap  (positive if bbox is further left)
                # #     mask_bbox[1] - bbox[1],   # top gap   (positive if bbox is higher)
                # #     bbox[2] - mask_bbox[2],   # right gap (positive if bbox is further right)
                # #     bbox[3] - mask_bbox[3],   # bottom gap(positive if bbox is lower)
                # # ], dtype=float)
                # # # normalize: horizontal by width, vertical by height
                # # diff_edges[[0, 2]] /= w
                # # diff_edges[[1, 3]] /= h
                # # subobj_iou = np.max(diff_edges)  # worst (largest) side where bbox exceeds mask
                
                # if np.isfinite(subobj_iou) and subobj_iou > self.subobj_score_thd :
                #     self.remove_object(inference_state,new_obj_id)
                #     print(f"\n ~~ REJECTING LIKELY SUBOBJECT : {subobj_iou}")
                #     continue
                # else:
                #     print(f"\n ~~ SUBOBJECT-RISK : {subobj_iou}")

            
            # updating tracked area and adding object to the list of constrastive initiater
            iou_idx_2_obj_id[det_idx] = new_obj_id
            tracked_area = self._update_tracked_area(
                inference_state,
                frame_idx,
                new_masks=new_masks,
                resize_to_mem_dim=False)
            if 'frames_with_active_references' in inference_state:
                inference_state['frames_with_active_references'].setdefault(frame_idx,{})[new_obj_id] = True
            new_obj_idxs.append(new_obj_idx)
            if self.lost_counter is not None:
                self.lost_counter[new_obj_id] = 0
            obj_idx_to_det_id[new_obj_idx] = det_id
        # Non-overlapping constraints and memory encoding
        # we place here the original logic of propagate_in_video_preflight
        for new_obj_idx in new_obj_idxs:
            new_obj_id = inference_state["obj_idx_to_id"][new_obj_idx]
            det_id = obj_idx_to_det_id[new_obj_idx] 
            storage_key = "cond_frame_outputs"
            obj_output_dict = inference_state["output_dict_per_obj"][new_obj_idx]
            obj_temp_output_dict = inference_state["temp_output_dict_per_obj"][new_obj_idx]
            out = obj_temp_output_dict.get(storage_key,None)
            if out is not None:
                out = out.get(frame_idx, None)
            if out is None:
                raise('WE SHOULD ALWAYS HAVE A TEMP COND_FRAME_OUTPUT AFTER ADD_BOX')
            
            # if out.get('maskmem_features', None) is not None:
            #     inference_state["output_dict_per_obj"][new_obj_idx][storage_key][frame_idx]  = obj_temp_output_dict
            #     inference_state["temp_output_dict_per_obj"][new_obj_idx][storage_key][frame_idx] = None
            # else:
            # if we used _apply_non_overlapping_constraints and therefore skipped mem-encoding in add_box 
            high_res_masks = torch.nn.functional.interpolate(
                out["pred_masks"].to(inference_state["device"]),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
            maskmem_features, maskmem_pos_enc = self._run_memory_encoder(
                inference_state=inference_state,
                frame_idx=frame_idx,
                batch_size=1,  # run on the slice of a single object
                high_res_masks=high_res_masks,
                object_score_logits=out["object_score_logits"],
                # these frames are what the user interacted with
                is_mask_from_pts=True,
            )
            out["maskmem_features"] = maskmem_features
            out["maskmem_pos_enc"] = maskmem_pos_enc

            obj_output_dict[storage_key][frame_idx] = out
            obj_temp_output_dict[storage_key].clear()

            # updating detections dicts
            bbox = inference_state['detections']["unresolved"]["bboxes"][frame_idx].pop(det_id)
            inference_state['detections']["matched"]["bboxes"].setdefault(frame_idx,{})[new_obj_id] = bbox
            inference_state['detections']["matched"]["bboxes_from_det"].setdefault(frame_idx,{})[new_obj_id] = bbox
            inference_state['detections']["matched"]["categories"].setdefault(frame_idx,{})[new_obj_id] = inference_state['detections']["unresolved"]["categories"][frame_idx].pop(det_id)
            inference_state['detections']["matched"]["scores"].setdefault(frame_idx,{})[new_obj_id] = inference_state['detections']["unresolved"]["scores"][frame_idx].pop(det_id)
            if return_masks:
                masks[new_obj_id] = obj_output_dict[storage_key][frame_idx]['pred_masks'][0:1] 
            # inference_state["frames_tracked_per_obj"][new_obj_idx][frame_idx] = {
            #     "reverse": False
            # }
        # Non-overlapping constraints and memptu encoding
        # reseting tracked_area to compute properly afte overlap-resolutions
        inference_state['tracked_area'][frame_idx] = tracked_area_from_prop 
        
        return masks, new_obj_idxs 


    def _tracker_checks_and_get_bbox(
            self,
            inference_state,
            obj_idx,
            frame_idx,
            storage_key
        ):
        """
        We filter unlikely objects and retrieving bbox from relevant ones
        In particular mask with tiny or huge resulting bbox areas
        And eventually exclude result with scores under self.lost_score_thd if > 0
        For those thracking result we consider relevant and keep we store the resulting bbox
        """
        #----------------------------------------------------------
        # retrieving bbox from presently tracked objects (segments)
        out = inference_state['output_dict_per_obj'][obj_idx][storage_key][frame_idx]
        obj_id = inference_state['obj_idx_to_id'][obj_idx]
         # we asumme single-mask pred
        # is_obj_appearing = torch.any(mask.flatten().float() > 0.0).item()
        # # faster alt: is_obj_appearing = object_score_logits > 0 but less gen ? (score not always computed ?)
        object_score_logits = out['object_score_logits'].item() 
        if object_score_logits > self.lost_score_thd:
            mask = out['pred_masks'][0:1]
            track_bbox = mask2bbox_torch(
                masks = mask,
                actual_im_size = (inference_state['video_width'],inference_state['video_height']) # scaling bbox to original im-size
            )
            if track_bbox is None:
                print('TRACK BOX IS NONE')
                print('mask\n',mask)
            if track_bbox is None or len(track_bbox)==0:
                track_box_area = 0
            else:
                # track_box_area = bbox_area_numpy(np.array([track_bbox]))[0]
                track_box_area = bbox_area_numpy(track_bbox)#[0]
            if track_box_area<20 or track_box_area>0.8*self.im_area:
                self._set_as_unfound_in_frame(
                    inference_state = inference_state,
                    obj_idx         = obj_idx,
                    frame_idx       = frame_idx,
                    storage_key     = 'all',
                    score_logits    = -10,
                    reencode_memory = True,
                    hard_no_obj_ptr = False,
                    use_obj_score_for_pix = True,
                )
            else:
                inference_state['detections']["current_bbox_from_segs"][obj_id] = track_bbox#[0]
        elif object_score_logits > 0 and object_score_logits <= self.lost_score_thd:
            self._set_as_unfound_in_frame(
                    inference_state = inference_state,
                    obj_idx         = obj_idx,
                    frame_idx       = frame_idx,
                    storage_key     = 'all',
                    score_logits    = -10,
                    reencode_memory = True,
                    hard_no_obj_ptr = False,
                    use_obj_score_for_pix = True,
                )

        #----------------------------------------------------------


    @torch.inference_mode()
    def propagate_mot_offline(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
        verbose=2,
        # offline results are consolidated in inference_state with a lag with respect to the tracking step (eg. overlapping resolution etc)
        # the yieds from online_results (propagate_mot) on the other end instance won't benefit from potential improvment form overlapping-manager
    ):
        """
        Offline results are consolidated in inference_state with a lag with respect to the tracking step (eg. overlapping resolution etc)
        Yieds from online_results - propagate_mot() - on the other end instance won't benefit from potential improvment form overlapping-manager
        propagate_mot_offline() allow for faster propagation if we only care about the consolidate results (this skips the online yields upsamplings)
        """
        if self.clear_old_state and not self.keep_lowres_pred:
            # not blocking but not advised
            print("\nWARNING : Propagating offline without keeping lowres mask result in the definitive loss of segmentation results\n")
        inference_state["processed_frame_count"] = 0
        for _ in self.propagate_mot(
            inference_state,
            start_frame_idx=start_frame_idx,
            max_frame_num_to_track=max_frame_num_to_track,
            reverse=reverse,
            yield_online_results = False,
            verbose=verbose
            ):
            inference_state["processed_frame_count"] += 1

    @torch.inference_mode()
    def propagate_mot(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
        yield_online_results = True,
        verbose=1,
        # offline results are consolidated result in inference_state at the end of full propagation
        # online_results for instance won't benefit from potential improvment form overlapping-manager
        # not yielding online result avoid unecessary creation of temporary masks (saving memory and risizing operations)
    ):
        if self.__class__.__name__=="LiAMSAM" and self.depth_module is None:
            self.use_depth = False
        """Propagate detected objects across frames to track in the entire video."""        
        num_frames = inference_state["num_frames"]
        # set start index, end index, and processing order
        if start_frame_idx is None:
            # default: start from the earliest frame with input points
            start_frame_idx = min(
                t
                for obj_output_dict in inference_state["output_dict_per_obj"].values()
                for t in obj_output_dict["cond_frame_outputs"]
            )
        if max_frame_num_to_track is None:
            # default: track all the frames in the video
            max_frame_num_to_track = num_frames
        if reverse:
            end_frame_idx = max(start_frame_idx - max_frame_num_to_track, 0)
            if start_frame_idx > 0:
                processing_order = range(start_frame_idx, end_frame_idx - 1, -1)
            else:
                processing_order = []  # skip reverse tracking if starting from frame 0
        else:
            end_frame_idx = min(
                start_frame_idx + max_frame_num_to_track, num_frames - 1
            )
            processing_order = range(start_frame_idx, end_frame_idx + 1)

        prof = IntervalProfiler(PROFILING_INTERVAL_FRAMES, device=inference_state.get("device")) if PROFILING_INTERVAL_FRAMES is not None else None
        for frame_idx in tqdm(processing_order, desc="propagate in video"):
            cm = prof.ctx("frame_total") if (prof and getattr(prof, "ctx", None)) else nullcontext()
            with cm:
                inference_state['detections']["current_bbox_from_segs"] = {}
                obj_ids = inference_state["obj_ids_active"]
                obj_idxs = [inference_state["obj_id_to_idx"][obj_id] for obj_id in obj_ids]
                batch_size = len(obj_idxs)#self._get_obj_num(inference_state)
                if verbose>0:
                    print(f'\nTracking {batch_size} objects...')
                pred_masks_per_obj = [None] * batch_size
                
                # no batching if few objects
                # TODO : maybe include an upper batch size limit + dynamic cpu offload when too much object
                # if len(obj_idxs) > 3:
                if len(obj_idxs)>0 or (getattr(self,"cos_pruning",False) and self._cosim_map is None):
                    if self.__class__.__name__ in ["LiAMSAM","LiAMSAM_Pruning"] and inference_state["batched_inference"]:
                        pred_masks_per_obj = self._propagate_masks_batched(obj_idxs, inference_state, pred_masks_per_obj, frame_idx, yield_online_results, prof)
                    else:
                        pred_masks_per_obj = self._propagate_masks_sequential(obj_idxs, inference_state, pred_masks_per_obj, frame_idx, yield_online_results, prof)
                
                # DECTIONS
                cm = prof.ctx("run_detector") if (prof and getattr(prof, "ctx", None)) else nullcontext()
                with cm:
                    self.run_detector(frame_idx, inference_state, clear_im_from_cache=False) # updates inference_state

                # MATCHING
                cm = prof.ctx("_match_det2track") if (prof and getattr(prof, "ctx", None)) else nullcontext()
                with cm:
                    self._match_det2track(frame_idx, inference_state, keep_det_boxes = self.keep_det_boxes) # updates inference_state

                # BUILDING TRACKED AREA MASK 
                if 'tracked_area' in inference_state:
                    cm = prof.ctx("_build_tracked_area") if (prof and getattr(prof, "ctx", None)) else nullcontext()
                    with cm:
                        # High-res for CTI
                        self._build_tracked_area(inference_state,frame_idx,r_dilation = None, resize_to_mem_dim = False)
                        # FOR SPATIAL MEMORY PRUNING : low-res + eventual delaation)
                        if self.__class__.__name__ in ["LiAMSAM","LiAMSAM_Pruning"] and self.ca_mem_pruning_keep_neg_obj: 
                            self._build_tracked_map_for_pruning(inference_state,frame_idx,r_dilation = self.neg_object_dil_size)


                # DEPTH MAP ## --> before occlusion as used in oclusion
                if self.__class__.__name__=="LiAMSAM" and self.use_depth:
                    cm = prof.ctx("_depth_map_prediction", per_obj=True) if (prof and getattr(prof, "ctx", None)) else nullcontext()
                    with cm:
                        inference_state['depth_map'] = self.depth_module.infer(inference_state['images_detector'][frame_idx])["depth"]
                        inference_state['depth_map'] = F.interpolate(
                            inference_state['depth_map'].float(),
                            size=(self.image_size // 4, self.image_size // 4),
                            align_corners=False,
                            mode="bilinear",
                            antialias=True,  # use antialias for downsampling
                        ).to(dtype = torch.bfloat16)
                        # WIP TODO CONTINUE
                        print(f"DEPTH (MIN, MAX) : ({inference_state['depth_map'].min().item():.1f}, {inference_state['depth_map'].max().item():.1f})")
                
                # TODO : reset at current frame
                if frame_idx>2:
                    self._clear_detector_img_cache(inference_state, frame_idx-2)

                
                # OCCLUSIONS
                if self.occlusion_manager is not None:
                    if self.occlusion_manager=='iou_simple':
                        cm = prof.ctx("_resolve_overlappers_simple") if (prof and getattr(prof, "ctx", None)) else nullcontext()
                        with cm:
                            self._resolve_overlappers_simple(inference_state,frame_idx,verbose=verbose)
                    elif self.occlusion_manager=='iou_mix':
                        cm = prof.ctx("_resolve_overlappers_mix") if (prof and getattr(prof, "ctx", None)) else nullcontext()
                        with cm:
                            self._resolve_overlappers_mix(inference_state,frame_idx,verbose=verbose)
                    else:
                        raise Exception(f"OCCLUSION MANAGER {self.occlusion_manager} IS NOT IMPLEMENTED")

                if self.__class__.__name__=="LiAMSAM" and self.use_depth:
                    cm = prof.ctx("_resolve_bleeders") if (prof and getattr(prof, "ctx", None)) else nullcontext()
                    with cm:
                        self._resolve_bleeders(inference_state,frame_idx,verbose=verbose)
                
                # NEW TRACKERS
                if len(inference_state['detections']["unresolved"]["bboxes"].get(frame_idx,[])) > 0:
                    # updates inference_state
                    cm = prof.ctx("_add_untracked_obj") if (prof and getattr(prof, "ctx", None)) else nullcontext()
                    with cm:
                        masks, new_obj_idxs = self._add_untracked_obj_super_contrast(frame_idx, inference_state, return_masks=yield_online_results)
                    if yield_online_results:
                        obj_ids = inference_state["obj_ids_active"]
                        pred_masks_per_obj += [None] * len(new_obj_idxs)
                        device = inference_state["device"] # gpu for resize operation
                        for new_obj_idx_active, new_obj_idx in enumerate(new_obj_idxs):
                            if self.debug:
                                print("masks[inference_state['obj_idx_to_id'][new_obj_idx]]",masks[inference_state['obj_idx_to_id'][new_obj_idx]].shape)
                            pred_masks_per_obj[new_obj_idx_active] = masks[inference_state['obj_idx_to_id'][new_obj_idx]]#.to(device, non_blocking=True)
                
                # # NOC MEMORY inference_state["batched_inference"] --> TODO: TO BE REMOVED
                # if self.noc_memory:
                #     cm = prof.ctx("_encode_noc_memory") if (prof and getattr(prof, "ctx", None)) else nullcontext()
                #     with cm:
                #         self._encode_noc_memory(inference_state,frame_idx)

                # CMEM-UPDATES
                if self.cmem_update_freq is not None:
                    cm = prof.ctx("_update_conditional_memory") if (prof and getattr(prof, "ctx", None)) else nullcontext()
                    with cm:
                        self._update_conditional_memory(inference_state,frame_idx)
                
                # DROP LOST OBJECT
                if self.max_num_lost_frame is not None:
                    for obj_id in inference_state['obj_ids_active'].copy():
                        # Dropping obj_id tracking if lost for too long
                        if self.lost_counter[obj_id] > self.max_num_lost_frame:
                            inference_state['obj_ids_active'] = [oid for oid in inference_state['obj_ids_active'] if oid!=obj_id]
                            inference_state['obj_ids_2_clear_cmem'].append(obj_id) 

                # DROP CONFUSERS
                if self.max_confusion_before_droping is not None:
                    for obj_id in inference_state['obj_ids_active'].copy():
                        if self.confusion_counter.get(obj_id,0) >= self.max_confusion_before_droping:
                            inference_state['obj_ids_active'] = [oid for oid in inference_state['obj_ids_active'] if oid!=obj_id]
                            inference_state['obj_ids_2_clear_cmem'].append(obj_id)  
                            if verbose>0:
                                print(f"[DROP CONFUSER] obj={obj_id} at frame={frame_idx} count={self.confusion_counter.get(obj_id)}")
                            self.confusion_counter.pop(obj_id) 
                            self.confusion_last_frame.pop(obj_id)
                
                # 3D MOTION UPDATE : STORING 3D POSITION OF CURRENT FRAMES AND NEXT FRAME PREDICTION
                # 3D pos measures : TODO include collected position removal/cleaning of removed confuser in _resolve_overlappers
                if self.__class__.__name__=="LiAMSAM" and self.use_depth:
                    cm = prof.ctx("_collect_3D_positions", per_obj=True) if (prof and getattr(prof, "ctx", None)) else nullcontext()
                    with cm:
                        self._collect_3D_positions(inference_state, frame_idx) # reupdating last frame measure cleaned fro
                    cm = prof.ctx("_update_movement_model", per_obj=True) if (prof and getattr(prof, "ctx", None)) else nullcontext()
                    with cm:
                        self._update_movement_model(inference_state, frame_idx)
                        if self.drop_exited:
                            ms = inference_state.get('motion', {})
                            for oid, st in list(ms.get('status', {}).items()):
                                if st == 'exited' and oid in inference_state['obj_ids_active']:
                                    inference_state['obj_ids_active'].remove(oid)
                                    inference_state['obj_ids_2_clear_cmem'].append(oid)

                # PRUNING CURRENT TIMESTEP MEMORY
                if self.__class__.__name__ in ["LiAMSAM","LiAMSAM_Pruning"] and self.ca_mem_spatial_pruning:
                    cm = prof.ctx("_prune_memory") if (prof and getattr(prof, "ctx", None)) else nullcontext()
                    with cm:
                        self._prune_memory(inference_state,frame_idx) #_batched
                        self._cosim_map = None

                # CACHE MANAGER
                if self.clear_old_state:
                    cm = prof.ctx("_clear_old_state") if (prof and getattr(prof, "ctx", None)) else nullcontext()
                    with cm:
                        self._clear_old_state(frame_idx, inference_state)

                if prof is not None: prof.next_frame(frame_idx)
                # Resize the output mask to the original video resolution (we directly use
                # the mask scores on GPU for output to avoid any CPU conversion in between)

                if yield_online_results:
                    if len(pred_masks_per_obj) > 1:
                        if self.debug:
                            for i,pred_masks in enumerate(pred_masks_per_obj):
                                print(f'pred_masks {i}',pred_masks.shape)
                        all_pred_masks = torch.cat(pred_masks_per_obj, dim=0)
                    else:
                        all_pred_masks = pred_masks_per_obj[0]
                    _, video_res_masks = self._get_orig_video_res_output(
                        inference_state, all_pred_masks
                    )
                    if inference_state["offload_yield_to_cpu"]:
                        video_res_masks = video_res_masks.to('cpu',non_blocking=True)
                    yield frame_idx, obj_ids, video_res_masks
                else:
                    yield None

        if self.__class__.__name__=="LiAMSAM" and self.use_depth and verbose>0:
            print(f"\nFLAGGED   BLEEDER : {self.CT_OVP}")
            print(f"\nPROCESSED BLEEDER : {self.CT_RES}")
            print("[over]")


    # @torch.inference_mode()
    # def propagate_mot(
    #     self,
    #     inference_state,
    #     start_frame_idx=None,
    #     max_frame_num_to_track=None,
    #     reverse=False,
    #     yield_online_results = True,
    #     verbose=1,
    #     # offline results are consolidated result in inference_state at the end of full propagation
    #     # online_results for instance won't benefit from potential improvment form overlapping-manager
    #     # not yielding online result avoid unecessary creation of temporary masks (saving memory and risizing operations)
    # ):
    #     """Propagate detected objects across frames to track in the entire video."""        
    #     num_frames = inference_state["num_frames"]
    #     # set start index, end index, and processing order
    #     if start_frame_idx is None:
    #         # default: start from the earliest frame with input points
    #         start_frame_idx = min(
    #             t
    #             for obj_output_dict in inference_state["output_dict_per_obj"].values()
    #             for t in obj_output_dict["cond_frame_outputs"]
    #         )
    #     if max_frame_num_to_track is None:
    #         # default: track all the frames in the video
    #         max_frame_num_to_track = num_frames
    #     if reverse:
    #         end_frame_idx = max(start_frame_idx - max_frame_num_to_track, 0)
    #         if start_frame_idx > 0:
    #             processing_order = range(start_frame_idx, end_frame_idx - 1, -1)
    #         else:
    #             processing_order = []  # skip reverse tracking if starting from frame 0
    #     else:
    #         end_frame_idx = min(
    #             start_frame_idx + max_frame_num_to_track, num_frames - 1
    #         )
    #         processing_order = range(start_frame_idx, end_frame_idx + 1)

    #     def skip_tracking(obj_idx, pred_masks_per_obj, inference_state, frame_idx, yield_online_results):
    #             obj_id = inference_state['obj_idx_to_id'][obj_idx]
    #             self.lost_counter[obj_id] += 1
    #             if yield_online_results:
    #                 pred_masks_per_obj[obj_idx] = torch.full(
    #                     (1, 1, self.image_size//4, self.image_size//4), # todo check rule of mask size is correct for all cases
    #                     NO_OBJ_SCORE
    #                 ) 
    #             inference_state["frames_tracked_per_obj"][obj_idx][frame_idx] = {
    #                 "reverse": reverse
    #             }
    #     prof = IntervalProfiler(PROFILING_INTERVAL_FRAMES, device=inference_state.get("device"))
    #     for frame_idx in tqdm(processing_order, desc="propagate in video"):
    #         cm = prof.ctx("frame_total") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #         with cm:
    #             inference_state['detections']["current_bbox_from_segs"] = {}
    #             obj_ids = inference_state["obj_ids_active"]
    #             obj_idxs = [inference_state["obj_id_to_idx"][obj_id] for obj_id in obj_ids]
    #             batch_size = len(obj_idxs)#self._get_obj_num(inference_state)
    #             if verbose>0:
    #                 print(f'\nTracking {batch_size} objects...')
    #             pred_masks_per_obj = [None] * batch_size
    #             # cond-memory manager
    #             if self.max_active_tracking:
    #                 ct_trk = 0 # number of actively tracked object for the current fame
                        
                
    #             # no batching if few objects
    #             # TODO : maybe include an upper batch size limit + dynamic cpu offload when too much object
    #             # if len(obj_idxs) > 3:
    #             pred_masks_per_obj = self._propagate_masks_sequential(obj_idxs, inference_state, pred_masks_per_obj, frame_idx, yield_online_results, prof)
                
                
    #             # adding new untracked objects
    #             # if frame_idx < 100:
    #             # DECTIONS
    #             cm = prof.ctx("run_detector") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #             with cm:
    #                 self.run_detector(frame_idx, inference_state) # updates inference_state
                
    #             # MATCHING
    #             # keep_det_boxes = True if (self.occlusion_manager is None or self.occlusion_manager=='simple') else False
    #             cm = prof.ctx("_match_det2track") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #             with cm:
    #                 self._match_det2track(frame_idx, inference_state, keep_det_boxes = self.keep_det_boxes) # updates inference_state
                
                
                
    #             # OCCLUSIONS
    #             if self.occlusion_manager is not None:
    #                 cm = prof.ctx("_resolve_overlappers_simple") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #                 with cm:
    #                     self._resolve_overlappers_simple(inference_state,frame_idx,verbose=verbose)

    #             # NEW TRACKERS
    #             if len(inference_state['detections']["unresolved"]["bboxes"].get(frame_idx,[])) > 0:
    #                 # updates inference_state
    #                 cm = prof.ctx("_add_untracked_obj") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #                 with cm:
    #                     if self.contrastive_all_overlap and self.iou_thd_contrastive_nt is not None:
    #                         masks, new_obj_idxs = self._add_untracked_obj_super_contrast(frame_idx, inference_state, return_masks=yield_online_results)
    #                     else:
    #                         masks, new_obj_idxs = self._add_untracked_obj(frame_idx, inference_state, return_masks=yield_online_results)
    #                 if yield_online_results:
    #                     obj_ids = inference_state["obj_ids_active"]
    #                     pred_masks_per_obj += [None] * len(new_obj_idxs)
    #                     device = inference_state["device"] # gpu for resize operation
    #                     for new_obj_idx_active, new_obj_idx in enumerate(new_obj_idxs):
    #                         if self.debug:
    #                             print("masks[inference_state['obj_idx_to_id'][new_obj_idx]]",masks[inference_state['obj_idx_to_id'][new_obj_idx]].shape)
    #                         pred_masks_per_obj[new_obj_idx_active] = masks[inference_state['obj_idx_to_id'][new_obj_idx]]#.to(device, non_blocking=True)
                
    #             # # OCCLUSIONS
    #             # if self.occlusion_manager is not None:
    #             #     if self.occlusion_manager=='iou_simple':
    #             #         cm = prof.ctx("_resolve_overlappers_simple") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #             #         with cm:
    #             #             self._resolve_overlappers_simple(inference_state,frame_idx,verbose=verbose)
    #             #     elif self.occlusion_manager == 'iou_score':
    #             #         cm = prof.ctx("_resolve_overlappers_score") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #             #         with cm:
    #             #             self._resolve_overlappers_score(inference_state,frame_idx,verbose=verbose)
    #             #     elif self.occlusion_manager=='iou_mix':
    #             #         cm = prof.ctx("_resolve_overlappers_mix") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #             #         with cm:
    #             #             self._resolve_overlappers_mix(inference_state,frame_idx,verbose=verbose)
    #             #     else:
    #             #         raise Exception(f"OCCLUSION MANAGER {self.occlusion_manager} IS NOT IMPLEMENTED")

    #             # NOC MEMORYinference_state["batched_inference"]
    #             if self.noc_memory:
    #                 cm = prof.ctx("_encode_noc_memory") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #                 with cm:
    #                     self._encode_noc_memory(inference_state,frame_idx)

    #             # CMEM-UPDATES
    #             if self.cmem_update_freq is not None:
    #                 if self.cmem_update_match_thd is not None:
    #                     cm = prof.ctx("_update_conditional_memory_auto") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #                     with cm:
    #                         self._update_conditional_memory_auto(inference_state,frame_idx)
    #                 else:
    #                     cm = prof.ctx("_update_conditional_memory") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #                     with cm:
    #                         self._update_conditional_memory(inference_state,frame_idx)

                
                
                
    #             # DROP LOST OBJECT
    #             if self.max_num_lost_frame is not None:
    #                 for obj_id in inference_state['obj_ids_active'].copy():
    #                     # Dropping obj_id tracking if lost for too long
    #                     if self.lost_counter[obj_id] > self.max_num_lost_frame:
    #                         inference_state['obj_ids_active'] = [oid for oid in inference_state['obj_ids_active'] if oid!=obj_id]
    #                         inference_state['obj_ids_2_clear_cmem'].append(obj_id) 

    #             # DROP CONFUSERS
    #             if self.max_confusion_before_droping is not None:
    #                 for obj_id in inference_state['obj_ids_active'].copy():
    #                     if self.confusion_counter.get(obj_id,0) >= self.max_confusion_before_droping:
    #                         inference_state['obj_ids_active'] = [oid for oid in inference_state['obj_ids_active'] if oid!=obj_id]
    #                         inference_state['obj_ids_2_clear_cmem'].append(obj_id)  
    #                         if verbose>0:
    #                             print(f"[DROP CONFUSER] obj={obj_id} at frame={frame_idx} count={self.confusion_counter.get(obj_id)}")
    #                         self.confusion_counter.pop(obj_id) 
    #                         self.confusion_last_frame.pop(obj_id)

    #             # BUILDING TRACKED AREA MASK (FOR SPATIAL MEMORY PRUNING)
    #             if 'tracked_area' in inference_state:
    #                 cm = prof.ctx("_build_tracked_area") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #                 with cm:
    #                     # High-res for CTI
    #                     self._build_tracked_area(inference_state,frame_idx,resize_to_mem_dim=False)


    #             # CACHE MANAGER
    #             if self.clear_old_state:
    #                 cm = prof.ctx("_clear_old_state") if (prof and getattr(prof, "ctx", None)) else nullcontext()
    #                 with cm:
    #                     self._clear_old_state(frame_idx, inference_state)

    #             if prof is not None: prof.next_frame(frame_idx)
    #             # Resize the output mask to the original video resolution (we directly use
    #             # the mask scores on GPU for output to avoid any CPU conversion in between)

    #             # TODO EXCLUDE EMPTY MASKS FROM ALL UNECESSARY OPERATIONS

    #             if yield_online_results:
    #                 if len(pred_masks_per_obj) > 1:
    #                     if self.debug:
    #                         for i,pred_masks in enumerate(pred_masks_per_obj):
    #                             print(f'pred_masks {i}',pred_masks.shape)
    #                     all_pred_masks = torch.cat(pred_masks_per_obj, dim=0)
    #                 else:
    #                     all_pred_masks = pred_masks_per_obj[0]
    #                 _, video_res_masks = self._get_orig_video_res_output(
    #                     inference_state, all_pred_masks
    #                 )
    #                 if inference_state["offload_yield_to_cpu"]:
    #                     video_res_masks = video_res_masks.to('cpu',non_blocking=True)
    #                 yield frame_idx, obj_ids, video_res_masks
    #             else:
    #                 yield None

    @torch.inference_mode()
    def clear_all_prompts_in_frame(
        self, inference_state, frame_idx, obj_id, need_output=True
    ):
        """Remove all input points or mask in a specific frame for a given object."""
        obj_idx = self._obj_id_to_idx(inference_state, obj_id)

        # Clear the conditioning information on the given frame
        inference_state["point_inputs_per_obj"][obj_idx].pop(frame_idx, None)
        inference_state["mask_inputs_per_obj"][obj_idx].pop(frame_idx, None)

        temp_output_dict_per_obj = inference_state["temp_output_dict_per_obj"]
        temp_output_dict_per_obj[obj_idx]["cond_frame_outputs"].pop(frame_idx, None)
        temp_output_dict_per_obj[obj_idx]["non_cond_frame_outputs"].pop(frame_idx, None)

        # Remove the frame's conditioning output (possibly downgrading it to non-conditioning)
        obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
        out = obj_output_dict["cond_frame_outputs"].pop(frame_idx, None)
        if out is not None:
            # The frame is not a conditioning frame anymore since it's not receiving inputs,
            # so we "downgrade" its output (if exists) to a non-conditioning frame output.
            obj_output_dict["non_cond_frame_outputs"][frame_idx] = out
            inference_state["frames_tracked_per_obj"][obj_idx].pop(frame_idx, None)

        if not need_output:
            return
        # Finally, output updated masks per object (after removing the inputs above)
        obj_ids = inference_state["obj_ids"]
        is_cond = any(
            frame_idx in obj_temp_output_dict["cond_frame_outputs"]
            for obj_temp_output_dict in temp_output_dict_per_obj.values()
        )
        consolidated_out = self._consolidate_temp_output_across_obj(
            inference_state,
            frame_idx,
            is_cond=is_cond,
            consolidate_at_video_res=True,
        )
        _, video_res_masks = self._get_orig_video_res_output(
            inference_state, consolidated_out["pred_masks_video_res"]
        )
        return frame_idx, obj_ids, video_res_masks

    @torch.inference_mode()
    def reset_state(self, inference_state):
        """Remove all input points or mask in all frames throughout the video."""
        self._reset_tracking_results(inference_state)
        # Remove all object ids
        inference_state["obj_id_to_idx"].clear()
        inference_state["obj_idx_to_id"].clear()
        inference_state["obj_ids"].clear()
        inference_state["obj_ids_active"].clear()
        inference_state["point_inputs_per_obj"].clear()
        inference_state["mask_inputs_per_obj"].clear()
        inference_state["output_dict_per_obj"].clear()
        inference_state["temp_output_dict_per_obj"].clear()
        inference_state["frames_tracked_per_obj"].clear()

    def _reset_tracking_results(self, inference_state):
        """Reset all tracking inputs and results across the videos."""
        for v in inference_state["point_inputs_per_obj"].values():
            v.clear()
        for v in inference_state["mask_inputs_per_obj"].values():
            v.clear()
        for v in inference_state["output_dict_per_obj"].values():
            v["cond_frame_outputs"].clear()
            v["non_cond_frame_outputs"].clear()
        for v in inference_state["temp_output_dict_per_obj"].values():
            v["cond_frame_outputs"].clear()
            v["non_cond_frame_outputs"].clear()
        for v in inference_state["frames_tracked_per_obj"].values():
            v.clear()

    def _get_image_feature(self, inference_state, frame_idx, batch_size):
        """Compute the image features on a given frame."""
        # if frame_idx == 0 and batch_size == 1:      # only once, first object
        #     # detached clone, CPU, to avoid GPU sync issues
        #     probe = inference_state["images"][frame_idx].cpu().float()
        # Look up in the cache first
        image, backbone_out = inference_state["cached_features"].get(
            frame_idx, (None, None)
        )
        if backbone_out is None:
            # Cache miss -- we will run inference on a single image
            device = inference_state["device"]
            image = wait_for_frame(
                inference_state["images"], frame_idx,
                max_trials=MAX_ASYNC_LOAD_TRIAL, initial_wait=True,
            )
            image = image.to(device).float().unsqueeze(0)
            backbone_out = self.forward_image(image)
            # Cache the most recent frame's feature (for repeated interactions with
            # a frame; we can use an LRU cache for more frames in the future).
            inference_state["cached_features"] = {frame_idx: (image, backbone_out)}

        # expand the features to have the same dimension as the number of objects
        expanded_image = image.expand(batch_size, -1, -1, -1)
        expanded_backbone_out = {
            "backbone_fpn": backbone_out["backbone_fpn"].copy(),
            "vision_pos_enc": backbone_out["vision_pos_enc"].copy(),
        }
        for i, feat in enumerate(expanded_backbone_out["backbone_fpn"]):
            expanded_backbone_out["backbone_fpn"][i] = feat.expand(
                batch_size, -1, -1, -1
            )
        for i, pos in enumerate(expanded_backbone_out["vision_pos_enc"]):
            pos = pos.expand(batch_size, -1, -1, -1)
            expanded_backbone_out["vision_pos_enc"][i] = pos

        features = self._prepare_backbone_features(expanded_backbone_out)
        features = (expanded_image,) + features
        if getattr(self,"cos_pruning",False) and getattr(self,"_cosim_map",None) is None:
            cos_thd = self.cos_thd
            if self.cos_adative_decay:
                num_obj = max(1,len(inference_state["obj_ids_active"]))
                cos_thd = cos_thd**(num_obj)
            if not hasattr(self,"_cosim_map"): self._cosim_map = None
            if len(inference_state["obj_ids_active"]) > self.max_contrastive_obj:
                self._cosim_map = self._build_similarity_map(backbone_out["backbone_fpn"][-1].flatten(2).permute(0,2,1)[0], cos_thd)
        return features

    def _run_single_frame_inference(
        self,
        inference_state,
        output_dict,
        frame_idx,
        batch_size,
        is_init_cond_frame,
        point_inputs,
        mask_inputs,
        reverse,
        run_mem_encoder,
        prev_sam_mask_logits=None,
    ):
        """Run tracking on a single frame based on current inputs and previous memory."""
        # Retrieve correct image features
        (
            _,
            _,
            current_vision_feats,
            current_vision_pos_embeds,
            feat_sizes,
        ) = self._get_image_feature(inference_state, frame_idx, batch_size)

        # point and mask should not appear as input simultaneously on the same frame
        assert point_inputs is None or mask_inputs is None
        if self.debug and frame_idx == 0 and batch_size == 1:
            print(
                "[DEBUG] is_init_cond_frame", is_init_cond_frame,
                "run_mem_encoder", run_mem_encoder,
                "point_inputs", None if point_inputs is None else point_inputs['point_coords'],#.shape,
                "mask_inputs", None if mask_inputs is None else mask_inputs.shape,
                "mem_feats", [None if m is None else m.shape for m in output_dict["cond_frame_outputs"].values()]
            )
        current_out = self.track_step(
            frame_idx=frame_idx,
            is_init_cond_frame=is_init_cond_frame,
            current_vision_feats=current_vision_feats,
            current_vision_pos_embeds=current_vision_pos_embeds,
            feat_sizes=feat_sizes,
            point_inputs=point_inputs,
            mask_inputs=mask_inputs,
            output_dict=output_dict,
            num_frames=inference_state["num_frames"],
            track_in_reverse=reverse,
            run_mem_encoder=run_mem_encoder,
            prev_sam_mask_logits=prev_sam_mask_logits,
        )

        # optionally offload the output to CPU memory to save GPU space
        storage_device = inference_state["storage_device"]
        maskmem_features = current_out["maskmem_features"]
        if maskmem_features is not None:
            maskmem_features = maskmem_features.to(torch.bfloat16)
            maskmem_features = maskmem_features.to(storage_device, non_blocking=True)
        pred_masks_gpu = current_out["pred_masks"]
        # potentially fill holes in the predicted masks
        if self.fill_hole_area > 0:
            pred_masks_gpu = fill_holes_in_mask_scores(
                pred_masks_gpu, self.fill_hole_area
            )
        pred_masks = pred_masks_gpu.to(storage_device, non_blocking=True)
        # "maskmem_pos_enc" is the same across frames, so we only need to store one copy of it
        maskmem_pos_enc = self._get_maskmem_pos_enc(inference_state, current_out)
        # object pointer is a small tensor, so we always keep it on GPU memory for fast access
        obj_ptr = current_out["obj_ptr"]
        object_score_logits = current_out["object_score_logits"]
        if storage_device.type=='cpu':
            obj_ptr = obj_ptr.to(torch.bfloat16)
            obj_ptr = obj_ptr.to(storage_device, non_blocking=True)
            object_score_logits = object_score_logits.to(torch.bfloat16)
            object_score_logits = object_score_logits.to(storage_device, non_blocking=True)
        # make a compact version of this frame's output to reduce the state size
        compact_current_out = {
            "maskmem_features": maskmem_features,
            "maskmem_pos_enc": maskmem_pos_enc,
            "pred_masks": pred_masks,
            "obj_ptr": obj_ptr,
            "object_score_logits": object_score_logits,
        }
        if "distractor_map" in current_out:
            compact_current_out["distractor_map"] = current_out["distractor_map"]
            compact_current_out["distractor_score"] = current_out["distractor_score"].item()
        return compact_current_out, pred_masks_gpu

    def _run_memory_encoder(
        self,
        inference_state,
        frame_idx,
        batch_size,
        high_res_masks,
        object_score_logits,
        is_mask_from_pts,
    ):
        """
        Run the memory encoder on `high_res_masks`. This is usually after applying
        non-overlapping constraints to object scores. Since their scores changed, their
        memory also need to be computed again with the memory encoder.
        """
        # Retrieve correct image features
        _, _, current_vision_feats, _, feat_sizes = self._get_image_feature(
            inference_state, frame_idx, batch_size
        )
        maskmem_features, maskmem_pos_enc = self._encode_new_memory(
            current_vision_feats=current_vision_feats,
            feat_sizes=feat_sizes,
            pred_masks_high_res=high_res_masks,
            object_score_logits=object_score_logits,
            is_mask_from_pts=is_mask_from_pts,
        )

        # optionally offload the output to CPU memory to save GPU space
        storage_device = inference_state["storage_device"]
        maskmem_features = maskmem_features.to(torch.bfloat16)
        maskmem_features = maskmem_features.to(storage_device, non_blocking=True)
        # "maskmem_pos_enc" is the same across frames, so we only need to store one copy of it
        maskmem_pos_enc = self._get_maskmem_pos_enc(
            inference_state, {"maskmem_pos_enc": maskmem_pos_enc}
        )
        return maskmem_features, maskmem_pos_enc

    def _get_maskmem_pos_enc(self, inference_state, current_out):
        """
        `maskmem_pos_enc` is the same across frames and objects, so we cache it as
        a constant in the inference session to reduce session storage size.
        """
        model_constants = inference_state["constants"]
        # "out_maskmem_pos_enc" should be either a list of tensors or None
        out_maskmem_pos_enc = current_out["maskmem_pos_enc"]
        if out_maskmem_pos_enc is not None:
            if "maskmem_pos_enc" not in model_constants:
                assert isinstance(out_maskmem_pos_enc, list)
                # only take the slice for one object, since it's same across objects
                maskmem_pos_enc = [x[0:1].clone() for x in out_maskmem_pos_enc]
                model_constants["maskmem_pos_enc"] = maskmem_pos_enc
            else:
                maskmem_pos_enc = model_constants["maskmem_pos_enc"]
            # expand the cached maskmem_pos_enc to the actual batch size
            batch_size = out_maskmem_pos_enc[0].size(0)
            expanded_maskmem_pos_enc = [
                x.expand(batch_size, -1, -1, -1) for x in maskmem_pos_enc
            ]
        else:
            expanded_maskmem_pos_enc = None
        return expanded_maskmem_pos_enc

    @torch.inference_mode()
    def remove_object(self, inference_state, obj_id, strict=False, need_output=True):
        """
        Remove an object id from the tracking state. If strict is True, we check whether
        the object id actually exists and raise an error if it doesn't exist.
        """
        old_obj_idx_to_rm = inference_state["obj_id_to_idx"].get(obj_id, None)
        updated_frames = []
        # Check whether this object_id to remove actually exists and possibly raise an error.
        if old_obj_idx_to_rm is None:
            if not strict:
                return inference_state["obj_ids"], updated_frames
            raise RuntimeError(
                f"Cannot remove object id {obj_id} as it doesn't exist. "
                f"All existing object ids: {inference_state['obj_ids']}."
            )

        # If this is the only remaining object id, we simply reset the state.
        if len(inference_state["obj_id_to_idx"]) == 1:
            self.reset_state(inference_state)
            return inference_state["obj_ids"], updated_frames

        # There are still remaining objects after removing this object id. In this case,
        # we need to delete the object storage from inference state tensors.
        # Step 0: clear the input on those frames where this object id has point or mask input
        # (note that this step is required as it might downgrade conditioning frames to
        # non-conditioning ones)
        obj_input_frames_inds = set()
        obj_input_frames_inds.update(
            inference_state["point_inputs_per_obj"][old_obj_idx_to_rm]
        )
        obj_input_frames_inds.update(
            inference_state["mask_inputs_per_obj"][old_obj_idx_to_rm]
        )
        for frame_idx in obj_input_frames_inds:
            self.clear_all_prompts_in_frame(
                inference_state, frame_idx, obj_id, need_output=False
            )

        # Step 1: Update the object id mapping (note that it must be done after Step 0,
        # since Step 0 still requires the old object id mappings in inference_state)
        old_obj_ids = inference_state["obj_ids"]
        old_obj_inds = list(range(len(old_obj_ids)))
        remain_old_obj_inds = old_obj_inds.copy()
        remain_old_obj_inds.remove(old_obj_idx_to_rm)
        new_obj_ids = [old_obj_ids[old_idx] for old_idx in remain_old_obj_inds]
        new_obj_inds = list(range(len(new_obj_ids)))
        # build new mappings
        old_idx_to_new_idx = dict(zip(remain_old_obj_inds, new_obj_inds))
        inference_state["obj_id_to_idx"] = dict(zip(new_obj_ids, new_obj_inds))
        inference_state["obj_idx_to_id"] = dict(zip(new_obj_inds, new_obj_ids))
        inference_state["obj_ids"] = new_obj_ids
        inference_state["obj_ids_active"] = [obj_id for obj_id in inference_state["obj_ids_active"] if obj_id in inference_state["obj_ids"]]

        # Step 2: For per-object tensor storage, we shift their obj_idx in the dict keys.
        def _map_keys(container):
            new_kvs = []
            for k in old_obj_inds:
                v = container.pop(k)
                if k in old_idx_to_new_idx:
                    new_kvs.append((old_idx_to_new_idx[k], v))
            container.update(new_kvs)

        _map_keys(inference_state["point_inputs_per_obj"])
        _map_keys(inference_state["mask_inputs_per_obj"])
        _map_keys(inference_state["output_dict_per_obj"])
        _map_keys(inference_state["temp_output_dict_per_obj"])
        _map_keys(inference_state["frames_tracked_per_obj"])

        # Step 3: Further collect the outputs on those frames in `obj_input_frames_inds`, which
        # could show an updated mask for objects previously occluded by the object being removed
        if need_output:
            temp_output_dict_per_obj = inference_state["temp_output_dict_per_obj"]
            for frame_idx in obj_input_frames_inds:
                is_cond = any(
                    frame_idx in obj_temp_output_dict["cond_frame_outputs"]
                    for obj_temp_output_dict in temp_output_dict_per_obj.values()
                )
                consolidated_out = self._consolidate_temp_output_across_obj(
                    inference_state,
                    frame_idx,
                    is_cond=is_cond,
                    consolidate_at_video_res=True,
                )
                _, video_res_masks = self._get_orig_video_res_output(
                    inference_state, consolidated_out["pred_masks_video_res"]
                )
                updated_frames.append((frame_idx, video_res_masks))

        return inference_state["obj_ids"], updated_frames

    def _clear_non_cond_mem_around_input(self, inference_state, frame_idx):
        """
        Remove the non-conditioning memory around the input frame. When users provide
        correction clicks, the surrounding frames' non-conditioning memories can still
        contain outdated object appearance information and could confuse the model.

        This method clears those non-conditioning memories surrounding the interacted
        frame to avoid giving the model both old and new information about the object.
        """
        r = self.memory_temporal_stride_for_eval
        frame_idx_begin = frame_idx - r * self.num_maskmem
        frame_idx_end = frame_idx + r * self.num_maskmem
        batch_size = self._get_obj_num(inference_state)
        for obj_idx in range(batch_size):
            obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
            non_cond_frame_outputs = obj_output_dict["non_cond_frame_outputs"]
            for t in range(frame_idx_begin, frame_idx_end + 1):
                non_cond_frame_outputs.pop(t, None)

    def _apply_non_overlapping_constraints(self, pred_masks: torch.Tensor):
        """
        Apply non-overlapping constraints (NOC) across objects and also return:
        - pairwise IoU matrix across objects (binarized at logit>0),
        - the indices of objects whose logits were actually clamped by NOC.
        Args:
            pred_masks: [B, 1, H, W] logits for B objects on the same frame.

        Returns:
            pred_masks_noc: [B, 1, H, W] logits after NOC.
            miou:           [B,  B]      pairwise IoU matrix (pre-NOC, from logits>0).
            modified_idx:   1D LongTensor of object indices whose logits changed due to NOC.
        """
        B = pred_masks.size(0)
        device = pred_masks.device

        # 1) Compute pairwise IoU *before* NOC (so you can diagnose overlaps)
        miou = pairwise_miou_from_logits(pred_masks)

        if B == 1:
            # Nothing to clamp; nobody modified.
            return pred_masks, miou, pred_masks.new_empty((0,), dtype=torch.long)

        # 2) Standard NOC (argmax across objects; clamp losers to <= -10)
        max_obj_inds = torch.argmax(pred_masks, dim=0, keepdim=True)                 # [1,1,H,W]
        batch_obj_inds = torch.arange(B, device=device)[:, None, None, None]         # [B,1,1,1]
        keep = (max_obj_inds == batch_obj_inds)                                      # [B,1,H,W]

        original = pred_masks
        clamped   = torch.clamp(original, max=-10.0)
        pred_masks_noc = torch.where(keep, original, clamped)

        # 3) Work out which objects actually changed
        # An object is "modified" if there exists at least one pixel where:
        #   - it is NOT the argmax (keep==False), AND
        #   - its original logit was > -10 (so NOC really clamped it down).
        changed_pixels = (~keep) & (original > -10.0)                                 # [B,1,H,W]
        modified_mask_per_obj = changed_pixels.flatten(1).any(dim=1)                  # [B]
        modified_idx = torch.nonzero(modified_mask_per_obj, as_tuple=False).squeeze(1).cpu().numpy().tolist()  # [K]

        return pred_masks_noc, miou, modified_idx
    
    def _apply_non_overlapping_constraints_in_range(
        self,
        pred_masks,
        *,
        miou_range = (0.0, 1.0),   # (a, b)
        reduce = "max",                           # "mean" or "max"
    ):
        """
        Apply non-overlapping constraints (NOC) across objects, but only for objects
        whose per-object IoU statistic (vs. the other objects) lies in [a, b].
        Also return:
        - pairwise IoU matrix across objects (binarized at logit>0),
        - indices of objects whose logits were actually clamped by NOC.
        Args:
            pred_masks: [B, 1, H, W] logits for B objects on the same frame.
            miou_range: (a, b) inclusive range to decide whether to apply NOC to an object.
            reduce:     how to turn the row of pairwise IoUs into a single score per object:
                        "mean" (default) = mean IoU vs. others (diagonal excluded)
                        "max"            = max IoU vs. others (diagonal excluded)
        Returns:
            pred_masks_noc: [B, 1, H, W] logits after selective NOC.
            miou:           [B,  B]      pairwise IoU matrix (pre-NOC, from logits>0).
            modified_idx:   list[int]    object indices whose logits changed due to NOC.
        """
        B = pred_masks.size(0)
        device = pred_masks.device
        a, b = miou_range
        if not (0.0 <= a <= 1.0 and 0.0 <= b <= 1.0 and a <= b):
            raise ValueError(f"miou_range must be 0<=a<=b<=1, got {miou_range}")

        # 1) Compute pairwise IoU *before* NOC (so you can diagnose overlaps)
        miou = pairwise_miou_from_logits(pred_masks)  # [B,B], in [0,1]

        if B == 1:
            # Nothing to clamp; nobody modified.
            return pred_masks, miou, []

        # 1b) Collapse each row (excluding the diagonal) to a single score per object
        if reduce == "mean":
            # mean IoU vs. other objects
            row_sums = miou.sum(dim=1) - torch.diagonal(miou)
            obj_scores = row_sums / (B - 1)                          # [B]
        elif reduce == "max":
            # max IoU vs. other objects
            neg_inf = torch.full((B,), float("-inf"), device=device)
            miou_no_diag = miou.clone()
            miou_no_diag[torch.arange(B, device=device), torch.arange(B, device=device)] = -float("inf")
            obj_scores, _ = miou_no_diag.max(dim=1)                   # [B]
            # If B==1 we already returned; for B>=2 this is safe.
        else:
            raise ValueError(f"Unknown reduce='{reduce}'. Use 'mean' or 'max'.")

        # 1c) Decide which objects should receive NOC based on score in [a,b]
        apply_noc_per_obj = (obj_scores >= a) & (obj_scores <= b)     # [B] bool
        apply_noc_b = apply_noc_per_obj[:, None, None, None]          # [B,1,1,1]

        # 2) Standard NOC argmax, but clamp only for eligible objects
        max_obj_inds = torch.argmax(pred_masks, dim=0, keepdim=True)  # [1,1,H,W]
        batch_obj_inds = torch.arange(B, device=device)[:, None, None, None]  # [B,1,1,1]
        keep = (max_obj_inds == batch_obj_inds)                       # [B,1,H,W]

        original = pred_masks
        clamped  = torch.clamp(original, max=-10.0)

        # Keep logits if:
        #  - the object wins the pixel (keep==True), OR
        #  - the object is NOT eligible for NOC (apply_noc_b==False).
        # Otherwise clamp.
        pred_masks_noc = torch.where(keep | (~apply_noc_b), original, clamped)

        # 3) Work out which objects actually changed (and were eligible)
        changed_pixels = (~keep) & apply_noc_b & (original > -10.0)   # [B,1,H,W]
        modified_mask_per_obj = changed_pixels.flatten(1).any(dim=1)  # [B]
        modified_idx = torch.nonzero(modified_mask_per_obj, as_tuple=False).squeeze(1).cpu().numpy().tolist()

        return pred_masks_noc, miou, modified_idx
    
    def _encode_noc_memory(self, inference_state, frame_idx):
        obj_ids = inference_state['obj_ids_active']
        pred_masks = []
        for obj_id in obj_ids:
            obj_idx = inference_state["obj_id_to_idx"][obj_id]
            mask = inference_state['output_dict_per_obj'][obj_idx]['non_cond_frame_outputs'].get(frame_idx,{'pred_masks':None})['pred_masks']
            if mask is None:
                mask = inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'].get(frame_idx,{'pred_masks':None})['pred_masks']
            if mask is None:
                raise Exception(f"Could not find a pred_masks for active obj_id {obj_id} (idx {obj_idx})")
            pred_masks.append(mask[0:1])
        pred_masks = torch.cat(pred_masks,dim=0)
        # pred_masks_noc, miou, modified_idxs = self._apply_non_overlapping_constraints_with_stats(pred_masks) 
        pred_masks_noc, miou, modified_idxs = self._apply_non_overlapping_constraints_in_range(
            pred_masks,
            miou_range = (0.0, self.noc_iou_thd)
        ) 
        for mod_idx in modified_idxs:
            obj_id = obj_ids[mod_idx]
            obj_idx = inference_state["obj_id_to_idx"][obj_id]
            out =  inference_state['output_dict_per_obj'][obj_idx]['non_cond_frame_outputs'].get(frame_idx,None)
            if out is None :
                out =  inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'].get(frame_idx,None)
            out['pred_masks'] = pred_masks_noc[mod_idx:mod_idx+1]
            high_res_masks = torch.nn.functional.interpolate(
                out["pred_masks"].to(inference_state["device"]),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
            maskmem_features, maskmem_pos_enc = self._run_memory_encoder(
                inference_state=inference_state,
                frame_idx=frame_idx,
                batch_size=1,  # run on the slice of a single object
                high_res_masks=high_res_masks,
                object_score_logits=out["object_score_logits"],
                # these frames are what the user interacted with
                is_mask_from_pts=True,
            )
            out["maskmem_features"] = maskmem_features
            out["maskmem_pos_enc"] = maskmem_pos_enc

    def _update_object_memory(self, inference_state, frame_idx, obj_idx, new_mask_bin, new_negs_logit_val = -2):
        num_updates=0
        for storage_key in ['non_cond_frame_outputs','cond_frame_outputs']:
            out =  inference_state['output_dict_per_obj'][obj_idx][storage_key].get(frame_idx,{'pred_masks':None})
            mask = out['pred_masks']
            if mask is None:
                continue
            num_updates+=1
            # print(f"\nMASK AREA BEFORE UPDATE: {(mask>0).sum().item()}")
            mask[(mask>0) & ~new_mask_bin] = new_negs_logit_val
            high_res_masks = torch.nn.functional.interpolate(
                out["pred_masks"].to(inference_state["device"]),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
            maskmem_features, maskmem_pos_enc = self._run_memory_encoder(
                inference_state=inference_state,
                frame_idx=frame_idx,
                batch_size=1,  # run on the slice of a single object
                high_res_masks=high_res_masks,
                object_score_logits=out["object_score_logits"],
                # these frames are what the user interacted with
                is_mask_from_pts=True,
            )
            out["maskmem_features"] = maskmem_features
            out["maskmem_pos_enc"] = maskmem_pos_enc
            out["pred_masks"] = mask
            # print(f"\nMASK AREA BEFORE UPDATE: {(inference_state['output_dict_per_obj'][obj_idx][storage_key][frame_idx]['pred_masks']>0).sum().item()}")
        if num_updates==0:
            raise Exception(f"Could not find a pred_masks for obj_idx {obj_idx})")

    def _propagate_masks_sequential(self, obj_idxs, inference_state, pred_masks_per_obj, frame_idx, yield_online_results, prof):
        for obj_idx_active, obj_idx in enumerate(obj_idxs): 
            # obj_idx is the inference_state cache index, obj_idx_active the working loop index
            # obj_idx is to access inference_state content - it actually works more as an ID than real index because of potential unactive trackers
            # obj_idx_active is just a local inner loop index to access the mask output in online mode
            obj_id = inference_state['obj_idx_to_id'][obj_idx]
            if self.max_active_tracking and ct_trk >= self.max_active_tracking-1:
                count_since_lost = self.lost_counter[obj_id]
                if count_since_lost > 0: # we never interupt active tracking for non-lost obj
                    if count_since_lost != max(self.lost_counter.values()):
                        self.skip_tracking(obj_idx, pred_masks_per_obj, inference_state, frame_idx, yield_online_results) # we skip tracking of the not oldest lost object
                        continue
                    else:
                        if ct_trk >= self.max_active_tracking: 
                            self.skip_tracking(obj_idx, pred_masks_per_obj, inference_state, frame_idx, yield_online_results) # we exclude even oldest lost obj from search   
                            continue
                else:
                    ct_trk +=1
            obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]

            cm = prof.ctx("_run_single_frame_inference", per_obj=True) if (prof and getattr(prof, "ctx", None)) else nullcontext()
            with cm:
                storage_key = "non_cond_frame_outputs"
                current_out, pred_masks = self._run_single_frame_inference(
                    inference_state=inference_state,
                    output_dict=obj_output_dict,
                    frame_idx=frame_idx,
                    batch_size=1,  # run on the slice of a single object
                    is_init_cond_frame=False,
                    point_inputs=None,
                    mask_inputs=None,
                    reverse=False,
                    run_mem_encoder=True,
                )
                obj_output_dict[storage_key][frame_idx] = current_out

            # if frame_idx < 100:
            # if self.occlusion_manager is not None:# and self.occlusion_manager''='simple':
            cm = prof.ctx("_tracker_checks_and_get_bbox", per_obj=True) if (prof and getattr(prof, "ctx", None)) else nullcontext()
            with cm:
                self._tracker_checks_and_get_bbox(
                    inference_state = inference_state,
                    obj_idx = obj_idx,
                    frame_idx = frame_idx,
                    storage_key =storage_key
                )

            inference_state["frames_tracked_per_obj"][obj_idx][frame_idx] = {
                "reverse": False
            }
            if self.lost_counter:
                if current_out['object_score_logits'].item() > self.lost_score_thd:
                    self.lost_counter[obj_id] = 0
                else:
                    if obj_id in self.lost_counter:
                        self.lost_counter[obj_id] += 1 
                    else:
                        self.lost_counter[obj_id] = 0 # normally already initialised in _add_untracked_obj
            if yield_online_results:
                pred_masks_per_obj[obj_idx_active] = pred_masks.to(device=inference_state['storage_device'],non_blocking=True) # TODO RMV storage_dev move
                if self.debug:
                    print('pred_masks',pred_masks.shape)
            
        return pred_masks_per_obj

# TODO: reimplement
# class LiAMSAM_Base_C(LiAMSAM_Base):
#     """Compiled"""

#     def __init__(self, *args, **kwargs):
#         debug = False
#         if debug:
#             print('\nLiAMSAM_Base args:')
#             print('--------------------------------------')
#             print('args')
#             print(args)
#             print('--------------------------------------')
#             print('kwargs')
#             print(kwargs)
#             print('--------------------------------------')
#             print(kwargs)
#         super().__init__(*args, **kwargs)
#         self._compile_all_components()
#         # if torch.cuda.get_device_properties(0).major >= 8:
#         #     self.detector.optimize_for_inference()

#     def _compile_all_components(self):
#         print("Compiling all components for VOS setting. First time may be very slow.")
#         mode = "max-autotune"
#         self.memory_encoder.forward = torch.compile(
#             self.memory_encoder.forward,
#             mode=mode,
#             fullgraph=True,
#             dynamic=False,
#         )

#         self.sam_prompt_encoder.forward = torch.compile(
#             self.sam_prompt_encoder.forward,
#             mode=mode,
#             fullgraph=True,
#             dynamic=False,  # Accuracy regression on True
#         )

#         self.sam_mask_decoder.forward = torch.compile(
#             self.sam_mask_decoder.forward,
#             mode=mode,
#             fullgraph=True,
#             dynamic=False,  # Accuracy regression on True
#         )

#         # print('\n\nNEW COMPILING TEST\n\n')
#         self.memory_attention.forward = torch.compile(
#             self.memory_attention.forward,
#             mode=mode,
#             fullgraph=True,
#             dynamic=True,  # Num. of memories varies
#         )
    
#     def forward_image(self, img_batch: torch.Tensor):
#         """
#         Identical to the corresponding method in the parent (SAM2VideoPredictor), but
#         cloning the backbone features and pos encoding to enable compilation.
#         """
#         backbone_out = self.image_encoder(img_batch)
#         if self.use_high_res_features_in_sam:
#             # precompute projected level 0 and level 1 features in SAM decoder
#             # to avoid running it again on every SAM click
#             backbone_out["backbone_fpn"][0] = self.sam_mask_decoder.conv_s0(
#                 backbone_out["backbone_fpn"][0]
#             )
#             backbone_out["backbone_fpn"][1] = self.sam_mask_decoder.conv_s1(
#                 backbone_out["backbone_fpn"][1]
#             )
#         # Clone to help torch.compile
#         for i in range(len(backbone_out["backbone_fpn"])):
#             backbone_out["backbone_fpn"][i] = backbone_out["backbone_fpn"][i].clone()
#             backbone_out["vision_pos_enc"][i] = backbone_out["vision_pos_enc"][
#                 i
#             ].clone()
#         return backbone_out
    
#     def _forward_sam_heads(
#         self,
#         backbone_features,
#         point_inputs=None,
#         mask_inputs=None,
#         high_res_features=None,
#         multimask_output=False,
#     ):
#         """
#         Identical to the corresponding method in the parent (SAM2VideoPredictor), but
#         cloning the outputs of prompt_encoder and mask_decoder to enable compilation.
#         """
#         B = backbone_features.size(0)
#         device = backbone_features.device
#         assert backbone_features.size(1) == self.sam_prompt_embed_dim
#         assert backbone_features.size(2) == self.sam_image_embedding_size
#         assert backbone_features.size(3) == self.sam_image_embedding_size

#         # a) Handle point prompts
#         if point_inputs is not None:
#             sam_point_coords = point_inputs["point_coords"]
#             sam_point_labels = point_inputs["point_labels"]
#             assert sam_point_coords.size(0) == B and sam_point_labels.size(0) == B
#         else:
#             # If no points are provide, pad with an empty point (with label -1)
#             sam_point_coords = torch.zeros(B, 1, 2, device=device)
#             sam_point_labels = -torch.ones(B, 1, dtype=torch.int32, device=device)

#         # b) Handle mask prompts
#         if mask_inputs is not None:
#             # If mask_inputs is provided, downsize it into low-res mask input if needed
#             # and feed it as a dense mask prompt into the SAM mask encoder
#             assert len(mask_inputs.shape) == 4 and mask_inputs.shape[:2] == (B, 1)
#             if mask_inputs.shape[-2:] != self.sam_prompt_encoder.mask_input_size:
#                 sam_mask_prompt = F.interpolate(
#                     mask_inputs.float(),
#                     size=self.sam_prompt_encoder.mask_input_size,
#                     align_corners=False,
#                     mode="bilinear",
#                     antialias=True,  # use antialias for downsampling
#                 )
#             else:
#                 sam_mask_prompt = mask_inputs
#         else:
#             # Otherwise, simply feed None (and SAM's prompt encoder will add
#             # a learned `no_mask_embed` to indicate no mask input in this case).
#             sam_mask_prompt = None

#         sparse_embeddings, dense_embeddings = self.sam_prompt_encoder(
#             points=(sam_point_coords, sam_point_labels),
#             boxes=None,
#             masks=sam_mask_prompt,
#         )
#         # Clone image_pe and the outputs of sam_prompt_encoder
#         # to enable compilation
#         sparse_embeddings = sparse_embeddings.clone()
#         dense_embeddings = dense_embeddings.clone()
#         image_pe = self.sam_prompt_encoder.get_dense_pe().clone()

#         # high_res_features = [hrf.clone() for hrf in high_res_features]
#         # backbone_features = backbone_features.clone()

#         (
#             low_res_multimasks,
#             ious,
#             sam_output_tokens,
#             object_score_logits,
#         ) = self.sam_mask_decoder(
#             image_embeddings=backbone_features,
#             image_pe=image_pe,
#             sparse_prompt_embeddings=sparse_embeddings,
#             dense_prompt_embeddings=dense_embeddings,
#             multimask_output=multimask_output,
#             repeat_image=False,  # the image is already batched
#             high_res_features=high_res_features,
#         )
#         # Clone the output of sam_mask_decoder
#         # to enable compilation
#         low_res_multimasks = low_res_multimasks.clone()
#         ious = ious.clone()
#         sam_output_tokens = sam_output_tokens.clone()
#         object_score_logits = object_score_logits.clone()

#         if self.pred_obj_scores:
#             is_obj_appearing = object_score_logits > 0

#             # Mask used for spatial memories is always a *hard* choice between obj and no obj,
#             # consistent with the actual mask prediction
#             low_res_multimasks = torch.where(
#                 is_obj_appearing[:, None, None],
#                 low_res_multimasks,
#                 NO_OBJ_SCORE,
#             )

#         # convert masks from possibly bfloat16 (or float16) to float32
#         # (older PyTorch versions before 2.1 don't support `interpolate` on bf16)
#         low_res_multimasks = low_res_multimasks.float()
#         high_res_multimasks = F.interpolate(
#             low_res_multimasks,
#             size=(self.image_size, self.image_size),
#             mode="bilinear",
#             align_corners=False,
#         )

#         sam_output_token = sam_output_tokens[:, 0]
#         if multimask_output:
#             # take the best mask prediction (with the highest IoU estimation)
#             best_iou_inds = torch.argmax(ious, dim=-1)
#             batch_inds = torch.arange(B, device=device)
#             low_res_masks = low_res_multimasks[batch_inds, best_iou_inds].unsqueeze(1)
#             high_res_masks = high_res_multimasks[batch_inds, best_iou_inds].unsqueeze(1)
#             if sam_output_tokens.size(1) > 1:
#                 sam_output_token = sam_output_tokens[batch_inds, best_iou_inds]
#         else:
#             low_res_masks, high_res_masks = low_res_multimasks, high_res_multimasks

#         # Extract object pointer from the SAM output token (with occlusion handling)
#         obj_ptr = self.obj_ptr_proj(sam_output_token)
#         if self.pred_obj_scores:
#             # Allow *soft* no obj ptr, unlike for masks
#             if self.soft_no_obj_ptr:
#                 lambda_is_obj_appearing = object_score_logits.sigmoid()
#             else:
#                 lambda_is_obj_appearing = is_obj_appearing.float()

#             if self.fixed_no_obj_ptr:
#                 obj_ptr = lambda_is_obj_appearing * obj_ptr
#             obj_ptr = obj_ptr + (1 - lambda_is_obj_appearing) * self.no_obj_ptr

#         return (
#             low_res_multimasks,
#             high_res_multimasks,
#             ious,
#             low_res_masks,
#             high_res_masks,
#             obj_ptr,
#             object_score_logits,
#         )

#     def _encode_new_memory(
#             self,
#             current_vision_feats,
#             feat_sizes,
#             pred_masks_high_res,
#             object_score_logits,
#             is_mask_from_pts,
#         ):
#             """
#             Identical to the corresponding method in the parent (SAM2VideoPredictor), but
#             cloning the memories and their pos enc to enable compilation.
#             """
#             B = current_vision_feats[-1].size(1)  # batch size on this frame
#             C = self.hidden_dim
#             H, W = feat_sizes[-1]  # top-level (lowest-resolution) feature size
#             # top-level feature, (HW)BC => BCHW
#             pix_feat = current_vision_feats[-1].permute(1, 2, 0).view(B, C, H, W)
#             if self.non_overlap_masks_for_mem_enc and not self.training:
#                 # optionally, apply non-overlapping constraints to the masks (it's applied
#                 # in the batch dimension and should only be used during eval, where all
#                 # the objects come from the same video under batch size 1).
#                 pred_masks_high_res = self._apply_non_overlapping_constraints(
#                     pred_masks_high_res
#                 )
#             # scale the raw mask logits with a temperature before applying sigmoid
#             binarize = self.binarize_mask_from_pts_for_mem_enc and is_mask_from_pts
#             if binarize and not self.training:
#                 mask_for_mem = (pred_masks_high_res > 0).float()
#             else:
#                 # apply sigmoid on the raw mask logits to turn them into range (0, 1)
#                 mask_for_mem = torch.sigmoid(pred_masks_high_res)
#             # apply scale and bias terms to the sigmoid probabilities
#             if self.sigmoid_scale_for_mem_enc != 1.0:
#                 mask_for_mem = mask_for_mem * self.sigmoid_scale_for_mem_enc
#             if self.sigmoid_bias_for_mem_enc != 0.0:
#                 mask_for_mem = mask_for_mem + self.sigmoid_bias_for_mem_enc
#             # mask_for_mem = mask_for_mem.clone()
#             # pix_feat = pix_feat.clone()
#             maskmem_out = self.memory_encoder(
#                 pix_feat, mask_for_mem, skip_mask_sigmoid=True  # sigmoid already applied
#             )
#             # Clone the feats and pos_enc to enable compilation
#             maskmem_features = maskmem_out["vision_features"].clone()
#             maskmem_pos_enc = [m.clone() for m in maskmem_out["vision_pos_enc"]]
#             # add a no-object embedding to the spatial memory to indicate that the frame
#             # is predicted to be occluded (i.e. no object is appearing in the frame)
#             if self.no_obj_embed_spatial is not None:
#                 is_obj_appearing = (object_score_logits > 0).float().to(maskmem_features.device)
#                 # is_obj_appearing = is_obj_appearing.clone()
#                 maskmem_features += (
#                     1 - is_obj_appearing[..., None, None]
#                 ) * self.no_obj_embed_spatial[..., None, None].expand(
#                     *maskmem_features.shape
#                 )
#                 maskmem_features = maskmem_features.clone()

#             return maskmem_features, maskmem_pos_enc
    
#     def _run_single_frame_inference(
#         self,
#         inference_state,
#         output_dict,
#         frame_idx,
#         batch_size,
#         is_init_cond_frame,
#         point_inputs,
#         mask_inputs,
#         reverse,
#         run_mem_encoder,
#         prev_sam_mask_logits=None,
#     ):
#         """Run tracking on a single frame based on current inputs and previous memory.
#            torch.compile compatible
#         """
#         torch.compiler.cudagraph_mark_step_begin()
#         # torch.compiler.cudagraph_mark_step_begin()
#         # Retrieve correct image features
#         (
#             _,
#             _,
#             current_vision_feats,
#             current_vision_pos_embeds,
#             feat_sizes,
#         ) = self._get_image_feature(inference_state, frame_idx, batch_size)

#         # point and mask should not appear as input simultaneously on the same frame
#         assert point_inputs is None or mask_inputs is None
#         # if self.debug and frame_idx == 0 and batch_size == 1:
#         #     print(
#         #         "[DEBUG] is_init_cond_frame", is_init_cond_frame,
#         #         "run_mem_encoder", run_mem_encoder,
#         #         "point_inputs", None if point_inputs is None else point_inputs['point_coords'],#.shape,
#         #         "mask_inputs", None if mask_inputs is None else mask_inputs.shape,
#         #         "mem_feats", [None if m is None else m.shape for m in output_dict["cond_frame_outputs"].values()]
#         #     )
#         current_out = self.track_step(
#             frame_idx=frame_idx,
#             is_init_cond_frame=is_init_cond_frame,
#             current_vision_feats=current_vision_feats,
#             current_vision_pos_embeds=current_vision_pos_embeds,
#             feat_sizes=feat_sizes,
#             point_inputs=point_inputs,
#             mask_inputs=mask_inputs,
#             output_dict=output_dict,
#             num_frames=inference_state["num_frames"],
#             track_in_reverse=reverse,
#             run_mem_encoder=run_mem_encoder,
#             prev_sam_mask_logits=prev_sam_mask_logits,
#         )

#         # optionally offload the output to CPU memory to save GPU space
#         storage_device = inference_state["storage_device"]
#         maskmem_features = current_out["maskmem_features"]
#         if maskmem_features is not None:
#             maskmem_features = maskmem_features.to(torch.bfloat16)
#             maskmem_features = maskmem_features.to(storage_device, non_blocking=True)#.clone()
#         pred_masks_gpu = current_out["pred_masks"]
#         # potentially fill holes in the predicted masks
#         if self.fill_hole_area > 0:
#             pred_masks_gpu = fill_holes_in_mask_scores(
#                 pred_masks_gpu, self.fill_hole_area
#             )
#         pred_masks = pred_masks_gpu.to(storage_device, non_blocking=True)#.clone()
#         # "maskmem_pos_enc" is the same across frames, so we only need to store one copy of it
#         maskmem_pos_enc = self._get_maskmem_pos_enc(inference_state, current_out)
#         # if maskmem_pos_enc is not None:
#         #     maskmem_pos_enc = maskmem_pos_enc.clone()
#         # object pointer is a small tensor, so we always keep it on GPU memory for fast access
#         obj_ptr = current_out["obj_ptr"]#.clone()
#         object_score_logits = current_out["object_score_logits"]#.clone()
#         if storage_device.type=='cpu':
#             obj_ptr = obj_ptr.to(torch.bfloat16)
#             obj_ptr = obj_ptr.to(storage_device, non_blocking=True)
#             object_score_logits = object_score_logits.to(torch.bfloat16)
#             object_score_logits = object_score_logits.to(storage_device, non_blocking=True)
#         # make a compact version of this frame's output to reduce the state size
#         compact_current_out = {
#             "maskmem_features": maskmem_features,
#             "maskmem_pos_enc": maskmem_pos_enc,
#             "pred_masks": pred_masks,
#             "obj_ptr": obj_ptr,
#             "object_score_logits": object_score_logits,
#         }
#         return compact_current_out, pred_masks_gpu

