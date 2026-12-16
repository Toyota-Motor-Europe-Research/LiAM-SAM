"""
class LiAMSAM_Pruning 

Batched and Pruning LiAM implementation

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
from liam_sam.utils.misc import IntervalProfiler, concat_points, fill_holes_in_mask_scores, load_video_frames
from liam_sam.utils.mot import filter_multiple_detections, filter_classes
from liam_sam.utils.mot import bbox_iou_numpy, bbox_area_numpy, matching_hungarian
from liam_sam.utils.mot import mask2bbox_torch, mask_areas_torch, masks_iou_matrix_torch_fast, pairwise_miou_from_logits
from liam_sam.utils.mot import filter_detections_nms
from liam_sam.utils.mot import sample_points_from_mask
from liam_sam.utils.mot import bin_mask_dilation, bin_mask_erosion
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


from liam_sam.liam_sam_base import LiAMSAM_Base, MAX_CACHED_FRAMES, PROFILING_INTERVAL_FRAMES

class LiAMSAM_Pruning(LiAMSAM_Base):
    """The predictor class to handle user interactions and manage inference states."""

    def __init__(
        self,
        detector,
        ca_mem_spatial_pruning = False,
        ca_mem_pruning_keep_neg_obj = False,
        neg_object_dil_size = 1,
        pruning_mask_dil_size = 1, # in patch size
        distractor_aware_pruning = False,
        distractor_logit_thd = 0.0,
        prune_lost_frames = False, # NOT DEBUGGED
        prune_distracless_frame = False, # NOT DEBUGGED
        distractor_dil_size = None,
        cos_pruning = False, # NOT DEBUGGED
        cos_thd = 0.35,
        cos_thd_adaptive = False,
        cos_adative_decay = 0.95, # aplied to the power of num object
        max_contrastive_obj = None, # thd to start cos-pruning when ca_mem_pruning_keep_neg_obj and cos_pruning, 
        # the idea for cos_adative_decay is that
        # with more objects we might need to take into account
        # more tokens with lowered similarity thresh
        # as the scene also becomes more complex

        # max_cached_frames = 600, # we hard place it directly in AsyncVideoFrameLoader
        **kwargs,
    ):
        super().__init__(detector,**kwargs)

        if pruning_mask_dil_size is not None and pruning_mask_dil_size==0:
            pruning_mask_dil_size = None
        if neg_object_dil_size is not None and neg_object_dil_size==0:
            neg_object_dil_size = None
        if distractor_dil_size is not None and distractor_dil_size==0:
            distractor_dil_size = None
        if max_contrastive_obj is None:
            max_contrastive_obj = 0
        self.max_contrastive_obj = max_contrastive_obj
        self.ca_mem_pruning_keep_neg_obj = ca_mem_pruning_keep_neg_obj
        self.pruning_mask_dil_size = pruning_mask_dil_size
        self.ca_mem_spatial_pruning = ca_mem_spatial_pruning
        self.distractor_aware_pruning = distractor_aware_pruning
        self.distractor_dil_size = distractor_dil_size
        self.prune_lost_frames = prune_lost_frames
        self.neg_object_dil_size = neg_object_dil_size
        self.distractor_logit_thd = distractor_logit_thd
        self.prune_distracless_frame = prune_distracless_frame


        self.cos_pruning = cos_pruning
        self.cos_thd = cos_thd
        self.cos_thd_adaptive = cos_thd_adaptive
        self.cos_adative_decay = cos_adative_decay # aplied to the power of num object

        self._cosim_map = None


        print(  '  self.ca_mem_spatial_pruning        :',self.ca_mem_spatial_pruning)  
        print(  '  self.pruning_mask_dil_size         :',self.pruning_mask_dil_size)  

        print(  '  self.ca_mem_pruning_keep_neg_obj   :',self.ca_mem_pruning_keep_neg_obj)  
        print(  '  self.neg_object_dil_size           :',self.neg_object_dil_size)  

        print(  '  self.distractor_aware_pruning      :',self.distractor_aware_pruning)  
        print(  '  self.distractor_logit_thd          :',self.distractor_logit_thd) 
        print(  '  self.distractor_dil_size           :',self.distractor_dil_size)  
        print(  '  self.prune_lost_frames             :',self.prune_lost_frames)  
        print(  '  self.prune_distracless_frame       :',self.prune_distracless_frame)  

        print(  '  self.cos_pruning                   :',self.cos_pruning)  
        print(  '  self.cos_thd                       :',self.cos_thd)  
        print(  '  self.cos_thd_adaptive              :',self.cos_thd_adaptive)  
        print(  '  self.cos_adative_decay             :',self.cos_adative_decay)  
        print(  '  self.max_contrastive_obj           :',self.max_contrastive_obj)  

    
    def _extract_simtoken_mask(self, out, cosim_map, r_dilation = None):
        # TODO STORE THOSE TO AVOID MULTIPLES CALCULATION 
        # (IMPORTANT - up to 0.2ms per ts, hence 10tsx10obj-->20ms | if comp only once --> 2ms)
        # TODO : sparsify cosim_map for even more optim
        verbose=0
        obj_mask =  self._extract_dilated_low_res_mask(out, r_dilation = r_dilation)
        B, T, H, W = obj_mask.shape
        obj_mask = obj_mask.flatten()
        if verbose>0:
            n_orig = obj_mask.numel()
        sim_mask = obj_mask | cosim_map[obj_mask, :].any(dim=0)
        if verbose>0:
            n_pruned =  sim_mask.sum().item()
            print(f"\n[PRUNING] K pruned by {100*(1-n_pruned/n_orig):.0f}% - NTOK {n_pruned}")
        return sim_mask #.view(B, T, H, W) # TODO REMOVE THE RESHAPING AND WORK ALL ALONG ON FLAT SEQUENCES

    def _extract_dilated_low_res_mask(self, out, r_dilation = None):
        mask = out['pred_masks']
        if out['object_score_logits'].item() <= 0:
            return torch.zeros(
                (*mask.shape[:-2],mask.size(-2) // 4, mask.size(-1) // 4),
                dtype=torch.bool,
                device=mask.device
            )  
        # downsampling to mem res
        mask = F.interpolate(
            mask.float(),
            size=(mask.size(-2) // 4, mask.size(-1) // 4),
            align_corners=False,
            mode="bilinear",
            antialias=True,  # use antialias for downsampling
        ) > 0 
        if r_dilation is not None:
            # morphological dilation via max-pool on a binary mask
            mask = F.max_pool2d(mask.float(), kernel_size=2*r_dilation + 1, stride=1, padding=r_dilation) > 0
        return mask
    
    def _extract_dilated_distractor_map(self, out, r_dilation = None):
        mask = out['distractor_map']
        # downsampling to mem res
        mask = F.interpolate(
            mask.float(),
            size=(mask.size(-2) // 4, mask.size(-1) // 4),
            align_corners=False,
            mode="bilinear",
            antialias=True,  # use antialias for downsampling
        ) > self.distractor_logit_thd
        if r_dilation is not None:
            # morphological dilation via max-pool on a binary mask
            mask = F.max_pool2d(mask.float(), kernel_size=2*r_dilation + 1, stride=1, padding=r_dilation) > 0
        return mask
    
    def _build_tracked_map_for_pruning(self, inference_state,frame_idx, r_dilation = None, r_erosion = None, dilation_first = True, resize_to_mem_dim = True):
        # r_dilation = 1
        device = inference_state["device"]
        storage_device = inference_state["storage_device"]
        def _untracked_case(inference_state,frame_idx,resize_to_mem_dim):
            if resize_to_mem_dim:
                inference_state['ta_for_pruning'][frame_idx] = torch.zeros((1, 1, self.image_size // 16, self.image_size // 16),dtype=torch.bool,device=storage_device)
            else:
                inference_state['ta_for_pruning'][frame_idx] = torch.zeros((1, 1, self.image_size // 4, self.image_size // 4),dtype=torch.bool,device=storage_device)
        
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
        inference_state['ta_for_pruning'][frame_idx] = tracked_area.to(device=storage_device, non_blocking=True)

    def _propagate_masks_batched(self, obj_idxs, inference_state, pred_masks_per_obj, frame_idx, yield_online_results, prof):
        cm = prof.ctx("_run_single_frame_inferenceBt") if (prof and getattr(prof, "ctx", None)) else nullcontext()
        with cm:
            # current_out, 
            current_outs, pred_masks_b = self._run_single_frame_inference_batched(
                inference_state=inference_state,
                obj_idxs=obj_idxs,
                frame_idx=frame_idx,
                batch_size=len(obj_idxs),  # run on the slice of a single object
                is_init_cond_frame=False,
                point_inputs=None,
                mask_inputs=None,
                reverse=False,
                run_mem_encoder=True,
                prof = prof
            )
            # obj_output_dict[storage_key][frame_idx] = current_out

            # if frame_idx < 100:
            # if self.occlusion_manager is not None:# and self.occlusion_manager''='simple':

        for obj_idx_active, obj_idx in enumerate(obj_idxs): 

            current_out = {
                'object_score_logits' : current_outs['object_score_logits'][obj_idx_active:obj_idx_active+1],
                'pred_masks'          : current_outs['pred_masks'][obj_idx_active:obj_idx_active+1],
                'maskmem_features'    : current_outs['maskmem_features'][obj_idx_active:obj_idx_active+1],
                'maskmem_pos_enc'     : [current_outs['maskmem_pos_enc'][idx_mpe][obj_idx_active:obj_idx_active+1] for idx_mpe in range(len(current_outs['maskmem_pos_enc']))],
                'obj_ptr'             : current_outs['obj_ptr'][obj_idx_active:obj_idx_active+1],
            }
            # TODO : test again without cloning
            current_out = {
                'object_score_logits' : current_out['object_score_logits'].clone(),
                'pred_masks'          : current_out['pred_masks'].clone(),
                'maskmem_features'    : current_out['maskmem_features'].clone(),
                'maskmem_pos_enc'     : [mpe.clone() for mpe in current_out['maskmem_pos_enc']],
                'obj_ptr'             : current_out['obj_ptr'].clone(),
            }
            if "distractor_map" in current_outs:
                current_out["distractor_map"] = current_outs["distractor_map"][obj_idx_active:obj_idx_active+1].clone()
                current_out["distractor_score"] = current_outs["distractor_score"][obj_idx_active:obj_idx_active+1].item()
            storage_key = "non_cond_frame_outputs"
            inference_state['output_dict_per_obj'][obj_idx][storage_key][frame_idx] = current_out

            obj_id = inference_state['obj_idx_to_id'][obj_idx]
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
                if inference_state['output_dict_per_obj'][obj_idx][storage_key][frame_idx]['object_score_logits'].item() > self.lost_score_thd:
                    self.lost_counter[obj_id] = 0
                else:
                    if obj_id in self.lost_counter:
                        self.lost_counter[obj_id] += 1 
                    else:
                        self.lost_counter[obj_id] = 0 # normally already initialised in _add_untracked_obj
            if yield_online_results:
                pred_masks = pred_masks_b[obj_idx_active:obj_idx_active+1]
                pred_masks_per_obj[obj_idx_active] = pred_masks.to(device=inference_state['storage_device'],non_blocking=True) # TODO RMV storage_dev move
                if self.debug:
                    print('pred_masks',pred_masks.shape)
            
        del current_outs
        if len(obj_idxs)>inference_state["max_obj_before_cache_safety"]: # and frame_idx%5 ==0
            cm = prof.ctx("cuda_clear_cache") if (prof and getattr(prof, "ctx", None)) else nullcontext()
            with cm:
                torch.cuda.empty_cache()
        return pred_masks_per_obj
    
    def _build_similarity_map(self, features, cos_thd, enforce_mp=False, store_triangle=True):
        assert features.dim() == 2 and features.size(1) == 256
        # L2-normalize each token (row)
        features = F.normalize(features, p=2, dim=1)
        simap = features @ features.T
        simap = (torch.abs(simap) > cos_thd) #| ( simap < -0.3) 
        return simap
    
    def _run_single_frame_inference_batched(
        self,
        inference_state,
        obj_idxs,
        frame_idx,
        batch_size,
        is_init_cond_frame,
        point_inputs,
        mask_inputs,
        reverse,
        run_mem_encoder,
        prev_sam_mask_logits=None,
        prof = None,
    ):
        """Run tracking on a single frame based on current inputs and previous memory."""
        # Retrieve correct image features
        cm = prof.ctx("_rsfi._get_image_feature") if (prof and getattr(prof, "ctx", None)) else nullcontext()
        with cm:
            (
                _,
                _,
                current_vision_feats,
                current_vision_pos_embeds,
                feat_sizes,
            ) = self._get_image_feature(inference_state, frame_idx, batch_size)

            # INTEGRATED IN _get_image_feature
            # if getattr(self,"cos_pruning",False):
            #     cos_thd = self.cos_thd
            #     if self.cos_adative_decay:
            #         num_obj = max(1,len(inference_state["obj_ids_active"]))
            #         cos_thd = cos_thd**(num_obj)
            #     if not hasattr(self,"_cosim_map"): self._cosim_map = None
            #     if self.ca_mem_pruning_keep_neg_obj and len(obj_idxs) > self.max_contrastive_obj:
            #         self._cosim_map = self._build_similarity_map(current_vision_feats[-1].permute(1,0,2)[0], self.cos_thd)

        # point and mask should not appear as input simultaneously on the same frame
        assert point_inputs is None or mask_inputs is None

        output_dicts = [inference_state['output_dict_per_obj'][obj_idx] for obj_idx in obj_idxs]

        if len(output_dicts) == 0 : return None, None
        
        current_outs = self.track_step_batched(
            frame_idx=frame_idx,
            is_init_cond_frame=is_init_cond_frame,
            current_vision_feats=current_vision_feats,
            current_vision_pos_embeds=current_vision_pos_embeds,
            feat_sizes=feat_sizes,
            point_inputs=point_inputs,
            mask_inputs=mask_inputs,
            output_dicts=output_dicts,
            num_frames=inference_state["num_frames"],
            track_in_reverse=reverse,
            run_mem_encoder=run_mem_encoder,
            prev_sam_mask_logits=prev_sam_mask_logits,
            prof=prof,
            tracked_areas=inference_state['ta_for_pruning']
        )
        del current_vision_feats
        del current_vision_pos_embeds

        # optionally offload the output to CPU memory to save GPU space
        storage_device = inference_state["storage_device"]
        maskmem_features = current_outs["maskmem_features"]
        if maskmem_features is not None:
            maskmem_features = maskmem_features.to(torch.bfloat16)
            maskmem_features = maskmem_features.to(storage_device, non_blocking=True)
        pred_masks_gpu = current_outs["pred_masks"]
        # potentially fill holes in the predicted masks
        if self.fill_hole_area > 0:
            pred_masks_gpu = fill_holes_in_mask_scores(
                pred_masks_gpu, self.fill_hole_area
            )
        pred_masks = pred_masks_gpu.to(storage_device, non_blocking=True)
        # "maskmem_pos_enc" is the same across frames, so we only need to store one copy of it

        cm = prof.ctx("_rsfi._get_maskmem_pos_enc") if (prof and getattr(prof, "ctx", None)) else nullcontext()
        with cm:
            maskmem_pos_enc = self._get_maskmem_pos_enc(inference_state, current_outs)
        # object pointer is a small tensor, so we always keep it on GPU memory for fast access
        obj_ptr = current_outs["obj_ptr"]
        object_score_logits = current_outs["object_score_logits"]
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
        if "distractor_map" in current_outs:
            compact_current_out["distractor_map"] = current_outs["distractor_map"]
            compact_current_out["distractor_score"] = current_outs["distractor_score"]
        return compact_current_out, pred_masks_gpu

    def track_step_batched(
        self,
        frame_idx,
        is_init_cond_frame,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        point_inputs,
        mask_inputs,
        output_dicts,
        num_frames,
        track_in_reverse=False,  # tracking in reverse time order (for demo usage)
        # Whether to run the memory encoder on the predicted masks. Sometimes we might want
        # to skip the memory encoder with `run_mem_encoder=False`. For example,
        # in demo we might call `track_step` multiple times for each user click,
        # and only encode the memory when the user finalizes their clicks. And in ablation
        # settings like SAM training on static images, we don't need the memory encoder.
        run_mem_encoder=True,
        # The previously predicted SAM mask logits (which can be fed together with new clicks in demo).
        prev_sam_mask_logits=None,
        prof=None,
        tracked_areas=None
    ):
        current_out, sam_outputs, _, _ = self._track_step_batched(
            frame_idx,
            is_init_cond_frame,
            current_vision_feats,
            current_vision_pos_embeds,
            feat_sizes,
            point_inputs,
            mask_inputs,
            output_dicts,
            num_frames,
            track_in_reverse,
            prev_sam_mask_logits,
            prof=prof,
            tracked_areas=tracked_areas
        )

        (
            low_res_multimasks,
            _,
            _,
            low_res_masks,
            high_res_masks,
            obj_ptr,
            object_score_logits,
        ) = sam_outputs

        if getattr(self, 'distractor_aware_pruning', False):
            distraction_logit_threshold = self.distractor_logit_thd
            current_out["distractor_map"] = torch.amax(low_res_multimasks,dim=1).unsqueeze(1)
            agg_dims = list(range(low_res_multimasks.dim())[1:])
            distraction_count = (current_out["distractor_map"]>distraction_logit_threshold).sum(dim=agg_dims)
            current_out["distractor_score"] = torch.zeros_like(distraction_count)
            current_out["distractor_score"] = torch.where(
                distraction_count > 0,
                1 - (low_res_masks>0).sum(dim=agg_dims)/ distraction_count ,
                current_out["distractor_score"]
            )

        current_out["pred_masks"] = low_res_masks
        current_out["pred_masks_high_res"] = high_res_masks
        current_out["obj_ptr"] = obj_ptr
        if not self.training:
            # Only add this in inference (to avoid unused param in activation checkpointing;
            # it's mainly used in the demo to encode spatial memories w/ consolidated masks)
            current_out["object_score_logits"] = object_score_logits

        # Finally run the memory encoder on the predicted mask to encode
        # it into a new memory feature (that can be used in future frames)
        self.non_overlap_masks_for_mem_enc = False # shouldnt ever be used with batching # TODO : implement noc for batch along mask dim only (priority low, never used with recomended sam2 configs)
        cm = prof.ctx("_rsfi._encode_memory_in_output") if (prof and getattr(prof, "ctx", None)) else nullcontext()
        with cm:
            self._encode_memory_in_output(
                current_vision_feats,
                feat_sizes,
                point_inputs,
                run_mem_encoder,
                high_res_masks,
                object_score_logits,
                current_out,
            )

        return current_out
    
    def _encode_memory_in_output(
        self,
        current_vision_feats,
        feat_sizes,
        point_inputs,
        run_mem_encoder,
        high_res_masks,
        object_score_logits,
        current_out,
    ):
        if run_mem_encoder and self.num_maskmem > 0:
            high_res_masks_for_mem_enc = high_res_masks
            maskmem_features, maskmem_pos_enc = self._encode_new_memory(
                current_vision_feats=current_vision_feats,
                feat_sizes=feat_sizes,
                pred_masks_high_res=high_res_masks_for_mem_enc,
                object_score_logits=object_score_logits,
                is_mask_from_pts=(point_inputs is not None),
            )
            current_out["maskmem_features"] = maskmem_features
            current_out["maskmem_pos_enc"] = maskmem_pos_enc
            # if getattr("cos_pruning",False):
            #     current_out["similarity_map"] = self._buil_cosim_map(maskmem_features, sim_thd=)
        else:
            current_out["maskmem_features"] = None
            current_out["maskmem_pos_enc"] = None

    
    def _track_step_batched(
        self,
        frame_idx,
        is_init_cond_frame,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        point_inputs,
        mask_inputs,
        output_dicts,
        num_frames,
        track_in_reverse,
        prev_sam_mask_logits,
        prof=None,
        tracked_areas=None
    ):
        """
        We assume for now no use of point_inputs nor mask_inputs
        I.e. batched implementation only for non_cond propagation
        TODO : implement batched prompting
        """
        current_out = {"point_inputs": point_inputs, "mask_inputs": mask_inputs}
        # High-resolution feature maps for the SAM head, reshape (HW)BC => BCHW
        if len(current_vision_feats) > 1:
            high_res_features = [
                x.permute(1, 2, 0).view(x.size(1), x.size(2), *s)
                for x, s in zip(current_vision_feats[:-1], feat_sizes[:-1])
            ]
        else:
            high_res_features = None
        if mask_inputs is not None and self.use_mask_input_as_output_without_sam:
            # When use_mask_input_as_output_without_sam=True, we directly output the mask input
            # (see it as a GT mask) without using a SAM prompt encoder + mask decoder.
            pix_feat = current_vision_feats[-1].permute(1, 2, 0)
            pix_feat = pix_feat.view(-1, self.hidden_dim, *feat_sizes[-1])
            sam_outputs = self._use_mask_as_output(
                pix_feat, high_res_features, mask_inputs
            )
        else:
            # fused the visual feature with previous memory features in the memory bank
            cm = prof.ctx("_rsfi._prepmem") if (prof and getattr(prof, "ctx", None)) else nullcontext()
            with cm:
                pix_feat = self._prepare_memory_conditioned_features_batched_OPTI( # _OPTI
                    frame_idx=frame_idx,
                    is_init_cond_frame=is_init_cond_frame,
                    current_vision_feats=current_vision_feats[-1:],
                    current_vision_pos_embeds=current_vision_pos_embeds[-1:],
                    feat_sizes=feat_sizes[-1:],
                    output_dicts=output_dicts,
                    num_frames=num_frames,
                    track_in_reverse=track_in_reverse,
                    prof=prof,
                    tracked_areas=tracked_areas,
                )
            # apply SAM-style segmentation head
            # here we might feed previously predicted low-res SAM mask logits into the SAM mask decoder,
            # e.g. in demo where such logits come from earlier interaction instead of correction sampling
            # (in this case, any `mask_inputs` shouldn't reach here as they are sent to _use_mask_as_output instead)
            # TODO : implement for batched scenarios
            if prev_sam_mask_logits is not None:
                assert point_inputs is not None and mask_inputs is None
                mask_inputs = prev_sam_mask_logits
            
            cm = prof.ctx("_rsfi._forward_sam_heads") if (prof and getattr(prof, "ctx", None)) else nullcontext()
            with cm:
                multimask_output = self._use_multimask(is_init_cond_frame, point_inputs)
                sam_outputs = self._forward_sam_heads(
                    backbone_features=pix_feat,
                    point_inputs=point_inputs,
                    mask_inputs=mask_inputs,
                    high_res_features=high_res_features,
                    multimask_output=multimask_output,
                )

        return current_out, sam_outputs, high_res_features, pix_feat
    
    def _prune_memory(self, inference_state,frame_idx):
        H, W = inference_state['cached_features'][frame_idx][1]['vision_features'][-1].shape[-2:]
        len_memory_elem = H*W
        nobj = len(inference_state['obj_ids_active'])
        for obj_id in inference_state['obj_ids_active']:
            obj_idx = inference_state['obj_id_to_idx'][obj_id]
            device = inference_state['device']
            storage_device = inference_state['storage_device']
            for storage_key in ['cond_frame_outputs','non_cond_frame_outputs']:
                out = inference_state['output_dict_per_obj'][obj_idx][storage_key].get(frame_idx,None)
                if out is None: continue
                out["pred_masks"] = out["pred_masks"].to(device, non_blocking=True)
                # building mask
                if (self.cos_pruning and not self.ca_mem_pruning_keep_neg_obj) or (self.cos_pruning and nobj > self.max_contrastive_obj): 
                    pruning_mask = self._extract_simtoken_mask(
                        out,  
                        self._cosim_map,
                        r_dilation = self.pruning_mask_dil_size
                    ).to(device, non_blocking=True) 
                elif self.ca_mem_pruning_keep_neg_obj:
                    pruning_mask = inference_state["ta_for_pruning"][frame_idx].flatten(2).squeeze()
                    if self.pruning_mask_dil_size > self.neg_object_dil_size:
                        pruning_mask = pruning_mask | self._extract_dilated_low_res_mask(out, r_dilation = self.pruning_mask_dil_size).to(device, non_blocking=True).flatten(2).squeeze()
                else:
                    pruning_mask = self._extract_dilated_low_res_mask(out, r_dilation = self.pruning_mask_dil_size).to(device, non_blocking=True).flatten(2).squeeze()
                if self.distractor_aware_pruning and out['distractor_score'] > 0:
                    pruning_mask = pruning_mask | self._extract_dilated_distractor_map(out, r_dilation = self.distractor_dil_size).to(device, non_blocking=True).flatten(2).squeeze()
                # pruning
                out["maskmem_features"] = out["maskmem_features"].to(device, non_blocking=True).flatten(2).permute(2, 0, 1)[pruning_mask].to(storage_device, non_blocking=True)
                out["maskmem_pos_enc"][-1] = out["maskmem_pos_enc"][-1].to(device, non_blocking=True).flatten(2).permute(2, 0, 1)[pruning_mask].to(storage_device, non_blocking=True)
                # if inference_state["offload_state_to_cpu"]:
                #     out["maskmem_features"] = out["maskmem_features"].to("cpu", non_blocking=True)
                #     out["maskmem_pos_enc"][-1] = out["maskmem_pos_enc"][-1].to("cpu", non_blocking=True)
                # attention helper
                out["memory_spatial_indexes"] = torch.arange(len_memory_elem, device=device, dtype=torch.long)[pruning_mask].to(storage_device, non_blocking=True)
                out["pred_masks"] = out["pred_masks"].to(storage_device, non_blocking=True)
        if self.cos_pruning:
            del self._cosim_map
            self._cosim_map = None

    def _prune_memory_batched(self, inference_state, frame_idx):
        H, W = inference_state['cached_features'][frame_idx][1]['vision_features'][-1].shape[-2:]
        len_memory_elem = H * W
        nobj = len(inference_state['obj_ids_active'])
        device = inference_state['device']
        # collect all per-obj outputs for this frame into a single batch
        batched_entries = []  # list of (obj_idx, storage_key, out)
        batched_pred_masks = []
        batched_scores = []
        for obj_id in inference_state['obj_ids_active']:
            obj_idx = inference_state['obj_id_to_idx'][obj_id]
            for storage_key in ['cond_frame_outputs', 'non_cond_frame_outputs']:
                out = inference_state['output_dict_per_obj'][obj_idx][storage_key].get(frame_idx, None)
                if out is None:
                    continue
                batched_entries.append((obj_idx, storage_key, out))
                # not needed for ca_mem_pruning_keep_neg_obj case alone
                if (self.cos_pruning and not self.ca_mem_pruning_keep_neg_obj) or \
                   (self.cos_pruning and nobj > self.max_contrastive_obj) or \
                   (not self.ca_mem_pruning_keep_neg_obj) or \
                   (self.ca_mem_pruning_keep_neg_obj and self.pruning_mask_dil_size > self.neg_object_dil_size):
                    batched_pred_masks.append(out['pred_masks'].to(device, non_blocking=True))
                    batched_scores.append(out['object_score_logits'].to(device, non_blocking=True))
        # nothing to prune
        if len(batched_entries) == 0:
            if self.cos_pruning:
                del self._cosim_map
                self._cosim_map = None
            return
        B = len(batched_entries)
        # decide which pruning strategy is used for this frame
        use_cos_pruning = (
            self.cos_pruning and
            (not self.ca_mem_pruning_keep_neg_obj or nobj > self.max_contrastive_obj)
        )
        use_ta_pruning = (self.ca_mem_pruning_keep_neg_obj and not use_cos_pruning)
        # build batched pruning masks (flattened to (B, len_memory_elem))
        def extract_dil_masks(batched_pred_masks,batched_scores,r_dilation):
            masks = torch.cat(batched_pred_masks, dim=0)  # (B, T, H_img, W_img) with T=1
            scores = torch.cat(batched_scores, dim=0) # (B, 1)
            pruning_mask = self._extract_dilated_low_res_mask_batched(
                masks,
                scores,
                r_dilation=r_dilation,
            ).to(device, non_blocking=True)  # (B, 1, H_mem, W_mem)
            pruning_mask = pruning_mask.flatten(2).squeeze()  # (B, len_memory_elem)
            return pruning_mask
        if use_cos_pruning:
            # masks: (B, 1, H_img, W_img) assuming each pred_mask is (1, H_img, W_img)
            masks = torch.cat(batched_pred_masks, dim=0)  # (B, T, H_img, W_img) with T=1
            scores = torch.cat(batched_scores, dim=0)  # (B, 1)
            # batched sim-token pruning at memory resolution
            pruning_mask = self._extract_simtoken_mask_batched(
                masks,
                scores,
                self._cosim_map,
                r_dilation=self.pruning_mask_dil_size,
            ).to(device, non_blocking=True)  # (B, 1, H_mem, W_mem)
            pruning_mask = pruning_mask.flatten(2).squeeze()  # (B, len_memory_elem)
        elif use_ta_pruning:
            # same global TA mask for all entries
            ta_mask = inference_state["ta_for_pruning"][frame_idx].to(device, non_blocking=True)
            ta_mask = ta_mask.flatten(2).squeeze()  # (len_memory_elem,)
            if ta_mask.dim() == 1:
                pruning_mask = ta_mask.unsqueeze(0).expand(B, -1)  # (B, len_memory_elem)
            else:
                pruning_mask = ta_mask  # already batched
            if self.pruning_mask_dil_size > self.neg_object_dil_size:
                pruning_mask = pruning_mask | extract_dil_masks(batched_pred_masks,batched_scores,self.pruning_mask_dil_size)
        else:
            # simple dilated low-res mask pruning, batched
            pruning_mask = extract_dil_masks(batched_pred_masks,batched_scores,self.pruning_mask_dil_size)
        # shared spatial index tensor
        spatial_indexes = torch.arange(
            len_memory_elem, device=device, dtype=torch.long
        )
        extra_batch = True
        if not extra_batch:
            # pruning per entry using the batched masks
            for b_idx, (obj_idx, storage_key, out) in enumerate(batched_entries):
                pmask = pruning_mask[b_idx]  # (len_memory_elem,)
                # pruning
                out["maskmem_features"] = (
                    out["maskmem_features"]
                    .to(device, non_blocking=True)
                    .flatten(2)                # (..., H_mem*W_mem)
                    .permute(2, 0, 1)[pmask]   # (len_kept, ..., ...)
                )
                out["maskmem_pos_enc"][-1] = (
                    out["maskmem_pos_enc"][-1]
                    .to(device, non_blocking=True)
                    .flatten(2)
                    .permute(2, 0, 1)[pmask]
                )
                if inference_state["offload_state_to_cpu"]:
                    out["maskmem_features"] = out["maskmem_features"].to("cpu", non_blocking=True)
                    out["maskmem_pos_enc"][-1] = out["maskmem_pos_enc"][-1].to("cpu", non_blocking=True)
                # attention helper
                out["memory_spatial_indexes"] = spatial_indexes[pmask]
        else:
            spatial_indexes = spatial_indexes.unsqueeze(0).expand(B, -1)                     # (B, len_memory_elem)
            # lengths per entry and total number of kept tokens
            lengths = pruning_mask.sum(dim=1).to(torch.long)  # (B,)
            total_kept = int(lengths.sum().item())
            # stack all maskmem_features and maskmem_pos_enc[-1] across entries
            features_list = []
            pos_list = []
            for _, _, out in batched_entries:
                feat = (
                    out["maskmem_features"]
                    .to(device, non_blocking=True)
                    .flatten(2)             # (..., len_memory_elem)
                    .permute(2, 0, 1)       # (len_memory_elem, ..., ...)
                )
                pos = (
                    out["maskmem_pos_enc"][-1]
                    .to(device, non_blocking=True)
                    .flatten(2)
                    .permute(2, 0, 1)       # (len_memory_elem, ..., ...)
                )
                features_list.append(feat)
                pos_list.append(pos)

            # (B, len_memory_elem, C1, C2)
            features = torch.stack(features_list, dim=0)
            pos_enc = torch.stack(pos_list, dim=0)
            B_, N_, *feat_tail = features.shape
            assert B_ == B and N_ == len_memory_elem
            _, N_idx = spatial_indexes.shape
            assert N_idx == len_memory_elem
            # flatten batch + spatial dim: (B*len_memory_elem, ...)
            features_flat = features.view(B * len_memory_elem, *feat_tail)
            pos_flat = pos_enc.view(B * len_memory_elem, *pos_enc.shape[2:])
            idx_flat = spatial_indexes.reshape(B * len_memory_elem)
            mask_flat = pruning_mask.reshape(B * len_memory_elem)  # (B*len_memory_elem,)
            # single big mask operation on GPU
            kept_features = features_flat[mask_flat]      # (total_kept, C1, C2)
            kept_pos = pos_flat[mask_flat]                # (total_kept, Cpe1, Cpe2)
            kept_indexes = idx_flat[mask_flat]            # (total_kept,)
            # split back per entry using prefix sums
            offsets = lengths.cumsum(dim=0)  # (B,)
            start = 0
            for b_idx, (_, _, out) in enumerate(batched_entries):
                end = int(offsets[b_idx].item())
                k = end - start
                out["maskmem_features"] = kept_features[start:end]      # (k, ..., ...)
                out["maskmem_pos_enc"][-1] = kept_pos[start:end]        # (k, ..., ...)
                out["memory_spatial_indexes"] = kept_indexes[start:end] # (k,)
                if inference_state["offload_state_to_cpu"]:
                    out["maskmem_features"] = out["maskmem_features"].to("cpu", non_blocking=True)
                    out["maskmem_pos_enc"][-1] = out["maskmem_pos_enc"][-1].to("cpu", non_blocking=True)
                start = end

        if self.cos_pruning:
            del self._cosim_map
            self._cosim_map = None


    def _extract_dilated_low_res_mask_batched(self, masks, scores, r_dilation = None):
        mask_shape = (*masks.shape[:-2],masks.size(-2) // 4, masks.size(-1) // 4)
        empty_mask = torch.zeros(
                mask_shape,
                dtype=torch.bool,
                device=masks.device
            )  
        if (scores>0).sum() == 0 : return empty_mask
        masks = F.interpolate(
            masks.float(),
            size=mask_shape[-2:],
            align_corners=False,
            mode="bilinear",
            antialias=True,  # use antialias for downsampling
        ) > 0 
        if r_dilation is not None:
            # morphological dilation via max-pool on a binary mask
            masks = F.max_pool2d(masks.float(), kernel_size=2*r_dilation + 1, stride=1, padding=r_dilation) > 0
        return masks
    
    def _extract_simtoken_mask_batched(self, masks, scores, cosim_map, r_dilation = None):
        # TODO STORE THOSE TO AVOID MULTIPLES CALCULATION 
        # (IMPORTANT - up to 0.2ms per ts, hence 10tsx10obj-->20ms | if comp only once --> 2ms)
        # TODO : sparsify cosim_map for even more optim
        verbose=0
        obj_mask =  self._extract_dilated_low_res_mask_batched(masks, scores, r_dilation = r_dilation)
        B, T, H, W = obj_mask.shape # TODO B>1 generalisation
        obj_mask = obj_mask.flatten(1)
        # cosim_map = cosim_map.unsqueeze(0)

        # sim_mask = obj_mask | cosim_map[obj_mask, :].any(dim=0)

        sim_mask = (obj_mask.unsqueeze(-1) & cosim_map.unsqueeze(0)).any(dim=1) # (B,N,1) & (1,N,N) -> BNN -> BN
        sim_mask = obj_mask | sim_mask # (B,N) & (B,N)
        sim_mask = sim_mask.view(B, T, H, W)

        if verbose>0:
            n_pruned =  sim_mask.sum().item() 
            n_orig = obj_mask.sum().item() 
            print(f"\n[PRUNING] K pruned by {100*(1-n_pruned/n_orig):.0f}% - NTOK {n_pruned} [{B} objects]")
        return sim_mask #.view(B, T, H, W) # TODO REMOVE THE RESHAPING AND WORK ALL ALONG ON FLAT SEQUENCES


    def _extract_dilated_distractor_map_batched(self, dist_masks, r_dilation = None):
        mask = dist_masks
        # downsampling to mem res
        mask = F.interpolate(
            mask.float(),
            size=(mask.size(-2) // 4, mask.size(-1) // 4),
            align_corners=False,
            mode="bilinear",
            antialias=True,  # use antialias for downsampling
        ) > self.distractor_logit_thd
        if r_dilation is not None:
            # morphological dilation via max-pool on a binary mask
            mask = F.max_pool2d(mask.float(), kernel_size=2*r_dilation + 1, stride=1, padding=r_dilation) > 0
        return mask

    def _pad_memory_and_pos(self, memory, memory_pos_embed, S):
        """
        Utility to prepare memory batchs of different objects for RoPEAttention
        Despite zero padding we must also pass mem_key_padding_mask as attn_mask in the attention because:
            1) k_proj might return non null values even for zero vector because of bias
            2) softmax attention weight would be impacted --> The softmax must be applied excluding the pads
        """
        # memory, memory_pos_embed: [L, B, C]
        L, B, C = memory.shape
        # if L > S:                         # optional: truncate if too long
        #     memory = memory[:S]
        #     memory_pos_embed = memory_pos_embed[:S]
        #     L = S

        pad_len = S - L
        assert pad_len >= 0
        if pad_len > 0:
            mem_pad  = memory.new_zeros(pad_len, B, C)
            pos_pad  = memory_pos_embed.new_zeros(pad_len, B, C)  # ⟵ PE=0 for pads
            memory   = torch.cat([memory, mem_pad], dim=0)
            memory_pos_embed = torch.cat([memory_pos_embed, pos_pad], dim=0)

        # key padding mask: [B, S], True = pad/ignore
        mem_key_padding_mask = torch.zeros(S, B, dtype=torch.bool, device=memory.device)
        mem_key_padding_mask[L:,:] = True
        # mem_key_padding_mask = None 

        return memory, memory_pos_embed, mem_key_padding_mask, pad_len
    
    def _pad_memory_indices(self, memory_indices, S):
        """
        Utility to prepare memory batchs of different objects for RoPEAttention
        Despite zero padding we must also pass mem_key_padding_mask as attn_mask in the attention because:
            1) k_proj might return non null values even for zero vector because of bias
            2) softmax attention weight would be impacted --> The softmax must be applied excluding the pads
        """
        # memory, memory_pos_embed: [L, B, C]
        L, B, C = memory_indices.shape
        # if L > S:                         # optional: truncate if too long
        #     memory = memory[:S]
        #     memory_pos_embed = memory_pos_embed[:S]
        #     L = S

        pad_len = S - L
        assert pad_len >= 0
        if pad_len > 0:
            mem_pad  = memory_indices.new_zeros(pad_len, B, C)
            memory_indices   = torch.cat([memory_indices, mem_pad], dim=0)

        return memory_indices, pad_len
    
    def _prepare_memory_conditioned_features_batched_OPTI(
        self,
        frame_idx,
        is_init_cond_frame,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        output_dicts,
        num_frames,
        track_in_reverse=False,  # tracking in reverse time order (for demo usage)
        prof=None,
        tracked_areas=None,
    ):
        from liam_sam.modeling.sam2_utils import get_1d_sine_pe, select_closest_cond_frames

        Bobj = current_vision_feats[-1].size(1)  # batch size on this frame
        B = 1  # original sam2 implementation artefact
        assert not track_in_reverse, "_prepare_memory_conditioned_features_batched not implemented for track_in_reverse"
        assert current_vision_feats[-1].size(1) == len(output_dicts), "current_vision_feats must be expanded to real batch size (num of objects)"
        C = self.hidden_dim
        H, W = feat_sizes[-1]  # top-level (lowest-resolution) feature size
        device = current_vision_feats[-1].device
        dtype = current_vision_feats[-1].dtype

        num_maskmem = self.num_maskmem
        mem_dim = self.mem_dim
        ca_mem_spatial_pruning = self.ca_mem_spatial_pruning
        prune_lost_frames = self.prune_lost_frames
        prune_distracless_frame = self.prune_distracless_frame

        len_memory_elem = H * W
        len_obj_ptrs = C // mem_dim

        # The case of `self.num_maskmem == 0` below is primarily used for reproducing SAM on images.
        # In this case, we skip the fusion with any memory.
        if num_maskmem == 0:  # Disable memory and skip fusion
            pix_feat = current_vision_feats[-1].permute(1, 2, 0).view(Bobj, C, H, W)
            return pix_feat

        # ------------------------------------------------------------------
        # Precompute constants that do not depend on the object index
        # ------------------------------------------------------------------
        stride = 1 if self.training else self.memory_temporal_stride_for_eval
        tpos_sign_mul = -1 if track_in_reverse else 1

        # Precompute mapping (t_pos -> prev_frame_idx) once.
        mem_tpos_and_frame_idxs = []
        for t_pos in range(1, num_maskmem):
            t_rel = num_maskmem - t_pos  # how many frames before current frame
            if t_rel == 1:
                # for t_rel == 1, we take the last frame (regardless of r)
                if not track_in_reverse:
                    # the frame immediately before this frame (i.e. frame_idx - 1)
                    prev_frame_idx = frame_idx - t_rel
                else:
                    # the frame immediately after this frame (i.e. frame_idx + 1)
                    prev_frame_idx = frame_idx + t_rel
            else:
                # for t_rel >= 2, we take the memory frame from every r-th frames
                if not track_in_reverse:
                    # first find the nearest frame among every r-th frames before this frame
                    # for r=1, this would be (frame_idx - 2)
                    prev_frame_idx = ((frame_idx - 2) // stride) * stride
                    # then seek further among every r-th frames
                    prev_frame_idx = prev_frame_idx - (t_rel - 2) * stride
                else:
                    # first find the nearest frame among every r-th frames after this frame
                    # for r=1, this would be (frame_idx + 2)
                    prev_frame_idx = -(-(frame_idx + 2) // stride) * stride
                    # then seek further among every r-th frames
                    prev_frame_idx = prev_frame_idx + (t_rel - 2) * stride
            mem_tpos_and_frame_idxs.append((t_pos, prev_frame_idx))

        # ------------------------------------------------------------------
        # Global chunk lists (we only cat ONCE at the end)
        # ------------------------------------------------------------------
        memory_chunks = []               # list of [L_chunk, B, mem_dim]
        memory_pos_chunks = []           # list of [L_chunk, B, mem_dim]
        rope_masks_per_object = []       # list of [L_obj] bool
        objs_length = []                 # list of ints (sequence length per object)
        num_obj_ptr_tokens_batch = []    # keep for compatibility (not used downstream)

        if ca_mem_spatial_pruning:
            memory_spatial_indexes_chunks = []  # list of [L_chunk] long
        else:
            memory_spatial_indexes_chunks = None

        # ------------------------------------------------------------------
        # Main loop over objects
        # ------------------------------------------------------------------
        for output_dict in output_dicts:
            if is_init_cond_frame:
                raise Exception("BATCHED _prepare_memory is not implemented for init_cond_frames")

            num_obj_ptr_tokens = 0
            obj_seq_len = 0  # total sequence length for this object

            # Retrieve the memories encoded with the maskmem backbone
            cond_outputs = output_dict["cond_frame_outputs"]
            assert len(cond_outputs) > 0

            # Select conditioning frames for attention
            selected_cond_outputs, unselected_cond_outputs = select_closest_cond_frames(
                frame_idx, cond_outputs, self.cmem_max_frame_in_att
            )

            # Start with conditioning frames (t_pos = 0)
            t_pos_and_prevs = [(0, out) for out in selected_cond_outputs.values()]

            # Add non-conditioning frames as memory
            for t_pos, prev_frame_idx in mem_tpos_and_frame_idxs:
                out = output_dict["non_cond_frame_outputs"].get(prev_frame_idx, None)
                if out is None:
                    # If an unselected conditioning frame is among the last (self.num_maskmem - 1)
                    # frames, we still attend to it as if it's a non-conditioning frame.
                    out = unselected_cond_outputs.get(prev_frame_idx, None)
                if out is None:
                    continue

                if prune_lost_frames and out["object_score_logits"] <= self.lost_score_thd:
                    continue
                if prune_distracless_frame and out["distracor_score"] <= 0.01:
                    continue

                t_pos_and_prevs.append((t_pos, out))

            # --------------------------------------------------------------
            # 1) Append memory from frames (conditioning + non-conditioning)
            # --------------------------------------------------------------
            for t_pos, prev in t_pos_and_prevs:
                if prev is None:
                    continue

                feats = prev["maskmem_features"]
                if feats.device != device:
                    feats = feats.to(device=device, non_blocking=True)
                # feats is already flattened upstream in _prune_memory: [L, B, mem_dim]
                memory_chunks.append(feats)
                obj_seq_len += feats.shape[0]

                # Spatial positional encoding (it might have been offloaded to CPU in eval)
                maskmem_enc = prev["maskmem_pos_enc"][-1]
                if maskmem_enc.device != device:
                    maskmem_enc = maskmem_enc.to(device=device, non_blocking=True)
                # Temporal positional encoding
                maskmem_enc = maskmem_enc + self.maskmem_tpos_enc[num_maskmem - t_pos - 1]
                memory_pos_chunks.append(maskmem_enc)

                if ca_mem_spatial_pruning:
                    memory_spatial_indexes_chunks.append(prev["memory_spatial_indexes"].to(device=device, non_blocking=True))

            # --------------------------------------------------------------
            # 2) Object pointer tokens (if enabled)
            # --------------------------------------------------------------
            if self.use_obj_ptrs_in_encoder:
                max_obj_ptrs_in_encoder = min(num_frames, self.max_obj_ptrs_in_encoder)

                # First add those object pointers from selected conditioning frames
                # (optionally, only include object pointers in the past during evaluation)
                if (not self.training) and self.only_obj_ptrs_in_the_past_for_eval:
                    ptr_cond_outputs = {
                        t: out
                        for t, out in selected_cond_outputs.items()
                        if (t >= frame_idx if track_in_reverse else t <= frame_idx)
                    }
                else:
                    ptr_cond_outputs = selected_cond_outputs

                pos_and_ptrs = [
                    (
                        (
                            (frame_idx - t) * tpos_sign_mul
                            if self.use_signed_tpos_enc_to_obj_ptrs
                            else abs(frame_idx - t)
                        ),
                        out["obj_ptr"].to(device=device, non_blocking=True),
                    )
                    for t, out in ptr_cond_outputs.items()
                ]

                # Add up to (max_obj_ptrs_in_encoder - 1) non-conditioning frames before current frame
                for t_diff in range(1, max_obj_ptrs_in_encoder):
                    t = frame_idx + t_diff if track_in_reverse else frame_idx - t_diff
                    if t < 0 or (num_frames is not None and t >= num_frames):
                        break
                    out = output_dict["non_cond_frame_outputs"].get(
                        t, unselected_cond_outputs.get(t, None)
                    )
                    if out is not None:
                        pos_and_ptrs.append((t_diff, out["obj_ptr"].to(device=device, non_blocking=True)))

                if len(pos_and_ptrs) > 0:
                    pos_list, ptrs_list = zip(*pos_and_ptrs)
                    # stack object pointers along dim=0 into [ptr_seq_len, B, C] shape
                    obj_ptrs = torch.stack(ptrs_list, dim=0)
                    if obj_ptrs.device != device:
                        obj_ptrs = obj_ptrs.to(device=device, non_blocking=True)

                    # temporal positional embedding for object pointers
                    if self.add_tpos_enc_to_obj_ptrs:
                        t_diff_max = max_obj_ptrs_in_encoder - 1
                        tpos_dim = C if self.proj_tpos_enc_in_obj_ptrs else mem_dim
                        obj_pos = torch.tensor(pos_list, device=device)
                        obj_pos = get_1d_sine_pe(obj_pos / t_diff_max, dim=tpos_dim)
                        obj_pos = self.obj_ptr_tpos_proj(obj_pos)
                        obj_pos = obj_pos.unsqueeze(1).expand(-1, B, mem_dim)
                    else:
                        obj_pos = obj_ptrs.new_zeros(len(pos_list), B, mem_dim)

                    if mem_dim < C:
                        # split a pointer into (C // mem_dim) tokens for mem_dim < C
                        split_factor = C // mem_dim
                        obj_ptrs = obj_ptrs.reshape(-1, B, split_factor, mem_dim)
                        obj_ptrs = obj_ptrs.permute(0, 2, 1, 3).flatten(0, 1)
                        obj_pos = obj_pos.repeat_interleave(split_factor, dim=0)

                    memory_chunks.append(obj_ptrs)
                    memory_pos_chunks.append(obj_pos)
                    num_obj_ptr_tokens = obj_ptrs.shape[0]
                    obj_seq_len += num_obj_ptr_tokens

                    if ca_mem_spatial_pruning:
                        # 0 buffers excluded after RoPE using num_k_exclude_rope,
                        # but needed for memory_spatial_indexes overall size
                        memory_spatial_indexes_chunks.append(
                            torch.zeros(num_obj_ptr_tokens, device=device, dtype=torch.long)
                        )
                else:
                    num_obj_ptr_tokens = 0
            else:
                num_obj_ptr_tokens = 0

            # --------------------------------------------------------------
            # 3) Per-object rope exclusion mask and bookkeeping
            # --------------------------------------------------------------
            assert obj_seq_len > 0, "Each object must have at least one memory token"
            rope_exclusion_mask = torch.zeros(obj_seq_len, device=device, dtype=torch.bool)
            if num_obj_ptr_tokens > 0:
                rope_exclusion_mask[obj_seq_len - num_obj_ptr_tokens :] = True

            rope_masks_per_object.append(rope_exclusion_mask)
            objs_length.append(obj_seq_len)
            num_obj_ptr_tokens_batch.append(num_obj_ptr_tokens)

        # ------------------------------------------------------------------
        # 4) Final packing (single cat for each structure)
        # ------------------------------------------------------------------
        memory_batched = torch.cat(memory_chunks, dim=0)
        memory_pos_embed_batched = torch.cat(memory_pos_chunks, dim=0)
        rope_exclusion_mask_batched = torch.cat(rope_masks_per_object, dim=0)

        objs_length = torch.tensor(objs_length, dtype=torch.int32, device=device)  # [Bobj]
        k_packed_cumerator = torch.empty(Bobj + 1, dtype=torch.int32, device=device)
        k_packed_cumerator[0] = 0
        k_packed_cumerator[1:] = objs_length.cumsum(0)

        if ca_mem_spatial_pruning:
            memory_spatial_indexes_batched = torch.cat(memory_spatial_indexes_chunks, dim=0)
        else:
            memory_spatial_indexes_batched = None

        k_max_seqlen = int(objs_length.max().item())


        cm = prof.ctx("_rsfi._prepmem.attention") if (prof and getattr(prof, "ctx", None)) else nullcontext()
        with cm:
            pix_feat_with_mem = self.memory_attention(
                curr=current_vision_feats,
                curr_pos=current_vision_pos_embeds,
                memory=memory_batched,
                memory_pos=memory_pos_embed_batched,
                rope_exclusion_mask = rope_exclusion_mask_batched,
                prof=prof,
                k_spatial_indexes = memory_spatial_indexes_batched,
                k_packed_cumulator = k_packed_cumerator,
                k_max_seqlen = k_max_seqlen,
            )
        # reshape the output (HW)BC => BCHW
        pix_feat_with_mem = pix_feat_with_mem.permute(1, 2, 0).view(Bobj, C, H, W)
        return pix_feat_with_mem

    def _prepare_memory_conditioned_features_batched(
        self,
        frame_idx,
        is_init_cond_frame,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        output_dicts,
        num_frames,
        track_in_reverse=False,  # tracking in reverse time order (for demo usage)
        prof=None,
        tracked_areas=None,
    ):
        from liam_sam.modeling.sam2_utils import get_1d_sine_pe, select_closest_cond_frames

        """Fuse the current frame's visual feature map with previous memory."""
        # B SHOULD BE ONE, CURRENT_VISION_FEATS WILL BE EXPANDED LATER
        Bobj = current_vision_feats[-1].size(1)  # batch size on this frame
        B = 1 # original sam2 implementation artefact
        # Bobj = len(output_dicts)
        assert not track_in_reverse, "_prepare_memory_conditioned_features_batched not implemented for track_in_reverse"
        assert current_vision_feats[-1].size(1) == len(output_dicts), "current_vision_feast must be expanded to real batch sze (num of objects)"
        C = self.hidden_dim
        H, W = feat_sizes[-1]  # top-level (lowest-resolution) feature size
        device = current_vision_feats[-1].device
        dtype = current_vision_feats[-1].dtype
        # The case of `self.num_maskmem == 0` below is primarily used for reproducing SAM on images.
        # In this case, we skip the fusion with any memory.
        if self.num_maskmem == 0:  # Disable memory and skip fusion
            pix_feat = current_vision_feats[-1].permute(1, 2, 0).view(Bobj, C, H, W)
            return pix_feat

        memory_batched = []
        memory_pos_embed_batched = []
        num_obj_ptr_tokens_batch = []
        objs_length = []
        rope_exclusion_mask_batched = []
        memory_spatial_indexes_batched = []
        len_memory_elem = H*W
        len_obj_ptrs = C // self.mem_dim

        for output_dict in output_dicts:
            num_obj_ptr_tokens = 0
            tpos_sign_mul = -1 if track_in_reverse else 1
            # Step 1: condition the visual features of the current frame on previous memories
            if not is_init_cond_frame:
                # Retrieve the memories encoded with the maskmem backbone
                to_cat_memory, to_cat_memory_pos_embed = [], []
                # Add conditioning frames's output first (all cond frames have t_pos=0 for
                # when getting temporal positional embedding below)
                assert len(output_dict["cond_frame_outputs"]) > 0
                # Select a maximum number of temporally closest cond frames for cross attention
                cond_outputs = output_dict["cond_frame_outputs"]
                selected_cond_outputs, unselected_cond_outputs = select_closest_cond_frames(
                    frame_idx, cond_outputs, self.cmem_max_frame_in_att
                )
                t_pos_and_prevs = [(0, out) for out in selected_cond_outputs.values()]
                
                # Add last (self.num_maskmem - 1) frames before current frame for non-conditioning memory
                # the earliest one has t_pos=1 and the latest one has t_pos=self.num_maskmem-1
                # We also allow taking the memory frame non-consecutively (with stride>1), in which case
                # we take (self.num_maskmem - 2) frames among every stride-th frames plus the last frame.
                stride = 1 if self.training else self.memory_temporal_stride_for_eval
                for t_pos in range(1, self.num_maskmem):
                    t_rel = self.num_maskmem - t_pos  # how many frames before current frame
                    if t_rel == 1:
                        # for t_rel == 1, we take the last frame (regardless of r)
                        if not track_in_reverse:
                            # the frame immediately before this frame (i.e. frame_idx - 1)
                            prev_frame_idx = frame_idx - t_rel
                        else:
                            # the frame immediately after this frame (i.e. frame_idx + 1)
                            prev_frame_idx = frame_idx + t_rel
                    else:
                        # for t_rel >= 2, we take the memory frame from every r-th frames
                        if not track_in_reverse:
                            # first find the nearest frame among every r-th frames before this frame
                            # for r=1, this would be (frame_idx - 2)
                            prev_frame_idx = ((frame_idx - 2) // stride) * stride
                            # then seek further among every r-th frames
                            prev_frame_idx = prev_frame_idx - (t_rel - 2) * stride
                        else:
                            # first find the nearest frame among every r-th frames after this frame
                            # for r=1, this would be (frame_idx + 2)
                            prev_frame_idx = -(-(frame_idx + 2) // stride) * stride
                            # then seek further among every r-th frames
                            prev_frame_idx = prev_frame_idx + (t_rel - 2) * stride
                    out = output_dict["non_cond_frame_outputs"].get(prev_frame_idx, None)
                    if out is None:
                        # If an unselected conditioning frame is among the last (self.num_maskmem - 1)
                        # frames, we still attend to it as if it's a non-conditioning frame.
                        out = unselected_cond_outputs.get(prev_frame_idx, None)
                    if self.prune_lost_frames:
                        if out['object_score_logits'] <= self.lost_score_thd:
                            continue
                    if self.prune_distracless_frame:
                        if out["distracor_score"] <= 0.01:
                            continue
                    t_pos_and_prevs.append((t_pos, out))

                memory_spatial_indexes = []
                for t_pos, prev in t_pos_and_prevs:
                    if prev is None:
                        continue  # skip padding frames
                    # "maskmem_features" might have been offloaded to CPU in demo use cases,
                    # so we load it back to GPU (it's a no-op if it's already on GPU).
                    
                    feats = prev["maskmem_features"].to(device, non_blocking=True)
                    to_cat_memory.append(feats) # already flattens in _prune_memory
                    # Spatial positional encoding (it might have been offloaded to CPU in eval)
                    maskmem_enc = prev["maskmem_pos_enc"][-1].to(device)
                    # Temporal positional encoding
                    maskmem_enc = (
                        maskmem_enc + self.maskmem_tpos_enc[self.num_maskmem - t_pos - 1]
                    )
                    to_cat_memory_pos_embed.append(maskmem_enc)

                    if self.ca_mem_spatial_pruning:

                        memory_spatial_indexes.append(prev['memory_spatial_indexes'])
                            
                # Construct the list of past object pointers
                if self.use_obj_ptrs_in_encoder:
                    max_obj_ptrs_in_encoder = min(num_frames, self.max_obj_ptrs_in_encoder)
                    # First add those object pointers from selected conditioning frames
                    # (optionally, only include object pointers in the past during evaluation)
                    if not self.training and self.only_obj_ptrs_in_the_past_for_eval:
                        ptr_cond_outputs = {
                            t: out
                            for t, out in selected_cond_outputs.items()
                            if (t >= frame_idx if track_in_reverse else t <= frame_idx)
                        }
                    else:
                        ptr_cond_outputs = selected_cond_outputs
                    pos_and_ptrs = [
                        # Temporal pos encoding contains how far anum_maskmemway each pointer is from current frame
                        (
                            (
                                (frame_idx - t) * tpos_sign_mul
                                if self.use_signed_tpos_enc_to_obj_ptrs
                                else abs(frame_idx - t)
                            ),
                            out["obj_ptr"],
                        )
                        for t, out in ptr_cond_outputs.items()
                    ]
                    # Add up to (max_obj_ptrs_in_encoder - 1) non-conditioning frames before current frame
                    for t_diff in range(1, max_obj_ptrs_in_encoder):
                        t = frame_idx + t_diff if track_in_reverse else frame_idx - t_diff
                        if t < 0 or (num_frames is not None and t >= num_frames):
                            break
                        # if t in ptr_cond_outputs.keys():  # TODO REGRESSION CHECK
                        #     break # TODO REGRESSION CHECK
                        out = output_dict["non_cond_frame_outputs"].get(
                            t, unselected_cond_outputs.get(t, None)
                        )
                        if out is not None:
                            pos_and_ptrs.append((t_diff, out["obj_ptr"]))
                    # If we have at least one object pointer, add them to the across attention
                    if len(pos_and_ptrs) > 0:
                        pos_list, ptrs_list = zip(*pos_and_ptrs)
                        # stack object pointers along dim=0 into [ptr_seq_len, B, C] shape
                        obj_ptrs = torch.stack(ptrs_list, dim=0)
                        if obj_ptrs.device != device:
                            obj_ptrs = obj_ptrs.to(dtype)
                            obj_ptrs = obj_ptrs.to(device, non_blocking=True)
                        # a temporal positional embedding based on how far each object pointer is from
                        # the current frame (sine embedding normalized by the max pointer num).
                        if self.add_tpos_enc_to_obj_ptrs:
                            t_diff_max = max_obj_ptrs_in_encoder - 1
                            tpos_dim = C if self.proj_tpos_enc_in_obj_ptrs else self.mem_dim
                            obj_pos = torch.tensor(pos_list).to(
                                device=device, non_blocking=True
                            )
                            obj_pos = get_1d_sine_pe(obj_pos / t_diff_max, dim=tpos_dim)
                            obj_pos = self.obj_ptr_tpos_proj(obj_pos)
                            obj_pos = obj_pos.unsqueeze(1).expand(-1, B, self.mem_dim)
                        else:
                            obj_pos = obj_ptrs.new_zeros(len(pos_list), B, self.mem_dim)
                        if self.mem_dim < C:
                            # split a pointer into (C // self.mem_dim) tokens for self.mem_dim < C
                            obj_ptrs = obj_ptrs.reshape(
                                -1, B, C // self.mem_dim, self.mem_dim
                            )
                            obj_ptrs = obj_ptrs.permute(0, 2, 1, 3).flatten(0, 1)
                            obj_pos = obj_pos.repeat_interleave(C // self.mem_dim, dim=0)
                        to_cat_memory.append(obj_ptrs)
                        to_cat_memory_pos_embed.append(obj_pos)
                        num_obj_ptr_tokens = obj_ptrs.shape[0]
                        if self.ca_mem_spatial_pruning:
                            # 0 buffers excluded after RoPE using num_k_exclude_rope, but needed for memory_spatial_indexes overall size
                            memory_spatial_indexes.append(torch.zeros(num_obj_ptr_tokens, device=device, dtype=torch.long))
                    else:
                        num_obj_ptr_tokens = 0

                    
            else:
                raise Exception("BATCHED _prepare_memory is not implemented for init_cond_frames") # bel
                # # for initial conditioning frames, encode them without using any previous memory
                # if self.directly_add_no_mem_embed:
                #     num_obj_ptr_tokens = 0
                #     # directly add no-mem embedding (instead of using the transformer encoder)
                #     pix_feat_with_mem = current_vision_feats[-1] + self.no_mem_embed
                #     pix_feat_with_mem = pix_feat_with_mem.permute(1, 2, 0).view(Bobj, C, H, W)
                #     return pix_feat_with_mem

                # # Use a dummy token on the first frame (to avoid empty memory input to tranformer encoder)
                # to_cat_memory = [self.no_mem_embed.expand(1, B, self.mem_dim)]
                # to_cat_memory_pos_embed = [self.no_mem_pos_enc.expand(1, B, self.mem_dim)]

            # Step 2: Concatenate the memories and forward through the transformer encoder
            memory = torch.cat(to_cat_memory, dim=0)
            memory_pos_embed = torch.cat(to_cat_memory_pos_embed, dim=0)
            if self.ca_mem_spatial_pruning:
                memory_spatial_indexes = torch.cat(memory_spatial_indexes, dim=0)



            # if sequence_length < memory.shape[0]:
            #     wtf=1
        
            memory_batched.append(memory)
            memory_pos_embed_batched.append(memory_pos_embed)
            num_obj_ptr_tokens_batch.append(num_obj_ptr_tokens)# + sequence_length - L)
            objs_length.append(memory.shape[0])

            rope_exclusion_mask = torch.zeros(memory.shape[0], device=device,dtype=torch.bool)
            rope_exclusion_mask[memory.shape[0]-num_obj_ptr_tokens:] = True
            rope_exclusion_mask_batched.append(rope_exclusion_mask)

            if self.ca_mem_spatial_pruning:
                memory_spatial_indexes_batched.append(memory_spatial_indexes)
            # mem_kpm_batched.append(mem_kpm)

            
        # sequence_length = max(objs_length)
        # for locidx_obj in range(Bobj):
        #     cm = prof.ctx("_rsfi._prepmem.padding",per_obj=True) if (prof and getattr(prof, "ctx", None)) else nullcontext()
        #     with cm:
        #         memory_batched[locidx_obj], memory_pos_embed_batched[locidx_obj], mem_kpm, pad_len = self._pad_memory_and_pos(
        #             memory_batched[locidx_obj], memory_pos_embed_batched[locidx_obj], sequence_length
        #         )
        #         mem_kpm_batched.append(mem_kpm)
        #         num_obj_ptr_tokens_batch[locidx_obj] += pad_len # to exclude those from RoPEncoding to
        #         if self.ca_mem_spatial_pruning:
        #             memory_spatial_indexes_batched[locidx_obj], pad_len2 = self._pad_memory_indices(memory_spatial_indexes_batched[locidx_obj], sequence_length)

        # WE PACK (no batch dim --> all along the sequence dim) INSTEAD OF BATCHING TO LEVERAGE FA2_varlen_packed implementations
        memory_batched = torch.cat(memory_batched, dim=0)
        memory_pos_embed_batched = torch.cat(memory_pos_embed_batched, dim=0)
        # num_obj_ptr_tokens_batch = torch.as_tensor(num_obj_ptr_tokens_batch, device=memory.device)
        # mem_kpm_batched = torch.cat(mem_kpm_batched, dim=0)
        rope_exclusion_mask_batched = torch.cat(rope_exclusion_mask_batched, dim=0)
        objs_length = torch.tensor(objs_length, dtype=torch.int32, device=device)  # [Bobj]
        k_packed_cumerator = torch.empty(Bobj + 1, dtype=torch.int32, device=device)
        k_packed_cumerator[0] = 0
        k_packed_cumerator[1:] = objs_length.cumsum(0)  
        if self.ca_mem_spatial_pruning:
            memory_spatial_indexes_batched = torch.cat(memory_spatial_indexes_batched, dim=0)
        else:
            memory_spatial_indexes_batched = None
        k_max_seqlen = objs_length.max().item()

        cm = prof.ctx("_rsfi._prepmem.attention") if (prof and getattr(prof, "ctx", None)) else nullcontext()
        with cm:
            pix_feat_with_mem = self.memory_attention(
                curr=current_vision_feats,
                curr_pos=current_vision_pos_embeds,
                memory=memory_batched,
                memory_pos=memory_pos_embed_batched,
                rope_exclusion_mask = rope_exclusion_mask_batched,
                prof=prof,
                k_spatial_indexes = memory_spatial_indexes_batched,
                k_packed_cumulator = k_packed_cumerator,
                k_max_seqlen = k_max_seqlen,
            )
        # reshape the output (HW)BC => BCHW
        pix_feat_with_mem = pix_feat_with_mem.permute(1, 2, 0).view(Bobj, C, H, W)
        return pix_feat_with_mem
    
    # def _update_conditional_memory(
    #         self,
    #         inference_state,
    #         frame_idx,
    #         rerun_encoding = False
    # ):
    #     boxes = inference_state['detections']["matched"]["bboxes"].get(frame_idx,None)
    #     if boxes is None:
    #         # if no active trackers there is no potention cond mem to update
    #         # note that even a tracking result without detection matched is stored in ['detections']["matched"] with class = -1
    #         return
    #     obj_ids = list(boxes.keys())
    #     if self.cmem_update_iou_thd is not None:
    #         obj_id_to_iou_idx = {obj_ids[det_idx]: det_idx for det_idx in range(len(obj_ids))}
    #         all_bboxes = deepcopy(boxes)
    #         if len(inference_state['detections']["unresolved"]["bboxes"].get(frame_idx,[])) > 0:
    #             all_bboxes.update(inference_state['detections']["unresolved"]["bboxes"][frame_idx])
    #         all_bboxes = np.array(list(all_bboxes.values()))
    #         iou = bbox_iou_numpy(all_bboxes, all_bboxes)    
            
    #     for obj_id in obj_ids:#inference_state['obj_idx_to_id'].keys():
    #         try:
    #             obj_idx = inference_state['obj_id_to_idx'][obj_id]
    #         except Exception as e:
    #             print('---------------------------------------------------------------------------')
    #             print(e)
    #             print(f'\nFRAME INDEX : {frame_idx}')
    #             if obj_id in inference_state["obj_ids_active"]:
    #                 print(f'\nobj_id {obj_id} in inference_state["obj_ids_active"]')
    #             if obj_id in inference_state["obj_ids_2_clear_cmem"]:
    #                 print(f'\nobj_id {obj_id} in inference_state["obj_ids_2_clear_cmem"]')
    #             if obj_id in inference_state["detections"]['matched']["bboxes"][frame_idx]:
    #                 print(f'\ninference_state["detections"][{obj_id}](categorie,score) = ({inference_state["detections"]["matched"]["categories"][frame_idx][obj_id]},{inference_state["detections"]["matched"]["scores"][frame_idx][obj_id]})')
    #             if obj_id in inference_state["occ_merged_objects"]['merged_obj_id_2_reference_obj_id']:
    #                 print(f"\ninference_state['occ_merged_objects']['merged_obj_id_2_reference_obj_id'] : {inference_state['occ_merged_objects']['merged_obj_id_2_reference_obj_id'][obj_id]}")
    #                 print(f"\ninference_state['occ_merged_objects']['merged_obj_id_2_merging_frame_idx'] : {inference_state['occ_merged_objects']['merged_obj_id_2_merging_frame_idx'][obj_id]}")
    #             raise Exception(e)
    #         nc_outputs = inference_state['output_dict_per_obj'][obj_idx]['non_cond_frame_outputs'].get(frame_idx,None)
            
    #         if nc_outputs is not None:
    #             if self.prune_distracless_frame and nc_outputs["distractor_score"] <= 0.01:
    #                 continue
    #             last_cond_frame = max(inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'].keys())
    #             update_mem = False
    #             if (frame_idx - last_cond_frame) > self.cmem_update_freq:   
    #                 if self.cmem_update_iou_thd is None:
    #                     update_mem = True
    #                 else:
    #                     obj_iou_idx = obj_id_to_iou_idx[obj_id]
    #                     iou[obj_iou_idx, obj_iou_idx] = 0
    #                     if iou[obj_iou_idx].max() <= self.cmem_update_iou_thd:
    #                         update_mem = True
    #             if update_mem:
    #                 if 'frames_with_active_references' in inference_state:
    #                     inference_state['frames_with_active_references'].setdefault(frame_idx,{})[obj_id] = True
    #                 # if not rerun_encoding:
    #                 inference_state['output_dict_per_obj'][obj_idx]['cond_frame_outputs'][frame_idx] = copy.deepcopy(nc_outputs)
    #                     # remove from nc_outputs ? Check if should make a diff or no (if cond and non_cond mem are processed differently --> only token order but should make no difference?)
