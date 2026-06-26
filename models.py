import queue
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from tqdm import tqdm
from timm.layers import PatchDropout

# CoTracker must be on the Python path; set COTRACKER_PATH env var or adjust this path.
sys.path.insert(0, "/gpfs/home5/isimion1/3DPoV/cotracker")
from hubconf import cotracker3_offline
from my_utils import track_grid_points_batch

class LearnableUpsampler(nn.Module):
    """
    A learnable upsampler that replaces bilinear interpolation.
    Uses transposed convolutions with learnable parameters.
    """
    def __init__(self, dim):
            super(LearnableUpsampler, self).__init__()
            self.up1 = nn.ConvTranspose2d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=7,
                stride=7,
                padding=0
            )
            # 112 -> 224
            self.up2 = nn.ConvTranspose2d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=2,
                stride=2,
                padding=0
            )

    def forward(self, x):
        # x: (batch_size, dim, 16, 16)
        x = self.up1(x)  # (batch_size, dim, 112, 112)
        x = self.up2(x)  # (batch_size, dim, 224, 224)
        return x


class FixedMaskPatchDropout(PatchDropout):
    def __init__(self, num_prefix_tokens=0):
        super().__init__(num_prefix_tokens=num_prefix_tokens)
        self.keep_indices = None
    

    def set_mask(self, keep_indices):
        self.keep_indices = keep_indices

    def forward(self, x):
        if not self.training or self.keep_indices is None:
            return x

        if self.num_prefix_tokens:
            prefix_tokens, x = x[:, :self.num_prefix_tokens], x[:, self.num_prefix_tokens:]
        else:
            prefix_tokens = None

        x = x.gather(1, self.keep_indices.unsqueeze(-1).expand((-1, -1) + x.shape[2:]))

        if prefix_tokens is not None:
            x = torch.cat((prefix_tokens, x), dim=1)

        return x

class FeatureExtractor(torch.nn.Module):
    def __init__(self, vit_model, eval_spatial_resolution=14, d_model=768, model_type="dino", mask_ratio=0, use_lora=False, lora_config=None):
        super().__init__()
        self.model = vit_model
        self.eval_spatial_resolution = eval_spatial_resolution
        self.d_model = d_model
        self.model_type = model_type
        self.mask_ratio = mask_ratio
        self.use_lora = use_lora

        if self.mask_ratio > 0:
            self.model.patch_drop = FixedMaskPatchDropout(num_prefix_tokens=self.model.num_prefix_tokens)
            # self.model.patch_drop = FixedMaskPatchDropout(num_prefix_tokens=self.model.num_register_tokens)
        
        # Apply LoRA if specified
        if use_lora and lora_config is not None:
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()

    def freeze_feature_extractor(self, unfreeze_layers=[]):
        if not self.use_lora:
            # Original freezing logic for non-LoRA approach
            for name, param in self.model.named_parameters():
                param.requires_grad = False
                for unfreeze_layer in unfreeze_layers:
                    if unfreeze_layer in name:
                        param.requires_grad = True
                        break

    def get_intermediate_layer_feats(self, imgs, feat="k", layer_num=-1):
        bs, c, h, w = imgs.shape
        imgs = imgs.reshape(bs, c, h, w)
        ## hook to get the intermediate layers
        feat_out = {}
        def hook_fn_forward_qkv(module, input, output):
            feat_out["qkv"] = output
        self.model._modules["blocks"][layer_num]._modules["attn"]._modules["qkv"].register_forward_hook(hook_fn_forward_qkv)
        self.model(imgs)
        attentions = self.model.get_last_selfattention(imgs)
        # Scaling factor
        average_cls_attention = torch.mean(attentions[:, :, 0, 1:], dim=1)
        temp_mins, temp_maxs = average_cls_attention.min(dim=1)[0], average_cls_attention.max(dim=1)[0]
        normalized_cls_attention = (average_cls_attention - temp_mins[:, None]) / (temp_maxs[:, None] - temp_mins[:, None])
        # cls_attentions = process_attentions(attentions[:, :, 0, 1:], self.spatial_resolution)  
        # Dimensions
        nb_im = attentions.shape[0]  # Batch size
        nh = attentions.shape[1]  # Number of heads
        nb_tokens = attentions.shape[2]  # Number of tokens
        qkv = (
            feat_out["qkv"]
            .reshape(nb_im, nb_tokens, 3, nh, -1 // nh)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        k = k.transpose(1, 2).reshape(nb_im, nb_tokens, -1)
        q = q.transpose(1, 2).reshape(nb_im, nb_tokens, -1)
        v = v.transpose(1, 2).reshape(nb_im, nb_tokens, -1)

        if feat == "k":
            feats = k[:, 1:, :]
        elif feat == "q":
            feats = q[:, 1:, :]
        elif feat == "v":
            feats = v[:, 1:, :]
        return feats, normalized_cls_attention
    
    def forward_features(self, imgs, mask=None):
        if mask is not None:
            self.model.patch_drop.set_mask(mask)
        if self.model_type == "dino-s" or self.model_type == "dino" or self.model_type =="dino-b":
            # try:
            #     ## for the backbones that does not support the function
            #     features = self.model.get_intermediate_layers(imgs)[0]
            #     features = features[:, 1:]
            #     normalized_cls_attention = self.model.get_last_selfattention(imgs)
            # except:
            if hasattr(self.model, 'forward_features'):
                features = self.model.forward_features(imgs)[:, self.model.num_prefix_tokens:]
                normalized_cls_attention = None
            else:
                #features = self.model(imgs)
                # if isinstance(features_out, dict):
                #     features = features_out["x_norm_patchtokens"]  # no CLS token here
                # else:
                #     features = features_out[:, 1:]  
                normalized_cls_attention = None
                features = self.model.get_intermediate_layers(imgs)[0]
                features = features[:, 1:]
                normalized_cls_attention = self.model.get_last_selfattention(imgs)
                #features = self.model.forward_features(imgs)[:, self.model.num_prefix_tokens:]
        elif "dinov2r" in self.model_type or "register" in self.model_type or 'dinov3' in self.model_type or 'dino-v3' in self.model_type:
            if hasattr(self.model, 'num_prefix_tokens'):
                features = self.model.forward_features(imgs)[:, self.model.num_prefix_tokens:]
                normalized_cls_attention = None
            else:
                features_out = self.model.forward_features(imgs)
                if isinstance(features_out, dict):
                    features = features_out["x_norm_patchtokens"]  # no CLS token here
                else:
                    features = features_out[:, 1:]  # fallback if output is tensor
                normalized_cls_attention = None
        elif "dinov2" in self.model_type or self.model_type == "NeCo-s":
            features = self.model.forward_features(imgs)[:, self.model.num_prefix_tokens:]
            normalized_cls_attention = None
        elif "clip" in self.model_type:
            features = self.model.forward_features(imgs)
            features = features[:, self.model.num_prefix_tokens:]
            normalized_cls_attention = None
        return features, normalized_cls_attention



class FeatureForwarder():
    def __init__(self, spatial_resolution, context_frames, context_window, topk, feature_head=None):
        super().__init__()
        self.spatial_resolution = spatial_resolution
        self.feature_head = feature_head
        self.context_frames = context_frames
        self.context_window = context_window
        self.topk = topk  
        self.mask_neighborhood = self.restrict_neighborhood(self.spatial_resolution, self.spatial_resolution, self.context_window)

    
    def restrict_neighborhood(self, h, w, size_mask_neighborhood):
        # We restrict the set of source nodes considered to a spatial neighborhood of the query node (i.e. ``local attention'')
        mask = torch.zeros(h, w, h, w)
        for i in range(h):
            for j in range(w):
                for p in range(2 * size_mask_neighborhood + 1):
                    for q in range(2 * size_mask_neighborhood + 1):
                        if i - size_mask_neighborhood + p < 0 or i - size_mask_neighborhood + p >= h:
                            continue
                        if j - size_mask_neighborhood + q < 0 or j - size_mask_neighborhood + q >= w:
                            continue
                        mask[i, j, i - size_mask_neighborhood + p, j - size_mask_neighborhood + q] = 1

        mask = mask.reshape(h * w, h * w)
        return mask

    def norm_mask(self, mask):
        c, h, w = mask.size()
        for cnt in range(c):
            mask_cnt = mask[cnt,:,:]
            if(mask_cnt.max() > 0):
                mask_cnt = (mask_cnt - mask_cnt.min())
                mask_cnt = mask_cnt/mask_cnt.max()
                mask[cnt,:,:] = mask_cnt
        return mask
    

    def forward(self, feature_list, first_perm_matrix, stopGradientFF=False):
        if not stopGradientFF:
            first_perm = first_perm_matrix
            # The queue stores the n preceeding frames
            que = queue.Queue(self.context_frames)
            frame1_feat = feature_list[0]
            frame1_feat = frame1_feat.squeeze()
            frame1_feat = frame1_feat.T
            k, n_ref, np_q, np_r = first_perm.shape
            
            perm_matrices_per_rank = [[] for _ in range(k)]
            for cnt in tqdm(range(1, feature_list.size(0))):
                feature_tar = feature_list[cnt]

                # we use the first segmentation and the n previous ones
                used_frame_feats = [frame1_feat] + [pair[0] for pair in list(que.queue)]
                used_perms = [first_perm] + [pair[1] for pair in list(que.queue)]
                frame_tar_avg, feat_tar = self.label_propagation(feature_tar, used_frame_feats, used_perms)

                # pop out oldest frame if neccessary
                if que.qsize() == self.context_frames:
                    que.get()
                # push current results into queue
                # seg = copy.deepcopy(frame_tar_avg.detach())
                perm= frame_tar_avg
                que.put([feat_tar, perm])
                for rank in range(k):
                    perm_matrices_per_rank[rank].append(frame_tar_avg[rank])

            permutations_tensor = torch.stack([torch.stack(r) for r in perm_matrices_per_rank], dim=0)
            return permutations_tensor  # [k, num_steps, n_ref, np_q, np_r]
        else:
            with torch.no_grad():
                first_perm = first_perm_matrix
                # The queue stores the n preceeding frames
                que = queue.Queue(self.context_frames)
                frame1_feat = feature_list[0]
                frame1_feat = frame1_feat.squeeze()
                frame1_feat = frame1_feat.T
                k, n_ref, np_q, np_r = first_perm.shape
                
                perm_matrices_per_rank = [[] for _ in range(k)]
                for cnt in tqdm(range(1, feature_list.size(0))):
                    feature_tar = feature_list[cnt]

                    # we use the first segmentation and the n previous ones
                    used_frame_feats = [frame1_feat] + [pair[0] for pair in list(que.queue)]
                    used_perms = [first_perm] + [pair[1] for pair in list(que.queue)]
                    #print(f"used_perms: {len(used_perms)}")
                    frame_tar_avg, feat_tar = self.label_propagation(feature_tar, used_frame_feats, used_perms)

                    # pop out oldest frame if neccessary
                    if que.qsize() == self.context_frames:
                        que.get()
                    # push current results into queue
                    # seg = copy.deepcopy(frame_tar_avg.detach())
                    perm= frame_tar_avg
                    que.put([feat_tar, perm])
                    for rank in range(k):
                        perm_matrices_per_rank[rank].append(frame_tar_avg[rank])

                permutations_tensor = torch.stack([torch.stack(r) for r in perm_matrices_per_rank], dim=0)
                return permutations_tensor  # [k, num_steps, n_ref, np_q, np_r]


    def label_propagation(self, feature_tar, list_frame_feats, list_perms):
        """
        Propagate permutation matrices from past frames to target frame.
        
        Args:
            feature_tar: [dim, h*w] target frame feature map
            list_frame_feats: list of [dim, h*w] features of past frames
            list_perms: list of [n_ref, np_q, np_r] permutation matrices

        Returns:
            perm_tar: propagated pseudo permutation matrices [n_ref, np_q, np_r]
            return_feat_tar: squeezed target feature 
        """
        h = w = self.spatial_resolution
        return_feat_tar = feature_tar.squeeze().T
        feat_tar = feature_tar
        ncontext = len(list_frame_feats)
        feat_sources = torch.stack(list_frame_feats)  # [n_context, dim, h*w]

        # Normalize
        feat_tar = F.normalize(feat_tar, dim=1, p=2)
        feat_sources = F.normalize(feat_sources, dim=1, p=2)

        # Compute affinity
        feat_tar = feat_tar.unsqueeze(0).repeat(ncontext, 1, 1)  # [n_context, dim, h*w]
        aff = torch.exp(torch.bmm(feat_tar, feat_sources) / 0.1)  # [n_context, h*w (target), h*w (sources)]
        aff = aff.to(feat_tar.device)

        # Apply local mask if needed
        if self.context_window > 0:
            if self.mask_neighborhood is None:
                self.mask_neighborhood = self.restrict_neighborhood(h, w, self.context_window)
                self.mask_neighborhood = self.mask_neighborhood.unsqueeze(0).repeat(ncontext, 1, 1)
                self.mask_neighborhood = self.mask_neighborhood.to(feat_tar.device)
            self.mask_neighborhood = self.mask_neighborhood.to(aff.device)
            aff = aff * self.mask_neighborhood  # [n_context, h*w, h*w]
        
        aff = aff.transpose(2, 1).reshape(-1, h * w)  # [n_context*h*w_source, h*w_target]

        # Top-k filtering
        tk_val, _ = torch.topk(aff, dim=0, k=self.topk)
        tk_val_min, _ = torch.min(tk_val, dim=0)
        aff[aff < tk_val_min] = 0

        aff = aff / (torch.sum(aff, dim=0, keepdim=True) + 1e-8)
        # Prepare pseudo permutation matrices
        list_perms = [s.to(feat_tar.device) for s in list_perms]  # each s: [n_ref, np_q, np_r]
        n_context = len(list_perms)
        k, n_ref, np_q, np_r = list_perms[0].shape

        # aff: [n_context * np_r, np_q]
        # We'll apply aff to each ref matrix individually

        all_ranks = []
        for rank in range(k):
            out_per_rank = []
            for ref_idx in range(n_ref):
                per_ref_perms = []
                for segs_per_frame in list_perms:
                    per_ref_perms.append(segs_per_frame[rank, ref_idx])  # [np_q, np_r]

                per_ref_perms = torch.cat(per_ref_perms, dim=0)  # [n_context * np_q, np_r]
                per_ref_perms = per_ref_perms.T  # [np_r, n_context * np_q]
                perm_tar = torch.mm(per_ref_perms.double(), aff.double())  # [np_r, np_q]
                perm_tar = perm_tar.unsqueeze(0)  # [1, np_r, np_q]
                out_per_rank.append(perm_tar)

            out_per_rank = torch.cat(out_per_rank, dim=0).transpose(-2, -1)  # [n_ref, np_q, np_r]
            all_ranks.append(out_per_rank)

        perm_tar = torch.stack(all_ranks, dim=0)  # [k, n_ref, np_q, np_r]
        return perm_tar, return_feat_tar


class CoTrackerFF(torch.nn.Module):
    def __init__(self, spatial_resolution, context_frames, context_window, topk, grid_size = 10, feature_head=None):
        super().__init__()
        self.co_tracker = cotracker3_offline(pretrained=True)
        self.grid_size = grid_size

    def forward(self, video):
        pred_tracks, pred_visibility = self.co_tracker(video, grid_size=self.grid_size) # B T N 2,  B T N 1
        return pred_tracks, pred_visibility


class CoTrackerV2FF(torch.nn.Module):
    def __init__(self, spatial_resolution=None, context_frames=None, context_window=None, topk=None, grid_size=10, feature_head=None, device="cuda"):
        super().__init__()
        self.co_tracker = torch.hub.load("facebookresearch/co-tracker", "cotracker2").to(device)
        self.grid_size = grid_size

    def forward(self, video):
        video = video.to(next(self.co_tracker.parameters()).device)
        pred_tracks, pred_visibility = self.co_tracker(video, grid_size=self.grid_size)
        return pred_tracks, pred_visibility


class RAFTFF(torch.nn.Module):
    def __init__(self, spatial_resolution, context_frames, context_window, topk, grid_size=10, feature_head=None):
        super().__init__()
        self.grid_size = grid_size

    def forward(self, video):
        pred_tracks, pred_visibility = track_grid_points_batch(video, self.grid_size)
        return pred_tracks, pred_visibility


# from nets.pips import Pips
# from utils.basic import meshgrid2d
class PipsFF(torch.nn.Module):
    def __init__(self, grid_size=16, stride=4, checkpoint_path='checkpoints/model-000200000.pth', device='cuda'):
        super().__init__()
        self.grid_size = grid_size
        self.device = device
        self.model = Pips(stride=stride).to(device)
        ckpt = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in ckpt:
            self.model.load_state_dict(ckpt['model_state_dict'])
        else:
            self.model.load_state_dict(ckpt)
        self.model.eval()

    def forward(self, video):
        B, S, C, H, W = video.shape
        video = video.to(self.device).float()
        N = self.grid_size ** 2
        grid_y, grid_x = meshgrid2d(B, self.grid_size, self.grid_size, stack=False, norm=False, device=self.device)
        grid_y = 8 + grid_y.reshape(B, -1) / (self.grid_size - 1) * (H - 16)
        grid_x = 8 + grid_x.reshape(B, -1) / (self.grid_size - 1) * (W - 16)
        xy = torch.stack([grid_x, grid_y], dim=-1)
        with torch.no_grad():
            preds, _, vis_e, _ = self.model(xy, video, iters=6)
        return preds[-1], vis_e


if __name__ == "__main__":

    img = torch.randn(1, 3, 224, 224)
    dino_vit_s16 = torch.hub.load('facebookresearch/dino:main', 'dino_vits16')
    dino_vit_s16.eval()
    feature_extractor = FeatureExtractor(dino_vit_s16)
    feats, attentions = feature_extractor.get_intermediate_layer_feats(img, feat="k", layer_num=-1)
    print(f"Feats shape : {feats.shape}")
    print(f"Attentions shape : {attentions.shape}")
