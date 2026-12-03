"""Risk-tube loss, identical to Deterministic_Base_Model/train.py training_step (per window: BCE over matched risk objects' 8 bins
+ BCE(0) over the other objects in the first num_box slots; windows without risk objects: BCE(0) over all slots; mean over the batch).
Computed in float32 outside autocast."""
import torch
import torch.nn.functional as F


def risk_tube_loss(score, batch, num_box):
    score = score.float()
    total = score.new_zeros(())
    B = score.shape[0]
    for i in range(B):
        pred = score[i]
        gt_ids = batch['risk_id'][i]
        gt = batch['risk_interval_H8'][i]
        ids = list(batch['all_objs_id'][i][-1])[:num_box]
        N = len(ids)
        if N == 0:
            li = pred.sum() * 0.0
        elif len(gt_ids) == 0:
            li = F.binary_cross_entropy(pred[:N], torch.zeros_like(pred[:N]))
        else:
            mp, mg, nr = [], [], []
            for j, o in enumerate(ids):
                if o in gt_ids:
                    mp.append(pred[j])
                    mg.append(gt[gt_ids.index(o)].to(pred.device))
                else:
                    nr.append(pred[j])
            if not mp:
                li = F.binary_cross_entropy(pred[:N], torch.zeros_like(pred[:N]))
            else:
                li = F.binary_cross_entropy(torch.stack(mp), torch.stack(mg))
                if nr:
                    nr = torch.stack(nr)
                    li = li + F.binary_cross_entropy(nr, torch.zeros_like(nr))
        total = total + li
    return total / B
