import numpy as np
import torch
from iou3d_nms import iou3d_nms_cuda

def filter_by_class_name(class_name, class_input, box3d_input, score_input=None):
    '''
    :param class_name: str
    :param class_input: List[(N,)]
    :param box3d_input: List[(N, 7/8) [x, y, z, w, l, h, alpha, (cls)]]
    :param score_input: List[(N,)]
    :return:
    '''
    class_output = []
    box3d_output = []
    score_output = None if score_input is None else []

    for i in range(len(class_input)):
        mask_np = np.equal(class_input[i].astype('str'), class_name)
        class_output.append(class_input[i][mask_np])

        mask_torch = torch.from_numpy(mask_np).to(box3d_input[i].device)
        box3d_output.append(box3d_input[i][mask_torch, :])
        if score_output is not None:
            score_output.append(score_input[i][mask_torch])

    if score_output is None:
        return class_output, box3d_output
    else:
        return class_output, box3d_output, score_output


def calculate_AP(box3d_gt, box3d_pred, score_pred, iou_threshold, type_AP, return_PRCurve=False):
    '''
    :param box3d_gt: List[(N, 7/8) [x, y, z, w, l, h, alpha, (cls)]]
    :param box3d_pred: List[(M, 7/8) [x, y, z, w, l, h, alpha, (cls)]]
    :param score_pred: List[(M,)]
    :param iou_threshold: float
    :param type_AP: str
    :return:
    '''
    device = box3d_gt[0].device

    num_gt = sum([len(box3d) for box3d in box3d_gt])
    num_pred = sum([len(box3d) for box3d in box3d_pred])

    if num_gt == 0 or num_pred == 0:
        # no ground truth or no prediction
        AP = torch.tensor(float('nan'), dtype=torch.float32, device=device)
        precision_adjusted = torch.zeros((num_pred,), dtype=torch.float32, device=device)
        recall_adjusted = torch.zeros((num_pred,), dtype=torch.float32, device=device) * float('nan')
    else:
        # judge TP or FP
        isTP = []

        for i, (this_box3d_gt, this_box3d_pred) in enumerate(zip(box3d_gt, box3d_pred)):
            this_isTP = torch.zeros((len(this_box3d_pred),), dtype=torch.bool, device=this_box3d_pred.device)

            if len(this_box3d_gt) > 0 and len(this_box3d_pred) > 0:
                iou3d = compute_box3d_iou3d(this_box3d_pred[:, :7], this_box3d_gt[:, :7])  # (M, N)
                max_iou3d, max_inds = iou3d.max(dim=0)  # (N, )
                mask = max_iou3d > iou_threshold
                inds_TP = max_inds[mask].unique()
                this_isTP[inds_TP] = True

            isTP.append(this_isTP)

        # sort isTP by score_pred
        sorted_score, sorted_inds = torch.sort(torch.cat(score_pred, dim=0), descending=True)
        sorted_isTP = torch.cat(isTP, dim=0)[sorted_inds]

        # calculate precision and recall
        cnt_TP = torch.cumsum(sorted_isTP, dim=0)
        cnt_FP = torch.cumsum(torch.logical_not(sorted_isTP), dim=0)
        precision = cnt_TP.float() / (cnt_TP + cnt_FP).float()
        recall = cnt_TP.float() / num_gt

        # calculate AP by type_AP
        if type_AP == 'R11':
            # select recall points
            recall_adjusted = torch.linspace(0.0, 1.0, 11, dtype=torch.float32, device=device)

            # adjust precision
            precision_adjusted = []
            for point in recall_adjusted:
                mask = recall >= point
                if mask.sum() > 0:
                    precision_adjusted.append(precision[mask].max())
                else:
                    precision_adjusted.append(torch.tensor(0.0, dtype=torch.float32, device=device))
            precision_adjusted = torch.stack(precision_adjusted, dim=0)

            # calculate mean as AP
            AP = precision_adjusted.mean()
        elif type_AP == 'R40':
            # select recall points
            recall_adjusted = torch.linspace(1.0 / 40, 1.0, 40, dtype=torch.float32, device=device)

            # adjust precision
            precision_adjusted = []
            for point in recall_adjusted:
                mask = recall >= point
                if mask.sum() > 0:
                    precision_adjusted.append(precision[mask].max())
                else:
                    precision_adjusted.append(torch.tensor(0.0, dtype=torch.float32, device=device))
            precision_adjusted = torch.stack(precision_adjusted, dim=0)

            # calculate mean as AP
            AP = precision_adjusted.mean()
        elif type_AP == 'Rall':
            # sort recall and precision
            recall_sorted, indices = torch.sort(recall)
            precision_sorted = precision[indices]

            # adjust precision and recall
            precision_adjusted = precision_sorted.clone()
            max_precision = precision_adjusted[-1]
            for i in range(len(precision_adjusted) - 1, -1, -1):
                max_precision = torch.maximum(max_precision, precision_adjusted[i])
                precision_adjusted[i] = max_precision
            precision_adjusted = torch.cat((precision_adjusted[0:1], precision_adjusted), dim=0)
            recall_adjusted = torch.cat((torch.zeros_like(recall_sorted[0:1]), recall_sorted), dim=0)

            # calculate area of curve by trapezoid as AP
            AP = torch.trapz(y=precision_adjusted, x=recall_adjusted)
        else:
            raise NotImplementedError

    if return_PRCurve:
        PRCurve = torch.stack((precision_adjusted, recall_adjusted), dim=1)
        return AP, PRCurve
    else:
        return AP


def calculate_mAP(class_names, class_gt, box3d_gt, class_pred, box3d_pred, score_pred, iou_threshold, type_AP):
    '''
    :param class_names: List[str]
    :param class_gt: List[(N,)]
    :param box3d_gt: List[(N, 7/8) [x, y, z, w, l, h, alpha, (cls)]]
    :param class_pred: List[(M,)]
    :param box3d_pred: List[(M, 7/8) [x, y, z, w, l, h, alpha, (cls)]]
    :param score_pred: List[(M,)]
    :param iou_threshold: float
    :param type_AP: str
    :return:
    '''
    mAP_dict = {}

    mAP = 0
    for class_name in class_names:
        this_class_gt, this_box3d_gt = filter_by_class_name(
            class_name=class_name, class_input=class_gt, box3d_input=box3d_gt)

        this_class_pred, this_box3d_pred, this_score_pred = filter_by_class_name(
            class_name=class_name, class_input=class_pred, box3d_input=box3d_pred, score_input=score_pred)

        AP = calculate_AP(box3d_gt=this_box3d_gt, box3d_pred=this_box3d_pred, score_pred=this_score_pred,
                          iou_threshold=iou_threshold, type_AP=type_AP)

        mAP_dict[f'AP@{int(iou_threshold * 100)}_{class_name}'] = AP
        mAP += AP

    mAP /= len(class_names)
    mAP_dict[f'mAP@{int(iou_threshold * 100)}'] = mAP

    return mAP_dict


def calculate_PRCurve(class_names, class_gt, box3d_gt, class_pred, box3d_pred, score_pred, iou_threshold, type_AP):
    '''
    :param class_names: List[str]
    :param class_gt: List[(N,)]
    :param box3d_gt: List[(N, 7/8) [x, y, z, w, l, h, alpha, (cls)]]
    :param class_pred: List[(M,)]
    :param box3d_pred: List[(M, 7/8) [x, y, z, w, l, h, alpha, (cls)]]
    :param score_pred: List[(M,)]
    :param iou_threshold: float
    :param type_AP: str
    :return:
    '''
    PRCurve_dict = {}

    for class_name in class_names:
        this_class_gt, this_box3d_gt = filter_by_class_name(
            class_name=class_name, class_input=class_gt, box3d_input=box3d_gt)

        this_class_pred, this_box3d_pred, this_score_pred = filter_by_class_name(
            class_name=class_name, class_input=class_pred, box3d_input=box3d_pred, score_input=score_pred)

        AP, PRCurve = calculate_AP(box3d_gt=this_box3d_gt, box3d_pred=this_box3d_pred, score_pred=this_score_pred,
                                   iou_threshold=iou_threshold, type_AP=type_AP, return_PRCurve=True)

        PRCurve_dict[f'PRCurve@{int(iou_threshold * 100)}_{class_name}'] = PRCurve
        # PRCurve_dict[f'AP@{int(iou_threshold * 100)}_{class_name}'] = AP

    return PRCurve_dict


def calculate_AR(box3d_gt, box3d_pred, iou_threshold):
    """
    :param box3d_gt: List[(N, 7/8) [x, y, z, w, l, h, alpha, (cls)]]
    :param box3d_pred: List[(M, 7/8) [x, y, z, w, l, h, alpha, (cls)]]
    :param iou_threshold: float
    """
    device = box3d_gt[0].device

    num_gt = sum([len(box3d) for box3d in box3d_gt])
    num_pred = sum([len(box3d) for box3d in box3d_pred])

    if num_gt == 0:
        # no ground truth
        AR = torch.tensor(float('nan'), dtype=torch.float32, device=device)
    elif num_pred == 0:
        # no prediction
        AR = torch.tensor(0.0, dtype=torch.float32, device=device)
    else:
        # judge TP or FP
        isTP = []

        for i, (this_box3d_gt, this_box3d_pred) in enumerate(zip(box3d_gt, box3d_pred)):
            this_isTP = torch.zeros((len(this_box3d_pred),), dtype=torch.bool, device=this_box3d_pred.device)

            if len(this_box3d_gt) > 0 and len(this_box3d_pred) > 0:
                iou3d = compute_box3d_iou3d(this_box3d_pred[:, :7], this_box3d_gt[:, :7])  # (M, N)
                max_iou3d, max_inds = iou3d.max(dim=0)  # (N, )
                mask = max_iou3d > iou_threshold
                inds_TP = max_inds[mask].unique()
                this_isTP[inds_TP] = True

            isTP.append(this_isTP)

        AR = torch.cat(isTP, dim=0).sum() / num_gt

    return AR


def calculate_mAR(class_names, class_gt, box3d_gt, class_pred, box3d_pred, iou_threshold):
    '''
    :param class_names: List[str]
    :param class_gt: List[(N,)]
    :param box3d_gt: List[(N, 7/8) [x, y, z, w, l, h, alpha, (cls)]]
    :param class_pred: List[(M,)]
    :param box3d_pred: List[(M, 7/8) [x, y, z, w, l, h, alpha, (cls)]]
    :param iou_threshold: float
    :return:
    '''
    mAR_dict = {}

    mAR = 0
    for class_name in class_names:
        this_class_gt, this_box3d_gt = filter_by_class_name(
            class_name=class_name, class_input=class_gt, box3d_input=box3d_gt)

        this_class_pred, this_box3d_pred = filter_by_class_name(
            class_name=class_name, class_input=class_pred, box3d_input=box3d_pred)

        AR = calculate_AR(box3d_gt=this_box3d_gt, box3d_pred=this_box3d_pred, iou_threshold=iou_threshold)

        mAR_dict[f'AR@{int(iou_threshold * 100)}_{class_name}'] = AR
        mAR += AR

    mAR /= len(class_names)
    mAR_dict[f'mAR@{int(iou_threshold * 100)}'] = mAR

    return mAR_dict


def compute_box3d_iou3d(box1, box2):
    '''
    :param box1: (N, 7) [x, y, z, dx, dy, dz, heading]
    :param box2: (M, 7) [x, y, z, dx, dy, dz, heading]
    :return: iou3d: (N, M)
    '''
    overlap3d = compute_box3d_overlap3d(box1, box2)

    volume1 = (box1[:, 3] * box1[:, 4] * box1[:, 5]).reshape(-1, 1)
    volume2 = (box2[:, 3] * box2[:, 4] * box2[:, 5]).reshape(1, -1)

    iou3d = overlap3d / torch.clamp(volume1 + volume2 - overlap3d, min=1e-6)

    return iou3d


def compute_box3d_overlap3d(box1, box2):
    '''
    :param box1: (N, 7) [x, y, z, dx, dy, dz, heading]
    :param box2: (M, 7) [x, y, z, dx, dy, dz, heading]
    :return: overlap3d: (N, M)
    '''
    # bev overlap
    overlapbev = compute_box3d_overlapbev(box1, box2)

    # height overlap
    box1_height_max = (box1[:, 2] + box1[:, 5] / 2).reshape(-1, 1)
    box1_height_min = (box1[:, 2] - box1[:, 5] / 2).reshape(-1, 1)
    box2_height_max = (box2[:, 2] + box2[:, 5] / 2).reshape(1, -1)
    box2_height_min = (box2[:, 2] - box2[:, 5] / 2).reshape(1, -1)
    max_of_min = torch.max(box1_height_min, box2_height_min)
    min_of_max = torch.min(box1_height_max, box2_height_max)
    overlap_height = torch.clamp(min_of_max - max_of_min, min=0)

    overlap3d = overlapbev * overlap_height

    return overlap3d


def compute_box3d_overlapbev(box1, box2):
    '''
    :param box1: (N, 7) [x, y, z, dx, dy, dz, heading]
    :param box2: (M, 7) [x, y, z, dx, dy, dz, heading]
    :return: overlapbev: (N, M)
    '''
    n = box1.shape[0]
    m = box2.shape[0]
    overlapbev = torch.zeros((n, m), dtype=torch.float32, device=box1.device)

    iou3d_nms_cuda.boxes_overlap_bev_gpu(box1.contiguous(), box2.contiguous(), overlapbev)

    return overlapbev
