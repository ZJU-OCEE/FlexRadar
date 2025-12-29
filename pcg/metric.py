import numpy as np
import torch
from tqdm import tqdm
import open3d as o3d
import matplotlib
import matplotlib.pyplot as plt

from devkits.box import points_in_box3d, points_in_box3d_gpu, points_in_boxbev, points_in_boxbev_gpu

matplotlib.use('TkAgg')

SHOW = False
DEGUB = False


@torch.no_grad()
def calculate_PCAP(preds, targs, radius, confs=None, coord='3D', box3ds=None, device=None, chunck_size=1024):
    '''
    :param preds: List[np.ndarray (N, 3 + C)]
    :param targs: List[np.ndarray (M, 3 + C)]
    :param radius: float
    :param confs: List[np.ndarray (N, )] or None
    :param coord: str, '3D' or 'BEV'
    :param box3ds: List[np.ndarray (K, 7)] or None
    :param device: None or str or torch.device
    :param chunck_size: int
    '''
    assert len(preds) == len(targs)

    if confs is not None:
        assert len(preds) == len(confs)
        for pred, conf in zip(preds, confs):
            assert len(pred) == len(conf)

    assert coord in ['3D', 'BEV']

    if box3ds is not None:
        assert len(preds) == len(box3ds)

    preds = preds.copy()
    targs = targs.copy()
    confs = confs.copy() if confs is not None else None
    box3ds = box3ds.copy() if box3ds is not None else None

    if device is not None:
        preds = [torch.from_numpy(pred).float().to(device) for pred in preds]
        targs = [torch.from_numpy(targ).float().to(device) for targ in targs]
        confs = [torch.from_numpy(conf).float().to(device) for conf in confs] if confs is not None else None
        box3ds = [torch.from_numpy(box3d).float().to(device) for box3d in box3ds] if box3ds is not None else None

    if box3ds is not None:
        # filter preds and targs by box3ds
        if DEGUB:
            progress = tqdm(range(len(preds)), desc='Filtering preds and targs by box3ds')
        else:
            progress = range(len(preds))

        for i in progress:
            if coord == '3D':
                preds[i] = points_in_box3d_gpu(preds[i], box3ds[i]) if device else points_in_box3d(preds[i], box3ds[i])
                targs[i] = points_in_box3d_gpu(targs[i], box3ds[i]) if device else points_in_box3d(targs[i], box3ds[i])
            else:
                preds[i] = points_in_boxbev_gpu(preds[i], box3ds[i][:, [0, 1, 3, 4, 6]]) if device \
                    else points_in_boxbev(preds[i], box3ds[i][:, [0, 1, 3, 4, 6]])
                targs[i] = points_in_boxbev_gpu(targs[i], box3ds[i][:, [0, 1, 3, 4, 6]]) if device \
                    else points_in_boxbev(targs[i], box3ds[i][:, [0, 1, 3, 4, 6]])

    # judge whether each pred is TP or FP
    adTPs = []  # allowing duplicated matches
    ndTPs = []  # not allowing duplicated matches
    if DEGUB:
        progress = tqdm(range(len(preds)), desc='Judging whether each pred is TP or FP')
    else:
        progress = range(len(preds))

    pred_dmins = []
    for i in progress:
        pred = preds[i]
        targ = targs[i]

        # allow duplicated matches
        adTP = torch.zeros(len(pred), dtype=bool, device=device) if device else np.zeros(len(pred), dtype=bool)
        # not allow duplicated matches
        ndTP = torch.zeros(len(pred), dtype=bool, device=device) if device else np.zeros(len(pred), dtype=bool)

        pred_dmin = torch.zeros(len(pred), dtype=torch.float32, device=device) \
            if device else np.zeros(len(pred), dtype=np.float32)

        if len(pred) > 0 and len(targ) > 0:
            dist_ad = []
            for p in range(0, len(pred), chunck_size):
                dist_ad_chunck = []
                for q in range(0, len(targ), chunck_size):
                    if coord == '3D':
                        if device:
                            dist = torch.unsqueeze(pred[p:p + chunck_size, :3], dim=1) - \
                                   torch.unsqueeze(targ[q:q + chunck_size, :3], dim=0)
                        else:
                            dist = np.expand_dims(pred[p:p + chunck_size, :3], axis=1) - \
                                   np.expand_dims(targ[q:q + chunck_size, :3], axis=0)
                    else:
                        if device:
                            dist = torch.unsqueeze(pred[p:p + chunck_size, :2], dim=1) - \
                                   torch.unsqueeze(targ[q:q + chunck_size, :2], dim=0)
                        else:
                            dist = np.expand_dims(pred[p:p + chunck_size, :2], axis=1) - \
                                   np.expand_dims(targ[q:q + chunck_size, :2], axis=0)

                    dist = torch.linalg.norm(dist, dim=2) if device else np.linalg.norm(dist, axis=2)

                    dist_min = dist.min(axis=1).values if device else dist.min(axis=1)

                    dist_ad_chunck.append(dist_min)

                dist_ad_chunck = torch.stack(dist_ad_chunck, dim=1) if device \
                    else np.stack(dist_ad_chunck, axis=1)

                dist_ad_chunck = dist_ad_chunck.min(axis=1).values if device else dist_ad_chunck.min(axis=1)

                dist_ad.append(dist_ad_chunck)

            dist_ad = torch.cat(dist_ad, dim=0) if device else np.concatenate(dist_ad, axis=0)
            pred_dmin = dist_ad

            adTP = dist_ad <= radius

            dist_nd = []
            ind_nd = []
            for q in range(0, len(targ), chunck_size):
                dist_nd_chunk = []
                ind_nd_chunk = []
                for p in range(0, len(pred), chunck_size):
                    if coord == '3D':
                        if device:
                            dist = torch.unsqueeze(pred[p:p + chunck_size, :3], dim=1) - \
                                   torch.unsqueeze(targ[q:q + chunck_size, :3], dim=0)
                        else:
                            dist = np.expand_dims(pred[p:p + chunck_size, :3], axis=1) - \
                                   np.expand_dims(targ[q:q + chunck_size, :3], axis=0)
                    else:
                        if device:
                            dist = torch.unsqueeze(pred[p:p + chunck_size, :2], dim=1) - \
                                   torch.unsqueeze(targ[q:q + chunck_size, :2], dim=0)
                        else:
                            dist = np.expand_dims(pred[p:p + chunck_size, :2], axis=1) - \
                                   np.expand_dims(targ[q:q + chunck_size, :2], axis=0)

                    dist = torch.linalg.norm(dist, dim=2) if device else np.linalg.norm(dist, axis=2)

                    if device:
                        dist_min, ind_min = dist.min(axis=0)
                    else:
                        ind_min = dist.argmin(axis=0)
                        dist_min = dist[ind_min, np.arange(len(ind_min))]

                    dist_nd_chunk.append(dist_min)
                    ind_nd_chunk.append(ind_min)

                dist_nd_chunk = torch.stack(dist_nd_chunk, dim=0) if device \
                    else np.stack(dist_nd_chunk, axis=0)
                ind_nd_chunk = torch.stack(ind_nd_chunk, dim=0) if device \
                    else np.stack(ind_nd_chunk, axis=0)

                if device:
                    dist_nd_chunk, ind_tmp = dist_nd_chunk.min(axis=0)
                else:
                    ind_tmp = dist_nd_chunk.argmin(axis=0)
                    dist_nd_chunk = dist_nd_chunk[ind_tmp, np.arange(len(ind_tmp))]
                ind_nd_chunk = ind_nd_chunk[ind_tmp, np.arange(len(ind_tmp))]

                dist_nd.append(dist_nd_chunk)
                ind_nd.append(ind_nd_chunk)

            dist_nd = torch.cat(dist_nd, dim=0) if device else np.concatenate(dist_nd, axis=0)
            ind_nd = torch.cat(ind_nd, dim=0) if device else np.concatenate(ind_nd, axis=0)

            mask = dist_nd <= radius
            ind_nd = torch.unique(ind_nd[mask]) if device else np.unique(ind_nd[mask])
            ndTP[ind_nd] = True

        adTPs.append(adTP)
        ndTPs.append(ndTP)

        pred_dmins.append(pred_dmin)

    if SHOW:
        for i in range(len(preds)):
            vis = o3d.visualization.Visualizer()
            vis.create_window(window_name='pcd', width=1920, height=1080)

            pts_pred = o3d.geometry.PointCloud()
            pts_pred.points = o3d.utility.Vector3dVector(
                preds[i][:, :3].detach().cpu().numpy() if device else preds[i][:, :3])
            colors_pred = np.tile(np.array([1, 0, 0]).reshape(1, -1), (len(preds[i]), 1))
            colors_pred[adTPs[i]] = np.array([0, 1, 0])
            pts_pred.colors = o3d.utility.Vector3dVector(colors_pred)
            vis.add_geometry(pts_pred)

            pts_targ = o3d.geometry.PointCloud()
            pts_targ.points = o3d.utility.Vector3dVector(
                targs[i][:, :3].detach().cpu().numpy() if device else targs[i][:, :3])
            colors_targ = np.tile(np.array([0, 0, 0]).reshape(1, -1), (len(targs[i]), 1))
            pts_targ.colors = o3d.utility.Vector3dVector(colors_targ)
            vis.add_geometry(pts_targ)

            for k in range(len(box3ds[i])):
                box = o3d.geometry.OrientedBoundingBox(
                    box3ds[i][k, :3].detach().cpu().numpy() if device else box3ds[i][k, :3],
                    o3d.geometry.get_rotation_matrix_from_xyz(
                        np.array([0, 0, box3ds[i][k, 6].detach().cpu().numpy() if device else box3ds[i][k, 6]])),
                    box3ds[i][k, 3:6].detach().cpu().numpy() if device else box3ds[i][k, 3:6]
                )
                box.color = np.array([0, 0, 0]) / 255.0
                vis.add_geometry(box)

            vis.get_render_option().background_color = np.asarray([1, 1, 1])
            vis.get_render_option().show_coordinate_frame = False
            vis.run()
            vis.destroy_window()

    # concatenate all the results
    preds = torch.cat(preds, dim=0) if device else np.concatenate(preds, axis=0)
    targs = torch.cat(targs, dim=0) if device else np.concatenate(targs, axis=0)
    adTPs = torch.cat(adTPs, dim=0) if device else np.concatenate(adTPs, axis=0)
    ndTPs = torch.cat(ndTPs, dim=0) if device else np.concatenate(ndTPs, axis=0)

    if confs is None:
        confs = [1.0 / pred_min for pred_min in pred_dmins]

    confs = torch.cat(confs, dim=0) if device else np.concatenate(confs, axis=0)
    # sort by confidence
    idxs = torch.argsort(confs, descending=True) if device else np.argsort(confs)[::-1]
    preds = preds[idxs]
    confs = confs[idxs]
    adTPs = adTPs[idxs]
    ndTPs = ndTPs[idxs]

    precisions = torch.cumsum(adTPs, dim=0) / torch.arange(1, len(preds) + 1, device=device) if device \
        else np.cumsum(adTPs, axis=0) / np.arange(1, len(preds) + 1)
    recalls = torch.cumsum(ndTPs, dim=0) / len(targs) if device \
        else np.cumsum(ndTPs, axis=0) / len(targs)

    # sort by recall
    idxs = torch.argsort(recalls) if device else np.argsort(recalls)
    precisions_sorted = precisions[idxs]
    recalls_sorted = recalls[idxs]

    # adjust precision
    precisions_adjusted = torch.zeros_like(precisions_sorted) if device else np.zeros_like(precisions_sorted)
    recalls_adjusted = torch.zeros_like(recalls_sorted) if device else np.zeros_like(recalls_sorted)
    v0 = torch.tensor(0, dtype=precisions_adjusted.dtype, device=device) if device \
        else np.zeros(1, dtype=precisions_adjusted.dtype)[0]
    precision_max = precisions_sorted[-1] if len(precisions_sorted) > 0 else v0
    if DEGUB:
        progress = tqdm(range(len(precisions_sorted) - 1, -1, -1), desc='Adjusting precision')
    else:
        progress = range(len(precisions_sorted) - 1, -1, -1)

    for i in progress:
        precision_max = max(precision_max, precisions_sorted[i])
        precisions_adjusted[i] = precision_max
        recalls_adjusted[i] = recalls_sorted[i]
    precisions_adjusted = torch.hstack([precision_max, precisions_adjusted]) if device \
        else np.hstack([precision_max, precisions_adjusted])
    recalls_adjusted = torch.hstack([v0, recalls_adjusted]) if device \
        else np.hstack([v0, recalls_adjusted])

    PCAP = torch.trapz(precisions_adjusted, recalls_adjusted) if device \
        else np.trapz(precisions_adjusted, recalls_adjusted)

    if SHOW:
        fig = plt.figure()
        ax = fig.add_axes((0.1, 0.1, 0.8, 0.8))
        ax.plot(
            recalls_adjusted.detach().cpu().numpy() if device else recalls_adjusted,
            precisions_adjusted.detach().cpu().numpy() if device else precisions_adjusted,
            'r-', linewidth=2
        )
        ax.plot(
            recalls_sorted.detach().cpu().numpy() if device else recalls_sorted,
            precisions_sorted.detach().cpu().numpy() if device else precisions_sorted,
            'g-', linewidth=1
        )
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'PCAP={PCAP:.6f}')
        plt.grid()
        plt.legend(['Adjusted', 'Original'])
        plt.show()

    return PCAP.item() if device else PCAP
