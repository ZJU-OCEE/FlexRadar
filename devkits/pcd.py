import csv
import numpy as np


def pcd_dict2nparray(pcd: dict, keys: list = None) -> np.array:
    if keys is not None:
        data_dict = {}
        for key in keys:
            data_dict[key] = pcd[key]
    else:
        data_dict = pcd
    data_nparray = np.array(list(data_dict.values()), dtype=np.float32).T
    return data_nparray


def pcd_in_rectangular_zone(pcd: dict, xlim=[-np.inf, np.inf], ylim=[-np.inf, np.inf], zlim=[-np.inf, np.inf]) -> dict:
    assert 'x' in pcd.keys() and 'y' in pcd.keys() and 'z' in pcd.keys()
    mask_x = np.logical_and(pcd['x'] >= xlim[0], pcd['x'] <= xlim[1])
    mask_y = np.logical_and(pcd['y'] >= ylim[0], pcd['y'] <= ylim[1])
    mask_z = np.logical_and(pcd['z'] >= zlim[0], pcd['z'] <= zlim[1])
    mask = np.logical_and(np.logical_and(mask_x, mask_y), mask_z)
    res = dict()
    for key, value in pcd.items():
        res[key] = value[mask]
    return res


def transform_pcd(x: np.array, y: np.array, z: np.array, extrinsic: np.array):
    assert x.shape == y.shape == z.shape
    assert extrinsic.shape == (4, 4)
    n_points = x.shape[0]
    xyz1 = np.stack((x, y, z, np.ones((n_points,), dtype=np.float32)))  # (4, n_points)
    xyz1_transformed = np.matmul(extrinsic, xyz1)
    x_transformed = xyz1_transformed[0, :]
    y_transformed = xyz1_transformed[1, :]
    z_transformed = xyz1_transformed[2, :]
    return x_transformed, y_transformed, z_transformed


def pcd_transform(pcd: dict, extrinsic: np.array) -> dict:
    assert 'x' in pcd.keys() and 'y' in pcd.keys() and 'z' in pcd.keys()
    x_transformed, y_transformed, z_transformed = transform_pcd(pcd['x'], pcd['y'], pcd['z'], extrinsic)
    res = dict()
    for key, value in pcd.items():
        if key in ['x', 'y', 'z']:
            res['x'] = x_transformed
            res['y'] = y_transformed
            res['z'] = z_transformed
        else:
            res[key] = value
    return res


def project_pcd(x: np.array, y: np.array, z: np.array, intrinsic: np.array):
    assert x.shape == y.shape == z.shape
    assert intrinsic.shape == (3, 3)
    xyz = np.stack((x, y, z))  # (3, n_points)
    uvd = np.matmul(intrinsic, xyz)
    d = uvd[2, :]
    u = uvd[0, :] / d
    v = uvd[1, :] / d
    return u, v, d


def transform_and_project_pcd(x: np.array, y: np.array, z: np.array,
                              intrinsic: np.array, extrinsic: np.array, with_mask=False):
    x_transformed, y_transformed, z_transformed = transform_pcd(x, y, z, extrinsic)
    mask_front = z_transformed >= 0  # front side, z-axis is pointing to the front
    if not mask_front.all():
        if with_mask:
            print('Warning: some points are behind the camera')
            x_transformed = x_transformed[mask_front]
            y_transformed = y_transformed[mask_front]
            z_transformed = z_transformed[mask_front]
        else:
            raise ValueError('Some points are behind the camera')
    u, v, d = project_pcd(x_transformed, y_transformed, z_transformed, intrinsic)
    if with_mask:
        return u, v, d, mask_front
    else:
        return u, v, d


def pcd_in_image(pcd: dict, image_height: int, image_width: int,
                 intrinsic: np.array, extrinsic: np.array, with_mask=True) -> dict:
    assert 'x' in pcd.keys() and 'y' in pcd.keys() and 'z' in pcd.keys()
    u, v, d, mask_valid = transform_and_project_pcd(pcd['x'], pcd['y'], pcd['z'], intrinsic, extrinsic, with_mask)
    u_int = np.round(u).astype(np.int64)
    v_int = np.round(v).astype(np.int64)
    mask = np.logical_and(
        np.logical_and(u_int >= 0, u_int < image_width),
        np.logical_and(v_int >= 0, v_int < image_height)
    )
    res = dict()
    for key, value in pcd.items():
        res[key] = value[mask_valid][mask]
    res['u'] = u[mask]
    res['v'] = v[mask]
    res['d'] = d[mask]
    res['u_int'] = u_int[mask]
    res['v_int'] = v_int[mask]
    return res


def rectangular2polar(right: np.array, front: np.array, up: np.array):
    r = np.sqrt(np.power(right, 2) + np.power(front, 2) + np.power(up, 2))

    # elevation (-90, 90)
    sin_elev = up / r
    sin_elev = np.clip(sin_elev, -1, 1)
    elev = np.arcsin(sin_elev) / np.pi * 180

    # azimuth (-180, 180]
    sin_azim = right / r / np.cos(elev / 180 * np.pi)
    sin_azim = np.clip(sin_azim, -1, 1)
    cos_azim = front / r / np.cos(elev / 180 * np.pi)
    cos_azim = np.clip(cos_azim, -1, 1)
    azim = np.arcsin(sin_azim) / np.pi * 180
    mask = (cos_azim < 0)
    azim[mask] = azim[mask] / np.abs(azim[mask]) * (180 - np.abs(azim[mask]))

    return azim, elev, r


def pcd_rectangular2polar(pcd: dict, right_key='x', front_key='y', up_key='z') -> dict:
    assert 'x' in pcd.keys() and 'y' in pcd.keys() and 'z' in pcd.keys()

    if '-' in right_key:
        right = -pcd[right_key.replace('-', '')]
    else:
        right = pcd[right_key]

    if '-' in front_key:
        front = -pcd[front_key.replace('-', '')]
    else:
        front = pcd[front_key]

    if '-' in right_key:
        up = -pcd[up_key.replace('-', '')]
    else:
        up = pcd[up_key]

    azim, elev, r = rectangular2polar(right, front, up)

    res = dict()
    for key, value in pcd.items():
        res[key] = value
    res['azim'] = azim
    res['elev'] = elev
    res['range'] = r
    return res


def pcd_in_polar_zone(pcd: dict, azimlim=[-np.inf, np.inf], elevlim=[-np.inf, np.inf], rangelim=[-np.inf, np.inf],
                      right_key='x', front_key='y', up_key='z') -> dict:
    if not ('azim' in pcd.keys() and 'elev' in pcd.keys() and 'range' in pcd.keys()):
        pcd_new = pcd_rectangular2polar(pcd, right_key=right_key, front_key=front_key, up_key=up_key)
    mask_azim = np.logical_and(pcd_new['azim'] >= azimlim[0], pcd_new['azim'] <= azimlim[1])
    mask_elev = np.logical_and(pcd_new['elev'] >= elevlim[0], pcd_new['elev'] <= elevlim[1])
    mask_range = np.logical_and(pcd_new['range'] >= rangelim[0], pcd_new['range'] <= rangelim[1])
    mask = np.logical_and(np.logical_and(mask_azim, mask_elev), mask_range)
    res = dict()
    for key, value in pcd.items():
        res[key] = value[mask]
    return res


def save_dict_as_pcd(path: str, pcd: dict):
    assert 'x' in pcd.keys() and 'y' in pcd.keys() and 'z' in pcd.keys()

    # sort keys
    pcd_sorted = {'x': pcd.pop('x'), 'y': pcd.pop('y'), 'z': pcd.pop('z')}
    pcd_sorted.update(pcd)

    with open(path, 'w', newline='') as file:
        keys = list(pcd_sorted.keys())
        n_keys = len(keys)
        n_points = len(pcd_sorted[keys[0]])

        file.write('VERSION .7\n')
        file.write('FIELDS')
        for key in keys:
            file.write(' {}'.format(key))
        file.write('\n')
        file.write('SIZE' + ' 4' * n_keys + '\n')
        file.write('TYPE' + ' F' * n_keys + '\n')
        file.write('COUNT' + ' 1' * n_keys + '\n')
        file.write('WIDTH {}\n'.format(n_points))
        file.write('HEIGHT 1\n')
        file.write('VIEWPOINT 0 0 0 1 0 0 0\n')
        file.write('POINTS {}\n'.format(n_points))
        file.write('DATA ascii\n')

        writer = csv.writer(file, delimiter=' ')
        rows = zip(*pcd_sorted.values())
        writer.writerows(rows)


def load_pcd_as_dict(path: str) -> dict:
    with open(path, "r") as f:
        data = f.readlines()
    keys = data[1].strip().split()[1:]
    values = np.genfromtxt(data[10:], delimiter=' ', dtype=np.float32)
    pcd = dict()
    for i, key in enumerate(keys):
        pcd[key] = values[:, i]
    return pcd
