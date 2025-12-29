import json
import numpy as np


def load_VelodyneLidar_pcd(path: str) -> dict:
    with open(path, "r") as f:
        data = f.readlines()
    keys = data[1].strip().split()[1:]  # keys = ['x', 'y', 'z', 'intensity', 'idx_laser', 'unix_timestamp']
    values = np.genfromtxt(data[10:], delimiter=' ', dtype=np.float32)
    pcd = dict()
    for i, key in enumerate(keys):
        pcd[key] = values[:, i]
    return pcd


def load_VelodyneLidar_json(path: str) -> dict:
    with open(path, "r") as f:
        data = json.load(f)
    for key, value in data.items():
        if key == 'annotation':
            continue
        if isinstance(value, list):
            data[key] = np.array(value, dtype=np.float32)
    return data


if __name__ == '__main__':
    import os
    import glob
    import open3d as o3d
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    dataset_root = '../data/FlexRadar_mini'
    group_name = '20221220_group0000_mode1_99frames'
    frame_name = 'frame0000'
    frame_folder = os.path.join(dataset_root, group_name, frame_name)

    pcd_path = glob.glob(os.path.join(frame_folder, 'VelodyneLidar', '*.pcd'))[0]
    pcd = load_VelodyneLidar_pcd(pcd_path)

    xyz = np.stack([pcd['x'], pcd['y'], pcd['z']], axis=1)
    color = pcd['intensity']
    cmap = plt.get_cmap('jet')
    norm = mcolors.Normalize(vmin=0, vmax=255)
    color = cmap(norm(color))[:, :3]

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name='vis', width=1920, height=1080)
    pointcloud = o3d.geometry.PointCloud()
    pointcloud.points = o3d.utility.Vector3dVector(xyz)
    pointcloud.colors = o3d.utility.Vector3dVector(color)
    vis.add_geometry(pointcloud)
    vis.get_render_option().background_color = np.array([1, 1, 1])
    vis.get_render_option().point_size = 2
    vis.get_render_option().show_coordinate_frame = True
    vis.run()
    vis.destroy_window()

    info_path = glob.glob(os.path.join(frame_folder, 'VelodyneLidar', '*.json'))[0]
    info = load_VelodyneLidar_json(info_path)
    for key, value in info.items():
        print(f'{key}: {type(value)}\n{value}')

    print('VelodyneLidar_pcd and VelodyneLidar_json are loaded successfully!')
