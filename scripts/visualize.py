import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import open3d as o3d

from devkits import Group, Frame
from devkits.utils import unix2local
from devkits.pcd import pcd_in_rectangular_zone, pcd_in_image, pcd_transform
from devkits.image import undistort_image

matplotlib.use("TkAgg")


def visualize_group():
    dataset_root = '../data/FlexRadar_mini'
    group_name = '20221220_group0000_mode1_99frames'

    group_folder = os.path.join(dataset_root, group_name)
    group = Group(group_folder)

    num_frames = len(group)
    route = group.get_route()

    for idx_frame in range(num_frames):
        print('=' * 100)
        print('idx_frame = {}'.format(idx_frame))

        frame = group[idx_frame]

        data = frame.get_sensor_data_all()

        timestamps = frame.get_timestamps()
        display_7sensors(idx_frame, num_frames, data, timestamps, route)

        matrices = frame.get_matrices()
        display_pcd_project_image(idx_frame, num_frames, data, matrices)

        display_pcd_transfer(idx_frame, num_frames, data, matrices)

        plt.show()

        label = frame.get_label()
        if label is not None:
            display_pcd_with_bbox(data['VelodyneLidar_pcd'], label, color_key='intensity', color_min=0, color_max=255)


def visualize_frame():
    dataset_root = '../data/FlexRadar_mini'
    group_name = '20221220_group0000_mode1_99frames'
    frame_name = 'frame0000'

    frame_folder = os.path.join(dataset_root, group_name, frame_name)
    frame = Frame(frame_folder)

    data = frame.get_sensor_data_all()

    timestamps = frame.get_timestamps()
    display_7sensors(0, 1, data, timestamps)

    matrices = frame.get_matrices()
    display_pcd_project_image(0, 1, data, matrices)

    display_pcd_transfer(0, 1, data, matrices)

    plt.show()

    label = frame.get_label()
    if label is not None:
        display_pcd_with_bbox(data['VelodyneLidar_pcd'], label, color_key='intensity', color_min=0, color_max=255)


def display_pcd_with_bbox(pcd, label, color_key, color_min=None, color_max=None):
    xyz = np.stack([pcd['x'], pcd['y'], pcd['z']], axis=1)
    color = pcd[color_key]
    cmap = plt.get_cmap('jet')
    norm = mcolors.Normalize(vmin=color_min, vmax=color_max)
    color = cmap(norm(color))[:, :3]
    # pointcloud and bbox visulization
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name='vis', width=1920, height=1080)
    pointcloud = o3d.geometry.PointCloud()
    pointcloud.points = o3d.utility.Vector3dVector(xyz)
    pointcloud.colors = o3d.utility.Vector3dVector(color)
    vis.add_geometry(pointcloud)
    for i, bbox in enumerate(label):
        b = o3d.geometry.OrientedBoundingBox()
        b.center = [bbox['x'], bbox['y'], bbox['z']]
        b.extent = [bbox['l'], bbox['w'], bbox['h']]
        R = o3d.geometry.OrientedBoundingBox.get_rotation_matrix_from_xyz((0, 0, bbox['alpha']))
        b.rotate(R, b.center)
        # vis.add_geometry(b)
        lines = [
            [1, 6], [6, 4], [4, 7], [7, 1],  # front face
            [0, 3], [3, 5], [5, 2], [2, 0],  # back face
            [1, 0], [6, 3], [4, 5], [7, 2]  # connect front-back
        ]
        # lines = [[5, 6] for _ in range(12)]
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(b.get_box_points())
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(np.tile([[1.0, 0.0, 0.0]], (len(lines), 1)))
        vis.add_geometry(line_set)
    vis.get_render_option().background_color = np.asarray([1., 1., 1.])
    vis.get_render_option().point_size = 2
    vis.get_render_option().show_coordinate_frame = True
    vis.run()
    vis.destroy_window()


def display_pcd_transfer(idx_frame, num_frames, data, matrices):
    pcd_sensors = ['OCULiiRadar', 'VelodyneLidar', 'TIRadar']
    colors = ['r', 'k', 'b']
    sizes = [10, 2, 10]
    markers = ['*', '.', '+']
    base = 'VelodyneLidar'
    middleware = 'LeopardCamera0'

    # ==================================================================================
    # =================================    PLOT    =====================================
    w_fig = 1920
    h_fig = 1080
    dpi_fig = 100

    xlim = [-w_fig / 20, w_fig / 20]
    ylim = [0, h_fig / 10]

    fig = plt.figure(figsize=(w_fig / dpi_fig, h_fig / dpi_fig), facecolor='white')
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
    for i in range(len(pcd_sensors)):
        pcd_sensor = pcd_sensors[i]
        pcd = data['{}_pcd'.format(pcd_sensor)]
        if pcd_sensor != base:
            extrinsic = np.matmul(
                np.linalg.inv(matrices['extrinsic_{}_to_{}'.format(base, middleware)]),
                matrices['extrinsic_{}_to_{}'.format(pcd_sensor, middleware)]
            )
            pcd = pcd_transform(pcd=pcd, extrinsic=extrinsic)

        pcd = pcd_in_rectangular_zone(pcd, xlim=xlim, ylim=ylim)

        ax.scatter(pcd['x'], pcd['y'], c=colors[i], s=sizes[i], marker=markers[i], label=pcd_sensor)

    ax.grid()
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel('x/m')
    ax.set_ylabel('y/m')
    ax.set_title('{}/{}'.format(idx_frame + 1, num_frames))
    plt.axis('equal')
    plt.legend()


def display_pcd_project_image(idx_frame, num_frames, data, matrices):
    rows = ['IRayCamera', 'LeopardCamera0', 'LeopardCamera1']
    cols = ['UndistortImage', 'OCULiiRadar', 'VelodyneLidar', 'TIRadar']

    image_undistorted = {}
    for camera in rows:
        image_undistorted['{}_png'.format(camera)] = undistort_image(
            data['{}_png'.format(camera)],
            intrinsic=matrices['intrinsic_{}'.format(camera)],
            radial_distortion=matrices['radial_distortion_{}'.format(camera)],
            tangential_distortion=matrices['tangential_distortion_{}'.format(camera)]
        )

    pcd_projected = {}
    for camera in rows:
        if camera not in pcd_projected.keys():
            pcd_projected[camera] = {}
        for pcd_sensor in cols[1:]:
            print('{} to {}'.format(pcd_sensor, camera))

            middleware = 'LeopardCamera0'
            if camera == middleware:
                print('origin')
                extrinsic = matrices['extrinsic_{}_to_{}'.format(pcd_sensor, camera)]
            else:
                print('through {}'.format(middleware))
                extrinsic = np.matmul(
                    np.linalg.inv(matrices['extrinsic_{}_to_{}'.format(camera, middleware)]),
                    matrices['extrinsic_{}_to_{}'.format(pcd_sensor, middleware)]
                )
            print(extrinsic)

            pcd_projected[camera][pcd_sensor] = pcd_in_image(
                pcd=data['{}_pcd'.format(pcd_sensor)],
                image_height=data['{}_png'.format(camera)].shape[0],
                image_width=data['{}_png'.format(camera)].shape[1],
                intrinsic=matrices['intrinsic_{}'.format(camera)],
                extrinsic=extrinsic
            )

    # ==================================================================================
    # =================================    PLOT    =====================================
    w_fig = 1920
    h_fig = 1080
    dpi_fig = 100
    fig = plt.figure(figsize=(w_fig / dpi_fig, h_fig / dpi_fig), facecolor='white')

    nrows = len(rows)
    ncols = len(cols)
    for i in range(nrows):
        for j in range(ncols):
            idx = i * ncols + j + 1
            ax = fig.add_subplot(nrows, ncols, idx)

            ax.imshow(image_undistorted['{}_png'.format(rows[i])], cmap='gray')
            ax.axis('off')

            if i == 0:
                ax.set_title(cols[j])

            if j == 0:
                ax.text(
                    0, 0.5, '{}({}/{})'.format(rows[i], idx_frame + 1, num_frames),
                    va='center', ha='right', rotation='vertical', transform=ax.transAxes, fontsize=14
                )
            else:
                ax.scatter(
                    pcd_projected[rows[i]][cols[j]]['u'],
                    pcd_projected[rows[i]][cols[j]]['v'],
                    s=1,
                    c=pcd_projected[rows[i]][cols[j]]['d'],
                    cmap='jet'
                )

    plt.tight_layout()


def display_7sensors(idx_frame, num_frames, data, timestamps, route=None):
    localtime = {}
    ts_base = float(timestamps['VelodyneLidar'])
    ts_offset = {}
    for key, value in timestamps.items():
        localtime[key] = unix2local(value)
        ts_offset[key] = float(value) - ts_base

    # ==================================================================================
    # =================================    PLOT    =====================================
    w_fig = 1920
    h_fig = 1080
    dpi_fig = 100
    fig = plt.figure(figsize=(w_fig / dpi_fig, h_fig / dpi_fig), facecolor='white')
    plt.tight_layout()

    n_col_row1 = 4
    n_col_row2 = 3
    w_padding_row1 = 20
    w_padding_row2 = 200
    h_padding_up = 50
    h_padding_mid = 30
    h_padding_down = 0
    r = 40
    doppler_min = -5
    doppler_max = 5
    cmap = 'jet'
    lidar_intensity_min = 0
    lidar_intensity_max = 255
    colorbar_pad = 0.09

    IRayCamera_png_height, IRayCamera_png_width = data['IRayCamera_png'].shape
    LeopardCamera0_png_height, LeopardCamera0_png_width, _ = data['LeopardCamera0_png'].shape
    LeopardCamera1_png_height, LeopardCamera1_png_width, _ = data['LeopardCamera1_png'].shape
    MEMS_height, MEMS_width = IRayCamera_png_height, IRayCamera_png_width

    w_all = IRayCamera_png_width + LeopardCamera0_png_width + LeopardCamera1_png_width \
            + MEMS_width + (n_col_row1 + 1) * w_padding_row1

    pcd_size = (w_all - (n_col_row2 + 1) * w_padding_row2) / n_col_row2
    OCULiiRadar_pcd_height, OCULiiRadar_pcd_width = pcd_size, pcd_size
    VelodyneLidar_pcd_height, VelodyneLidar_pcd_width = pcd_size, pcd_size
    TIRadar_pcd_height, TIRadar_pcd_width = pcd_size, pcd_size

    h_row1 = np.array(
        [IRayCamera_png_height, LeopardCamera0_png_height, LeopardCamera1_png_height, MEMS_height]).max()
    h_row2 = np.array([OCULiiRadar_pcd_height, VelodyneLidar_pcd_height, TIRadar_pcd_height]).max()
    h_all = h_padding_up + h_row1 + h_padding_mid + h_row2 + h_padding_down

    # IRayCamera
    left1 = w_padding_row1 / w_all
    bottom1 = (h_padding_mid + h_row2 + h_padding_down) / h_all
    w1 = IRayCamera_png_width / w_all
    h1 = h_row1 / h_all
    ax1 = fig.add_axes([left1, bottom1, w1, h1])
    ax1.imshow(data['IRayCamera_png'], cmap='gray')
    ax1.axis('off')
    ax1.set_title('IRayCamera({}/{})\n{}'.format(idx_frame + 1, num_frames, localtime['IRayCamera']))
    if ts_offset['IRayCamera'] >= 0:
        ax1.text(
            0, 0, '+{:.0f} ms'.format(np.abs(ts_offset['IRayCamera'] * 1000)),
            {'color': 'red', 'fontsize': 14, 'fontweight': 'bold'}
        )
    else:
        ax1.text(
            0, 0, '-{:.0f} ms'.format(np.abs(ts_offset['IRayCamera'] * 1000)),
            {'color': 'green', 'fontsize': 14, 'fontweight': 'bold'}
        )

    # LeopardCamera0
    left2 = left1 + w1 + w_padding_row1 / w_all
    bottom2 = (h_padding_mid + h_row2 + h_padding_down) / h_all
    w2 = LeopardCamera0_png_width / w_all
    h2 = h_row1 / h_all
    ax2 = fig.add_axes([left2, bottom2, w2, h2])
    ax2.imshow(data['LeopardCamera0_png'])
    ax2.axis('off')
    ax2.set_title('LeopardCamera0({}/{})\n{}'.format(idx_frame + 1, num_frames, localtime['LeopardCamera0']))
    if ts_offset['LeopardCamera0'] >= 0:
        ax2.text(
            0, 0, '+{:.0f} ms'.format(np.abs(ts_offset['LeopardCamera0'] * 1000)),
            {'color': 'red', 'fontsize': 14, 'fontweight': 'bold'}
        )
    else:
        ax2.text(
            0, 0, '-{:.0f} ms'.format(np.abs(ts_offset['LeopardCamera0'] * 1000)),
            {'color': 'green', 'fontsize': 14, 'fontweight': 'bold'}
        )

    # LeopardCamera1
    left3 = left2 + w2 + w_padding_row1 / w_all
    bottom3 = (h_padding_mid + h_row2 + h_padding_down) / h_all
    w3 = LeopardCamera1_png_width / w_all
    h3 = h_row1 / h_all
    ax3 = fig.add_axes([left3, bottom3, w3, h3])
    ax3.imshow(data['LeopardCamera1_png'])
    ax3.axis('off')
    ax3.set_title('LeopardCamera1({}/{})\n{}'.format(idx_frame + 1, num_frames, localtime['LeopardCamera1']))
    if ts_offset['LeopardCamera1'] >= 0:
        ax3.text(
            0, 0, '+{:.0f} ms'.format(np.abs(ts_offset['LeopardCamera1'] * 1000)),
            {'color': 'red', 'fontsize': 14, 'fontweight': 'bold'}
        )
    else:
        ax3.text(
            0, 0, '-{:.0f} ms'.format(np.abs(ts_offset['LeopardCamera1'] * 1000)),
            {'color': 'green', 'fontsize': 14, 'fontweight': 'bold'}
        )

    # MEMS
    left4 = left3 + w3 + w_padding_row1 / w_all
    bottom4 = (h_padding_mid + h_row2 + h_padding_down) / h_all
    w4 = MEMS_width / w_all
    h4 = h_row1 / h_all
    ax4 = fig.add_axes([left4, bottom4, w4, h4])
    if route is not None:
        # plot route
        ax4.plot(route['longitude_E'].values, route['latitude_N'].values, '-', c='k', linewidth=1)
        ax4.scatter(
            route['longitude_E'].values, route['latitude_N'].values,
            s=10, c=np.round(route.index.values), cmap='jet'
        )
    # plot MEMS info
    ax4.scatter(
        data['MEMS_json']['msg_ins']['longitude_E'], data['MEMS_json']['msg_ins']['latitude_N'],
        s=100, c='red', marker='P'
    )
    if route is not None:
        delta_latitude_N = route['latitude_N'].values[0] - route['latitude_N'].values[-1]
        delta_longitude_E = route['longitude_E'].values[0] - route['longitude_E'].values[-1]
        if delta_latitude_N * delta_longitude_E > 0:
            ax4.text(
                route['longitude_E'].values.min(), route['latitude_N'].values.max(),
                '{:.6f}N\n{:.6f}E\nvn={:.3f}m/s\nve={:.3f}m/s\nazimuth={:.3f}°'.format(
                    data['MEMS_json']['msg_ins']['longitude_E'], data['MEMS_json']['msg_ins']['latitude_N'],
                    data['MEMS_json']['msg_ins']['north_vel'], data['MEMS_json']['msg_ins']['east_vel'],
                    data['MEMS_json']['msg_ins']['azimuth']
                ),
                horizontalalignment='left', verticalalignment='top'
            )
        else:
            ax4.text(
                route['longitude_E'].values.min(), route['latitude_N'].values.min(),
                '{:.6f}°N\n{:.6f}°E\nvn={:.3f}m/s\nve={:.3f}m/s\nazimuth={:.3f}°'.format(
                    data['MEMS_json']['msg_ins']['longitude_E'], data['MEMS_json']['msg_ins']['latitude_N'],
                    data['MEMS_json']['msg_ins']['north_vel'], data['MEMS_json']['msg_ins']['east_vel'],
                    data['MEMS_json']['msg_ins']['azimuth']
                ),
                horizontalalignment='left', verticalalignment='bottom'
            )
    else:
        ax4.text(
            data['MEMS_json']['msg_ins']['longitude_E'], data['MEMS_json']['msg_ins']['latitude_N'],
            '{:.6f}°N\n{:.6f}°E\nvn={:.3f}m/s\nve={:.3f}m/s\nazimuth={:.3f}°'.format(
                data['MEMS_json']['msg_ins']['longitude_E'], data['MEMS_json']['msg_ins']['latitude_N'],
                data['MEMS_json']['msg_ins']['north_vel'], data['MEMS_json']['msg_ins']['east_vel'],
                data['MEMS_json']['msg_ins']['azimuth']
            ),
            horizontalalignment='left', verticalalignment='bottom'
        )
    ax4.axes.xaxis.set_ticklabels([])
    ax4.axes.yaxis.set_ticklabels([])
    ax4.set_xlabel('longitude')
    ax4.set_ylabel('latitude')
    ax4.grid(color='gray', linestyle='-', linewidth=1, alpha=0.5)
    if route is not None:
        delta_x = route['longitude_E'].values.max() - route['longitude_E'].values.min() + 1e-6
        delta_y = route['latitude_N'].values.max() - route['latitude_N'].values.min() + 1e-6
        ax4.set_aspect(MEMS_height / MEMS_width * delta_x / delta_y)
    ax4.set_title('MEMS({}/{})\n{}'.format(idx_frame + 1, num_frames, localtime['MEMS']))
    ax4_x_min, _ = ax4.get_xlim()
    _, ax4_y_max = ax4.get_ylim()
    if ts_offset['MEMS'] >= 0:
        ax4.text(
            ax4_x_min, ax4_y_max, '+{:.0f} ms'.format(np.abs(ts_offset['MEMS'] * 1000)),
            {'color': 'red', 'fontsize': 14, 'fontweight': 'bold'}
        )
    else:
        ax4.text(
            ax4_x_min, ax4_y_max, '-{:.0f} ms'.format(np.abs(ts_offset['MEMS'] * 1000)),
            {'color': 'green', 'fontsize': 14, 'fontweight': 'bold'}
        )

    # OCULiiRadar
    left5 = w_padding_row2 / w_all
    bottom5 = h_padding_down / h_all
    w5 = OCULiiRadar_pcd_width / w_all
    h5 = h_row2 / h_all
    ax5 = fig.add_axes([left5, bottom5, w5, h5])
    OCULiiRadar_pcd_in_zone = pcd_in_rectangular_zone(data['OCULiiRadar_pcd'], xlim=[-r, r], zlim=[0, 2 * r])
    ax5.scatter(
        OCULiiRadar_pcd_in_zone['x'], OCULiiRadar_pcd_in_zone['z'],
        s=np.round(OCULiiRadar_pcd_in_zone['snr']),
        c=np.round(OCULiiRadar_pcd_in_zone['doppler']),
        cmap=cmap, vmin=doppler_min, vmax=doppler_max
    )
    ax5.set_xlim([-r, r])
    ax5.set_ylim([0, 2 * r])
    ax5.set_xlabel('x/m')
    ax5.set_ylabel('z/m')
    ax5.grid(color='gray', linestyle='-', linewidth=1)
    ax5.set_aspect(1)
    ax5.set_title('OCULiiRadar({}/{})\n{}'.format(idx_frame + 1, num_frames, localtime['OCULiiRadar']))
    plt.colorbar(
        plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=doppler_min, vmax=doppler_max)),
        ax=ax5, location='bottom', orientation='horizontal', label='doppler(m/s)', pad=colorbar_pad
    )
    if ts_offset['OCULiiRadar'] >= 0:
        ax5.text(
            -r, 2 * r, '+{:.0f} ms'.format(np.abs(ts_offset['OCULiiRadar'] * 1000)),
            {'color': 'red', 'fontsize': 14, 'fontweight': 'bold'}
        )
    else:
        ax5.text(
            -r, 2 * r, '-{:.0f} ms'.format(np.abs(ts_offset['OCULiiRadar'] * 1000)),
            {'color': 'green', 'fontsize': 14, 'fontweight': 'bold'}
        )

    # VelodyneLidar
    left6 = left5 + w5 + w_padding_row2 / w_all
    bottom6 = h_padding_down / h_all
    w6 = VelodyneLidar_pcd_width / w_all
    h6 = h_row2 / h_all
    ax6 = fig.add_axes([left6, bottom6, w6, h6])
    VelodyneLidar_pcd_in_zone = pcd_in_rectangular_zone(data['VelodyneLidar_pcd'], xlim=[-r, r], ylim=[0, 2 * r])
    ax6.scatter(
        VelodyneLidar_pcd_in_zone['x'], VelodyneLidar_pcd_in_zone['y'],
        s=1,
        c=np.round(VelodyneLidar_pcd_in_zone['intensity']),
        cmap=cmap, vmin=lidar_intensity_min, vmax=lidar_intensity_max
    )
    ax6.set_xlim([-r, r])
    ax6.set_ylim([0, 2 * r])
    ax6.set_xlabel('x/m')
    ax6.set_ylabel('y/m')
    ax6.grid(color='gray', linestyle='-', linewidth=1)
    ax6.set_aspect(1)
    ax6.set_title('VelodyneLidar({}/{})\n{}'.format(idx_frame + 1, num_frames, localtime['VelodyneLidar']))
    plt.colorbar(
        plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=lidar_intensity_min, vmax=lidar_intensity_max)),
        ax=ax6, location='bottom', orientation='horizontal', label='intensity', pad=colorbar_pad
    )
    if ts_offset['VelodyneLidar'] >= 0:
        ax6.text(
            -r, 2 * r, '+{:.0f} ms'.format(np.abs(ts_offset['VelodyneLidar'] * 1000)),
            {'color': 'red', 'fontsize': 14, 'fontweight': 'bold'}
        )
    else:
        ax6.text(
            -r, 2 * r, '-{:.0f} ms'.format(np.abs(ts_offset['VelodyneLidar'] * 1000)),
            {'color': 'green', 'fontsize': 14, 'fontweight': 'bold'}
        )

    # TIRadar
    left7 = left6 + w6 + w_padding_row2 / w_all
    bottom7 = h_padding_down / h_all
    w7 = TIRadar_pcd_width / w_all
    h7 = h_row2 / h_all
    ax7 = fig.add_axes([left7, bottom7, w7, h7])
    TIRadar_pcd_in_zone = pcd_in_rectangular_zone(data['TIRadar_pcd'], xlim=[-r, r], ylim=[0, 2 * r])
    ax7.scatter(
        TIRadar_pcd_in_zone['x'], TIRadar_pcd_in_zone['y'],
        s=np.round(TIRadar_pcd_in_zone['snr']),
        c=np.round(TIRadar_pcd_in_zone['doppler']),
        cmap=cmap, vmin=doppler_min, vmax=doppler_max
    )
    ax7.set_xlim([-r, r])
    ax7.set_ylim([0, 2 * r])
    ax7.set_xlabel('x/m')
    ax7.set_ylabel('y/m')
    ax7.grid(color='gray', linestyle='-', linewidth=1)
    ax7.set_aspect(1)
    ax7.set_title('TIRadar({}/{})\n{}'.format(idx_frame + 1, num_frames, localtime['TIRadar']))
    plt.colorbar(
        plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=doppler_min, vmax=doppler_max)),
        ax=ax7, location='bottom', orientation='horizontal', label='doppler(m/s)', pad=colorbar_pad
    )
    if ts_offset['TIRadar'] >= 0:
        ax7.text(
            -r, 2 * r, '+{:.0f} ms'.format(np.abs(ts_offset['TIRadar'] * 1000)),
            {'color': 'red', 'fontsize': 14, 'fontweight': 'bold'}
        )
    else:
        ax7.text(
            -r, 2 * r, '-{:.0f} ms'.format(np.abs(ts_offset['TIRadar'] * 1000)),
            {'color': 'green', 'fontsize': 14, 'fontweight': 'bold'}
        )


if __name__ == '__main__':
    visualize_frame()

    visualize_group()
