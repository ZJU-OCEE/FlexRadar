import os
import glob
import numpy as np
import pandas as pd

from .IRayCamera import load_IRayCamera_png, load_IRayCamera_json
from .LeopardCamera0 import load_LeopardCamera0_png, load_LeopardCamera0_json
from .LeopardCamera1 import load_LeopardCamera1_png, load_LeopardCamera1_json
from .MEMS import load_MEMS_json
from .OCULiiRadar import load_OCULiiRadar_pcd, load_OCULiiRadar_json
from .TIRadar import load_TIRadar_pcd, load_TIRadar_json, load_TIRadar_rawdata, load_TIRadar_calibmat, \
    load_TIRadar_heatmapBEV
from .VelodyneLidar import load_VelodyneLidar_pcd, load_VelodyneLidar_json


class Group(object):
    def __init__(self, root):
        self.root = root

        self.group_foldername = os.path.basename(self.root)
        items = self.group_foldername.split('_')
        self.date = items[0]
        self.group_id = int(items[1].replace('group', ''))
        self.mode = items[2]
        self.num_frames = int(items[3].replace('frames', ''))

        self.frame_foldernames = os.listdir(self.root)
        self.frame_foldernames.sort()
        self.length = len(self.frame_foldernames)

        # if self.length != self.num_frames:
        #     print(f'Warning: {self.group_foldername} has only {self.length} frames.')

    def __len__(self):
        return self.length

    def __getitem__(self, idx_frame):
        return Frame(os.path.join(self.root, self.frame_foldernames[idx_frame]))

    def get_route(self):
        route = {
            'note': [],
            'timestamp': [],
            'latitude_N': [],
            'longitude_E': [],
            'height': [],
            'north_vel': [],
            'east_vel': [],
            'up_vel': [],
            'pitch': [],
            'roll': [],
            'azimuth': []
        }
        for idx_frame in range(self.__len__()):
            frame = self.__getitem__(idx_frame)
            route['note'].append(f'{self.date}_group{self.group_id:04d}_frame{frame.frame_id:04d}')
            MEMS_json = frame.get_sensor_data('MEMS_json')
            route['timestamp'].append(MEMS_json['timestamp'])
            route['latitude_N'].append(MEMS_json['msg_ins']['latitude_N'])
            route['longitude_E'].append(MEMS_json['msg_ins']['longitude_E'])
            route['height'].append(MEMS_json['msg_ins']['height'])
            route['north_vel'].append(MEMS_json['msg_ins']['north_vel'])
            route['east_vel'].append(MEMS_json['msg_ins']['east_vel'])
            route['up_vel'].append(MEMS_json['msg_ins']['up_vel'])
            route['pitch'].append(MEMS_json['msg_ins']['pitch'])
            route['roll'].append(MEMS_json['msg_ins']['roll'])
            route['azimuth'].append(MEMS_json['msg_ins']['azimuth'])

        route = pd.DataFrame(route)
        return route


class Frame(object):
    def __init__(self, root):
        self.root = root

        self.group_foldername = os.path.basename(os.path.dirname(self.root))
        items = self.group_foldername.split('_')
        self.date = items[0]
        self.group_id = int(items[1].replace('group', ''))
        self.mode = items[2]
        self.num_frames = int(items[3].replace('frames', ''))

        self.frame_foldername = os.path.basename(self.root)
        self.frame_id = int(self.frame_foldername.replace('frame', ''))

        self.format = {
            'IRayCamera': {
                'png': '.png',
                'json': '.json'
            },
            'LeopardCamera0': {
                'png': '.png',
                'json': '.json'
            },
            'LeopardCamera1': {
                'png': '.png',
                'json': '.json'
            },
            'MEMS': {
                'json': '.json'
            },
            'OCULiiRadar': {
                'pcd': '.pcd',
                'json': '.json'
            },
            'TIRadar': {
                'pcd': '.pcd',
                'json': '.json',
                'rawdata': '.adcdata.npz',
                'calibmat': '.mat',
                'heatmapBEV': '.heatmapBEV.npz'
            },
            'VelodyneLidar': {
                'pcd': '.pcd',
                'json': '.json'
            }
        }

        self.is_labeled = None
        self.label = None

        self.timestamps = None

        self.matrices = None

    def get_sensor_path(self, sensor_type):
        sensor = sensor_type.split('_')[0]
        assert sensor in self.format.keys()

        type = sensor_type.split('_')[1]
        assert type in self.format[sensor].keys()

        path = glob.glob(os.path.join(self.root, sensor, '*{}'.format(self.format[sensor][type])))

        if self.mode == 'mixmode' and sensor == 'TIRadar' and type == 'calibmat':
            assert len(path) == 4
            # By default, the order is mode1/2/3/4
            return path
        else:
            assert len(path) == 1
            return path[0]

    def get_sensor_data(self, sensor_type):
        sensor = sensor_type.split('_')[0]
        assert sensor in self.format.keys()

        type = sensor_type.split('_')[1]
        assert type in self.format[sensor].keys()

        function = eval(f'load_{sensor}_{type}')
        path = self.get_sensor_path(sensor_type)

        if self.mode == 'mixmode' and sensor == 'TIRadar' and type == 'calibmat':
            res = [function(p) for p in path]
        else:
            res = function(path)
        return res

    def get_sensor_data_all(self, ignore=['rawdata', 'calibmat', 'heatmapBEV']):
        data = {}
        for sensor in self.format.keys():
            for type in self.format[sensor].keys():
                if (sensor not in ignore) and (type not in ignore):
                    sensor_type = '{}_{}'.format(sensor, type)
                    data[sensor_type] = self.get_sensor_data(sensor_type)
        return data

    def get_label(self):
        '''
            get label
        '''

        if self.is_labeled is None:
            '''
                label:
                    alpha: rotation_z
                    class: [car, bus, truck, special_vehicle, pedestrian, motorcyclist, motorcycle,
                            cyclist, cycle, tricyclist, tricycle], 11 catorgories
                    l, w, h: object's size
                    motion: whether the object is moving? 0-no, 1-yes
                    object_id: object unique identification
                    occluded: occlusion level, [0(<25%), 1(>=25%, <50%), 2(>=50%, <75%), 3(>=75%)]
                    truncated: truncation level, [0(<25%), 1(>=25%, <50%), 2(>=50%, <75%), 3(>=75%)]
                    x, y, z: object's center position in VelodyneLidar's coordinate
            '''
            info_VelodyneLidar = self.get_sensor_data('VelodyneLidar_json')
            if 'annotation' in info_VelodyneLidar.keys():
                self.is_labeled = True
                self.label = info_VelodyneLidar['annotation']
            else:
                self.is_labeled = False
                self.label = None

        return self.label

    def get_timestamps(self):
        if self.timestamps is None:
            self.timestamps = {}
            for sensor in self.format.keys():
                info = self.get_sensor_data('{}_json'.format(sensor))
                if 'timestamp' in info.keys():
                    self.timestamps[sensor] = info['timestamp']
        return self.timestamps

    def get_matrices(self):
        if self.matrices is None:
            matrices = {}
            for sensor in self.format.keys():
                info = self.get_sensor_data('{}_json'.format(sensor))
                for key in info.keys():
                    if 'intrinsic' in key:
                        matrices['intrinsic_{}'.format(sensor)] = info[key]
                    if 'radial_distortion' in key:
                        matrices['radial_distortion_{}'.format(sensor)] = info[key]
                    if 'tangential_distortion' in key:
                        matrices['tangential_distortion_{}'.format(sensor)] = info[key]
                    if 'extrinsic' in key:
                        matrices['extrinsic_{}'.format(key.replace('_extrinsic', ''))] = info[key]

            # supplement extrinsic
            for sensor1 in self.format.keys():
                for sensor2 in self.format.keys():
                    if sensor1 == sensor2:
                        continue
                    if sensor1 == 'MEMS' or sensor2 == 'MEMS':
                        continue

                    key = 'extrinsic_{}_to_{}'.format(sensor1, sensor2)
                    key_inv = 'extrinsic_{}_to_{}'.format(sensor2, sensor1)
                    if key not in matrices.keys():
                        if key_inv in matrices.keys():
                            matrices[key] = np.linalg.inv(matrices[key_inv])
                        else:
                            ext1 = matrices['extrinsic_{}_to_LeopardCamera0'.format(sensor1)]
                            ext2 = matrices['extrinsic_{}_to_LeopardCamera0'.format(sensor2)]
                            matrices[key] = np.matmul(np.linalg.inv(ext2), ext1)

            # sort by key
            self.matrices = {}
            for key in sorted(matrices.keys()):
                self.matrices[key] = matrices[key]

        return self.matrices
