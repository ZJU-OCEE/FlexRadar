import os
import json
import time

import numpy as np


def load_json(path: str) -> dict:
    with open(path, "r") as f:
        data = json.load(f)
    return data


def save_dict_as_json(json_path, dict_data):
    # check nparray, transfer to list
    for k, v in dict_data.items():
        if isinstance(v, np.ndarray):
            dict_data[k] = v.tolist()

    data = json.dumps(dict_data, sort_keys=True, indent=4)
    with open(json_path, 'w', newline='\n') as f:
        f.write(data)


def unix2local(unix_ts_str, round_to=3):
    # unix_timestamp_str --> local_timestamp_str
    return '{}.{}'.format(
        time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(float(unix_ts_str))),
        unix_ts_str.split('.')[-1][:round_to]
    )


def check_and_create_path(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print('Create {}'.format(path))
    else:
        print('Already create {}'.format(path))


CLASS_RGB = {
    'car': [241, 64, 64],
    'bus': [26, 111, 223],
    'pedestrain': [55, 173, 107],
    'motorcyclist': [177, 119, 222],
    'truck': [204, 153, 0],
    'motorcycle': [0, 203, 204],
    'cycle': [125, 78, 78],
    'cyclist': [142, 142, 0],
    'tricycle': [251, 101, 1],
    'special_vehicle': [102, 153, 204],
    'tricyclist': [111, 184, 2]
}
