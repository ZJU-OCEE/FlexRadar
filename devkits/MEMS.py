import json
import numpy as np

def load_MEMS_json(path: str) -> dict:
    with open(path, "r") as f:
        data = json.load(f)
    for key, value in data.items():
        if isinstance(value, list):
            data[key] = np.array(value, dtype=np.float32)
    return data


if __name__ == '__main__':
    import os
    import glob

    dataset_root = '../data/FlexRadar_mini'
    group_name = '20221220_group0000_mode1_99frames'
    frame_name = 'frame0000'
    frame_folder = os.path.join(dataset_root, group_name, frame_name)

    info_path = glob.glob(os.path.join(frame_folder, 'MEMS', '*.json'))[0]
    info = load_MEMS_json(info_path)
    for key, value in info.items():
        print(f'{key}: {type(value)}\n{value}')

    print('MEMS_json is loaded successfully!')
