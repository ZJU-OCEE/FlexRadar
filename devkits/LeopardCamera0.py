import json
import cv2
import numpy as np


def load_LeopardCamera0_png(path: str) -> np.array:
    '''
        load LeopardCamera0's visible image
    '''
    image_bgr = cv2.imread(path)
    # BGR -> RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = image_rgb.astype(np.float32) / 255.0
    return image_rgb


def load_LeopardCamera0_json(path: str) -> dict:
    with open(path, "r") as f:
        data = json.load(f)
    for key, value in data.items():
        if isinstance(value, list):
            data[key] = np.array(value, dtype=np.float32)
    return data


if __name__ == '__main__':
    import os
    import glob
    import matplotlib.pyplot as plt

    dataset_root = '../data/FlexRadar_mini'
    group_name = '20221220_group0000_mode1_99frames'
    frame_name = 'frame0000'
    frame_folder = os.path.join(dataset_root, group_name, frame_name)

    image_path = glob.glob(os.path.join(frame_folder, 'LeopardCamera0', '*.png'))[0]
    image = load_LeopardCamera0_png(image_path)
    plt.imshow(image)
    plt.show()

    info_path = glob.glob(os.path.join(frame_folder, 'LeopardCamera0', '*.json'))[0]
    info = load_LeopardCamera0_json(info_path)
    for key, value in info.items():
        print(f'{key}: {type(value)}\n{value}')

    print('LeopardCamera0_png and LeopardCamera0_json are loaded successfully!')
