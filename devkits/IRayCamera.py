import json
import cv2
import numpy as np


def load_IRayCamera_png(path: str) -> np.array:
    '''
        load IRayCamera's infrared image
    '''
    image_gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    image_gray = image_gray.astype(np.float32) / 255.0
    return image_gray


def load_IRayCamera_json(path: str) -> dict:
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

    image_path = glob.glob(os.path.join(frame_folder, 'IRayCamera', '*.png'))[0]
    image = load_IRayCamera_png(image_path)
    plt.imshow(image, cmap='gray')
    plt.show()

    info_path = glob.glob(os.path.join(frame_folder, 'IRayCamera', '*.json'))[0]
    info = load_IRayCamera_json(info_path)
    for key, value in info.items():
        print(f'{key}: {type(value)}\n{value}')

    print('IRayCamera_png and IRayCamera_json are loaded successfully!')
