import cv2
import numpy as np


def undistort_image(image: np.array, intrinsic: np.array,
                    radial_distortion: np.array, tangential_distortion: np.array) -> np.array:
    k1, k2, k3 = radial_distortion
    p1, p2 = tangential_distortion

    image_undistorted = cv2.undistort(image, intrinsic, np.array([k1, k2, p1, p2, k3]))

    return image_undistorted


def load_image(path: str) -> np.array:
    image = cv2.imread(path)
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0
    return image


def save_image(path: str, image: np.array):
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    image = (image * 255.0).astype(np.uint8)
    cv2.imwrite(path, image)
