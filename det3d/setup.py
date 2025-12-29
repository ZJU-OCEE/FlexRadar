from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

if __name__ == '__main__':
    setup(
        name='custom_cuda_ops',
        ext_modules=[
            CUDAExtension(
                name='iou3d_nms.iou3d_nms_cuda',
                sources=[
                    'iou3d_nms/src/iou3d_cpu.cpp',
                    'iou3d_nms/src/iou3d_nms_api.cpp',
                    'iou3d_nms/src/iou3d_nms.cpp',
                    'iou3d_nms/src/iou3d_nms_kernel.cu',
                ]
            ),
        ],
        cmdclass={'build_ext': BuildExtension},
    )