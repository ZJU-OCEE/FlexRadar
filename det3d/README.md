# 3D Obejcet Detection (Det3d)

## Additional Environment Setup

```bash
conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.7 -c pytorch -c nvidia
conda install tqdm scipy scikit-learn openpyxl
pip install tensorboard pyyaml spconv-cu117

cd det3d/
python setup.py develop
```