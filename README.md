# FlexRadar Dataset

This repository provides a comprehensive description of FlexRadar, along with access to its acquisition process and development tools.
<p align="center">
    <img src="assets/20221220_group0000_mode1_99frames.gif" width="1080">
</p>

## Introduction

FlexRadar is a novel multi-modal dataset built around a fully open 4D radar pipeline. It features dual 4D radars: a commercial-grade radar with a closed pipeline for stable point clouds, and a development-level radar with an open pipeline for flexible research. FlexRadar also includes visible light camera, infrared camera, lidar, and an integrated navigation system, providing rich sensor diversity for multi-sensor fusion studies. With 68,850 synchronized frames from 374 sequences and 9,905 annotated frames with 3D bounding boxes and track IDs, FlexRadar supports research under diverse scenes, weather conditions, and challenging scenarios such as low light and adverse weather.
<p align="center">
    <img src="assets/radar_pipeline.jpg" height="480">
    <img src="assets/platform.png" height="480">
</p>

## Data Preparation

### Download

The dataset is made freely available for non-commercial research purposes only.

Currently, only **FlexRadar_mini** is publicly available for direct download [[Baidu](https://pan.baidu.com/s/1T_VBgAPDb9S7GJAoH7Gyaw?pwd=4rnw)/[Google](https://drive.google.com/file/d/1-wkRA3UGd5f3tHNZLLkzcf4AV9aWXcj0/view?usp=drive_link)], which is intended for users to familiarize themselves with and understand the dataset. 

The full **FlexRadar** and the annotated **FlexRadar_label** datasets will be available soon.

### Structure

After downloading and unzipping, the dataset should be organized as follows:

```
${ProjectRoot}/data/FlexRadar/
├── ${Date}_group${GroupID}_${TIRadarMode}_${NumFrame}frames/
│   ├── frame${FrameID}/
│   │   ├── IRayCamera/
│   │   │   ├── xxx.json
│   │   │   ├── xxx.png
│   │   ├── LeopardCamera0/
│   │   │   ├── xxx.json
│   │   │   ├── xxx.png
│   │   ├── LeopardCamera1/
│   │   │   ├── xxx.json
│   │   │   ├── xxx.png
│   │   ├── MEMS/
│   │   │   ├── xxx.json
│   │   ├── OCULiiRadar/
│   │   │   ├── xxx.json
│   │   │   ├── xxx.pcd
│   │   ├── TIRadar/
│   │   │   ├── xxx.json
│   │   │   ├── xxx.pcd
│   │   │   ├── xxx.adcdata.npz
│   │   │   ├── xxx.heatmapBEV.npz
│   │   │   ├── xxx.mat
│   │   ├── VelodyneLidar/
│   │   │   ├── xxx.json
│   │   │   ├── xxx.pcd
├── ...
```

## Environment Setup
```bash
conda create -n flexradar python=3.9
conda activate flexradar
conda install numpy pandas matplotlib
pip install opencv-python open3d==0.16.0
python setup.py develop
```

