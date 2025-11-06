# -*- coding: utf-8 -*-
import sys
import os

from ultralytics import YOLO
# 将当前项目的路径添加到 sys.path

import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # model.load('yolo11n.pt') # 加载预训练权重,改进或者做对比实验时候不建议打开，因为用预训练模型整体精度没有很明显的提升
    model = YOLO(model=r'ultralytics/cfg/models/11/yolo11 -AFPN4-C3k2_simAM.yaml.yaml', task='detect')
    model.train(data=r'E:/data_sonar/yolo11_sonar.yaml',   ## （声呐）
                imgsz=640,
                epochs=60,
                batch=16,  #4，16
                workers=4,   #0,4
                device='0',
                optimizer='SGD',
                close_mosaic=10,
                patience=100,
                resume=False,
                project='runs/train',
                name='exp',
                single_cls=False,
                cache=False,
                )