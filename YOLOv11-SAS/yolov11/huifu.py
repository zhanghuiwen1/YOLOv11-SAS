# -*- coding: utf-8 -*-
"""
@Auth ： 挂科边缘
@File ：trian.py
@IDE ：PyCharm
@Motto:学习新思想，争做新青年
@Email ：179958974@qq.com
"""
import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO
import os

if __name__ == '__main__':
    # ========== 关键修改部分 ==========
    # 1. 定义上次训练的实验路径
    exp_dir = 'runs/train/exp19'  # 根据实际路径修改（如exp3）

    # 2. 加载last.pt（而非YAML）
    model_path = os.path.join(exp_dir, 'weights/last.pt')
    model = YOLO(model_path)  # 直接从last.pt加载

    # 3. 设置恢复训练参数
    model.train(
        resume=True,  # 必须设置为True
        data=r'zhw/dataset/yolo_dataset.yaml',
        epochs=50,  # 总epoch数建议大于初始值（如原计划50则无需修改）
        batch=4,
        project=os.path.dirname(exp_dir),  # 指向父目录（如'runs/train'）
        name=os.path.basename(exp_dir),  # 保持原实验名称（如'exp'）
        optimizer='SGD',
        device='',
        workers=0,
        single_cls=False,
        cache=False,
        close_mosaic=10
    )