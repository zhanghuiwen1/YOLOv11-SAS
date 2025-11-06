# -*- coding: utf-8 -*-
import sys
import os
from ultralytics import YOLO
import warnings

warnings.filterwarnings('ignore')


def evaluate_model():
    # 加载模型
    model = YOLO(r'C:\Users\Administrator\Desktop\model\yolov11-P2S.pt')

    # 使用val()方法进行验证评估
    results = model.val(
        data='E:/data_sonar/yolo11_sonar.yaml',  # 需要数据配置文件
        split='test',
        imgsz=640,
        batch=16,
        save_json=True,  # 保存JSON格式的评估结果
        conf=0.25,  # 置信度阈值
        iou=0.5,  # NMS IoU阈值
        project='runs/val',
        name='exp',
        exist_ok=True
    )

    # 输出评估指标
    print("\n" + "=" * 60)
    print("YOLO模型评估结果")
    print("=" * 60)

    # 主要指标
    if hasattr(results, 'box'):
        print(f"mAP50:     {results.box.map50:.4f}")
        print(f"mAP50-95:  {results.box.map:.4f}")
        print(f"Precision: {results.box.mp:.4f}")
        print(f"Recall:    {results.box.mr:.4f}")
        print(f"F1 Score:  {2 * results.box.mp * results.box.mr / (results.box.mp + results.box.mr):.4f}")

    return results


if __name__ == '__main__':
    results = evaluate_model()