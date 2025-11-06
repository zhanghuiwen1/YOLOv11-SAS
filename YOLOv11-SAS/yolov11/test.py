import cv2
from ultralytics import YOLO
import time

# 加载模型
model = YOLO('E:/Project/pythonProject/ultralytics-main/yolov11/runs/train/exp15/weights/best.pt')

# 打开视频文件
video_path = "E:/Project/pythonProject/sonar_image/test.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: 无法打开视频文件！")
    exit()

# 获取视频参数
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)  # 获取原始视频的FPS

# 创建 VideoWriter 对象
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(
    'E:/Project/pythonProject/sonar_image/runs/out_video/oooo.mp4',
    fourcc,
    fps if fps > 0 else 20.0,  # 如果无法获取FPS，默认20.0
    (frame_width, frame_height)
)

# FPS计算变量
frame_count = 0
total_time = 0.0
start_time = time.time()

try:
    while cap.isOpened():
        frame_start = time.time()  # 帧开始处理时间

        success, frame = cap.read()
        if not success:
            break  # 视频结束

        # 使用 YOLOv11 进行预测
        results = model(frame)
        annotated_frame = results[0].plot()  # 可视化结果

        # 计算帧处理时间
        frame_time = time.time() - frame_start
        total_time += frame_time
        frame_count += 1

        # 计算实时FPS
    #    current_fps = 1.0 / frame_time if frame_time > 0 else 0

        # 在画面上显示FPS（可选）
    #    cv2.putText(annotated_frame, f"FPS: {current_fps:.1f}", (10, 30),
    #                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 写入视频文件
        out.write(annotated_frame)

        # 显示带注释的帧
        cv2.imshow('YOLO Detection', annotated_frame)

        # 如果按下 'q' 键，则退出循环
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"发生错误: {e}")

finally:
    # 计算平均FPS
    average_fps = frame_count / total_time if total_time > 0 else 0

    # 确保资源被释放
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # 确保所有 OpenCV 窗口关闭

    # 输出FPS统计信息
    print("\n=== 处理统计 ===")
    print(f"总处理帧数: {frame_count}")
    print(f"总处理时间: {total_time:.2f}秒")
    print(f"平均FPS: {average_fps:.2f}")
    print("程序正常退出")