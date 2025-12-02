import cv2
import os
from natsort import natsorted

# 设置图片文件夹路径和输出视频路径
img_folder = 'data/RealADSim/trainset/level1/scene_2/images'
output_video = 'output.mp4'
fps = 12  # 帧率

# 获取所有图片文件名并排序
img_files = [f for f in os.listdir(img_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
img_files = natsorted(img_files)  # 自然排序，防止1,10,2顺序问题
img_files = img_files[:100]  # 只取前300张图片
# 读取第一张图片确定尺寸
first_img = cv2.imread(os.path.join(img_folder, img_files[0]))
height, width, layers = first_img.shape

# 定义视频编码器
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# 逐张写入视频
for img_file in img_files:
    img_path = os.path.join(img_folder, img_file)
    img = cv2.imread(img_path)
    if img is not None:
        video.write(img)

video.release()
print(f'视频已保存为 {output_video}')

