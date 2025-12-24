from PIL import Image
import numpy as np
import os

# 输入和输出路径
input_path = '/Users/havoc420/Documents/Projects/tools/whu-city-images/images/architecture-1.png'
output_path = '/Users/havoc420/Documents/Projects/tools/whu-city-images/images/architecture-1-1.png'

# 打开图片
img = Image.open(input_path)
img = img.convert('RGBA')  # 确保图片是RGBA模式

# 将图片转换为numpy数组
img_array = np.array(img)

# 获取图片的宽和高
height, width, _ = img_array.shape

# 调整阈值范围，匹配黑色背景
# 背景是接近黑色的，所以阈值设为较低值
lower_gray = np.array([0, 0, 0, 0])  # 黑色下限
upper_gray = np.array([50, 50, 50, 100])  # 黑色上限，适当放宽范围

# 创建掩码，将黑色背景部分设为0（透明）
mask = np.all((img_array >= lower_gray) & (img_array <= upper_gray), axis=-1)

# 对掩码进行边缘平滑处理
# 使用膨胀和腐蚀操作来清理边缘
from scipy.ndimage import binary_erosion, binary_dilation

# 先腐蚀再膨胀，去除边缘噪点
# 定义结构元素
struct_element = np.ones((3, 3), dtype=bool)
mask = binary_erosion(mask, structure=struct_element)
mask = binary_dilation(mask, structure=struct_element)

# 将背景部分的alpha通道设为0
img_array[mask, 3] = 0

# 对边缘像素进行平滑处理
# 找到边缘像素（alpha通道在0-255之间的像素）
edge_mask = (img_array[:,:,3] > 0) & (img_array[:,:,3] < 255)

# 对边缘像素应用模糊处理，使过渡更自然
if np.any(edge_mask):
    from scipy.ndimage import gaussian_filter
    
    # 分离RGB通道和Alpha通道
    rgb = img_array[:,:,:3]
    alpha = img_array[:,:,3]
    
    # 对Alpha通道应用高斯模糊
    alpha_smoothed = gaussian_filter(alpha.astype(float), sigma=1.0)
    
    # 将模糊后的alpha通道重新赋值
    img_array[:,:,3] = alpha_smoothed.astype(np.uint8)

# 将numpy数组转换回PIL图片
result_img = Image.fromarray(img_array)

# 保存图片
result_img.save(output_path, 'PNG')

print(f"图片处理完成，透明背景图片已保存到: {output_path}")