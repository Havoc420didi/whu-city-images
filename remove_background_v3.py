from PIL import Image
import numpy as np
import os
import glob
import cv2
from sklearn.cluster import KMeans

def remove_surrounding_black_background(input_path, output_path, tolerance=20, dry_run=False):
    """
    去除图片的黑色背景并转换为透明背景
    
    参数:
    input_path: 输入图片路径
    output_path: 输出图片路径
    tolerance: 黑色的容忍度，数值越大，允许的非黑色像素越多
    dry_run: 如果为True，不保存图片，只返回有色部分的尺寸
    """
    try:
        # 打开图片
        img = Image.open(input_path)
        img = img.convert('RGBA')  # 确保图片是RGBA模式
        
        # 将图片转换为numpy数组
        img_array = np.array(img)
        
        # 定义黑色背景的阈值范围
        black_threshold = tolerance
        upper_black = np.array([black_threshold, black_threshold, black_threshold, 255])  # 黑色上限
        lower_black = np.array([0, 0, 0, 255])  # 黑色下限
        
        # 创建掩码，将黑色背景部分设为True
        black_mask = np.all((img_array >= lower_black) & (img_array <= upper_black), axis=-1)
        
        # 将黑色背景部分的alpha通道设为0（透明）
        img_array[black_mask, 3] = 0
        
        # 去除离散的有色点（连通区域分析）
        # 创建二进制掩码：透明区域为0，不透明区域为1
        mask = (img_array[:, :, 3] > 0).astype(np.uint8) * 255
        
        # 使用连通区域分析找到所有连通区域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        print(f"找到 {num_labels - 1} 个连通区域")
        
        # 如果只有一个连通区域（背景），直接返回
        if num_labels <= 1:
            # 将numpy数组转换回PIL图片
            result_img = Image.fromarray(img_array)
        else:
            # 保留所有非背景的连通区域（标签0是背景）
            # 创建一个掩码，保留所有非背景区域
            non_background_mask = (labels > 0).astype(np.uint8)
            
            # 确保只有非背景区域的alpha通道保持不变
            img_array[:, :, 3] = img_array[:, :, 3] * non_background_mask
            
            # 将numpy数组转换回PIL图片
            result_img = Image.fromarray(img_array)
        
        # 找到非透明部分的边界
        bbox = result_img.getbbox()
        if bbox is None:
            print(f"警告: {os.path.basename(input_path)} 可能全是透明背景")
            # 如果图片全是透明的，返回原始尺寸
            return result_img.size
        
        # 裁剪到有色部分
        cropped_img = result_img.crop(bbox)
        
        # 获取有色部分的尺寸
        cropped_width, cropped_height = cropped_img.size
        
        # 如果是dry_run模式，不保存图片
        if dry_run:
            return (cropped_width, cropped_height)
        
        # 否则保存图片
        result_img.save(output_path, 'PNG')
        
        return (cropped_width, cropped_height)
    except Exception as e:
        print(f"处理图片 {os.path.basename(input_path)} 时出错: {str(e)}")
        return False

def cluster_and_split_image(input_path, output_dir, n_clusters=5):
    """
    使用K-means聚类方法将图像拆分为n个子图
    
    参数:
    input_path: 输入图片路径
    output_dir: 输出目录
    n_clusters: 聚类数量
    """
    try:
        # 打开图片
        img = Image.open(input_path)
        img = img.convert('RGBA')
        
        # 将图片转换为numpy数组
        img_array = np.array(img)
        
        # 获取非透明像素的坐标和颜色
        alpha_channel = img_array[:, :, 3]
        non_transparent_mask = alpha_channel > 0
        
        # 获取非透明像素的坐标和颜色
        y_coords, x_coords = np.where(non_transparent_mask)
        pixel_colors = img_array[non_transparent_mask]
        
        if len(pixel_colors) == 0:
            print(f"警告: {os.path.basename(input_path)} 全是透明背景")
            return []
        
        # 进行K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(pixel_colors)
        
        # 为每个聚类创建子图
        output_files = []
        filename = os.path.splitext(os.path.basename(input_path))[0]
        
        for cluster_id in range(n_clusters):
            # 创建一个新的透明背景图片
            cluster_img_array = np.zeros_like(img_array)
            cluster_img_array[:, :, 3] = 0  # 设置透明
            
            # 获取当前聚类的像素
            cluster_mask = clusters == cluster_id
            cluster_y = y_coords[cluster_mask]
            cluster_x = x_coords[cluster_mask]
            cluster_colors = pixel_colors[cluster_mask]
            
            # 将聚类像素复制到新图片
            cluster_img_array[cluster_y, cluster_x] = cluster_colors
            
            # 将numpy数组转换回PIL图片
            cluster_img = Image.fromarray(cluster_img_array)
            
            # 裁剪到聚类内容
            bbox = cluster_img.getbbox()
            if bbox is not None:
                cluster_img = cluster_img.crop(bbox)
            
            # 保存子图
            cluster_output_path = os.path.join(output_dir, f"{filename}_cluster_{cluster_id}.png")
            cluster_img.save(cluster_output_path, 'PNG')
            output_files.append(cluster_output_path)
        
        return output_files
    except Exception as e:
        print(f"聚类分割图片 {os.path.basename(input_path)} 时出错: {str(e)}")
        return []

def resize_and_adjust_image(input_path, output_path, target_size=(512, 512)):
    """
    将图片调整为目标尺寸，包含边缘高度微调
    
    参数:
    input_path: 输入图片路径
    output_path: 输出图片路径
    target_size: 目标尺寸 (width, height)
    """
    try:
        # 打开图片
        img = Image.open(input_path)
        img = img.convert('RGBA')
        
        # 找到非透明部分的边界
        bbox = img.getbbox()
        if bbox is None:
            print(f"警告: {os.path.basename(input_path)} 全是透明背景")
            return False
        
        # 裁剪到有色部分
        cropped_img = img.crop(bbox)
        
        # 获取有色部分的尺寸
        cropped_width, cropped_height = cropped_img.size
        
        # 创建一个新的透明背景图片，尺寸为目标尺寸
        target_width, target_height = target_size
        new_img = Image.new('RGBA', (target_width, target_height), (0, 0, 0, 0))
        
        # 计算基础缩放比例（宽度统一为目标宽度）
        base_scale = target_width / cropped_width
        
        # 计算原始图片的宽高比
        original_aspect_ratio = cropped_width / cropped_height
        
        # 计算目标宽高比
        target_aspect_ratio = target_width / target_height
        
        # 计算高度调整因子：根据原始宽高比与目标宽高比的差异调整高度
        # 如果原始图片比目标宽高比宽，适当增加高度
        # 如果原始图片比目标宽高比窄，保持原有高度缩放
        height_adjustment_factor = 1.0
        
        if original_aspect_ratio > target_aspect_ratio:
            # 图片较宽，需要适当增加高度
            height_adjustment_factor = original_aspect_ratio / target_aspect_ratio
            
            # 限制调整幅度，避免过度拉伸
            max_adjustment = 1.5
            min_adjustment = 0.8
            height_adjustment_factor = max(min_adjustment, min(height_adjustment_factor, max_adjustment))
        
        # 计算最终缩放比例
        final_scale = base_scale * height_adjustment_factor
        
        # 计算缩放后的尺寸
        scaled_width = target_width  # 宽度统一为目标宽度
        scaled_height = int(cropped_height * final_scale)  # 高度按调整后的比例计算
        
        # 缩放有色部分
        scaled_img = cropped_img.resize((scaled_width, scaled_height), Image.LANCZOS)
        
        # 计算缩放后有色部分在新图片中的位置
        x = 0  # 宽度已经统一，x坐标为0
        
        # 如果缩放后高度小于等于目标高度，垂直居中显示
        # 如果缩放后高度超过目标高度，截取中间部分
        if scaled_height <= target_height:
            y = (target_height - scaled_height) // 2
            # 将整个缩放后的图片粘贴到新图片中
            new_img.paste(scaled_img, (x, y))
        else:
            # 截取缩放后图片的中间部分，高度为目标高度
            start_y = (scaled_height - target_height) // 2
            end_y = start_y + target_height
            # 裁剪缩放后的图片到目标高度
            cropped_scaled_img = scaled_img.crop((0, start_y, scaled_width, end_y))
            # 将裁剪后的图片粘贴到新图片中
            new_img.paste(cropped_scaled_img, (x, 0))
        
        # 保存图片
        new_img.save(output_path, 'PNG')
        
        return True
    except Exception as e:
        print(f"调整图片 {os.path.basename(input_path)} 时出错: {str(e)}")
        return False

# 主程序
if __name__ == "__main__":
    # 定义输入输出目录
    base_dir = '/Users/havoc420/Documents/Projects/tools/whu-city-images'
    raw_dir = os.path.join(base_dir, 'images/raw')
    output_dir = os.path.join(base_dir, 'images/processed')
    temp_dir = os.path.join(base_dir, 'images/temp')
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)
    
    # 获取raw目录下的所有图片文件
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(raw_dir, ext)))
        image_files.extend(glob.glob(os.path.join(raw_dir, ext.upper())))
    
    if not image_files:
        print(f"在 {raw_dir} 目录下未找到图片文件")
    else:
        print(f"找到 {len(image_files)} 个图片文件")
        
        for input_path in image_files:
            print(f"\n处理图片: {os.path.basename(input_path)}")
            
            # 第一步：去除黑色背景并转换为透明背景
            temp_bg_removed_path = os.path.join(temp_dir, f"bg_removed_{os.path.basename(input_path)}")
            bg_result = remove_surrounding_black_background(input_path, temp_bg_removed_path, tolerance=20)
            
            exit(0)
            
            if bg_result:
                print(f"  黑色背景已转换为透明")
                
                # 第二步：使用K-means聚类将图像拆分为5个子图
                cluster_files = cluster_and_split_image(temp_bg_removed_path, temp_dir, n_clusters=5)
                
                if cluster_files:
                    print(f"  已将图像拆分为 {len(cluster_files)} 个子图")
                    
                    # 第三步：将每个子图调整为512x512大小
                    for cluster_file in cluster_files:
                        # 构建最终输出路径
                        cluster_filename = os.path.basename(cluster_file)
                        final_output_path = os.path.join(output_dir, cluster_filename)
                        
                        # 调整图片大小
                        resize_result = resize_and_adjust_image(cluster_file, final_output_path, target_size=(512, 512))
                        
                        if resize_result:
                            print(f"  子图已调整为512x512尺寸: {cluster_filename}")
        
        print(f"\n所有图片处理完成！")
        print(f"  处理结果保存在: {output_dir}")
