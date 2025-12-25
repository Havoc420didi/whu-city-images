from PIL import Image
import numpy as np
import os
import glob
import cv2

def detect_background_color(input_path, sample_size=10):
    """
    自动检测图片的背景颜色（黑色或白色）
    
    参数:
    input_path: 输入图片路径
    sample_size: 采样边缘的像素宽度，默认10像素
    
    返回:
    'black' 或 'white'，表示检测到的背景颜色
    """
    try:
        # 打开图片
        img = Image.open(input_path)
        img = img.convert('RGB')  # 转换为RGB模式，忽略alpha通道
        
        # 将图片转换为numpy数组
        img_array = np.array(img)
        height, width, _ = img_array.shape
        
        # 采样边缘像素：顶部、底部、左侧、右侧
        # 顶部采样
        top_samples = img_array[:sample_size, :, :]
        # 底部采样
        bottom_samples = img_array[-sample_size:, :, :]
        # 左侧采样
        left_samples = img_array[:, :sample_size, :]
        # 右侧采样
        right_samples = img_array[:, -sample_size:, :]
        
        # 将所有采样点展平为2D数组（所有像素 × 3）
        top_flat = top_samples.reshape(-1, 3)
        bottom_flat = bottom_samples.reshape(-1, 3)
        left_flat = left_samples.reshape(-1, 3)
        right_flat = right_samples.reshape(-1, 3)
        
        # 将所有采样点合并
        edge_samples = np.concatenate([top_flat, bottom_flat, left_flat, right_flat])
        
        # 计算所有采样点的平均亮度（RGB三通道的平均值）
        average_brightness = np.mean(edge_samples) / 255.0
        
        # 判断背景颜色：亮度大于0.5判断为白色，否则为黑色
        if average_brightness > 0.5:
            return 'white'
        else:
            return 'black'
    except Exception as e:
        print(f"检测背景色时出错: {str(e)}")
        return 'white'  # 默认返回白色

def remove_surrounding_background(input_path, output_path, tolerance=20, target_size=None, dry_run=False, background_color='white'):
    """
    去除图片的背景并转换为透明背景，同时将图片规范为统一大小
    
    参数:
    input_path: 输入图片路径
    output_path: 输出图片路径
    tolerance: 背景色的容忍度，数值越大，允许的非背景色像素越多
    target_size: 目标尺寸 (width, height)，如果为None，则使用所有图片中的最大尺寸
    dry_run: 如果为True，不保存图片，只返回有色部分的尺寸
    background_color: 要去除的背景颜色，可以是 'white' 或 'black'
    """
    try:
        # 打开图片
        img = Image.open(input_path)
        img = img.convert('RGBA')  # 确保图片是RGBA模式
        
        # 将图片转换为numpy数组
        img_array = np.array(img)
        
        # 根据参数选择要去除的背景颜色
        if background_color.lower() == 'white':
            # 定义白色背景的阈值范围
            threshold = 255 - tolerance
            lower_bound = np.array([threshold, threshold, threshold, 255])  # 白色下限
            upper_bound = np.array([255, 255, 255, 255])  # 白色上限
        elif background_color.lower() == 'black':
            # 定义黑色背景的阈值范围
            threshold = tolerance
            lower_bound = np.array([0, 0, 0, 255])  # 黑色下限
            upper_bound = np.array([threshold, threshold, threshold, 255])  # 黑色上限
        else:
            raise ValueError(f"不支持的背景颜色: {background_color}，请使用 'white' 或 'black'")
        
        # 创建掩码，将背景部分设为True
        background_mask = np.all((img_array >= lower_bound) & (img_array <= upper_bound), axis=-1)
        
        # 将背景部分的alpha通道设为0（透明）
        img_array[background_mask, 3] = 0
        
        # 去除离散的有色点（连通区域分析）
        # 创建二进制掩码：透明区域为0，不透明区域为1
        mask = (img_array[:, :, 3] > 0).astype(np.uint8) * 255
        
        # 使用连通区域分析找到所有连通区域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        # 如果只有一个连通区域（背景），直接返回
        if num_labels <= 1:
            # 将numpy数组转换回PIL图片
            result_img = Image.fromarray(img_array)
        else:
            # 找到面积最大的连通区域（索引0是背景，所以从1开始）
            max_area = 0
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area > max_area:
                    max_area = area
            
            # 设置阈值，保留所有面积超过最大面积10%的连通区域
            # 这样可以保留所有主要的有色块，同时去除小的噪点
            threshold = max_area * 0.1
            
            # 创建一个新的掩码，保留所有符合阈值条件的连通区域
            new_mask = np.zeros_like(mask)
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area >= threshold:
                    # 将符合条件的连通区域加入新掩码
                    new_mask[labels == i] = 1
            
            # 将非保留连通区域的alpha通道设为0（透明）
            img_array[:, :, 3] = img_array[:, :, 3] * new_mask
            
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
        
        # 如果没有提供目标尺寸，返回有色部分的尺寸
        if target_size is None or dry_run:
            # 如果是dry_run模式，不保存图片
            if dry_run:
                return (cropped_width, cropped_height)
            # 否则保存图片
            result_img.save(output_path, 'PNG')
            
            print(f"图片处理完成: {os.path.basename(input_path)}")
            print(f"  输出路径: {output_path}")
            print(f"  {background_color}色背景已转换为透明")
            print(f"  有色部分尺寸: {cropped_width}x{cropped_height}像素")
            return (cropped_width, cropped_height)
        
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
        
        print(f"图片处理完成: {os.path.basename(input_path)}")
        print(f"  输出路径: {output_path}")
        print(f"  {background_color}色背景已转换为透明")
        print(f"  有色部分尺寸: {cropped_width}x{cropped_height}像素")
        print(f"  规范后尺寸: {target_width}x{target_height}像素")
        return True
    except Exception as e:
        print(f"处理图片 {os.path.basename(input_path)} 时出错: {str(e)}")
        return False

# 主程序
if __name__ == "__main__":
    # 定义输入输出目录
    base_dir = '/Users/havoc420/Documents/Projects/tools/whu-city-images/images'
    raw_dir = os.path.join(base_dir, 'raw')
    output_dir = base_dir
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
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
        
        # 第一步：先获取所有图片的有色部分尺寸，计算平均宽高比
        print("\n计算所有图片的平均宽高比...")
        aspect_ratios = []
        cropped_sizes = []
        
        for input_path in image_files:
            # 构建临时输出路径（dry_run模式不会保存）
            output_path = os.path.join(output_dir, f"temp_{os.path.basename(input_path)}")
            
            # 自动检测背景色
            background_color = detect_background_color(input_path)
            print(f"  {os.path.basename(input_path)}: 检测到背景色为 {background_color}")
            
            # 以dry_run模式处理图片，获取有色部分尺寸
            cropped_size = remove_surrounding_background(input_path, output_path, tolerance=20, dry_run=True, background_color=background_color)
            if cropped_size:
                cropped_width, cropped_height = cropped_size
                cropped_sizes.append(cropped_size)
                # 计算宽高比（width/height）
                aspect_ratio = cropped_width / cropped_height
                aspect_ratios.append(aspect_ratio)
        
        # 计算平均宽高比
        if aspect_ratios:
            average_aspect_ratio = sum(aspect_ratios) / len(aspect_ratios)
            print(f"  所有图片的平均宽高比: {average_aspect_ratio:.4f}")
        else:
            print("  警告: 没有成功获取任何图片的尺寸")
            average_aspect_ratio = 1.0  # 默认宽高比为1:1
        
        # 第二步：根据平均宽高比和目标宽度计算统一的目标高度
        target_width = 512  # 固定目标宽度
        target_height = 512 # int(target_width / average_aspect_ratio)  # 根据平均宽高比计算目标高度
        
        print(f"\n使用目标尺寸 {target_width}x{target_height} 处理所有图片...")
        
        # 处理所有图片
        processed_count = 0
        for input_path in image_files:
            # 获取文件名（含扩展名）
            filename = os.path.basename(input_path)
            
            # 构建输出路径
            output_path = os.path.join(output_dir, filename)
            
            # 自动检测背景色
            background_color = detect_background_color(input_path)
            print(f"\n处理 {filename}: 检测到背景色为 {background_color}")
            
            # 处理图片
            if remove_surrounding_background(input_path, output_path, tolerance=20, target_size=(target_width, target_height), background_color=background_color):
                processed_count += 1
        
        print(f"\n处理完成！总共处理了 {processed_count} 个图片文件")
        print(f"所有图片已规范为 {target_width}x{target_height} 像素")