# author:    PyImageSearch
# website:   http://www.pyimagesearch.com

# import the necessary packages
import numpy as np
import cv2

def iou(boxA, boxB):
    """
    计算两个边界框的交并比 (Intersection over Union)
    
    :param boxA: 第一个边界框 [xmin, ymin, xmax, ymax] 或 [x, y, w, h]
    :param boxB: 第二个边界框 [xmin, ymin, xmax, ymax] 或 [x, y, w, h]
    :return: IoU 值 (0.0 ~ 1.0)
    """
    # 确保是 xyxy 格式
    if len(boxA) == 4 and len(boxB) == 4:
        # 检查是否是 xywh 格式 (通过判断 xmax > xmin)
        if boxA[2] < boxA[0] or boxA[2] > boxA[0] * 10:  # 简单启发式判断
            boxA = xywh_to_xyxy(boxA)
        if boxB[2] < boxB[0] or boxB[2] > boxB[0] * 10:
            boxB = xywh_to_xyxy(boxB)
    
    # 计算交集区域
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    
    # 计算交集面积
    interArea = max(0, xB - xA) * max(0, yB - yA)
    
    # 计算两个框的面积
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    
    # 计算 IoU
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    
    return iou


def xywh_to_xyxy(box):
    """
    将 [x, y, w, h] 格式转换为 [xmin, ymin, xmax, ymax] 格式
    
    :param box: [x, y, w, h] 格式的边界框
    :return: [xmin, ymin, xmax, ymax] 格式的边界框
    """
    x, y, w, h = box
    return [x, y, x + w, y + h]


def xyxy_to_xywh(box):
    """
    将 [xmin, ymin, xmax, ymax] 格式转换为 [x, y, w, h] 格式
    
    :param box: [xmin, ymin, xmax, ymax] 格式的边界框
    :return: [x, y, w, h] 格式的边界框
    """
    xmin, ymin, xmax, ymax = box
    return [xmin, ymin, xmax - xmin, ymax - ymin]


def center_xywh_to_xyxy(box):
    """
    将中心点格式 [cx, cy, w, h] 转换为 [xmin, ymin, xmax, ymax]
    
    :param box: [cx, cy, w, h] 格式的边界框
    :return: [xmin, ymin, xmax, ymax] 格式的边界框
    """
    cx, cy, w, h = box
    return [cx - w/2, cy - h/2, cx + w/2, cy + h/2]


def xyxy_to_center_xywh(box):
    """
    将 [xmin, ymin, xmax, ymax] 格式转换为中心点格式 [cx, cy, w, h]
    
    :param box: [xmin, ymin, xmax, ymax] 格式的边界框
    :return: [cx, cy, w, h] 格式的边界框
    """
    xmin, ymin, xmax, ymax = box
    w = xmax - xmin
    h = ymax - ymin
    cx = xmin + w / 2
    cy = ymin + h / 2
    return [cx, cy, w, h]


def draw_bbox(image, box, label=None, color=(0, 255, 0), thickness=2, 
              font_scale=0.6, text_color=None, text_bg_color=None):
    """
    在图像上绘制带标签的边界框
    
    :param image: OpenCV 图像 (numpy array)
    :param box: 边界框 [xmin, ymin, xmax, ymax] 或 [x, y, w, h]
    :param label: 标签文本 (可选)
    :param color: 框的颜色 (BGR)
    :param thickness: 框线粗细
    :param font_scale: 字体大小
    :param text_color: 文字颜色 (默认与框颜色相同)
    :param text_bg_color: 文字背景颜色 (默认与框颜色相同)
    :return: 绘制后的图像
    """
    # 确保是 xyxy 格式
    if len(box) == 4:
        # 启发式判断是否是 xywh 格式
        if box[2] < box[0] or box[2] > box[0] * 10:
            box = xywh_to_xyxy(box)
    
    xmin, ymin, xmax, ymax = [int(v) for v in box]
    
    # 绘制边界框
    cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color, thickness)
    
    # 绘制标签
    if label is not None:
        if text_color is None:
            text_color = color
        if text_bg_color is None:
            text_bg_color = color
            
        # 计算文字大小
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        
        # 绘制文字背景
        cv2.rectangle(image, 
                     (xmin, ymin - text_height - 10),
                     (xmin + text_width, ymin),
                     text_bg_color, -1)
        
        # 绘制文字
        cv2.putText(image, label, (xmin, ymin - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1)
    
    return image


def resize_bbox(box, original_size, new_size, format='xyxy'):
    """
    当图像缩放时，同步缩放边界框坐标
    
    :param box: 原始边界框
    :param original_size: 原始图像尺寸 (width, height)
    :param new_size: 新图像尺寸 (width, height)
    :param format: 边界框格式 ('xyxy' 或 'xywh')
    :return: 缩放后的边界框
    """
    orig_w, orig_h = original_size
    new_w, new_h = new_size
    
    # 计算缩放比例
    scale_x = new_w / float(orig_w)
    scale_y = new_h / float(orig_h)
    
    if format == 'xyxy':
        xmin, ymin, xmax, ymax = box
        new_box = [
            xmin * scale_x,
            ymin * scale_y,
            xmax * scale_x,
            ymax * scale_y
        ]
    elif format == 'xywh':
        x, y, w, h = box
        new_box = [
            x * scale_x,
            y * scale_y,
            w * scale_x,
            h * scale_y
        ]
    else:
        raise ValueError("format must be 'xyxy' or 'xywh'")
    
    return new_box


def clip_bbox(box, image_width, image_height, format='xyxy'):
    """
    将边界框裁剪到图像边界内
    
    :param box: 边界框
    :param image_width: 图像宽度
    :param image_height: 图像高度
    :param format: 边界框格式 ('xyxy' 或 'xywh')
    :return: 裁剪后的边界框
    """
    if format == 'xyxy':
        xmin, ymin, xmax, ymax = box
        xmin = max(0, min(xmin, image_width - 1))
        ymin = max(0, min(ymin, image_height - 1))
        xmax = max(0, min(xmax, image_width - 1))
        ymax = max(0, min(ymax, image_height - 1))
        return [xmin, ymin, xmax, ymax]
    elif format == 'xywh':
        x, y, w, h = box
        x = max(0, min(x, image_width - 1))
        y = max(0, min(y, image_height - 1))
        w = min(w, image_width - x)
        h = min(h, image_height - y)
        return [x, y, w, h]
    else:
        raise ValueError("format must be 'xyxy' or 'xywh'")


def bbox_area(box, format='xyxy'):
    """
    计算边界框面积
    
    :param box: 边界框
    :param format: 边界框格式 ('xyxy' 或 'xywh')
    :return: 面积
    """
    if format == 'xyxy':
        xmin, ymin, xmax, ymax = box
        return max(0, xmax - xmin) * max(0, ymax - ymin)
    elif format == 'xywh':
        x, y, w, h = box
        return w * h
    else:
        raise ValueError("format must be 'xyxy' or 'xywh'")


def batch_iou(boxesA, boxesB):
    """
    批量计算两组边界框之间的 IoU
    
    :param boxesA: 第一组边界框，形状为 (N, 4)
    :param boxesB: 第二组边界框，形状为 (M, 4)
    :return: IoU 矩阵，形状为 (N, M)
    """
    boxesA = np.array(boxesA)
    boxesB = np.array(boxesB)
    
    # 计算面积
    areaA = (boxesA[:, 2] - boxesA[:, 0]) * (boxesA[:, 3] - boxesA[:, 1])
    areaB = (boxesB[:, 2] - boxesB[:, 0]) * (boxesB[:, 3] - boxesB[:, 1])
    
    # 计算交集
    xmin = np.maximum(boxesA[:, None, 0], boxesB[None, :, 0])
    ymin = np.maximum(boxesA[:, None, 1], boxesB[None, :, 1])
    xmax = np.minimum(boxesA[:, None, 2], boxesB[None, :, 2])
    ymax = np.minimum(boxesA[:, None, 3], boxesB[None, :, 3])
    
    inter_w = np.maximum(0, xmax - xmin)
    inter_h = np.maximum(0, ymax - ymin)
    inter_area = inter_w * inter_h
    
    # 计算 IoU
    union_area = areaA[:, None] + areaB[None, :] - inter_area
    iou_matrix = inter_area / (union_area + 1e-6)
    
    return iou_matrix
