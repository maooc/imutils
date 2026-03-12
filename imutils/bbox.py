import numpy as np
import cv2

def xywh_to_xyxy(box):
    """
    Convert [x, y, w, h] format to [xmin, ymin, xmax, ymax] format
    
    Args:
        box: Single bounding box or multiple bounding boxes (N, 4)
    
    Returns:
        Converted bounding box(es)
    """
    box = np.array(box, dtype=np.float32)
    if box.ndim == 1:
        x, y, w, h = box
        return np.array([x, y, x + w, y + h], dtype=np.float32)
    else:
        x, y, w, h = box[:, 0], box[:, 1], box[:, 2], box[:, 3]
        return np.column_stack([x, y, x + w, y + h])

def xyxy_to_xywh(box):
    """
    Convert [xmin, ymin, xmax, ymax] format to [x, y, w, h] format
    
    Args:
        box: Single bounding box or multiple bounding boxes (N, 4)
    
    Returns:
        Converted bounding box(es)
    """
    box = np.array(box, dtype=np.float32)
    if box.ndim == 1:
        xmin, ymin, xmax, ymax = box
        return np.array([xmin, ymin, xmax - xmin, ymax - ymin], dtype=np.float32)
    else:
        xmin, ymin, xmax, ymax = box[:, 0], box[:, 1], box[:, 2], box[:, 3]
        return np.column_stack([xmin, ymin, xmax - xmin, ymax - ymin])

def compute_iou(boxA, boxB):
    """
    Compute IoU (Intersection over Union) between two bounding boxes
    
    Args:
        boxA: Bounding box in [xmin, ymin, xmax, ymax] format
        boxB: Bounding box in [xmin, ymin, xmax, ymax] format
    
    Returns:
        IoU value (0.0 - 1.0)
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-7)
    return iou

def compute_iou_matrix(boxesA, boxesB):
    """
    Compute IoU matrix between two sets of bounding boxes
    
    Args:
        boxesA: First set of boxes (N, 4)
        boxesB: Second set of boxes (M, 4)
    
    Returns:
        IoU matrix of shape (N, M)
    """
    boxesA = np.array(boxesA)
    boxesB = np.array(boxesB)
    
    iou_matrix = np.zeros((len(boxesA), len(boxesB)))
    for i, boxA in enumerate(boxesA):
        for j, boxB in enumerate(boxesB):
            iou_matrix[i, j] = compute_iou(boxA, boxB)
    return iou_matrix

def draw_bbox(image, box, label=None, color=(0, 255, 0), thickness=2,
              font_scale=0.6, font_thickness=2):
    """
    Draw a labeled bounding box on an image
    
    Args:
        image: OpenCV image
        box: Bounding box in [xmin, ymin, xmax, ymax] format
        label: Optional label text
        color: Box color
        thickness: Box line thickness
        font_scale: Font scale for label
        font_thickness: Font thickness for label
    
    Returns:
        Image with bounding box drawn
    """
    xmin, ymin, xmax, ymax = map(int, box)
    
    cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color, thickness)
    
    if label:
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        cv2.rectangle(image, (xmin, ymin - text_h - baseline - 5),
                      (xmin + text_w, ymin), color, -1)
        cv2.putText(image, label, (xmin, ymin - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness)
    
    return image

def draw_bboxes(image, boxes, labels=None, colors=None, thickness=2,
                font_scale=0.6, font_thickness=2):
    """
    Draw multiple labeled bounding boxes on an image
    
    Args:
        image: OpenCV image
        boxes: List of bounding boxes in [xmin, ymin, xmax, ymax] format
        labels: Optional list of label texts
        colors: Optional list of colors (or single color for all)
        thickness: Box line thickness
        font_scale: Font scale for labels
        font_thickness: Font thickness for labels
    
    Returns:
        Image with bounding boxes drawn
    """
    if labels is None:
        labels = [None] * len(boxes)
    
    if colors is None:
        colors = [(0, 255, 0)] * len(boxes)
    elif isinstance(colors, tuple):
        colors = [colors] * len(boxes)
    
    for box, label, color in zip(boxes, labels, colors):
        image = draw_bbox(image, box, label, color, thickness, font_scale, font_thickness)
    
    return image

def scale_bbox(box, scale, image_shape=None):
    """
    Scale bounding box coordinates
    
    Args:
        box: Bounding box in [xmin, ymin, xmax, ymax] format (single or multiple)
        scale: Scale factor or (scale_x, scale_y) tuple
        image_shape: Optional original image shape (h, w) or (h, w, c)
                     If provided along with target size as scale, computes scale automatically
    
    Returns:
        Scaled bounding box
    """
    box = np.array(box, dtype=np.float32)
    
    if image_shape is not None:
        orig_h, orig_w = image_shape[:2]
        if isinstance(scale, (tuple, list)) and len(scale) == 2:
            new_w, new_h = scale
            scale_x = new_w / orig_w
            scale_y = new_h / orig_h
        else:
            scale_x = scale_y = scale
    else:
        if isinstance(scale, (tuple, list)) and len(scale) == 2:
            scale_x, scale_y = scale
        else:
            scale_x = scale_y = scale
    
    if box.ndim == 1:
        box[0] *= scale_x
        box[1] *= scale_y
        box[2] *= scale_x
        box[3] *= scale_y
    else:
        box[:, 0] *= scale_x
        box[:, 1] *= scale_y
        box[:, 2] *= scale_x
        box[:, 3] *= scale_y
    
    return box

def clip_bbox(box, image_width, image_height):
    """
    Clip bounding box to image boundaries
    
    Args:
        box: Bounding box in [xmin, ymin, xmax, ymax] format (single or multiple)
        image_width: Image width
        image_height: Image height
    
    Returns:
        Clipped bounding box
    """
    box = np.array(box, dtype=np.float32)
    
    if box.ndim == 1:
        box[0] = max(0, box[0])
        box[1] = max(0, box[1])
        box[2] = min(image_width, box[2])
        box[3] = min(image_height, box[3])
    else:
        box[:, 0] = np.clip(box[:, 0], 0, image_width)
        box[:, 1] = np.clip(box[:, 1], 0, image_height)
        box[:, 2] = np.clip(box[:, 2], 0, image_width)
        box[:, 3] = np.clip(box[:, 3], 0, image_height)
    
    return box

def bbox_area(box):
    """
    Compute bounding box area
    
    Args:
        box: Bounding box in [xmin, ymin, xmax, ymax] format (single or multiple)
    
    Returns:
        Area of bounding box
    """
    box = np.array(box, dtype=np.float32)
    
    if box.ndim == 1:
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    else:
        return np.maximum(0, box[:, 2] - box[:, 0]) * np.maximum(0, box[:, 3] - box[:, 1])

def bbox_center(box):
    """
    Compute bounding box center
    
    Args:
        box: Bounding box in [xmin, ymin, xmax, ymax] format
    
    Returns:
        Center point (cx, cy)
    """
    box = np.array(box, dtype=np.float32)
    
    if box.ndim == 1:
        return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    else:
        cx = (box[:, 0] + box[:, 2]) / 2
        cy = (box[:, 1] + box[:, 3]) / 2
        return np.column_stack([cx, cy])

def normalize_bbox(box, image_width, image_height):
    """
    Normalize bounding box coordinates to [0, 1] range
    
    Args:
        box: Bounding box in [xmin, ymin, xmax, ymax] format
        image_width: Image width
        image_height: Image height
    
    Returns:
        Normalized bounding box
    """
    box = np.array(box, dtype=np.float32)
    
    if box.ndim == 1:
        box[0] /= image_width
        box[1] /= image_height
        box[2] /= image_width
        box[3] /= image_height
    else:
        box[:, 0] /= image_width
        box[:, 1] /= image_height
        box[:, 2] /= image_width
        box[:, 3] /= image_height
    
    return box

def denormalize_bbox(box, image_width, image_height):
    """
    Denormalize bounding box coordinates from [0, 1] range to pixel coordinates
    
    Args:
        box: Normalized bounding box in [xmin, ymin, xmax, ymax] format
        image_width: Image width
        image_height: Image height
    
    Returns:
        Denormalized bounding box in pixel coordinates
    """
    box = np.array(box, dtype=np.float32)
    
    if box.ndim == 1:
        box[0] *= image_width
        box[1] *= image_height
        box[2] *= image_width
        box[3] *= image_height
    else:
        box[:, 0] *= image_width
        box[:, 1] *= image_height
        box[:, 2] *= image_width
        box[:, 3] *= image_height
    
    return box
