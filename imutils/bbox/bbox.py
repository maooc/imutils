# author:    Adrian Rosebrock
# website:   http://www.pyimagesearch.com

# import the necessary packages
import cv2
import numpy as np

def iou(boxA, boxB):
    """
    Calculate the Intersection over Union (IoU) of two bounding boxes.
    
    Args:
        boxA: Bounding box in format [x1, y1, x2, y2]
        boxB: Bounding box in format [x1, y1, x2, y2]
    
    Returns:
        float: IoU value between 0 and 1
    """
    # determine the (x, y)-coordinates of the intersection rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    # compute the area of intersection rectangle
    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)

    # compute the area of both the prediction and ground-truth
    # rectangles
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)

    # compute the intersection over union by taking the intersection
    # area and dividing it by the sum of prediction + ground-truth
    # areas - the interesection area
    iou = interArea / float(boxAArea + boxBArea - interArea)

    # return the intersection over union value
    return iou

def xywh_to_xyxy(box):
    """
    Convert bounding box format from [x, y, w, h] to [x1, y1, x2, y2].
    
    Args:
        box: Bounding box in format [x, y, w, h] where (x, y) is the top-left corner
    
    Returns:
        list: Bounding box in format [x1, y1, x2, y2]
    """
    x, y, w, h = box
    return [x, y, x + w, y + h]

def xyxy_to_xywh(box):
    """
    Convert bounding box format from [x1, y1, x2, y2] to [x, y, w, h].
    
    Args:
        box: Bounding box in format [x1, y1, x2, y2]
    
    Returns:
        list: Bounding box in format [x, y, w, h] where (x, y) is the top-left corner
    """
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]

def draw_bbox(image, box, label=None, color=(0, 255, 0), thickness=2, font_scale=0.5):
    """
    Draw a bounding box with optional label on an image.
    
    Args:
        image: OpenCV image
        box: Bounding box in format [x1, y1, x2, y2]
        label: Optional label text
        color: BGR color tuple
        thickness: Line thickness
        font_scale: Font scale for label
    
    Returns:
        numpy.ndarray: Image with bounding box drawn
    """
    # make a copy of the image to avoid modifying the original
    image = image.copy()
    
    # draw the bounding box
    cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), color, thickness)
    
    # if a label is provided, draw it
    if label:
        # get text size
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        
        # calculate text position (above the bounding box)
        text_x = box[0]
        text_y = box[1] - 10 if box[1] - 10 > text_height else box[1] + text_height + 5
        
        # draw filled rectangle for text background
        cv2.rectangle(image, (text_x, text_y - text_height - 5), (text_x + text_width + 5, text_y), color, -1)
        
        # draw text
        cv2.putText(image, label, (text_x + 5, text_y - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1)
    
    return image

def scale_bbox(box, original_size, new_size):
    """
    Scale a bounding box coordinates when an image is resized.
    
    Args:
        box: Bounding box in format [x1, y1, x2, y2]
        original_size: Tuple of (original_width, original_height)
        new_size: Tuple of (new_width, new_height)
    
    Returns:
        list: Scaled bounding box in format [x1, y1, x2, y2]
    """
    # calculate scaling factors
    width_scale = new_size[0] / original_size[0]
    height_scale = new_size[1] / original_size[1]
    
    # scale the bounding box
    scaled_box = [
        int(box[0] * width_scale),
        int(box[1] * height_scale),
        int(box[2] * width_scale),
        int(box[3] * height_scale)
    ]
    
    return scaled_box
