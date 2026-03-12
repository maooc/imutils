import numpy as np
import cv2
import random
from .convenience import adjust_brightness_contrast

def add_gaussian_noise(image, mean=0, sigma=25):
    """
    Add Gaussian noise to an image
    
    Args:
        image: Input image
        mean: Mean of the noise
        sigma: Standard deviation of the noise
    
    Returns:
        Image with Gaussian noise added
    """
    noise = np.random.normal(mean, sigma, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    return noisy

def add_salt_pepper_noise(image, prob=0.01):
    """
    Add salt and pepper noise to an image
    
    Args:
        image: Input image
        prob: Probability of each pixel being affected
    
    Returns:
        Image with salt and pepper noise added
    """
    output = image.copy()
    
    salt = np.random.random(image.shape[:2]) < prob / 2
    output[salt] = 255
    
    pepper = np.random.random(image.shape[:2]) < prob / 2
    output[pepper] = 0
    
    return output

def random_brightness(image, delta=50):
    """
    Randomly adjust brightness of an image
    
    Args:
        image: Input image
        delta: Brightness change range [-delta, delta]
    
    Returns:
        Brightness-adjusted image
    """
    brightness = random.uniform(-delta, delta)
    return adjust_brightness_contrast(image, brightness=brightness, contrast=0)

def random_contrast(image, lower=0.5, upper=1.5):
    """
    Randomly adjust contrast of an image
    
    Args:
        image: Input image
        lower: Lower bound of contrast multiplier
        upper: Upper bound of contrast multiplier
    
    Returns:
        Contrast-adjusted image
    """
    contrast = random.uniform(lower, upper)
    return adjust_brightness_contrast(image, brightness=0, contrast=(contrast - 1) * 100)

def random_brightness_contrast(image, brightness_delta=50, contrast_lower=0.5, contrast_upper=1.5):
    """
    Randomly adjust both brightness and contrast of an image
    
    Args:
        image: Input image
        brightness_delta: Brightness change range
        contrast_lower: Lower bound of contrast multiplier
        contrast_upper: Upper bound of contrast multiplier
    
    Returns:
        Adjusted image
    """
    brightness = random.uniform(-brightness_delta, brightness_delta)
    contrast = (random.uniform(contrast_lower, contrast_upper) - 1) * 100
    return adjust_brightness_contrast(image, brightness=brightness, contrast=contrast)

def cutout(image, num_holes=1, hole_size=16, fill_value=0):
    """
    Apply Cutout augmentation - randomly mask out rectangular regions
    
    Args:
        image: Input image
        num_holes: Number of regions to mask out
        hole_size: Size of each hole (int or tuple of (width, height))
        fill_value: Value to fill the holes with (int or RGB tuple)
    
    Returns:
        Image with cutout applied
    """
    output = image.copy()
    h, w = image.shape[:2]
    
    if isinstance(hole_size, int):
        hole_w = hole_h = hole_size
    else:
        hole_w, hole_h = hole_size
    
    for _ in range(num_holes):
        y = random.randint(0, h - 1)
        x = random.randint(0, w - 1)
        
        y1 = max(0, y - hole_h // 2)
        y2 = min(h, y + hole_h // 2)
        x1 = max(0, x - hole_w // 2)
        x2 = min(w, x + hole_w // 2)
        
        output[y1:y2, x1:x2] = fill_value
    
    return output

def random_hue(image, delta=18):
    """
    Randomly adjust hue of an image
    
    Args:
        image: Input image (BGR format)
        delta: Hue change range [-delta, delta]
    
    Returns:
        Hue-adjusted image
    """
    if len(image.shape) == 2:
        return image
    
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] += random.uniform(-delta, delta)
    hsv[:, :, 0] = np.clip(hsv[:, :, 0], 0, 180)
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def random_saturation(image, lower=0.5, upper=1.5):
    """
    Randomly adjust saturation of an image
    
    Args:
        image: Input image (BGR format)
        lower: Lower bound of saturation multiplier
        upper: Upper bound of saturation multiplier
    
    Returns:
        Saturation-adjusted image
    """
    if len(image.shape) == 2:
        return image
    
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= random.uniform(lower, upper)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def random_hsv(image, hue_delta=18, saturation_lower=0.5, saturation_upper=1.5):
    """
    Randomly adjust HSV of an image
    
    Args:
        image: Input image (BGR format)
        hue_delta: Hue change range
        saturation_lower: Lower bound of saturation multiplier
        saturation_upper: Upper bound of saturation multiplier
    
    Returns:
        HSV-adjusted image
    """
    if len(image.shape) == 2:
        return image
    
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    
    hsv[:, :, 0] += random.uniform(-hue_delta, hue_delta)
    hsv[:, :, 0] = np.clip(hsv[:, :, 0], 0, 180)
    
    hsv[:, :, 1] *= random.uniform(saturation_lower, saturation_upper)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def random_rotation(image, angle_range=(-30, 30), bboxes=None):
    """
    Randomly rotate an image
    
    Args:
        image: Input image
        angle_range: Tuple of (min_angle, max_angle) in degrees
        bboxes: Optional list of bounding boxes in [xmin, ymin, xmax, ymax] format
    
    Returns:
        Rotated image (and optionally transformed bounding boxes)
    """
    angle = random.uniform(angle_range[0], angle_range[1])
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h))
    
    if bboxes is not None:
        rotated_bboxes = []
        for bbox in bboxes:
            corners = np.array([
                [bbox[0], bbox[1], 1],
                [bbox[2], bbox[1], 1],
                [bbox[2], bbox[3], 1],
                [bbox[0], bbox[3], 1]
            ])
            transformed = M @ corners.T
            x_coords = transformed[0, :]
            y_coords = transformed[1, :]
            new_bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
            rotated_bboxes.append(new_bbox)
        return rotated, rotated_bboxes
    
    return rotated

def random_flip(image, bboxes=None, flip_code=None):
    """
    Randomly flip an image
    
    Args:
        image: Input image
        bboxes: Optional list of bounding boxes in [xmin, ymin, xmax, ymax] format
        flip_code: Flip type (None=random, 0=vertical, 1=horizontal, -1=both)
    
    Returns:
        Flipped image (and optionally transformed bounding boxes)
    """
    if flip_code is None:
        flip_code = random.choice([0, 1, -1])
    
    flipped = cv2.flip(image, flip_code)
    
    if bboxes is not None:
        h, w = image.shape[:2]
        flipped_bboxes = []
        for bbox in bboxes:
            xmin, ymin, xmax, ymax = bbox
            if flip_code == 1:
                new_bbox = [w - xmax, ymin, w - xmin, ymax]
            elif flip_code == 0:
                new_bbox = [xmin, h - ymax, xmax, h - ymin]
            else:
                new_bbox = [w - xmax, h - ymax, w - xmin, h - ymin]
            flipped_bboxes.append(new_bbox)
        return flipped, flipped_bboxes
    
    return flipped

def random_scale(image, scale_range=(0.8, 1.2), bboxes=None):
    """
    Randomly scale an image
    
    Args:
        image: Input image
        scale_range: Tuple of (min_scale, max_scale)
        bboxes: Optional list of bounding boxes
    
    Returns:
        Scaled image (and optionally scaled bounding boxes)
    """
    scale = random.uniform(scale_range[0], scale_range[1])
    h, w = image.shape[:2]
    new_w, new_h = int(w * scale), int(h * scale)
    
    scaled = cv2.resize(image, (new_w, new_h))
    
    if bboxes is not None:
        scaled_bboxes = []
        for bbox in bboxes:
            scaled_bboxes.append([bbox[0] * scale, bbox[1] * scale, 
                                  bbox[2] * scale, bbox[3] * scale])
        return scaled, scaled_bboxes
    
    return scaled

def random_translation(image, translate_range=(0.1, 0.1), bboxes=None):
    """
    Randomly translate an image
    
    Args:
        image: Input image
        translate_range: Tuple of (x_range, y_range) as fraction of image size
        bboxes: Optional list of bounding boxes
    
    Returns:
        Translated image (and optionally translated bounding boxes)
    """
    h, w = image.shape[:2]
    tx = random.uniform(-translate_range[0], translate_range[0]) * w
    ty = random.uniform(-translate_range[1], translate_range[1]) * h
    
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    translated = cv2.warpAffine(image, M, (w, h))
    
    if bboxes is not None:
        translated_bboxes = []
        for bbox in bboxes:
            translated_bboxes.append([bbox[0] + tx, bbox[1] + ty,
                                      bbox[2] + tx, bbox[3] + ty])
        return translated, translated_bboxes
    
    return translated

def random_crop(image, crop_range=(0.8, 1.0), bboxes=None):
    """
    Randomly crop an image
    
    Args:
        image: Input image
        crop_range: Tuple of (min_crop, max_crop) as fraction of image size
        bboxes: Optional list of bounding boxes
    
    Returns:
        Cropped image (and optionally adjusted bounding boxes)
    """
    h, w = image.shape[:2]
    scale = random.uniform(crop_range[0], crop_range[1])
    new_h, new_w = int(h * scale), int(w * scale)
    
    y = random.randint(0, h - new_h)
    x = random.randint(0, w - new_w)
    
    cropped = image[y:y+new_h, x:x+new_w]
    
    if bboxes is not None:
        cropped_bboxes = []
        for bbox in bboxes:
            new_bbox = [max(0, bbox[0] - x), max(0, bbox[1] - y),
                        min(new_w, bbox[2] - x), min(new_h, bbox[3] - y)]
            if new_bbox[2] > new_bbox[0] and new_bbox[3] > new_bbox[1]:
                cropped_bboxes.append(new_bbox)
        return cropped, cropped_bboxes
    
    return cropped

def compose_augmentations(image, augmentations, bboxes=None, p=0.5):
    """
    Compose multiple augmentation operations
    
    Args:
        image: Input image
        augmentations: List of augmentation functions
        bboxes: Optional bounding boxes
        p: Probability of applying each augmentation
    
    Returns:
        Augmented image (and optionally augmented bounding boxes)
    """
    result = image
    result_bboxes = bboxes
    
    for aug_func in augmentations:
        if random.random() < p:
            if result_bboxes is not None:
                try:
                    result, result_bboxes = aug_func(result, result_bboxes)
                except TypeError:
                    result = aug_func(result)
            else:
                result = aug_func(result)
    
    if result_bboxes is not None:
        return result, result_bboxes
    return result

def random_augment(image, bboxes=None, 
                   brightness_delta=50,
                   contrast_range=(0.5, 1.5),
                   hue_delta=18,
                   saturation_range=(0.5, 1.5),
                   angle_range=(-30, 30),
                   flip_p=0.5,
                   scale_range=(0.8, 1.2),
                   translate_range=(0.1, 0.1),
                   crop_range=(0.8, 1.0),
                   noise_p=0.3,
                   cutout_p=0.3):
    """
    Apply a comprehensive set of random augmentations
    
    Args:
        image: Input image
        bboxes: Optional bounding boxes
        brightness_delta: Brightness change range
        contrast_range: Contrast multiplier range
        hue_delta: Hue change range
        saturation_range: Saturation multiplier range
        angle_range: Rotation angle range
        flip_p: Probability of applying flip
        scale_range: Scale range
        translate_range: Translation range as fraction
        crop_range: Crop range as fraction
        noise_p: Probability of adding noise
        cutout_p: Probability of applying cutout
    
    Returns:
        Augmented image (and optionally augmented bounding boxes)
    """
    result = image
    result_bboxes = bboxes
    
    if random.random() < 0.5:
        if result_bboxes is not None:
            result, result_bboxes = random_flip(result, result_bboxes)
        else:
            result = random_flip(result)
    
    if random.random() < 0.5:
        if result_bboxes is not None:
            result, result_bboxes = random_rotation(result, angle_range, result_bboxes)
        else:
            result = random_rotation(result, angle_range)
    
    if random.random() < 0.5:
        result = random_brightness_contrast(result, brightness_delta, 
                                            contrast_range[0], contrast_range[1])
    
    if random.random() < 0.5:
        result = random_hsv(result, hue_delta, saturation_range[0], saturation_range[1])
    
    if random.random() < noise_p:
        if random.random() < 0.5:
            result = add_gaussian_noise(result)
        else:
            result = add_salt_pepper_noise(result)
    
    if random.random() < cutout_p:
        result = cutout(result)
    
    if result_bboxes is not None:
        return result, result_bboxes
    return result
