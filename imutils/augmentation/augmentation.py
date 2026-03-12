# author:    Adrian Rosebrock
# website:   http://www.pyimagesearch.com

# import the necessary packages
import cv2
import numpy as np

def random_brightness_contrast(image, brightness_range=(-50, 50), contrast_range=(0.5, 1.5)):
    """
    Randomly adjust brightness and contrast of an image.
    
    Args:
        image: OpenCV BGR image
        brightness_range: Tuple of (min, max) brightness adjustment
        contrast_range: Tuple of (min, max) contrast adjustment
    
    Returns:
        numpy.ndarray: Augmented image
    """
    # make a copy of the image
    image = image.copy()
    
    # randomly generate brightness and contrast values
    brightness = np.random.uniform(brightness_range[0], brightness_range[1])
    contrast = np.random.uniform(contrast_range[0], contrast_range[1])
    
    # apply brightness and contrast adjustment
    adjusted = cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)
    
    return adjusted

def add_gaussian_noise(image, mean=0, std=25):
    """
    Add Gaussian noise to an image.
    
    Args:
        image: OpenCV BGR image
        mean: Mean of Gaussian distribution
        std: Standard deviation of Gaussian distribution
    
    Returns:
        numpy.ndarray: Image with Gaussian noise added
    """
    # make a copy of the image
    image = image.copy()
    
    # generate Gaussian noise
    noise = np.random.normal(mean, std, image.shape).astype(np.uint8)
    
    # add noise to image
    noisy = cv2.add(image, noise)
    
    return noisy

def add_salt_pepper_noise(image, salt_prob=0.02, pepper_prob=0.02):
    """
    Add salt and pepper noise to an image.
    
    Args:
        image: OpenCV BGR image
        salt_prob: Probability of salt noise (white pixels)
        pepper_prob: Probability of pepper noise (black pixels)
    
    Returns:
        numpy.ndarray: Image with salt and pepper noise added
    """
    # make a copy of the image
    image = image.copy()
    
    # generate salt noise
    salt_mask = np.random.random(image.shape[:2]) < salt_prob
    image[salt_mask] = 255
    
    # generate pepper noise
    pepper_mask = np.random.random(image.shape[:2]) < pepper_prob
    image[pepper_mask] = 0
    
    return image

def cutout(image, num_holes=1, max_size=0.3):
    """
    Apply Cutout augmentation to an image.
    
    Args:
        image: OpenCV BGR image
        num_holes: Number of holes to cut out
        max_size: Maximum size of holes as fraction of image size
    
    Returns:
        numpy.ndarray: Image with cutout holes
    """
    # make a copy of the image
    image = image.copy()
    
    h, w = image.shape[:2]
    max_hole_size = int(min(w, h) * max_size)
    
    for _ in range(num_holes):
        # random hole size and position
        hole_size = np.random.randint(1, max_hole_size)
        x = np.random.randint(0, w - hole_size)
        y = np.random.randint(0, h - hole_size)
        
        # fill hole with black
        image[y:y+hole_size, x:x+hole_size] = 0
    
    return image
