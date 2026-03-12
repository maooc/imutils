from ..convenience import is_cv2, is_cv3, is_cv4, is_cv5
import cv2
from .dense import DENSE
from .gftt import GFTT
from .harris import HARRIS
from .rootsift import RootSIFT

_CONTRIB_FUNCS = {"SURF", "STAR", "BRIEF", "FREAK"}

def _build_detector_factory():
    """Build detector factory based on OpenCV version and available modules."""
    factory = {
        "BRISK": cv2.BRISK_create,
        "DENSE": DENSE,
        "GFTT": GFTT,
        "HARRIS": HARRIS,
        "ORB": cv2.ORB_create,
    }
    
    if hasattr(cv2, 'FastFeatureDetector_create'):
        factory["FAST"] = cv2.FastFeatureDetector_create
    
    if hasattr(cv2, 'MSER_create'):
        factory["MSER"] = cv2.MSER_create
    
    if hasattr(cv2, 'SIFT_create'):
        factory["SIFT"] = cv2.SIFT_create
    elif hasattr(cv2, 'xfeatures2d') and hasattr(cv2.xfeatures2d, 'SIFT_create'):
        factory["SIFT"] = cv2.xfeatures2d.SIFT_create
    else:
        _CONTRIB_FUNCS.add("SIFT")
    
    if hasattr(cv2, 'xfeatures2d'):
        if hasattr(cv2.xfeatures2d, 'SURF_create'):
            factory["SURF"] = cv2.xfeatures2d.SURF_create
        if hasattr(cv2.xfeatures2d, 'StarDetector_create'):
            factory["STAR"] = cv2.xfeatures2d.StarDetector_create
    
    return factory

def _build_extractor_factory():
    """Build extractor factory based on OpenCV version and available modules."""
    factory = {
        "ROOTSIFT": RootSIFT,
        "ORB": cv2.ORB_create,
        "BRISK": cv2.BRISK_create,
    }
    
    if hasattr(cv2, 'SIFT_create'):
        factory["SIFT"] = cv2.SIFT_create
    elif hasattr(cv2, 'xfeatures2d') and hasattr(cv2.xfeatures2d, 'SIFT_create'):
        factory["SIFT"] = cv2.xfeatures2d.SIFT_create
    else:
        _CONTRIB_FUNCS.add("SIFT")
    
    if hasattr(cv2, 'xfeatures2d'):
        if hasattr(cv2.xfeatures2d, 'SURF_create'):
            factory["SURF"] = cv2.xfeatures2d.SURF_create
        if hasattr(cv2.xfeatures2d, 'BriefDescriptorExtractor_create'):
            factory["BRIEF"] = cv2.xfeatures2d.BriefDescriptorExtractor_create
        if hasattr(cv2.xfeatures2d, 'FREAK_create'):
            factory["FREAK"] = cv2.xfeatures2d.FREAK_create
    
    return factory

def _build_matcher_factory():
    """Build matcher factory based on OpenCV version."""
    if is_cv2():
        return {
            "BruteForce": cv2.DESCRIPTOR_MATCHER_BRUTEFORCE,
            "BruteForce-SL2": cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_SL2,
            "BruteForce-L1": cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_L1,
            "BruteForce-Hamming": cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING,
            "FlannBased": cv2.DESCRIPTOR_MATCHER_FLANNBASED
        }
    else:
        return {
            "BruteForce": cv2.DESCRIPTOR_MATCHER_BRUTEFORCE,
            "BruteForce-SL2": cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_SL2,
            "BruteForce-L1": cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_L1,
            "BruteForce-Hamming": cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING,
            "FlannBased": cv2.DESCRIPTOR_MATCHER_FLANNBASED
        }

_DETECTOR_FACTORY = _build_detector_factory()
_EXTRACTOR_FACTORY = _build_extractor_factory()
_MATCHER_FACTORY = _build_matcher_factory()

if is_cv2():
    def FeatureDetector_create(method):
        """
        Create a feature detector (OpenCV 2.x version).
        
        :param method: string of the type of keypoint detector to return
        :return: the key point detector object
        """
        method = method.upper()
        if method == "DENSE":
            return DENSE()
        elif method == "GFTT":
            return GFTT()
        elif method == "HARRIS":
            return HARRIS()
        return cv2.FeatureDetector_create(method)

    def DescriptorExtractor_create(method):
        """
        Create a descriptor extractor (OpenCV 2.x version).
        
        :param method: string of the type of descriptor extractor to return
        :return: the descriptor extractor object
        """
        method = method.upper()
        if method == "ROOTSIFT":
            return RootSIFT()
        return cv2.DescriptorExtractor_create(method)

    def DescriptorMatcher_create(method):
        """
        Create a descriptor matcher (OpenCV 2.x version).
        
        :param method: string of the type of descriptor matcher to return
        :return: the matcher object
        """
        return cv2.DescriptorMatcher_create(method)

else:
    def FeatureDetector_create(detector, *args, **kw_args):
        """
        Create a feature detector (OpenCV 3.x/4.x/5.x version).
        
        :param detector: string of the type of keypoint detector to return
        :param args: positional arguments for detector
        :param kw_args: keyword arguments for detector
        :return: the key point detector object
        """
        try:
            detr = _DETECTOR_FACTORY[detector.upper()]
        except KeyError:
            if detector.upper() in _CONTRIB_FUNCS:
                msg = "OpenCV needs to be compiled with opencv_contrib to support {}".format(detector)
                raise AttributeError(msg)
            raise AttributeError("{} not a supported detector".format(detector))

        return detr(*args, **kw_args)

    def DescriptorExtractor_create(extractor, *args, **kw_args):
        """
        Create a descriptor extractor (OpenCV 3.x/4.x/5.x version).
        
        :param extractor: string of the type of descriptor extractor to return
        :param args: positional arguments for extractor
        :param kw_args: keyword arguments for extractor
        :return: the descriptor extractor object
        """
        try:
            extr = _EXTRACTOR_FACTORY[extractor.upper()]
        except KeyError:
            if extractor.upper() in _CONTRIB_FUNCS:
                msg = "OpenCV needs to be compiled with opencv_contrib to support {}".format(extractor)
                raise AttributeError(msg)
            raise AttributeError("{} not a supported extractor".format(extractor))

        return extr(*args, **kw_args)

    def DescriptorMatcher_create(matcher):
        """
        Create a descriptor matcher (OpenCV 3.x/4.x/5.x version).
        
        :param matcher: string of the type of descriptor matcher to return
        :return: the matcher object
        """
        try:
            extr = _MATCHER_FACTORY[matcher]
        except KeyError:
            raise AttributeError("{} not a supported matcher".format(matcher))

        return cv2.DescriptorMatcher_create(extr)
