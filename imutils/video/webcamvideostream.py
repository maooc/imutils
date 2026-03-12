from threading import Thread, Lock
import cv2
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WebcamVideoStream:
    def __init__(self, src=0, name="WebcamVideoStream", 
                 reconnect_attempts=5, reconnect_delay=2.0,
                 timeout=None, skip_frames_on_lag=True):
        """
        Initialize video stream with enhanced fault tolerance
        
        Args:
            src: Video source (camera index, RTSP/HTTP URL, etc.)
            name: Thread name
            reconnect_attempts: Number of reconnection attempts on disconnect
            reconnect_delay: Delay between reconnection attempts in seconds
            timeout: Read timeout in seconds
            skip_frames_on_lag: Whether to skip frames when lagging behind
        """
        self.src = src
        self.name = name
        self.reconnect_attempts = reconnect_attempts
        self.reconnect_delay = reconnect_delay
        self.timeout = timeout
        self.skip_frames_on_lag = skip_frames_on_lag
        
        self.stream = None
        self.grabbed = False
        self.frame = None
        self.stopped = False
        self.lock = Lock()
        self.last_frame_time = time.time()
        self.connection_lost = False
        self.reconnect_count = 0
        
        self._initialize_stream()

    def _initialize_stream(self):
        """Initialize or reinitialize video stream connection"""
        if self.stream is not None:
            self.stream.release()
        
        self.stream = cv2.VideoCapture(self.src)
        
        if self.timeout is not None:
            self.stream.set(cv2.CAP_PROP_FPS, 30)
        
        (self.grabbed, self.frame) = self.stream.read()
        
        if not self.grabbed:
            logger.warning(f"Failed to read initial frame from source: {self.src}")
            return False
        
        self.connection_lost = False
        self.last_frame_time = time.time()
        logger.info(f"Successfully connected to video source: {self.src}")
        return True

    def _attempt_reconnect(self):
        """Attempt to reconnect to video source"""
        self.connection_lost = True
        self.reconnect_count = 0
        
        while self.reconnect_count < self.reconnect_attempts and not self.stopped:
            self.reconnect_count += 1
            logger.warning(f"Attempting reconnect {self.reconnect_count}/{self.reconnect_attempts}")
            
            if self._initialize_stream():
                logger.info("Reconnection successful!")
                return True
            
            time.sleep(self.reconnect_delay)
        
        logger.error(f"Failed to reconnect after {self.reconnect_attempts} attempts")
        return False

    def start(self):
        """Start the video stream thread"""
        t = Thread(target=self.update, name=self.name, args=())
        t.daemon = True
        t.start()
        return self

    def update(self):
        """Main loop for continuously reading frames"""
        consecutive_failures = 0
        max_consecutive_failures = 10
        
        while True:
            if self.stopped:
                return
            
            if self.connection_lost:
                if not self._attempt_reconnect():
                    time.sleep(1.0)
                    continue
            
            try:
                (grabbed, frame) = self.stream.read()
                
                if not grabbed:
                    consecutive_failures += 1
                    
                    if consecutive_failures >= max_consecutive_failures:
                        logger.warning("Multiple consecutive frame read failures, attempting reconnect")
                        self.connection_lost = True
                        consecutive_failures = 0
                    
                    time.sleep(0.01)
                    continue
                
                consecutive_failures = 0
                
                with self.lock:
                    self.grabbed = grabbed
                    self.frame = frame
                    self.last_frame_time = time.time()
                
                if self.skip_frames_on_lag:
                    lag = time.time() - self.last_frame_time
                    if lag > 0.1:
                        for _ in range(2):
                            self.stream.grab()
                            
            except Exception as e:
                logger.error(f"Error reading frame: {e}")
                self.connection_lost = True
                time.sleep(0.1)

    def read(self):
        """Read the latest frame"""
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy() if self.frame is not None else None

    def is_connected(self):
        """Check connection status"""
        return not self.connection_lost and self.grabbed

    def get_reconnect_count(self):
        """Get number of reconnection attempts"""
        return self.reconnect_count

    def stop(self):
        """Stop the video stream"""
        self.stopped = True
        if self.stream is not None:
            self.stream.release()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
