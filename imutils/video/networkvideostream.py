from threading import Thread, Lock, Event
import cv2
import time
import logging
import queue

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NetworkVideoStream:
    """
    Enhanced video stream class specifically for network streams (RTSP/HTTP)
    Provides robust network fault tolerance capabilities
    """
    
    def __init__(self, src, name="NetworkVideoStream",
                 buffer_size=128, reconnect_attempts=10,
                 reconnect_delay=3.0, read_timeout=5.0,
                 max_lag_threshold=2.0):
        """
        Initialize network video stream
        
        Args:
            src: RTSP/HTTP video stream URL
            name: Thread name
            buffer_size: Frame buffer size
            reconnect_attempts: Maximum reconnection attempts
            reconnect_delay: Reconnection delay in seconds
            read_timeout: Read timeout in seconds
            max_lag_threshold: Maximum allowed lag in seconds, skip frames if exceeded
        """
        self.src = src
        self.name = name
        self.buffer_size = buffer_size
        self.reconnect_attempts = reconnect_attempts
        self.reconnect_delay = reconnect_delay
        self.read_timeout = read_timeout
        self.max_lag_threshold = max_lag_threshold
        
        self.stream = None
        self.stopped = False
        self.frame_buffer = queue.Queue(maxsize=buffer_size)
        self.lock = Lock()
        self.connected = Event()
        self.connection_timeouts = 0
        self.frames_dropped = 0
        self.total_frames = 0
        
        self._connect()

    def _connect(self):
        """Establish network video stream connection"""
        if self.stream is not None:
            self.stream.release()
        
        logger.info(f"Connecting to network stream: {self.src}")
        
        self.stream = cv2.VideoCapture(self.src)
        
        if not self.stream.isOpened():
            logger.error(f"Failed to open network stream: {self.src}")
            self.connected.clear()
            return False
        
        ret, frame = self.stream.read()
        if not ret or frame is None:
            logger.error("Failed to read initial frame from network stream")
            self.connected.clear()
            return False
        
        self.connected.set()
        logger.info("Network stream connected successfully")
        return True

    def _reconnect_loop(self):
        """Reconnection loop"""
        attempt = 0
        while attempt < self.reconnect_attempts and not self.stopped:
            attempt += 1
            logger.warning(f"Reconnection attempt {attempt}/{self.reconnect_attempts}")
            
            if self._connect():
                self.connection_timeouts += 1
                return True
            
            time.sleep(self.reconnect_delay)
        
        logger.error("All reconnection attempts failed")
        return False

    def start(self):
        """Start the video stream"""
        t = Thread(target=self._update, name=self.name, args=())
        t.daemon = True
        t.start()
        
        self.connected.wait(timeout=self.read_timeout)
        return self

    def _update(self):
        """Main frame reading loop"""
        last_read_time = time.time()
        
        while not self.stopped:
            if not self.connected.is_set():
                if not self._reconnect_loop():
                    time.sleep(1.0)
                    continue
            
            try:
                ret, frame = self.stream.read()
                
                if not ret or frame is None:
                    logger.warning("Frame read failed, connection may be lost")
                    self.connected.clear()
                    continue
                
                current_time = time.time()
                lag = current_time - last_read_time
                last_read_time = current_time
                self.total_frames += 1
                
                if lag > self.max_lag_threshold:
                    self.frames_dropped += 1
                    while self.frame_buffer.qsize() > 1:
                        try:
                            self.frame_buffer.get_nowait()
                        except queue.Empty:
                            break
                
                if self.frame_buffer.full():
                    try:
                        self.frame_buffer.get_nowait()
                        self.frames_dropped += 1
                    except queue.Empty:
                        pass
                
                self.frame_buffer.put(frame)
                
            except Exception as e:
                logger.error(f"Error in frame reading: {e}")
                self.connected.clear()
                time.sleep(0.1)

    def read(self):
        """Read the latest frame"""
        if not self.connected.is_set():
            return None
        
        try:
            return self.frame_buffer.get(timeout=self.read_timeout)
        except queue.Empty:
            logger.warning("Frame buffer empty, possible connection issue")
            return None

    def get_stats(self):
        """Get stream statistics"""
        return {
            "connected": self.connected.is_set(),
            "buffer_size": self.frame_buffer.qsize(),
            "total_frames": self.total_frames,
            "frames_dropped": self.frames_dropped,
            "connection_timeouts": self.connection_timeouts
        }

    def stop(self):
        """Stop the video stream"""
        self.stopped = True
        self.connected.clear()
        if self.stream is not None:
            self.stream.release()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
