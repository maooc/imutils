from .webcamvideostream import WebcamVideoStream

class VideoStream:
    def __init__(self, src=0, usePiCamera=False, resolution=(320, 240),
                 framerate=32, useNetworkStream=False, **kwargs):
        """
        Initialize video stream with automatic source detection
        
        Args:
            src: Video source (camera index, RTSP/HTTP URL, etc.)
            usePiCamera: Whether to use Raspberry Pi camera
            resolution: Resolution for Pi camera
            framerate: Framerate for Pi camera
            useNetworkStream: Force use of enhanced network stream mode
            **kwargs: Additional arguments passed to underlying stream class
        """
        if usePiCamera:
            from .pivideostream import PiVideoStream
            self.stream = PiVideoStream(resolution=resolution,
                                        framerate=framerate, **kwargs)
        elif useNetworkStream or (isinstance(src, str) and 
                                   (src.startswith('rtsp://') or 
                                    src.startswith('http://') or 
                                    src.startswith('https://'))):
            from .networkvideostream import NetworkVideoStream
            self.stream = NetworkVideoStream(src=src, **kwargs)
        else:
            self.stream = WebcamVideoStream(src=src, **kwargs)

    def start(self):
        """Start the threaded video stream"""
        return self.stream.start()

    def update(self):
        """Grab the next frame from the stream"""
        self.stream.update()

    def read(self):
        """Return the current frame"""
        return self.stream.read()

    def stop(self):
        """Stop the thread and release any resources"""
        self.stream.stop()

    def is_connected(self):
        """Check connection status"""
        if hasattr(self.stream, 'is_connected'):
            return self.stream.is_connected()
        return True

    def get_stats(self):
        """Get stream statistics"""
        if hasattr(self.stream, 'get_stats'):
            return self.stream.get_stats()
        return None

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
