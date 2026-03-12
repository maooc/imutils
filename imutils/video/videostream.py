# import the necessary packages
from .webcamvideostream import WebcamVideoStream

class VideoStream:
	def __init__(self, src=0, usePiCamera=False, resolution=(320, 240),
		framerate=32, enable_reconnect=True, max_reconnect_attempts=5,
		reconnect_delay=1.0, frame_timeout=5.0,
		skip_frames_on_reconnect=True, **kwargs):
		"""
		初始化视频流
		
		:param src: 视频源 (摄像头索引或 RTSP/HTTP URL)
		:param usePiCamera: 是否使用树莓派摄像头
		:param resolution: 分辨率 (仅用于 PiCamera)
		:param framerate: 帧率 (仅用于 PiCamera)
		:param enable_reconnect: 是否启用断线重连 (网络流)
		:param max_reconnect_attempts: 最大重连尝试次数
		:param reconnect_delay: 重连间隔(秒)
		:param frame_timeout: 帧读取超时时间(秒)
		:param skip_frames_on_reconnect: 重连后是否跳过缓冲帧
		:param kwargs: 其他参数
		"""
		# check to see if the picamera module should be used
		if usePiCamera:
			# only import the picamera packages unless we are
			# explicity told to do so -- this helps remove the
			# requirement of `picamera[array]` from desktops or
			# laptops that still want to use the `imutils` package
			from .pivideostream import PiVideoStream

			# initialize the picamera stream and allow the camera
			# sensor to warmup
			self.stream = PiVideoStream(resolution=resolution,
				framerate=framerate, **kwargs)

		# otherwise, we are using OpenCV so initialize the webcam
		# stream
		else:
			self.stream = WebcamVideoStream(
				src=src,
				enable_reconnect=enable_reconnect,
				max_reconnect_attempts=max_reconnect_attempts,
				reconnect_delay=reconnect_delay,
				frame_timeout=frame_timeout,
				skip_frames_on_reconnect=skip_frames_on_reconnect,
				**kwargs
			)

	def start(self):
		# start the threaded video stream
		return self.stream.start()

	def update(self):
		# grab the next frame from the stream
		self.stream.update()

	def read(self):
		# return the current frame
		return self.stream.read()
	
	def is_connected(self):
		"""检查流是否连接正常 (仅适用于 WebcamVideoStream)"""
		if hasattr(self.stream, 'is_connected'):
			return self.stream.is_connected()
		return True
	
	def get_stats(self):
		"""获取流统计信息 (仅适用于 WebcamVideoStream)"""
		if hasattr(self.stream, 'get_stats'):
			return self.stream.get_stats()
		return {}

	def stop(self):
		# stop the thread and release any resources
		self.stream.stop()
