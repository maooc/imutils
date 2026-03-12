# import the necessary packages
from threading import Thread, Lock
import cv2
import time

class WebcamVideoStream:
	def __init__(self, src=0, name="WebcamVideoStream",
			enable_reconnect=True, max_reconnect_attempts=5,
			reconnect_delay=1.0, frame_timeout=5.0,
			skip_frames_on_reconnect=True, max_frame_lag=0.1):
		"""
		初始化视频流
		
		:param src: 视频源 (摄像头索引或 RTSP/HTTP URL)
		:param name: 线程名称
		:param enable_reconnect: 是否启用断线重连
		:param max_reconnect_attempts: 最大重连尝试次数
		:param reconnect_delay: 重连间隔(秒)
		:param frame_timeout: 帧读取超时时间(秒)
		:param skip_frames_on_reconnect: 重连后是否跳过缓冲帧
		:param max_frame_lag: 最大允许帧延迟(秒)，超过则跳过过期帧
		"""
		# 保存配置参数
		self.src = src
		self.enable_reconnect = enable_reconnect
		self.max_reconnect_attempts = max_reconnect_attempts
		self.reconnect_delay = reconnect_delay
		self.frame_timeout = frame_timeout
		self.skip_frames_on_reconnect = skip_frames_on_reconnect
		self.max_frame_lag = max_frame_lag
		
		# 初始化视频捕获
		self.stream = cv2.VideoCapture(src)
		
		# 尝试设置缓冲区大小以减小延迟
		self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
		
		# 读取第一帧
		(self.grabbed, self.frame) = self.stream.read()
		
		# 初始化线程名称
		self.name = name
		
		# 初始化停止标志
		self.stopped = False
		
		# 初始化线程锁
		self.lock = Lock()
		
		# 统计信息
		self.frame_count = 0
		self.error_count = 0
		self.last_frame_time = time.time()
		self.is_connected = self.grabbed
		
		# 重连相关
		self.reconnect_attempts = 0
		self.last_successful_frame = None
		
		# 丢帧统计
		self.skipped_frames = 0
		
		# 获取视频流的FPS用于计算帧延迟
		self.fps = self.stream.get(cv2.CAP_PROP_FPS)
		if self.fps <= 0:
			self.fps = 30  # 默认30fps

	def start(self):
		# 启动线程读取视频流
		t = Thread(target=self.update, name=self.name, args=())
		t.daemon = True
		t.start()
		return self

	def _is_network_stream(self):
		"""检查是否是网络流 (RTSP/HTTP/HTTPS)"""
		if isinstance(self.src, str):
			return self.src.startswith(('rtsp://', 'http://', 'https://'))
		return False
	
	def _reconnect(self):
		"""尝试重新连接视频流"""
		if not self.enable_reconnect:
			return False
		
		# 只在网络流上启用重连
		if not self._is_network_stream():
			return False
		
		with self.lock:
			if self.reconnect_attempts >= self.max_reconnect_attempts:
				return False
			
			self.reconnect_attempts += 1
			
		# 释放旧连接
		try:
			self.stream.release()
		except:
			pass
		
		# 等待后重连
		time.sleep(self.reconnect_delay)
		
		try:
			# 创建新连接
			new_stream = cv2.VideoCapture(self.src)
			new_stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
			
			# 测试读取
			(grabbed, frame) = new_stream.read()
			
			if grabbed:
				with self.lock:
					self.stream = new_stream
					self.grabbed = grabbed
					self.frame = frame
					self.reconnect_attempts = 0
					self.is_connected = True
					self.last_frame_time = time.time()
					
					# 如果需要，跳过缓冲帧
					if self.skip_frames_on_reconnect:
						for _ in range(5):  # 跳过前5帧
							new_stream.grab()
				
				return True
			else:
				new_stream.release()
				return False
				
		except Exception as e:
			return False

	def _skip_lagged_frames(self):
		"""
		跳过延迟的帧以保持实时性。
		如果缓冲区中的帧延迟超过 max_frame_lag，则连续调用 grab() 跳过过期帧。
		"""
		if not self._is_network_stream():
			return
		
		# 计算当前缓冲区中帧的估计延迟
		# 获取当前缓冲区中的帧数
		buffer_size = self.stream.get(cv2.CAP_PROP_FRAME_COUNT)
		
		# 尝试获取当前位置
		try:
			# 对于实时流，我们检查是否有可读取的帧在缓冲区中
			# 使用 grab 快速跳过帧而不解码
			skipped = 0
			max_skip = int(self.fps * self.max_frame_lag * 2)  # 最多跳过的帧数
			
			while skipped < max_skip:
				# 检查是否有帧可读且会延迟
				if self.stream.grab():
					skipped += 1
				else:
					break
			
			if skipped > 0:
				with self.lock:
					self.skipped_frames += skipped
					
		except Exception:
			pass

	def update(self):
		# 持续读取帧直到线程停止
		while True:
			# 如果线程指示停止，则退出
			if self.stopped:
				return
			
			try:
				# 在读取新帧之前，检查并跳过延迟的帧
				self._skip_lagged_frames()
				
				# 读取下一帧
				(grabbed, frame) = self.stream.read()
				
				with self.lock:
					if grabbed:
						self.grabbed = True
						self.frame = frame
						self.frame_count += 1
						self.last_frame_time = time.time()
						self.is_connected = True
						self.reconnect_attempts = 0
						self.last_successful_frame = frame.copy()
					else:
						# 读取失败
						self.error_count += 1
						self.is_connected = False
						
						# 检查是否需要重连
						current_time = time.time()
						time_since_last_frame = current_time - self.last_frame_time
						
						if time_since_last_frame > self.frame_timeout:
							if self._reconnect():
								continue
						
						# 如果无法重连，使用最后一帧
						if self.last_successful_frame is not None:
							self.frame = self.last_successful_frame.copy()
							self.grabbed = True
						else:
							self.grabbed = False
							
			except Exception as e:
				self.error_count += 1
				with self.lock:
					self.is_connected = False
			
			# 短暂休眠避免 CPU 占用过高
			time.sleep(0.001)

	def read(self):
		# 返回最近读取的帧
		with self.lock:
			return self.frame.copy() if self.frame is not None else None
	
	def is_connected(self):
		"""检查流是否连接正常"""
		with self.lock:
			return self.is_connected
	
	def get_stats(self):
		"""获取流统计信息"""
		with self.lock:
			return {
				'frame_count': self.frame_count,
				'error_count': self.error_count,
				'skipped_frames': self.skipped_frames,
				'is_connected': self.is_connected,
				'reconnect_attempts': self.reconnect_attempts
			}

	def stop(self):
		# 指示线程停止
		self.stopped = True
		# 释放资源
		self.stream.release()
