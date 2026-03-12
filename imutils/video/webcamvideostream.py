# import the necessary packages
from threading import Thread
import cv2
import time

class WebcamVideoStream:
	def __init__(self, src=0, name="WebcamVideoStream", retry_interval=2, timeout=10, skip_frames=0):
		# initialize the video camera stream and read the first frame
		# from the stream
		self.src = src
		self.stream = cv2.VideoCapture(src)
		(self.grabbed, self.frame) = self.stream.read()

		# initialize the thread name
		self.name = name

		# initialize the variable used to indicate if the thread should
		# be stopped
		self.stopped = False
		
		# network fault tolerance parameters
		self.retry_interval = retry_interval  # seconds between reconnection attempts
		self.timeout = timeout  # seconds before timing out a connection attempt
		
		# frame skipping parameters
		self.skip_frames = skip_frames  # number of frames to skip between captures
		self.frame_count = 0

	def start(self):
		# start the thread to read frames from the video stream
		t = Thread(target=self.update, name=self.name, args=())
		t.daemon = True
		t.start()
		return self

	def update(self):
		# keep looping infinitely until the thread is stopped
		while True:
			# if the thread indicator variable is set, stop the thread
			if self.stopped:
				return

			# try to read the next frame from the stream
			try:
				# set timeout for network streams
				if isinstance(self.src, str) and (self.src.startswith('rtsp://') or self.src.startswith('http://')):
					# Set capture properties for network streams
					self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
					
					# Read with timeout handling
					start_time = time.time()
					success = False
					while time.time() - start_time < self.timeout:
						# Read frame
						(self.grabbed, frame) = self.stream.read()
						
						# Check if frame was grabbed
						if self.grabbed:
							# Handle frame skipping
							if self.frame_count % (self.skip_frames + 1) == 0:
								self.frame = frame
								success = True
							
							# Increment frame count
							self.frame_count += 1
							
							# If we have a successful frame, break
							if success:
								break
						
						# Small delay to prevent busy looping
						time.sleep(0.01)
					
					if not success:
						# Connection lost, try to reconnect
						self._reconnect()
						continue
				
				else:
					# Regular webcam, no timeout needed
					(self.grabbed, frame) = self.stream.read()
					
					# Handle frame skipping
					if self.grabbed:
						if self.frame_count % (self.skip_frames + 1) == 0:
							self.frame = frame
						
					# Increment frame count
					self.frame_count += 1
				
				# If frame not grabbed, try to reconnect
				if not self.grabbed:
					self._reconnect()
					continue
			
			except Exception as e:
				# Handle any exceptions, try to reconnect
				print(f"Error reading frame: {e}")
				self._reconnect()
				continue

	def _reconnect(self):
		"""
		Attempt to reconnect to the video stream
		"""
		print(f"Attempting to reconnect to stream {self.src}...")
		
		# Release the current stream
		if self.stream.isOpened():
			self.stream.release()
		
		# Wait before attempting to reconnect
		time.sleep(self.retry_interval)
		
		# Try to open the stream again
		self.stream = cv2.VideoCapture(self.src)
		
		# Try to read a frame to verify connection
		connected = False
		start_time = time.time()
		while time.time() - start_time < self.timeout:
			(grabbed, frame) = self.stream.read()
			if grabbed:
				self.grabbed = grabbed
				self.frame = frame
				connected = True
				break
			time.sleep(0.1)
		
		if connected:
			print(f"Successfully reconnected to stream {self.src}")
		else:
			print(f"Failed to reconnect to stream {self.src}")

	def read(self):
		# return the frame most recently read
		return self.frame

	def stop(self):
		# indicate that the thread should be stopped
		self.stopped = True
		# release the stream
		if self.stream.isOpened():
			self.stream.release()
