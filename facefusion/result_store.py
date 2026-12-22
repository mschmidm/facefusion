import threading
import uuid
from typing import Dict, List, Optional, Tuple

import cv2

from facefusion import process_manager
from facefusion.types import VisionFrame
from facefusion.vision import restrict_frame

RESULT_LOCK = threading.Lock()
RESULT_ID : Optional[str] = None
RESULT_LIMIT : int = 500
RESULT_INTERVAL : int = 1
RESULT_IMAGES : Dict[int, Tuple[bytes, bytes]] = {}


def start() -> None:
	global RESULT_ID

	clear()
	RESULT_ID = uuid.uuid4().hex


def clear() -> None:
	global RESULT_ID, RESULT_INTERVAL

	with RESULT_LOCK:
		RESULT_ID = None
		RESULT_INTERVAL = 1
		RESULT_IMAGES.clear()


def add_frame(frame_number : int, target_vision_frame : VisionFrame, result_vision_frame : VisionFrame) -> None:
	global RESULT_INTERVAL

	if RESULT_ID and process_manager.is_processing():
		images = encode_image(target_vision_frame), encode_image(result_vision_frame)

		with RESULT_LOCK:
			RESULT_IMAGES[frame_number] = images
			newest_frame_number = max(RESULT_IMAGES)

			# long videos keep fewer images per second, so the memory usage stays limited
			if len(RESULT_IMAGES) > RESULT_LIMIT:
				RESULT_INTERVAL *= 2

			for result_frame_number in list(RESULT_IMAGES):
				if result_frame_number % RESULT_INTERVAL and not result_frame_number == newest_frame_number:
					del RESULT_IMAGES[result_frame_number]


def encode_image(vision_frame : VisionFrame) -> bytes:
	_, image_buffer = cv2.imencode('.jpg', restrict_frame(vision_frame[:, :, :3], (1024, 1024)), [ cv2.IMWRITE_JPEG_QUALITY, 85 ])
	return image_buffer.tobytes()


def get_id() -> Optional[str]:
	return RESULT_ID


def get_frame_numbers() -> List[int]:
	with RESULT_LOCK:
		return sorted(RESULT_IMAGES)


def get_images(frame_number : int) -> Optional[Tuple[bytes, bytes]]:
	with RESULT_LOCK:
		return RESULT_IMAGES.get(frame_number)
