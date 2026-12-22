import os
import tempfile
from typing import Optional, Tuple

import cv2

from facefusion import content_analyser, ffmpeg, logger, state_manager
from facefusion.filesystem import get_file_extension
from facefusion.temp_helper import clear_temp_directory, create_temp_directory, get_temp_file_path
from facefusion.types import VisionFrame
from facefusion.vision import detect_image_resolution, obscure_frame, read_image, restrict_frame, restrict_image_resolution, scale_resolution, write_image
from facefusion.workflows.core import conditional_get_target_vision_frames, process_vision_frame

RESULT_DIRECTORY : Optional[tempfile.TemporaryDirectory[str]] = None
RESULT_KEY : Optional[str] = None
RESULT_PATH : Optional[str] = None


def create_key() -> str:
	return str([ state_manager.get_item(key) for key in [ 'target_path', 'source_paths', 'processors', 'face_swapper_pixel_boost', 'face_mask_types', 'face_selector_mode', 'reference_face_position', 'reference_frame_number' ] ]) #type:ignore[arg-type]


def is_settled() -> bool:
	return RESULT_KEY == create_key()


def get_path() -> Optional[str]:
	return RESULT_PATH if is_settled() else None


def clear() -> None:
	global RESULT_DIRECTORY, RESULT_KEY, RESULT_PATH

	RESULT_KEY = None
	RESULT_PATH = None
	if RESULT_DIRECTORY:
		RESULT_DIRECTORY.cleanup()
		RESULT_DIRECTORY = None


def create() -> Optional[Tuple[VisionFrame, VisionFrame]]:
	global RESULT_DIRECTORY, RESULT_KEY, RESULT_PATH

	clear()
	result_key = create_key()
	target_path = state_manager.get_item('target_path')
	result_directory = tempfile.TemporaryDirectory(prefix = 'facefusion-')
	result_path = os.path.join(result_directory.name, 'result' + get_file_extension(target_path))
	vision_frames = None
	has_result = False

	try:
		if content_analyser.analyse_image(target_path):
			target_vision_frame = obscure_frame(create_display_frame(read_image(target_path)))
			vision_frames = target_vision_frame, target_vision_frame
		else:
			vision_frames = process_photo(target_path, result_path)
			has_result = bool(vision_frames)
	except Exception as exception:
		logger.error(str(exception), __name__)

	# choices that changed in the meantime make the result outdated
	if result_key == create_key():
		RESULT_DIRECTORY = result_directory
		RESULT_KEY = result_key
		RESULT_PATH = result_path if has_result else None
	else:
		result_directory.cleanup()
	return vision_frames


def process_photo(target_path : str, result_path : str) -> Optional[Tuple[VisionFrame, VisionFrame]]:
	output_image_resolution = scale_resolution(detect_image_resolution(target_path), state_manager.get_item('output_image_scale'))
	temp_image_resolution = restrict_image_resolution(target_path, output_image_resolution)
	temp_image_path = get_temp_file_path(target_path)

	create_temp_directory(target_path)

	try:
		if ffmpeg.copy_image(target_path, temp_image_resolution):
			target_vision_frame = read_image(temp_image_path, 'rgba')
			result_vision_frame = process_vision_frame(conditional_get_target_vision_frames(0), target_vision_frame, 0)

			if write_image(temp_image_path, result_vision_frame) and ffmpeg.finalize_image(target_path, result_path, output_image_resolution):
				return create_display_frame(target_vision_frame), create_display_frame(result_vision_frame)
	finally:
		clear_temp_directory(target_path)
	return None


def create_display_frame(vision_frame : VisionFrame) -> VisionFrame:
	display_vision_frame = restrict_frame(vision_frame, (1024, 1024))

	if display_vision_frame.shape[2] == 4:
		return cv2.cvtColor(display_vision_frame, cv2.COLOR_BGRA2RGBA)
	return cv2.cvtColor(display_vision_frame, cv2.COLOR_BGR2RGB)
