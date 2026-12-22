import os
from time import sleep, time
from typing import Iterator

import cv2
import numpy
import pytest
from PIL import Image

from facefusion import content_analyser, state_manager
from facefusion.args import apply_args
from facefusion.download import conditional_download
from facefusion.face_store import clear_faces
from facefusion.program import create_program
from facefusion.uis import people_finder, photo_result, task_runner
from facefusion.uis.layouts import simple
from facefusion.vision import read_image, read_static_image, read_video_frame
from .helper import get_test_example_file, get_test_examples_directory, get_test_jobs_directory, get_test_output_file, get_test_outputs_directory, prepare_test_output_directory


@pytest.fixture(scope = 'module', autouse = True)
def before_all() -> None:
	conditional_download(get_test_examples_directory(),
	[
		'https://github.com/facefusion/facefusion-assets/releases/download/examples-3.0.0/source.jpg',
		'https://github.com/facefusion/facefusion-assets/releases/download/examples-3.0.0/target-240p.mp4'
	])


@pytest.fixture(scope = 'function', autouse = True)
def before_each(monkeypatch : pytest.MonkeyPatch) -> Iterator[None]:
	prepare_test_output_directory()
	read_static_image.cache_clear()
	content_analyser.analyse_image.cache_clear()
	clear_faces()
	target_path = get_test_output_file('photo.jpg')
	apply_args(vars(create_program().parse_args([ 'headless-run', '--jobs-path', get_test_jobs_directory(), '-s', get_test_example_file('source.jpg'), '-t', target_path, '-o', get_test_outputs_directory(), '--face-selector-mode', 'many' ])), state_manager.init_item)

	# phones store a rotated picture together with a note how to turn it
	vision_frame = cv2.resize(read_video_frame(get_test_example_file('target-240p.mp4'), 0), (1704, 904))
	exif = Image.Exif()
	exif[0x0112] = 6
	Image.fromarray(cv2.cvtColor(numpy.rot90(vision_frame), cv2.COLOR_BGR2RGB)).save(target_path, quality = 95, exif = exif)

	monkeypatch.setattr(simple, 'TASK_NAME', 'replace_face')
	people_finder.find_people(target_path)
	assert people_finder.get_people()
	yield
	photo_result.clear()
	task_runner.reset()
	monkeypatch.setattr(task_runner, 'TASK_STATUS', 'idle')


def test_save_matches_job() -> None:
	list(simple.update_preview(0))
	simple.start()

	assert task_runner.get_status() == 'done'

	save_path = task_runner.get_output_path()
	save_vision_frame = read_image(save_path)
	target_vision_frame = read_image(state_manager.get_item('target_path'))

	assert save_vision_frame.shape == (904, 1704, 3)
	assert numpy.abs(save_vision_frame.astype(int) - target_vision_frame).max() > 50

	job_path = get_test_output_file('job.jpg')
	assert task_runner.start_job(job_path)
	deadline = time() + 120
	while task_runner.is_running() and time() < deadline:
		sleep(0.1)

	assert task_runner.get_status() == 'done'
	assert numpy.abs(save_vision_frame.astype(int) - read_image(job_path)).mean() < 0.5


def test_outdated_result() -> None:
	assert simple.create_start_button().interactive is False

	list(simple.update_preview(0))
	result_path = photo_result.get_path()

	assert os.path.isfile(result_path)
	assert simple.create_start_button().interactive is True

	# nothing changed, so the work must not be repeated
	list(simple.update_preview(0))

	assert photo_result.get_path() == result_path

	state_manager.init_item('face_mask_types', [ 'box', 'occlusion' ])

	assert photo_result.get_path() is None
	assert simple.create_start_button().interactive is False

	list(simple.update_preview(0))

	assert not os.path.isfile(result_path)
	assert os.path.isfile(photo_result.get_path())


def test_change_while_processing(monkeypatch : pytest.MonkeyPatch) -> None:
	finalize_image = photo_result.ffmpeg.finalize_image

	def change_and_finalize(target_path : str, output_path : str, resolution : tuple[int, int]) -> bool:
		state_manager.init_item('face_selector_mode', 'reference')
		return finalize_image(target_path, output_path, resolution)

	monkeypatch.setattr(photo_result.ffmpeg, 'finalize_image', change_and_finalize)
	list(simple.update_preview(0))

	assert photo_result.get_path() is None
	assert simple.create_start_button().interactive is False


def test_blocked_photo(monkeypatch : pytest.MonkeyPatch) -> None:
	monkeypatch.setattr(content_analyser, 'detect_nsfw', lambda vision_frame: True)
	list(simple.update_preview(0))

	assert photo_result.is_settled()
	assert photo_result.get_path() is None
	assert simple.PREVIEW_VISION_FRAMES
