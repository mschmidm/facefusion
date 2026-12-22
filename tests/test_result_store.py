from typing import Iterator

import cv2
import numpy
import pytest

from facefusion import process_manager, result_store
from facefusion.types import VisionFrame


@pytest.fixture(scope = 'function', autouse = True)
def before_each() -> Iterator[None]:
	process_manager.start()
	result_store.start()
	yield
	result_store.clear()
	process_manager.end()


def create_vision_frame(value : int) -> VisionFrame:
	return numpy.full((8, 8, 3), value, numpy.uint8)


def test_add_frame_restricts_and_drops_alpha() -> None:
	target_vision_frame = numpy.zeros((1080, 2048, 4), numpy.uint8)
	target_vision_frame[:, :, 2] = 200
	result_store.add_frame(0, target_vision_frame, create_vision_frame(100))
	before_vision_frame, after_vision_frame = [ cv2.imdecode(numpy.frombuffer(image, numpy.uint8), cv2.IMREAD_UNCHANGED) for image in result_store.get_images(0) ]

	assert before_vision_frame.shape == (540, 1024, 3)
	assert numpy.allclose(before_vision_frame[0, 0], [ 0, 0, 200 ], atol = 3)
	assert numpy.allclose(after_vision_frame[0, 0], [ 100, 100, 100 ], atol = 3)


def test_add_frame_limits_memory(monkeypatch : pytest.MonkeyPatch) -> None:
	monkeypatch.setattr(result_store, 'RESULT_LIMIT', 10)

	for frame_number in range(100):
		result_store.add_frame(frame_number, create_vision_frame(0), create_vision_frame(0))

		assert len(result_store.get_frame_numbers()) <= 10
		assert result_store.get_frame_numbers()[-1] == frame_number

	# the remaining images still cover the whole video evenly
	assert result_store.get_frame_numbers() == [ 0, 16, 32, 48, 64, 80, 96, 99 ]


def test_clear_stops_recording() -> None:
	result_store.add_frame(0, create_vision_frame(0), create_vision_frame(0))
	result_store.clear()
	result_store.add_frame(1, create_vision_frame(0), create_vision_frame(0))

	assert result_store.get_frame_numbers() == []
