from typing import Iterator

import pytest

from facefusion import state_manager
from facefusion.uis import preview_timer


@pytest.fixture(scope = 'function', autouse = True)
def before_each() -> Iterator[None]:
	preview_timer.DURATION_SET.clear()
	yield
	preview_timer.DURATION_SET.clear()


def test_estimate_seconds_left() -> None:
	assert preview_timer.estimate_seconds_left('fast', 0) is None

	preview_timer.add_duration('fast', 100)

	assert preview_timer.estimate_seconds_left('fast', 30) == 70
	assert preview_timer.estimate_seconds_left('natural', 0) is None

	# old measurements have to fade out
	for duration in [ 4, 6, 8 ]:
		preview_timer.add_duration('fast', duration)

	assert preview_timer.estimate_seconds_left('fast', 1) == 5
	assert preview_timer.estimate_seconds_left('fast', 10) == 0


def test_create_key() -> None:
	keys = set()

	for processors, pixel_boost, face_mask_types in [ ([ 'face_swapper' ], '256x256', [ 'box' ]), ([ 'face_swapper', 'face_enhancer' ], '256x256', [ 'box' ]), ([ 'face_swapper' ], '1024x1024', [ 'box' ]), ([ 'face_swapper' ], '256x256', [ 'box', 'occlusion' ]) ]:
		state_manager.init_item('processors', processors)
		state_manager.init_item('face_swapper_pixel_boost', pixel_boost)
		state_manager.init_item('face_mask_types', face_mask_types)
		keys.add(preview_timer.create_key())

	assert len(keys) == 4
