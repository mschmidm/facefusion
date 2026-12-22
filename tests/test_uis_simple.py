from typing import List

import pytest

from facefusion import state_manager
from facefusion.args import apply_args
from facefusion.program import create_program
from facefusion.uis.layouts import simple
from facefusion.uis.types import TaskName, TaskQuality


@pytest.fixture(scope = 'function', autouse = True)
def before_each(monkeypatch : pytest.MonkeyPatch) -> None:
	apply_args(vars(create_program().parse_args([ 'headless-run', '--face-mask-types', 'region' ])), state_manager.init_item)
	monkeypatch.setattr(simple, 'FACE_MASK_TYPES', [ 'region' ])
	monkeypatch.setattr(simple, 'FACE_SWAPPER_PIXEL_BOOST', '256x256')


@pytest.mark.parametrize('task_name, task_quality, keep_expression, processors, pixel_boost, face_mask_types',
[
	('replace_face', 'fast', False, [ 'face_swapper' ], '256x256', [ 'region' ]),
	('replace_face', 'balanced', True, [ 'face_swapper', 'expression_restorer', 'face_enhancer' ], '256x256', [ 'region', 'occlusion' ]),
	('replace_face', 'natural', False, [ 'face_swapper' ], '1024x1024', [ 'region', 'occlusion' ]),
	('sharpen_faces', 'natural', True, [ 'face_enhancer' ], '256x256', [ 'region' ])
])
def test_apply_task(monkeypatch : pytest.MonkeyPatch, task_name : TaskName, task_quality : TaskQuality, keep_expression : bool, processors : List[str], pixel_boost : str, face_mask_types : List[str]) -> None:
	monkeypatch.setattr(simple, 'TASK_NAME', task_name)
	monkeypatch.setattr(simple, 'TASK_QUALITY', task_quality)
	monkeypatch.setattr(simple, 'KEEP_EXPRESSION', keep_expression)

	# applying twice must not pile up settings
	for _ in range(2):
		simple.apply_task()

		# the simple layout writes to the ui state
		state_manager.sync_state()

		assert state_manager.get_item('processors') == processors
		assert state_manager.get_item('face_swapper_pixel_boost') == pixel_boost
		assert state_manager.get_item('face_mask_types') == face_mask_types
