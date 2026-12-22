from threading import Event
from time import sleep, time
from typing import List

import pytest
from tqdm import tqdm

from facefusion import content_analyser, process_manager, result_store, state_manager
from facefusion.args import apply_args, collect_step_args
from facefusion.download import conditional_download
from facefusion.face_store import clear_faces
from facefusion.program import create_program
from facefusion.types import VisionFrame
from facefusion.uis import task_runner
from facefusion.uis.types import ProgressMark, TaskStatus
from .helper import get_test_example_file, get_test_examples_directory, get_test_jobs_directory, get_test_output_file, is_test_output_file, prepare_test_output_directory


@pytest.fixture(scope = 'module', autouse = True)
def before_all() -> None:
	conditional_download(get_test_examples_directory(),
	[
		'https://github.com/facefusion/facefusion-assets/releases/download/examples-3.0.0/source.jpg',
		'https://github.com/facefusion/facefusion-assets/releases/download/examples-3.0.0/target-240p.mp4'
	])


@pytest.fixture(scope = 'function', autouse = True)
def before_each() -> None:
	prepare_test_output_directory()
	content_analyser.analyse_video.cache_clear()
	clear_faces()
	program = create_program()
	args = vars(program.parse_args([ 'headless-run', '--jobs-path', get_test_jobs_directory(), '-s', get_test_example_file('source.jpg'), '-t', get_test_example_file('target-240p.mp4'), '-o', get_test_output_file('task-runner.mp4'), '--trim-frame-end', '30' ]))
	apply_args(args, state_manager.init_item)


def wait_for_status() -> TaskStatus:
	deadline = time() + 120

	while task_runner.is_running() and time() < deadline:
		sleep(0.05)
	return task_runner.get_status()


def test_run_job_blocked(monkeypatch : pytest.MonkeyPatch) -> None:
	def flag_vision_frame(vision_frame : VisionFrame) -> bool:
		return True

	monkeypatch.setattr(content_analyser, 'analyse_frame', flag_vision_frame)

	# a different trim must not slip through because the reader of the first run is exhausted
	for trim_frame_end in [ 270, 150 ]:
		step_args = collect_step_args()
		step_args['trim_frame_end'] = trim_frame_end

		assert task_runner.run_job(step_args) == 'blocked'
		assert is_test_output_file('task-runner.mp4') is False


def test_start_job_and_cancel() -> None:
	assert task_runner.start_job(get_test_output_file('task-runner.mp4'))
	assert task_runner.start_prepare() is False

	while not process_manager.is_processing():
		sleep(0.01)
	task_runner.cancel()

	while task_runner.is_running():
		task_runner.enforce_cancel()
		sleep(0.05)

	assert task_runner.get_status() == 'cancelled'
	assert process_manager.is_pending()
	assert is_test_output_file('task-runner.mp4') is False

	assert task_runner.start_job(get_test_output_file('task-runner.mp4'))
	assert wait_for_status() == 'done'
	assert is_test_output_file('task-runner.mp4') is True


@pytest.mark.parametrize('workflow_strategy', [ 'disk', 'memory' ])
def test_run_job_records_results(workflow_strategy : str) -> None:
	step_args = collect_step_args()
	step_args['workflow_strategy'] = workflow_strategy
	step_args['trim_frame_start'] = 10

	assert task_runner.run_job(step_args) == 'done'
	assert result_store.get_frame_numbers() == list(range(10, 30))

	result_store.clear()


def test_start_recovers_from_exception() -> None:
	def crash() -> TaskStatus:
		raise RuntimeError('crash')

	process_manager.start()

	assert task_runner.start('running', crash)
	assert wait_for_status() == 'failed'
	assert process_manager.is_pending()


def test_reset_keeps_running_task() -> None:
	event = Event()

	def wait() -> TaskStatus:
		event.wait(10)
		return 'done'

	task_runner.start('running', wait)
	task_runner.reset()

	assert task_runner.is_running()

	event.set()

	assert wait_for_status() == 'done'

	task_runner.reset()

	assert task_runner.get_status() == 'idle'


def test_estimate_seconds_left() -> None:
	progress_marks : List[ProgressMark] = []
	seconds_left_set = {}

	# loading the models delays the first frame by 30 seconds, then every frame takes 2 seconds
	for current in range(1, 31):
		progress_marks = task_runner.update_progress_marks(progress_marks, current, 28 + current * 2)
		seconds_left_set[current] = task_runner.estimate_seconds_left(progress_marks, 30)

	assert seconds_left_set.get(1) is None
	assert seconds_left_set.get(15) is None
	assert seconds_left_set.get(16) == 28
	assert seconds_left_set.get(30) == 0


def test_get_progress_with_disabled_bar() -> None:
	task_runner.listen()

	for disable, stage in [ (True, None), (False, 'processing') ]:
		task_runner.PROGRESS_BAR = None

		with tqdm(total = 10, desc = 'processing', disable = disable) as progress_bar:
			progress_bar.update(5)

		assert task_runner.get_progress().get('stage') == stage
