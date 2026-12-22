import shutil
import threading
from time import time
from typing import Callable, List, Optional

from tqdm import tqdm

from facefusion import logger, process_manager, result_store, state_manager
from facefusion.args import collect_step_args
from facefusion.jobs import job_manager
from facefusion.processors.core import get_processors_modules
from facefusion.types import Args
from facefusion.uis.components.instant_runner import create_and_run_job
from facefusion.uis.types import ProgressMark, TaskProgress, TaskStatus

TASK_LOCK = threading.Lock()
TASK_STATUS : TaskStatus = 'idle'
OUTPUT_PATH : Optional[str] = None
CANCEL_EVENT = threading.Event()
PROGRESS_BAR : Optional[tqdm] = None
PROGRESS_MARKS : List[ProgressMark] = []
TQDM_UPDATE = tqdm.update


def listen() -> None:
	tqdm.update = tqdm_update


def tqdm_update(self : tqdm, n : int = 1) -> Optional[bool]:
	global PROGRESS_BAR, PROGRESS_MARKS

	has_displayed = TQDM_UPDATE(self, n)

	if not self.disable:
		if self is not PROGRESS_BAR:
			PROGRESS_BAR = self
			PROGRESS_MARKS = []
		PROGRESS_MARKS = update_progress_marks(PROGRESS_MARKS, self.n, time())
	return has_displayed


def update_progress_marks(progress_marks : List[ProgressMark], current : int, current_time : float) -> List[ProgressMark]:
	# the first frames of all threads include loading the models, so measuring starts after them
	if progress_marks:
		return [ progress_marks[0], (current, current_time) ]
	if current >= state_manager.get_item('execution_thread_count'):
		return [ (current, current_time) ]
	return []


def get_status() -> TaskStatus:
	return TASK_STATUS


def get_output_path() -> Optional[str]:
	return OUTPUT_PATH


def is_running() -> bool:
	return TASK_STATUS in [ 'preparing', 'running' ]


def is_cancelling() -> bool:
	return is_running() and CANCEL_EVENT.is_set()


def reset() -> None:
	global TASK_STATUS

	with TASK_LOCK:
		if not is_running():
			TASK_STATUS = 'idle'


def start_prepare() -> bool:
	return start('preparing', prepare)


def start_job(output_path : str) -> bool:
	global OUTPUT_PATH

	step_args = collect_step_args()
	step_args['output_path'] = output_path

	if start('running', lambda: run_job(step_args)):
		OUTPUT_PATH = output_path
		return True
	return False


def save_result(result_path : str, output_path : str) -> bool:
	global TASK_STATUS, OUTPUT_PATH

	with TASK_LOCK:
		if is_running():
			return False
		try:
			shutil.copyfile(result_path, output_path)
			OUTPUT_PATH = output_path
			TASK_STATUS = 'done'
		except OSError as exception:
			logger.error(str(exception), __name__)
			TASK_STATUS = 'failed'
	return TASK_STATUS == 'done'


def start(status : TaskStatus, work : Callable[[], TaskStatus]) -> bool:
	global TASK_STATUS, PROGRESS_BAR

	with TASK_LOCK:
		if is_running():
			return False
		TASK_STATUS = status
		PROGRESS_BAR = None
		CANCEL_EVENT.clear()

	threading.Thread(target = run, args = [ work ], daemon = True).start()
	return True


def run(work : Callable[[], TaskStatus]) -> None:
	global TASK_STATUS

	status : TaskStatus = 'failed'

	try:
		status = work()
	except Exception as exception:
		logger.error(str(exception), __name__)
	finally:
		process_manager.end()
		result_store.clear()
		TASK_STATUS = status


def prepare() -> TaskStatus:
	for processor_module in get_processors_modules(state_manager.get_item('processors')):
		if not processor_module.pre_check():
			return 'unprepared'
	return 'idle'


def run_job(step_args : Args) -> TaskStatus:
	process_manager.set_error_code(0)
	result_store.start()

	if job_manager.init_jobs(state_manager.get_item('jobs_path')) and create_and_run_job(step_args):
		return 'done'
	if CANCEL_EVENT.is_set():
		return 'cancelled'
	if process_manager.get_error_code() == 3:
		return 'blocked'
	return 'failed'


def cancel() -> None:
	CANCEL_EVENT.set()
	enforce_cancel()


def enforce_cancel() -> None:
	# a model check resets the process state, so the stop has to be repeated until the job is gone
	if is_cancelling() and process_manager.is_processing():
		process_manager.stop()


def get_progress() -> TaskProgress:
	progress_bar = PROGRESS_BAR

	if progress_bar is None or not progress_bar.total:
		return { 'stage': None, 'current': 0, 'total': 0, 'seconds_left': None }

	return\
	{
		'stage': progress_bar.desc.rstrip(': '),
		'current': progress_bar.n,
		'total': progress_bar.total,
		'seconds_left': estimate_seconds_left(PROGRESS_MARKS, progress_bar.total)
	}


def estimate_seconds_left(progress_marks : List[ProgressMark], total : int) -> Optional[float]:
	if len(progress_marks) == 2:
		(start, start_time), (current, current_time) = progress_marks

		if current - start >= state_manager.get_item('execution_thread_count') and current_time - start_time > 1:
			return (total - current) * (current_time - start_time) / (current - start)
	return None
