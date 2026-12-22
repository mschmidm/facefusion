import threading
from contextlib import contextmanager
from typing import Iterator

from facefusion.types import ErrorCode, ProcessState

PROCESS_STATE : ProcessState = 'pending'
ERROR_CODE : ErrorCode = 0
THREAD_CONTEXT = threading.local()


class ProcessStopped(Exception):
	pass


def get_process_state() -> ProcessState:
	return PROCESS_STATE


def set_process_state(process_state : ProcessState) -> None:
	global PROCESS_STATE

	PROCESS_STATE = process_state


def get_error_code() -> ErrorCode:
	return ERROR_CODE


def set_error_code(error_code : ErrorCode) -> None:
	global ERROR_CODE

	ERROR_CODE = error_code


def is_checking() -> bool:
	return get_process_state() == 'checking'


def is_processing() -> bool:
	return get_process_state() == 'processing'


def is_stopping() -> bool:
	return get_process_state() == 'stopping'


def is_pending() -> bool:
	return get_process_state() == 'pending'


def check() -> None:
	set_process_state('checking')


def start() -> None:
	set_process_state('processing')


def stop() -> None:
	set_process_state('stopping')


def end() -> None:
	set_process_state('pending')


@contextmanager
def abort_on_stop() -> Iterator[None]:
	THREAD_CONTEXT.is_abortable = True

	try:
		yield
	except ProcessStopped:
		pass
	finally:
		THREAD_CONTEXT.is_abortable = False


def conditional_abort() -> None:
	# only the threads of a job may be aborted, a preview runs without a process
	if getattr(THREAD_CONTEXT, 'is_abortable', False) and (is_stopping() or is_pending()):
		raise ProcessStopped
