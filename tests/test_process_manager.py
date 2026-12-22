from facefusion.process_manager import abort_on_stop, conditional_abort, end, is_pending, is_processing, is_stopping, set_process_state, start, stop


def test_start() -> None:
	set_process_state('pending')
	start()

	assert is_processing()


def test_stop() -> None:
	set_process_state('processing')
	stop()

	assert is_stopping()


def test_end() -> None:
	set_process_state('processing')
	end()

	assert is_pending()


def test_abort_on_stop() -> None:
	steps = []

	start()

	with abort_on_stop():
		conditional_abort()
		steps.append('processing')
		stop()
		conditional_abort()
		steps.append('stopping')

	# a preview without a running process must not be aborted
	end()
	conditional_abort()

	assert steps == [ 'processing' ]
