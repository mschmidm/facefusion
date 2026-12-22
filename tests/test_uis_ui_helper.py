import os

from facefusion.uis.ui_helper import suggest_readable_output_path
from .helper import get_test_output_file, get_test_outputs_directory, prepare_test_output_directory


def test_suggest_readable_output_path() -> None:
	prepare_test_output_directory()

	for output_name in [ 'my.holiday-replaced.mp4', 'my.holiday-replaced-2.mp4', 'my.holiday-replaced-3.mp4' ]:
		output_path = suggest_readable_output_path(get_test_outputs_directory(), os.path.join('videos', 'my.holiday.MP4'), 'replaced')

		assert output_path == get_test_output_file(output_name)

		open(output_path, 'w').close()
