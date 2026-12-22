import cv2
import numpy
import pytest

from facefusion import face_classifier, face_detector, face_landmarker, face_recognizer, state_manager
from facefusion.args import apply_args
from facefusion.download import conditional_download
from facefusion.face_creator import get_static_faces
from facefusion.face_selector import select_faces
from facefusion.face_store import clear_faces
from facefusion.program import create_program
from facefusion.uis import people_finder
from facefusion.vision import read_static_image, read_video_frame
from .helper import get_test_example_file, get_test_examples_directory


@pytest.fixture(scope = 'module', autouse = True)
def before_all() -> None:
	conditional_download(get_test_examples_directory(),
	[
		'https://github.com/facefusion/facefusion-assets/releases/download/examples-3.0.0/source.jpg',
		'https://github.com/facefusion/facefusion-assets/releases/download/examples-3.0.0/target-240p.mp4'
	])
	apply_args(vars(create_program().parse_args([ 'headless-run' ])), state_manager.init_item)

	for common_module in [ face_classifier, face_detector, face_landmarker, face_recognizer ]:
		common_module.pre_check()

	target_vision_frame = cv2.resize(read_video_frame(get_test_example_file('target-240p.mp4'), 0), None, fx = 2, fy = 2)
	source_vision_frame = cv2.resize(read_static_image(get_test_example_file('source.jpg')), (target_vision_frame.shape[0], target_vision_frame.shape[0]))
	cv2.imwrite(get_test_example_file('two-people.jpg'), numpy.hstack((target_vision_frame, source_vision_frame)))
	cv2.imwrite(get_test_example_file('no-people.jpg'), numpy.full((256, 256, 3), 127, dtype = numpy.uint8))


@pytest.fixture(scope = 'function', autouse = True)
def before_each() -> None:
	clear_faces()
	people_finder.clear_people()


def test_find_people_in_video() -> None:
	state_manager.init_item('target_path', get_test_example_file('target-240p.mp4'))

	assert people_finder.has_searched() is False

	people_finder.find_people(get_test_example_file('target-240p.mp4'))

	assert people_finder.has_searched() is True
	assert len(people_finder.get_people()) == 1
	assert people_finder.get_people()[0].get('count') > 1


def test_find_people_in_image() -> None:
	state_manager.init_item('target_path', get_test_example_file('no-people.jpg'))
	people_finder.find_people(get_test_example_file('no-people.jpg'))

	assert people_finder.has_searched() is True
	assert people_finder.get_people() == []


def test_find_people_of_replaced_target() -> None:
	state_manager.init_item('target_path', get_test_example_file('no-people.jpg'))
	people_finder.find_people(get_test_example_file('two-people.jpg'))

	assert people_finder.has_searched() is False
	assert people_finder.get_people() == []


def test_select_person() -> None:
	state_manager.init_item('target_path', get_test_example_file('two-people.jpg'))
	target_vision_frame = read_static_image(get_test_example_file('two-people.jpg'))
	people_finder.find_people(get_test_example_file('two-people.jpg'))

	assert len(people_finder.get_people()) == 2

	for index, person in enumerate(people_finder.get_people()):
		people_finder.select_person(index)
		state_manager.sync_state()
		selected_faces = select_faces(target_vision_frame, [], [ target_vision_frame ])

		assert people_finder.get_selected_index() == index
		assert len(selected_faces) == 1
		assert numpy.array_equal(selected_faces[0].bounding_box, person.get('face').bounding_box)

	people_finder.select_person(2)
	state_manager.sync_state()

	assert people_finder.get_selected_index() == 2
	assert len(select_faces(target_vision_frame, [], [ target_vision_frame ])) == len(get_static_faces([ target_vision_frame ])) == 2


def test_find_more_people() -> None:
	target_path = get_test_example_file('target-240p.mp4')
	state_manager.init_item('target_path', target_path)
	people_finder.set_people(target_path, [])
	people_finder.find_more_people(target_path, 0)

	assert len(people_finder.get_people()) == 1
	assert people_finder.get_people()[0].get('count') == 1

	people_finder.find_more_people(target_path, 100)

	assert len(people_finder.get_people()) == 1
	assert people_finder.get_people()[0].get('count') == 2


def test_sample_frame_numbers() -> None:
	frame_numbers = people_finder.sample_frame_numbers(get_test_example_file('target-240p.mp4'))

	assert len(set(frame_numbers)) == 12
	assert frame_numbers[0] < 270 / 12
	assert 270 - 270 / 12 < frame_numbers[-1] < 270
