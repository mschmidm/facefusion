from typing import List, Optional

import cv2
import numpy

from facefusion import state_manager
from facefusion.face_creator import get_static_faces
from facefusion.face_selector import compare_faces, get_bounding_box_area, sort_and_filter_faces
from facefusion.filesystem import is_image, is_video
from facefusion.types import Face, VisionFrame
from facefusion.uis.components.preview import extract_crop_frame
from facefusion.uis.types import Person
from facefusion.vision import count_video_frame_total, fit_cover_frame, is_vision_frame, read_static_image, read_video_frame

SAMPLE_TOTAL = 12
PEOPLE : List[Person] = []
SEARCHED_PATH : Optional[str] = None


def get_people() -> List[Person]:
	return PEOPLE if has_searched() else []


def has_searched() -> bool:
	return bool(SEARCHED_PATH) and SEARCHED_PATH == state_manager.get_item('target_path')


def clear_people() -> None:
	set_people(None, [])


def set_people(target_path : Optional[str], people : List[Person]) -> None:
	global PEOPLE, SEARCHED_PATH

	PEOPLE = people
	SEARCHED_PATH = target_path


def find_people(target_path : str) -> None:
	people : List[Person] = []

	for frame_number in sample_frame_numbers(target_path):
		collect_people(people, target_path, frame_number)
	set_people(target_path, sorted(people, key = lambda person: person.get('count'), reverse = True))


def find_more_people(target_path : str, frame_number : int) -> None:
	people = get_people().copy()
	collect_people(people, target_path, frame_number)
	set_people(target_path, people)


def sample_frame_numbers(target_path : str) -> List[int]:
	if is_video(target_path):
		frame_total = count_video_frame_total(target_path)
		sample_total = min(SAMPLE_TOTAL, frame_total)
		return [ int((index + 0.5) * frame_total / sample_total) for index in range(sample_total) ]
	return [ 0 ]


def collect_people(people : List[Person], target_path : str, frame_number : int) -> None:
	vision_frame = read_target_frame(target_path, frame_number)

	if is_vision_frame(vision_frame):
		for position, face in enumerate(sort_and_filter_faces([], get_static_faces([ vision_frame ]))):
			crop_vision_frame = extract_crop_frame(vision_frame, face)
			match_person = find_person(people, face)

			if is_vision_frame(crop_vision_frame):
				crop_vision_frame = cv2.cvtColor(fit_cover_frame(crop_vision_frame, (192, 192)), cv2.COLOR_BGR2RGB)
				person : Person =\
				{
					'face': face,
					'count': 1,
					'frame_number': frame_number,
					'position': position,
					'vision_frame': crop_vision_frame
				}

				if match_person:
					person['count'] += match_person.get('count')
					match_person['count'] = person.get('count')

					if get_bounding_box_area(face) > get_bounding_box_area(match_person.get('face')):
						match_person.update(person)
				else:
					people.append(person)


def find_person(people : List[Person], face : Face) -> Optional[Person]:
	for person in people:
		if compare_faces(face, person.get('face'), state_manager.get_item('reference_face_distance')):
			return person
	return None


def read_target_frame(target_path : str, frame_number : int) -> Optional[VisionFrame]:
	if is_image(target_path):
		return read_static_image(target_path)
	return read_video_frame(target_path, frame_number)


def select_person(index : int) -> None:
	people = get_people()

	if index < len(people):
		state_manager.set_item('face_selector_mode', 'reference')
		state_manager.set_item('reference_frame_number', people[index].get('frame_number'))
		state_manager.set_item('reference_face_position', people[index].get('position'))
	else:
		state_manager.set_item('face_selector_mode', 'many')


def get_selected_index() -> int:
	people = get_people()

	if state_manager.get_item('face_selector_mode') == 'reference':
		for index, person in enumerate(people):
			if person.get('frame_number') == state_manager.get_item('reference_frame_number') and person.get('position') == state_manager.get_item('reference_face_position'):
				return index
	return len(people)


def create_group_frame() -> VisionFrame:
	return numpy.hstack([ fit_cover_frame(person.get('vision_frame'), (96, 192)) for person in get_people()[:2] ])
