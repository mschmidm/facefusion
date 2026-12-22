import os
from concurrent.futures import ThreadPoolExecutor, wait
from html import escape
from math import ceil
from time import sleep, time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import gradio
from gradio_rangeslider import RangeSlider

from facefusion import process_manager, result_store, state_manager, translator
from facefusion.face_creator import get_static_faces
from facefusion.face_store import clear_faces
from facefusion.ffprobe import probe_video_entries
from facefusion.filesystem import has_audio, has_image, is_directory, is_file, is_image, is_video
from facefusion.types import FaceMaskType, VisionFrame
from facefusion.uis import choices as uis_choices, people_finder, photo_result, player, preview_timer, task_runner
from facefusion.uis.components.preview import create_preview_frame
from facefusion.uis.components.trim_frame import update_trim_frame
from facefusion.uis.types import Component, ComponentOptions, Task, TaskName, TaskProgress, TaskQuality
from facefusion.uis.ui_helper import suggest_output_directory, suggest_readable_output_path
from facefusion.vision import count_video_frame_total, detect_video_duration, detect_video_fps, is_vision_frame, read_static_image, read_static_images

TASK_NAME : TaskName = 'replace_face'
TASK_QUALITY : TaskQuality = 'balanced'
KEEP_EXPRESSION : bool = False
PREVIEW_VISION_FRAMES : Optional[Tuple[VisionFrame, VisionFrame]] = None
FACE_MASK_TYPES : List[FaceMaskType] = []
FACE_SWAPPER_PIXEL_BOOST : Optional[str] = None

TASK_RADIO : Optional[gradio.Radio] = None
TARGET_TITLE : Optional[gradio.HTML] = None
TARGET_FILE : Optional[gradio.File] = None
TARGET_NOTE : Optional[gradio.HTML] = None
SOURCE_GROUP : Optional[gradio.Column] = None
SOURCE_TITLE : Optional[gradio.HTML] = None
SOURCE_IMAGE : Optional[gradio.Image] = None
SOURCE_AUDIO : Optional[gradio.Audio] = None
SOURCE_NOTE : Optional[gradio.HTML] = None
PERSON_GROUP : Optional[gradio.Column] = None
PERSON_TITLE : Optional[gradio.HTML] = None
PERSON_NOTE : Optional[gradio.HTML] = None
PERSON_GALLERY : Optional[gradio.Gallery] = None
PERSON_BUTTON : Optional[gradio.Button] = None
OPTIONS_ACCORDION : Optional[gradio.Accordion] = None
QUALITY_RADIO : Optional[gradio.Radio] = None
EXPRESSION_CHECKBOX : Optional[gradio.Checkbox] = None
TRIM_SLIDER : Optional[RangeSlider] = None
EMPTY_HTML : Optional[gradio.HTML] = None
PREVIEW_GROUP : Optional[gradio.Column] = None
PREVIEW_NOTE : Optional[gradio.HTML] = None
PREVIEW_IMAGE : Optional[gradio.Image] = None
PREVIEW_COMPARE : Optional[gradio.ImageSlider] = None
MOMENT_SLIDER : Optional[gradio.Slider] = None
LIVE_GROUP : Optional[gradio.Column] = None
STATUS_HTML : Optional[gradio.HTML] = None
START_BUTTON : Optional[gradio.Button] = None
CANCEL_BUTTON : Optional[gradio.Button] = None
RESULT_GROUP : Optional[gradio.Column] = None
RESULT_NOTE : Optional[gradio.HTML] = None
RESULT_IMAGE : Optional[gradio.Image] = None
RESULT_VIDEO : Optional[gradio.Video] = None
RESULT_PLAYER : Optional[gradio.HTML] = None
DOWNLOAD_BUTTON : Optional[gradio.DownloadButton] = None
CONTINUE_BUTTON : Optional[gradio.Button] = None
RETRY_BUTTON : Optional[gradio.Button] = None
RESTART_BUTTON : Optional[gradio.Button] = None


def pre_check() -> bool:
	global FACE_MASK_TYPES, FACE_SWAPPER_PIXEL_BOOST

	FACE_MASK_TYPES = state_manager.get_item('face_mask_types')
	FACE_SWAPPER_PIXEL_BOOST = state_manager.get_item('face_swapper_pixel_boost')
	apply_task()
	return task_runner.prepare() == 'idle'


def render() -> gradio.Blocks:
	global TASK_RADIO, TARGET_TITLE, TARGET_FILE, TARGET_NOTE, SOURCE_GROUP, SOURCE_TITLE, SOURCE_IMAGE, SOURCE_AUDIO, SOURCE_NOTE
	global PERSON_GROUP, PERSON_TITLE, PERSON_NOTE, PERSON_GALLERY, PERSON_BUTTON, OPTIONS_ACCORDION, QUALITY_RADIO, EXPRESSION_CHECKBOX, TRIM_SLIDER
	global EMPTY_HTML, PREVIEW_GROUP, PREVIEW_NOTE, PREVIEW_IMAGE, PREVIEW_COMPARE, MOMENT_SLIDER, LIVE_GROUP, STATUS_HTML, START_BUTTON, CANCEL_BUTTON
	global RESULT_GROUP, RESULT_NOTE, RESULT_IMAGE, RESULT_VIDEO, RESULT_PLAYER, DOWNLOAD_BUTTON, CONTINUE_BUTTON, RETRY_BUTTON, RESTART_BUTTON

	with gradio.Blocks() as layout:
		with gradio.Column(elem_classes = 'simple'):
			gradio.HTML('<header><h1>' + get_text('title') + '</h1><p>' + get_text('subtitle') + '</p></header>')
			TASK_RADIO = gradio.Radio(
				label = get_text('title'),
				show_label = False,
				container = False,
				choices = [ (get_text('tasks.' + task_name + '.name'), task_name) for task_name in uis_choices.task_set ],
				value = TASK_NAME,
				elem_classes = 'simple-tasks'
			)
			with gradio.Row(elem_classes = 'simple-main'):
				with gradio.Column(scale = 2, min_width = 320, elem_classes = 'simple-steps'):
					with gradio.Column(elem_classes = 'simple-card'):
						TARGET_TITLE = gradio.HTML()
						TARGET_FILE = gradio.File(show_label = False, file_types = [ 'image', 'video' ], height = 130)
						TARGET_NOTE = gradio.HTML(visible = False)
					with gradio.Column(elem_classes = 'simple-card') as SOURCE_GROUP:
						SOURCE_TITLE = gradio.HTML()
						SOURCE_IMAGE = gradio.Image(show_label = False, type = 'filepath', image_mode = None, sources = [ 'upload' ], height = 190, show_download_button = False, show_fullscreen_button = False)
						SOURCE_AUDIO = gradio.Audio(show_label = False, type = 'filepath', sources = [ 'upload', 'microphone' ])
						SOURCE_NOTE = gradio.HTML()
					with gradio.Column(elem_classes = 'simple-card') as PERSON_GROUP:
						PERSON_TITLE = gradio.HTML()
						PERSON_NOTE = gradio.HTML()
						PERSON_GALLERY = gradio.Gallery(show_label = False, columns = 4, height = 'auto', object_fit = 'cover', allow_preview = False, interactive = False, elem_classes = 'simple-people')
						PERSON_BUTTON = gradio.Button(get_text('person_button'), size = 'sm', elem_classes = 'simple-link')
					with gradio.Accordion(get_text('options'), open = False, elem_classes = 'simple-card') as OPTIONS_ACCORDION:
						QUALITY_RADIO = gradio.Radio(
							label = get_text('quality'),
							choices = [ (get_text('qualities.' + task_quality), task_quality) for task_quality in uis_choices.task_quality_set ],
							value = TASK_QUALITY
						)
						EXPRESSION_CHECKBOX = gradio.Checkbox(label = get_text('expression'), info = get_text('expression_help'), value = KEEP_EXPRESSION)
						TRIM_SLIDER = RangeSlider(label = get_text('trim'), minimum = 0, maximum = 1, step = 0.1)
				with gradio.Column(scale = 3, min_width = 320, elem_classes = [ 'simple-card', 'simple-stage' ]):
					EMPTY_HTML = gradio.HTML()
					with gradio.Column(elem_classes = 'simple-preview') as PREVIEW_GROUP:
						PREVIEW_NOTE = gradio.HTML()
						PREVIEW_IMAGE = gradio.Image(visible = False, show_label = False, interactive = False, show_download_button = False, show_fullscreen_button = False, elem_classes = 'simple-media')
						PREVIEW_COMPARE = gradio.ImageSlider(visible = False, show_label = False, interactive = False, show_download_button = False, max_height = 520, slider_position = 10, elem_classes = 'simple-media')
						MOMENT_SLIDER = gradio.Slider(label = get_text('moment'), minimum = 0, maximum = 1, step = 0.1, value = 0)
					with gradio.Column(visible = False) as LIVE_GROUP:
						gradio.HTML(player.create_frame_player())
					with gradio.Column() as RESULT_GROUP:
						RESULT_NOTE = gradio.HTML()
						RESULT_IMAGE = gradio.Image(show_label = False, interactive = False, show_download_button = False, elem_classes = 'simple-media')
						RESULT_VIDEO = gradio.Video(show_label = False, interactive = False, show_download_button = False, elem_classes = 'simple-media')
						RESULT_PLAYER = gradio.HTML()
						DOWNLOAD_BUTTON = gradio.DownloadButton(get_text('download_button'), variant = 'primary')
						with gradio.Row():
							RETRY_BUTTON = gradio.Button(get_text('retry_button'), size = 'md')
							RESTART_BUTTON = gradio.Button(get_text('restart_button'), size = 'md')
						CONTINUE_BUTTON = gradio.Button(get_text('continue_button'), size = 'md')
					with gradio.Column(elem_classes = 'simple-action'):
						STATUS_HTML = gradio.HTML()
						START_BUTTON = gradio.Button(variant = 'primary')
						CANCEL_BUTTON = gradio.Button(get_text('cancel_button'), size = 'md')
	return layout


def listen() -> None:
	task_runner.listen()
	view = get_view_components()
	preview = [ PREVIEW_NOTE, PREVIEW_IMAGE, PREVIEW_COMPARE, START_BUTTON ]
	run_options : ComponentOptions =\
	{
		'show_progress': 'hidden',
		'concurrency_limit': None
	}

	gradio.context.Context.root_block.load(restore, outputs = view + [ PREVIEW_NOTE, PREVIEW_IMAGE, PREVIEW_COMPARE ], show_progress = 'hidden').then(highlight_person, outputs = PERSON_GALLERY, show_progress = 'hidden').then(watch, outputs = view, **run_options).then(search_people, outputs = view, show_progress = 'hidden').then(highlight_person, outputs = PERSON_GALLERY, show_progress = 'hidden').then(update_preview, inputs = MOMENT_SLIDER, outputs = preview, show_progress = 'hidden')

	for event in [ TASK_RADIO.input(update_task, inputs = [ TASK_RADIO, SOURCE_IMAGE, SOURCE_AUDIO ], outputs = view, show_progress = 'hidden'), QUALITY_RADIO.input(update_quality, inputs = [ QUALITY_RADIO, EXPRESSION_CHECKBOX ], outputs = view, show_progress = 'hidden'), EXPRESSION_CHECKBOX.input(update_quality, inputs = [ QUALITY_RADIO, EXPRESSION_CHECKBOX ], outputs = view, show_progress = 'hidden') ]:
		event.then(watch, outputs = view, **run_options).then(search_people, outputs = view, show_progress = 'hidden').then(highlight_person, outputs = PERSON_GALLERY, show_progress = 'hidden').then(update_preview, inputs = MOMENT_SLIDER, outputs = preview, show_progress = 'hidden')

	for event in\
	[
		TARGET_FILE.upload(update_target, inputs = TARGET_FILE, outputs = view, show_progress = 'hidden'),
		TARGET_FILE.clear(update_target, inputs = TARGET_FILE, outputs = view, show_progress = 'hidden'),
		RETRY_BUTTON.click(retry, outputs = view, show_progress = 'hidden'),
		CONTINUE_BUTTON.click(continue_with_result, outputs = view, show_progress = 'hidden'),
		RESTART_BUTTON.click(restart, outputs = view, show_progress = 'hidden')
	]:
		event.then(search_people, outputs = view, show_progress = 'hidden').then(highlight_person, outputs = PERSON_GALLERY, show_progress = 'hidden').then(update_preview, inputs = MOMENT_SLIDER, outputs = preview, show_progress = 'hidden')

	for event in\
	[
		SOURCE_IMAGE.upload(update_source, inputs = SOURCE_IMAGE, outputs = view, show_progress = 'hidden'),
		SOURCE_IMAGE.clear(update_source, inputs = SOURCE_IMAGE, outputs = view, show_progress = 'hidden'),
		SOURCE_AUDIO.input(update_source, inputs = SOURCE_AUDIO, outputs = view, show_progress = 'hidden'),
		SOURCE_AUDIO.clear(update_source, inputs = SOURCE_AUDIO, outputs = view, show_progress = 'hidden'),
		PERSON_GALLERY.select(update_person, outputs = [ PERSON_GALLERY, MOMENT_SLIDER ], show_progress = 'hidden'),
		PERSON_BUTTON.click(search_more_people, inputs = MOMENT_SLIDER, outputs = view).then(highlight_person, outputs = PERSON_GALLERY, show_progress = 'hidden')
	]:
		event.then(update_preview, inputs = MOMENT_SLIDER, outputs = preview, show_progress = 'hidden')

	MOMENT_SLIDER.input(update_preview, inputs = MOMENT_SLIDER, outputs = preview, show_progress = 'hidden', trigger_mode = 'always_last')
	TRIM_SLIDER.release(update_trim, inputs = TRIM_SLIDER)
	START_BUTTON.click(start, outputs = view, show_progress = 'hidden').then(watch, outputs = view, **run_options)
	CANCEL_BUTTON.click(cancel, outputs = STATUS_HTML, show_progress = 'hidden')


def run(ui : gradio.Blocks) -> None:
	app, _, _ = ui.launch(favicon_path = 'facefusion.ico', inbrowser = state_manager.get_item('open_browser'), prevent_thread_lock = True)
	player.register_routes(app)
	ui.block_thread()


def get_text(notation : str) -> str:
	return translator.get('uis.simple.' + notation)


def get_task() -> Task:
	return uis_choices.task_set.get(TASK_NAME)


def apply_task() -> None:
	processors = get_task().get('processors').copy()
	face_swapper_pixel_boost = FACE_SWAPPER_PIXEL_BOOST
	face_mask_types = FACE_MASK_TYPES.copy()

	if TASK_NAME == 'replace_face':
		quality_options = uis_choices.task_quality_set.get(TASK_QUALITY)
		face_swapper_pixel_boost = quality_options.get('face_swapper_pixel_boost') or FACE_SWAPPER_PIXEL_BOOST

		if KEEP_EXPRESSION:
			processors.append('expression_restorer')
		processors.extend(quality_options.get('processors'))
		if quality_options.get('face_occlusion') and 'occlusion' not in face_mask_types:
			face_mask_types.append('occlusion')

	state_manager.set_item('processors', processors)
	state_manager.set_item('face_swapper_pixel_boost', face_swapper_pixel_boost)
	state_manager.set_item('face_mask_types', face_mask_types)


def is_locked() -> bool:
	return task_runner.is_running() or task_runner.get_status() == 'done'


def get_view_components() -> List[Component]:
	return [ TASK_RADIO, TARGET_TITLE, TARGET_FILE, TARGET_NOTE, SOURCE_GROUP, SOURCE_TITLE, SOURCE_IMAGE, SOURCE_AUDIO, SOURCE_NOTE, PERSON_GROUP, PERSON_TITLE, PERSON_NOTE, PERSON_GALLERY, PERSON_BUTTON, OPTIONS_ACCORDION, QUALITY_RADIO, EXPRESSION_CHECKBOX, TRIM_SLIDER, EMPTY_HTML, PREVIEW_GROUP, MOMENT_SLIDER, LIVE_GROUP, STATUS_HTML, START_BUTTON, CANCEL_BUTTON, RESULT_GROUP, RESULT_NOTE, RESULT_IMAGE, RESULT_VIDEO, RESULT_PLAYER, DOWNLOAD_BUTTON, CONTINUE_BUTTON ]


def create_view() -> Dict[Component, Any]:
	task = get_task()
	task_text = 'tasks.' + TASK_NAME
	target_path = state_manager.get_item('target_path')
	is_done = task_runner.get_status() == 'done'
	is_live = has_live_view()
	source_issue = find_source_issue()
	status_text = create_status()
	people = people_finder.get_people()
	has_person_step = task.get('select_person') and bool(target_path) and (is_video(target_path) or not len(people) == 1)

	return\
	{
		TASK_RADIO: gradio.Radio(interactive = not is_locked()),
		TARGET_TITLE: create_step_title(1, get_text('target_title'), get_text('target_help')),
		TARGET_FILE: gradio.File(interactive = not is_locked()),
		SOURCE_GROUP: gradio.Column(visible = bool(task.get('source'))),
		SOURCE_TITLE: create_step_title(2, get_text(task_text + '.source_title'), get_text(task_text + '.source_help')) if task.get('source') else '',
		SOURCE_IMAGE: gradio.Image(visible = task.get('source') == 'image', interactive = not is_locked()),
		SOURCE_AUDIO: gradio.Audio(visible = task.get('source') == 'audio', interactive = not is_locked()),
		SOURCE_NOTE: gradio.HTML(create_note(source_issue, 'error') if source_issue else '', visible = bool(source_issue)),
		PERSON_GROUP: gradio.Column(visible = has_person_step),
		PERSON_TITLE: create_step_title(3, get_text(task_text + '.person_title')) if task.get('select_person') else '',
		PERSON_NOTE: gradio.HTML(create_person_note(), visible = not people),
		PERSON_GALLERY: gradio.Gallery(visible = bool(people)),
		PERSON_BUTTON: gradio.Button(visible = is_video(target_path) and people_finder.has_searched(), interactive = not is_locked()),
		OPTIONS_ACCORDION: gradio.Accordion(visible = TASK_NAME == 'replace_face' or is_video(target_path)),
		QUALITY_RADIO: gradio.Radio(visible = TASK_NAME == 'replace_face', interactive = not is_locked()),
		EXPRESSION_CHECKBOX: gradio.Checkbox(visible = TASK_NAME == 'replace_face', interactive = not is_locked()),
		TRIM_SLIDER: RangeSlider(visible = is_video(target_path), interactive = not is_locked()),
		EMPTY_HTML: gradio.HTML(create_empty_state(), visible = not target_path),
		PREVIEW_GROUP: gradio.Column(visible = bool(target_path) and not is_done and not is_live),
		LIVE_GROUP: gradio.Column(visible = is_live),
		MOMENT_SLIDER: gradio.Slider(visible = is_video(target_path), interactive = not is_locked()),
		STATUS_HTML: gradio.HTML(status_text, visible = bool(status_text)),
		START_BUTTON: create_start_button(),
		CANCEL_BUTTON: gradio.Button(visible = task_runner.get_status() == 'running'),
		RESULT_GROUP: gradio.Column(visible = is_done),
		CONTINUE_BUTTON: gradio.Button(visible = len(people) > 1)
	}


def create_start_button() -> gradio.Button:
	button_text = 'save_button' if is_image(state_manager.get_item('target_path')) else 'tasks.' + TASK_NAME + '.start_button'
	is_ready = find_missing_input() is None and (not has_photo_result() or photo_result.is_settled())
	return gradio.Button(get_text(button_text), visible = not is_locked(), interactive = is_ready)


def has_photo_result() -> bool:
	return is_image(state_manager.get_item('target_path')) and find_missing_input() is None


def create_step_title(number : int, title : str, help_text : str = '') -> str:
	return '<div class="simple-step"><span>' + str(number) + '</span><div><h2>' + title + '</h2><p>' + help_text + '</p></div></div>'


def create_note(text : str, kind : str = 'info') -> str:
	role = 'alert' if kind == 'error' else 'status'
	return '<p class="simple-note is-' + kind + '" role="' + role + '">' + escape(text) + '</p>'


def create_empty_state() -> str:
	return '<div class="simple-empty"><h2>' + get_text('empty_title') + '</h2><p>' + get_text('empty_help') + '</p></div>'


def create_person_note() -> str:
	if not people_finder.has_searched():
		return create_note(get_text('person_searching'))
	if not people_finder.get_people():
		return create_note(get_text('person_missing_video' if is_video(state_manager.get_item('target_path')) else 'person_missing_image'), 'error')
	return ''


def create_status() -> str:
	status = task_runner.get_status()

	if status == 'done':
		return ''
	if task_runner.is_running():
		return create_progress(task_runner.get_progress())
	if status in [ 'unprepared', 'cancelled', 'blocked', 'failed' ]:
		return create_note(get_text('statuses.' + status), 'info' if status == 'cancelled' else 'error')
	missing_input = find_missing_input()
	if missing_input:
		return create_note(get_text('missing.' + missing_input))
	return ''


def create_progress(progress : TaskProgress) -> str:
	stage = progress.get('stage')
	percent = int(progress.get('current') / progress.get('total') * 100) if progress.get('total') else 0
	is_measured = stage in [ translator.get('downloading'), translator.get('analysing'), translator.get('processing') ] and percent < 100
	text = get_text('stages.starting')
	detail = ''

	if task_runner.is_cancelling():
		text = get_text('stages.cancelling')
		is_measured = False
	elif stage == translator.get('downloading'):
		text = get_text('stages.downloading').format(size = max(1, round(progress.get('total') / 1024 / 1024)))
	elif stage == translator.get('analysing'):
		text = get_text('stages.analysing')
	elif stage == translator.get('processing'):
		text = get_text('stages.processing' if is_measured else 'stages.saving')

	if is_measured:
		detail = str(percent) + '%'
		if progress.get('seconds_left'):
			detail += ' · ' + format_seconds_left(progress.get('seconds_left'))
		elif stage == translator.get('processing'):
			detail += ' · ' + get_text('time_left_unknown')

	bar_attributes = 'aria-valuenow="' + str(percent) + '" style="--progress: ' + str(percent) + '%"' if is_measured else 'data-busy'
	return '<div class="simple-progress"><p><b>' + text + '</b><span>' + detail + '</span></p><div role="progressbar" aria-label="' + text + '" aria-valuemin="0" aria-valuemax="100" ' + bar_attributes + '></div></div>'


def format_seconds_left(seconds_left : float) -> str:
	if seconds_left < 60:
		return get_text('time_left_short')
	if seconds_left < 5400:
		return get_text('time_left_minutes').format(minutes = round(seconds_left / 60 + 0.5))
	return get_text('time_left_hours').format(hours = round(seconds_left / 3600, 1))


def find_source_issue() -> Optional[str]:
	source_paths = state_manager.get_item('source_paths')

	if source_paths and get_task().get('source') == 'image':
		if not has_image(source_paths):
			return get_text('source_unsupported')
		if not get_static_faces(read_static_images(source_paths)):
			return get_text('source_without_face')
	if source_paths and get_task().get('source') == 'audio' and not has_audio(source_paths):
		return get_text('source_unsupported')
	return None


def find_missing_input() -> Optional[str]:
	task = get_task()

	if not state_manager.get_item('target_path'):
		return 'target'
	if task.get('source') and (not state_manager.get_item('source_paths') or find_source_issue()):
		return 'source_' + task.get('source')
	if task.get('select_person') and not people_finder.get_people():
		return 'person'
	return None


def set_source(source_path : Optional[str]) -> None:
	state_manager.set_item('source_paths', [ source_path ] if source_path else None)


def is_readable(target_path : Optional[str]) -> bool:
	if is_video(target_path):
		return bool(probe_video_entries(target_path, [ 'width' ]))
	return is_vision_frame(read_static_image(target_path))


def set_target(target_path : Optional[str]) -> None:
	global PREVIEW_VISION_FRAMES

	PREVIEW_VISION_FRAMES = None
	photo_result.clear()
	is_supported = is_readable(target_path)

	clear_faces()
	people_finder.clear_people()
	state_manager.set_item('target_path', target_path if is_supported else None)
	state_manager.set_item('output_video_fps', detect_video_fps(target_path) if is_supported and is_video(target_path) else None)
	state_manager.set_item('trim_frame_start', None)
	state_manager.set_item('trim_frame_end', None)
	state_manager.set_item('reference_frame_number', 0)
	state_manager.set_item('reference_face_position', 0)


def create_target_view() -> Dict[Component, Any]:
	target_path = state_manager.get_item('target_path')
	view = create_view()
	view[TARGET_FILE] = gradio.File(value = target_path, interactive = not is_locked())

	if is_video(target_path):
		duration = round(detect_video_duration(target_path), 1)
		video_fps = detect_video_fps(target_path)
		trim_start = (state_manager.get_item('trim_frame_start') or 0) / video_fps
		trim_end = (state_manager.get_item('trim_frame_end') or count_video_frame_total(target_path)) / video_fps
		view[MOMENT_SLIDER] = gradio.Slider(value = get_person_moment(), maximum = duration, visible = True, interactive = not is_locked())
		view[TRIM_SLIDER] = RangeSlider(value = (round(trim_start, 1), round(trim_end, 1)), maximum = duration, visible = True, interactive = not is_locked())
	return view


def create_people_view() -> Dict[Component, Any]:
	people = people_finder.get_people()
	view = create_target_view()

	if people:
		gallery = [ (person.get('vision_frame'), get_text('person').format(number = index + 1)) for index, person in enumerate(people) ]
		if len(people) > 1:
			gallery.append((people_finder.create_group_frame(), get_text('everyone')))
		view[PERSON_GALLERY] = gradio.Gallery(value = gallery, visible = True)
	return view


def get_person_moment() -> float:
	target_path = state_manager.get_item('target_path')

	if is_video(target_path):
		return round(state_manager.get_item('reference_frame_number') / detect_video_fps(target_path), 1)
	return 0


def create_result_view() -> Dict[Component, Any]:
	output_path = task_runner.get_output_path()
	view = create_view()

	if task_runner.get_status() == 'done':
		has_player = player.is_playable(output_path)
		view[RESULT_NOTE] = '<div class="simple-result"><h2>' + get_text('done') + '</h2><p>' + get_text('saved').format(output_path = escape(output_path)) + '</p></div>'
		view[RESULT_IMAGE] = gradio.Image(value = output_path if is_image(output_path) else None, visible = is_image(output_path))
		view[RESULT_VIDEO] = gradio.Video(value = output_path if is_video(output_path) and not has_player else None, visible = is_video(output_path) and not has_player)
		view[RESULT_PLAYER] = gradio.HTML(player.create_video_player() if has_player else '', visible = has_player)
		view[DOWNLOAD_BUTTON] = gradio.DownloadButton(value = output_path)
	return view


def restore() -> Dict[Component, Any]:
	source_paths = state_manager.get_item('source_paths') or []
	view = create_people_view()

	view[TASK_RADIO] = gradio.Radio(value = TASK_NAME, interactive = not is_locked())
	view[QUALITY_RADIO] = gradio.Radio(value = TASK_QUALITY, visible = TASK_NAME == 'replace_face', interactive = not is_locked())
	view[EXPRESSION_CHECKBOX] = gradio.Checkbox(value = KEEP_EXPRESSION, visible = TASK_NAME == 'replace_face', interactive = not is_locked())
	if has_image(source_paths):
		view[SOURCE_IMAGE] = gradio.Image(value = source_paths[0], visible = get_task().get('source') == 'image')
	if has_audio(source_paths):
		view[SOURCE_AUDIO] = gradio.Audio(value = source_paths[0], visible = get_task().get('source') == 'audio')
	view.update(create_preview_view())
	return view


def highlight_person() -> gradio.Gallery:
	return gradio.Gallery(selected_index = people_finder.get_selected_index())


def update_task(task_name : TaskName, source_image_path : Optional[str], source_audio_path : Optional[str]) -> Dict[Component, Any]:
	global TASK_NAME

	if not task_runner.is_running():
		TASK_NAME = task_name
		source_paths = state_manager.get_item('source_paths')

		if get_task().get('source') == 'image' and not has_image(source_paths):
			set_source(source_image_path)
		if get_task().get('source') == 'audio' and not has_audio(source_paths):
			set_source(source_audio_path)
		if not get_task().get('source'):
			set_source(None)
		apply_task()
		people_finder.select_person(0)
		task_runner.start_prepare()
	return create_view()


def update_quality(task_quality : TaskQuality, keep_expression : bool) -> Dict[Component, Any]:
	global TASK_QUALITY, KEEP_EXPRESSION

	if not task_runner.is_running():
		TASK_QUALITY = task_quality
		KEEP_EXPRESSION = keep_expression
		apply_task()
		task_runner.start_prepare()
	return create_view()


def update_target(target_path : Optional[str]) -> Dict[Component, Any]:
	if not task_runner.is_running():
		task_runner.reset()
		set_target(target_path)

	is_rejected = bool(target_path) and not state_manager.get_item('target_path')
	view = create_target_view()
	view[TARGET_NOTE] = gradio.HTML(create_note(get_text('target_unsupported'), 'error'), visible = is_rejected)
	return view


def update_source(source_path : Optional[str]) -> Dict[Component, Any]:
	if not task_runner.is_running():
		task_runner.reset()
		set_source(source_path)
	return create_view()


def search_people() -> Dict[Component, Any]:
	target_path = state_manager.get_item('target_path')

	if target_path and get_task().get('select_person') and not people_finder.has_searched() and not task_runner.is_running():
		people_finder.find_people(target_path)
		people_finder.select_person(0)
	if not get_task().get('select_person'):
		state_manager.set_item('face_selector_mode', 'many')
	return create_people_view()


def search_more_people(moment : float) -> Dict[Component, Any]:
	if not task_runner.is_running():
		people_total = len(people_finder.get_people())
		person_index = people_finder.get_selected_index()
		people_finder.find_more_people(state_manager.get_item('target_path'), convert_to_frame_number(moment))

		if len(people_finder.get_people()) > people_total:
			people_finder.select_person(people_total)
		else:
			people_finder.select_person(person_index)
			gradio.Info(get_text('person_not_added'))
	return create_people_view()


def update_person(event : gradio.SelectData) -> Tuple[gradio.Gallery, gradio.Slider]:
	if not is_locked():
		people_finder.select_person(event.index)
	return highlight_person(), gradio.Slider(value = get_person_moment())


def update_trim(trim_range : Tuple[float, float]) -> None:
	if not task_runner.is_running() and is_video(state_manager.get_item('target_path')):
		trim_start, trim_end = trim_range
		update_trim_frame((convert_to_frame_number(trim_start), convert_to_frame_number(trim_end, True)))


def convert_to_frame_number(moment : float, is_end : bool = False) -> int:
	target_path = state_manager.get_item('target_path')

	if is_video(target_path):
		frame_total = count_video_frame_total(target_path)
		if is_end and moment >= round(detect_video_duration(target_path), 1):
			return frame_total
		return min(round(moment * detect_video_fps(target_path)), frame_total if is_end else frame_total - 1)
	return 0


def create_preview_view() -> Dict[Component, Any]:
	is_ready = find_missing_input() is None

	if PREVIEW_VISION_FRAMES and state_manager.get_item('target_path'):
		return\
		{
			PREVIEW_NOTE: gradio.HTML(create_note(get_text('preview_compare')), visible = is_ready),
			PREVIEW_IMAGE: gradio.Image(value = PREVIEW_VISION_FRAMES[0], visible = not is_ready),
			PREVIEW_COMPARE: gradio.ImageSlider(value = PREVIEW_VISION_FRAMES, visible = is_ready),
			START_BUTTON: create_start_button()
		}
	return\
	{
		PREVIEW_NOTE: gradio.HTML(visible = False),
		PREVIEW_IMAGE: gradio.Image(value = None, visible = False),
		PREVIEW_COMPARE: gradio.ImageSlider(value = None, visible = False),
		START_BUTTON: create_start_button()
	}


def create_loading_note(text : str, seconds_passed : float, seconds_left : Optional[float]) -> str:
	if seconds_left:
		text += ' ' + get_text('preview_seconds_left').format(seconds = ceil(seconds_left))
	elif seconds_left == 0:
		text += ' ' + get_text('preview_overdue')
	# the timer role keeps screen readers from announcing every second, the passed time keeps the spinner turning evenly
	return '<p class="simple-note is-loading" role="timer" style="--seconds-passed: ' + str(round(seconds_passed, 2)) + '">' + escape(text) + '</p>'


def create_loading_view(seconds_passed : float, seconds_left : Optional[float]) -> Dict[Component, Any]:
	if PREVIEW_VISION_FRAMES:
		return\
		{
			PREVIEW_NOTE: gradio.HTML(create_loading_note(get_text('preview_updating'), seconds_passed, seconds_left), visible = True),
			START_BUTTON: create_start_button()
		}
	return\
	{
		PREVIEW_NOTE: gradio.HTML('<div class="simple-empty">' + create_loading_note(get_text('preview_loading'), seconds_passed, seconds_left) + '</div>', visible = True),
		PREVIEW_IMAGE: gradio.Image(visible = False),
		PREVIEW_COMPARE: gradio.ImageSlider(visible = False),
		START_BUTTON: create_start_button()
	}


def create_preview_frames(moment : float) -> Optional[Tuple[VisionFrame, VisionFrame]]:
	while process_manager.is_checking():
		sleep(0.5)

	# a photo is processed once in full quality, so saving it does not repeat the work
	if has_photo_result():
		return photo_result.create()

	photo_result.clear()
	preview_vision_frame = create_preview_frame('frame-by-frame', uis_choices.preview_resolutions[-1], convert_to_frame_number(moment))

	if is_vision_frame(preview_vision_frame):
		center = preview_vision_frame.shape[1] // 2
		return preview_vision_frame[:, :center], preview_vision_frame[:, center:]
	return None


def update_preview(moment : float) -> Iterator[Dict[Component, Any]]:
	global PREVIEW_VISION_FRAMES

	if not is_locked() and not (has_photo_result() and photo_result.is_settled()):
		# a preview without all inputs skips work, so it must not count for the complete one
		timer_key = preview_timer.create_key() + str(find_missing_input())
		start_time = time()

		with ThreadPoolExecutor(max_workers = 1) as executor:
			future = executor.submit(create_preview_frames, moment)

			while state_manager.get_item('target_path') and not future.done():
				seconds_passed = time() - start_time
				yield create_loading_view(seconds_passed, preview_timer.estimate_seconds_left(timer_key, seconds_passed))
				wait([ future ], timeout = 1)

			PREVIEW_VISION_FRAMES = future.result()

		if PREVIEW_VISION_FRAMES:
			preview_timer.add_duration(timer_key, time() - start_time)
	yield create_preview_view()


def has_live_view() -> bool:
	return task_runner.get_status() == 'running' and bool(result_store.get_frame_numbers())


def start() -> Dict[Component, Any]:
	output_path = state_manager.get_item('output_path') or suggest_output_directory()

	if find_missing_input() is None:
		if is_file(output_path):
			output_path = os.path.dirname(output_path)
		if is_directory(output_path):
			output_path = suggest_readable_output_path(output_path, state_manager.get_item('target_path'), get_task().get('output_suffix'))
		result_path = photo_result.get_path()

		if result_path:
			task_runner.save_result(result_path, output_path)
		else:
			task_runner.start_job(output_path)
	return create_view()


def watch() -> Iterator[Dict[Component, Any]]:
	yield create_view()

	while task_runner.is_running():
		task_runner.enforce_cancel()
		yield\
		{
			STATUS_HTML: create_status(),
			PREVIEW_GROUP: gradio.Column(visible = bool(state_manager.get_item('target_path')) and not has_live_view()),
			LIVE_GROUP: gradio.Column(visible = has_live_view())
		}
		sleep(0.5)

	yield create_result_view()


def cancel() -> str:
	task_runner.cancel()
	return create_status()


def retry() -> Dict[Component, Any]:
	task_runner.reset()
	return create_view()


def continue_with_result() -> Dict[Component, Any]:
	return update_target(task_runner.get_output_path())


def restart() -> Dict[Component, Any]:
	return update_target(None)
