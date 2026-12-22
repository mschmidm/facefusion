import uuid
from html import escape
from typing import Any, Dict, Literal, Tuple

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse

from facefusion import result_store, state_manager, translator
from facefusion.ffprobe import probe_video_entries
from facefusion.filesystem import get_file_extension, is_video
from facefusion.uis import task_runner
from facefusion.vision import detect_video_duration, detect_video_fps, restrict_trim_frame


def register_routes(app : FastAPI) -> None:
	app.add_api_route('/player/state', get_state)
	app.add_api_route('/player/frame/{frame_number}/{side}', get_frame)
	app.add_api_route('/player/video/{side}', get_video)


def get_trim_range() -> Tuple[int, int]:
	return restrict_trim_frame(state_manager.get_item('target_path'), state_manager.get_item('trim_frame_start'), state_manager.get_item('trim_frame_end'))


def get_state() -> Dict[str, Any]:
	target_path = state_manager.get_item('target_path')
	frame_numbers = result_store.get_frame_numbers()

	if frame_numbers and is_video(target_path):
		trim_frame_start, trim_frame_end = get_trim_range()
		return\
		{
			'id': result_store.get_id(),
			'fps': detect_video_fps(target_path),
			'frame_start': trim_frame_start,
			'frame_end': trim_frame_end,
			'frame_numbers': frame_numbers
		}
	return { 'id': None, 'frame_numbers': [] }


def get_frame(frame_number : int, side : Literal['before', 'after']) -> Response:
	images = result_store.get_images(frame_number)

	if images:
		before_image, after_image = images
		return Response(before_image if side == 'before' else after_image, media_type = 'image/jpeg', headers = { 'Cache-Control': 'no-store' })
	return Response(status_code = 404)


def get_video(side : Literal['before', 'after']) -> Response:
	video_path = state_manager.get_item('target_path') if side == 'before' else task_runner.get_output_path()

	if task_runner.get_status() == 'done' and is_video(video_path):
		# browsers refuse the quicktime type although they can play the content
		media_type = 'video/mp4' if get_file_extension(video_path) == '.mov' else None
		return FileResponse(video_path, media_type = media_type, headers = { 'Cache-Control': 'no-store' })
	return Response(status_code = 404)


def is_playable(video_path : str) -> bool:
	if is_video(video_path) and get_file_extension(video_path) in [ '.m4v', '.mov', '.mp4', '.webm' ]:
		return probe_video_entries(video_path, [ 'codec_name' ]).get('codec_name') in [ 'av1', 'h264', 'vp8', 'vp9' ]
	return False


def get_picture_duration(video_path : str) -> float:
	duration = probe_video_entries(video_path, [ 'duration' ]).get('duration')

	# webm files do not know the duration of a single stream
	if duration and not duration == 'N/A':
		return float(duration)
	return detect_video_duration(video_path)


def create_frame_player() -> str:
	return create_player('data-mode="frames"')


def create_video_player() -> str:
	trim_frame_start, _ = get_trim_range()
	target_path = state_manager.get_item('target_path')
	video_fps = detect_video_fps(target_path)
	offset = trim_frame_start / video_fps
	# the sound can be longer than the picture, so the loop ends with the last frame that both videos have
	end = min(get_picture_duration(target_path) - offset, get_picture_duration(task_runner.get_output_path())) - 1 / video_fps
	# the id keeps browsers from reusing an earlier result
	return create_player('data-mode="video" data-offset="' + str(offset) + '" data-end="' + str(end) + '" data-id="' + uuid.uuid4().hex + '"')


def create_player(attributes : str) -> str:
	text_set = { key: escape(translator.get('uis.simple.player.' + key)) for key in [ 'note', 'compare', 'position', 'play', 'pause', 'sound_on', 'sound_off', 'newest', 'loop' ] }
	return '''
	<div class="simple-player" {attributes} data-note="{note}" data-play="{play}" data-pause="{pause}" data-sound-on="{sound_on}" data-sound-off="{sound_off}" data-newest="{newest}" data-loop="{loop}">
		<p class="simple-note is-info"></p>
		<div class="simple-player-stage">
			<canvas width="16" height="9"></canvas>
			<i class="simple-player-handle"></i>
			<input class="simple-player-compare" type="range" min="0" max="100" step="0.5" value="50" aria-label="{compare}">
		</div>
		<div class="simple-player-controls">
			<button class="simple-player-play" type="button">{pause}</button>
			<input class="simple-player-position" type="range" min="0" max="1" step="any" value="0" aria-label="{position}">
			<button class="simple-player-sound" type="button">{sound_on}</button>
			<button class="simple-player-newest" type="button">{newest}</button>
		</div>
	</div>'''.format(attributes = attributes, **text_set)
