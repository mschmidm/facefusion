from typing import Dict, List

from facefusion.types import Color, WebcamMode
from facefusion.uis.types import JobManagerAction, JobRunnerAction, PreviewMode, Task, TaskName, TaskQuality, TaskQualityOptions

job_manager_actions : List[JobManagerAction] = [ 'job-create', 'job-submit', 'job-delete', 'job-add-step', 'job-remix-step', 'job-insert-step', 'job-remove-step' ]
job_runner_actions : List[JobRunnerAction] = [ 'job-run', 'job-run-all', 'job-retry', 'job-retry-all' ]

preview_modes : List[PreviewMode] = [ 'default', 'frame-by-frame', 'face-by-face' ]
preview_resolutions : List[str] = [ '512x512', '768x768', '1024x1024' ]

webcam_modes : List[WebcamMode] = [ 'inline', 'udp', 'v4l2' ]
webcam_resolutions : List[str] = [ '320x240', '640x480', '800x600', '1024x768', '1280x720', '1280x960', '1920x1080' ]

background_remover_fill_colors : Dict[str, Color] =\
{
	'red' : (255, 0, 0, 255),
	'green' : (0, 255, 0, 255),
	'blue' : (0, 0, 255, 255),
	'black' : (0, 0, 0, 255),
	'white' : (255, 255, 255, 255),
	'alpha' : (0, 0, 0, 0)
}

task_quality_set : Dict[TaskQuality, TaskQualityOptions] =\
{
	'fast':
	{
		'processors': [],
		'face_swapper_pixel_boost': None,
		'face_occlusion': False
	},
	'balanced':
	{
		'processors': [ 'face_enhancer' ],
		'face_swapper_pixel_boost': None,
		'face_occlusion': True
	},
	'natural':
	{
		'processors': [],
		'face_swapper_pixel_boost': '1024x1024',
		'face_occlusion': True
	}
}
task_set : Dict[TaskName, Task] =\
{
	'replace_face':
	{
		'processors': [ 'face_swapper' ],
		'source': 'image',
		'select_person': True,
		'output_suffix': 'replaced'
	},
	'sharpen_faces':
	{
		'processors': [ 'face_enhancer' ],
		'source': None,
		'select_person': False,
		'output_suffix': 'sharpened'
	},
	'sync_lips':
	{
		'processors': [ 'lip_syncer' ],
		'source': 'audio',
		'select_person': True,
		'output_suffix': 'lip-synced'
	},
	'add_color':
	{
		'processors': [ 'frame_colorizer' ],
		'source': None,
		'select_person': False,
		'output_suffix': 'colorized'
	}
}
