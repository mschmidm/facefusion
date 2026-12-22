from statistics import mean
from typing import Dict, List, Optional

from facefusion import state_manager

DURATION_SET : Dict[str, List[float]] = {}


def create_key() -> str:
	return str([ state_manager.get_item(key) for key in [ 'processors', 'face_swapper_pixel_boost', 'face_mask_types' ] ]) #type:ignore[arg-type]


def add_duration(key : str, duration : float) -> None:
	# the speed of the computer varies, so only the latest previews count
	DURATION_SET[key] = (DURATION_SET.get(key, []) + [ duration ])[-3:]


def estimate_seconds_left(key : str, seconds_passed : float) -> Optional[float]:
	if key in DURATION_SET:
		return max(0, mean(DURATION_SET.get(key)) - seconds_passed)
	return None
