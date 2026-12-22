(() =>
{
	const SIDES = [ 'before', 'after' ];
	const POLL_INTERVAL = 700;
	const LOAD_LIMIT = 6;
	const DRIFT_LIMIT = 0.15;

	const isVisible = (element) => element.offsetParent !== null;

	const loadImage = async (path) =>
	{
		const image = new Image();
		image.src = path;
		await image.decode();
		return image;
	};

	// A source provides the pictures of a player:
	// play(), pause(), seek(position), refresh() and read(time) -> { before, after, width, height, position, start, end } or null

	// the finished frames of a video that is still being created
	const createFrameSource = (element) =>
	{
		const note = element.querySelector('.simple-note');
		const newest = element.querySelector('.simple-player-newest');
		const frames = new Map();
		const loading = new Set();
		let state = {};
		let numbers = [];
		let isPlaying = false;
		let isFollowing = true;
		let position = 0;
		let lastTime = 0;

		const setFollowing = (value) =>
		{
			isFollowing = value;
			element.classList.toggle('is-following', value);
			newest.textContent = value ? element.dataset.loop : element.dataset.newest;
		};

		newest.addEventListener('click', () => setFollowing(!isFollowing));
		setFollowing(isFollowing);

		const loadFrame = async (number) =>
		{
			const { id } = state;
			loading.add(number);

			try
			{
				const images = await Promise.all(SIDES.map((side) => loadImage(`player/frame/${number}/${side}?id=${id}`)));

				if (id === state.id)
				{
					frames.set(number, images);
					numbers = [ ...frames.keys() ].sort((a, b) => a - b);
				}
			}
			finally
			{
				loading.delete(number);
			}
			loadFrames();
		};

		const loadFrames = () =>
		{
			const missing = state.frame_numbers.filter((number) => !frames.has(number) && !loading.has(number));
			// the next refresh repeats what could not be loaded
			missing.slice(0, LOAD_LIMIT - loading.size).forEach((number) => loadFrame(number).catch(() => {}));
		};

		const updateNote = (number, end) =>
		{
			const seconds =
			{
				finished: (end + 1 - state.frame_start) / state.fps,
				total: (state.frame_end - state.frame_start) / state.fps,
				moment: number / state.fps
			};
			note.textContent = element.dataset.note.replace(/\{(\w+)\}/g, (_, key) => seconds[key].toFixed(1));
		};

		return {
			play: () => isPlaying = true,
			pause: () => isPlaying = false,
			seek: (value) => position = value,
			refresh: async () =>
			{
				const nextState = await (await fetch('player/state', { cache: 'no-store' })).json();

				// the last frames stay until a new run delivers its own
				if (nextState.id)
				{
					const isSameRun = nextState.id === state.id;
					state = nextState;
					numbers = numbers.filter((number) => isSameRun && state.frame_numbers.includes(number));
					[ ...frames.keys() ].filter((number) => !numbers.includes(number)).forEach((number) => frames.delete(number));
					loadFrames();
				}
			},
			read: (time) =>
			{
				const passed = time - lastTime;
				lastTime = time;

				if (!numbers.length)
				{
					return null;
				}
				const [ start, end ] = [ numbers[0], numbers.at(-1) ];

				if (isPlaying)
				{
					position += passed / 1000 * state.fps;
				}
				if (position < start || position >= end + 1)
				{
					position = start;
				}
				const number = isFollowing ? end : numbers.findLast((value) => value <= position);
				const [ before, after ] = frames.get(number);
				updateNote(number, end);
				return { before, after, width: after.width, height: after.height, position: number, start, end };
			}
		};
	};

	// the original and the finished video in sync
	const createVideoSource = (element) =>
	{
		const offset = Number(element.dataset.offset);
		const end = Number(element.dataset.end);
		const sound = element.querySelector('.simple-player-sound');
		const videos = SIDES.map((side) =>
		{
			const video = document.createElement('video');
			video.muted = true;
			video.playsInline = true;
			video.preload = 'auto';
			video.src = `player/video/${side}?id=${element.dataset.id}`;
			return video;
		});
		const [ before, after ] = videos;

		// without a playable original there is nothing to compare
		before.addEventListener('error', () => element.classList.add('is-single'));
		sound.addEventListener('click', () =>
		{
			after.muted = !after.muted;
			sound.textContent = after.muted ? element.dataset.soundOn : element.dataset.soundOff;
		});

		const synchronize = () =>
		{
			const drift = after.currentTime + offset - before.currentTime;

			if (Math.abs(drift) > (after.paused ? 0.01 : DRIFT_LIMIT))
			{
				before.currentTime += drift;
			}
			before.playbackRate = 1 + Math.max(-DRIFT_LIMIT, Math.min(DRIFT_LIMIT, drift));
		};

		const play = () => videos.forEach((video) => video.play().catch(() => {}));

		const restart = () =>
		{
			after.currentTime = 0;
			before.currentTime = offset;
			play();
		};

		return {
			play,
			pause: () => videos.forEach((video) => video.pause()),
			seek: (value) => after.currentTime = value,
			refresh: async () => {},
			read: () =>
			{
				const active = before.error ? [ after ] : videos;
				const isReady = () => active.every((video) => !video.seeking && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA);

				if (isReady())
				{
					if (after.currentTime >= end)
					{
						restart();
					}
					else if (!before.error)
					{
						synchronize();
					}
				}
				// while a video is seeking, the player keeps the last picture
				if (!isReady())
				{
					return null;
				}
				return { before: before.error ? null : before, after, width: after.videoWidth, height: after.videoHeight, position: after.currentTime, start: 0, end };
			}
		};
	};

	const createPlayer = (element) =>
	{
		const source = element.dataset.mode === 'video' ? createVideoSource(element) : createFrameSource(element);
		const canvas = element.querySelector('canvas');
		const context = canvas.getContext('2d');
		const handle = element.querySelector('.simple-player-handle');
		const compare = element.querySelector('.simple-player-compare');
		const position = element.querySelector('.simple-player-position');
		const button = element.querySelector('.simple-player-play');
		let isPlaying = false;
		let isShown = true;

		const setPlaying = (value) =>
		{
			isPlaying = value;
			button.textContent = value ? element.dataset.pause : element.dataset.play;
			value ? source.play() : source.pause();
		};

		button.addEventListener('click', () => setPlaying(!isPlaying));
		position.addEventListener('input', () =>
		{
			setPlaying(false);
			source.seek(position.valueAsNumber);
		});
		setPlaying(!matchMedia('(prefers-reduced-motion: reduce)').matches);

		return {
			setShown: (value) =>
			{
				if (value !== isShown)
				{
					isShown = value;
					isShown && isPlaying ? source.play() : source.pause();
				}
			},
			refresh: source.refresh,
			draw: (time) =>
			{
				const picture = source.read(time);
				handle.style.left = `${compare.value}%`;

				if (!picture)
				{
					return;
				}
				const { before, after, width, height } = picture;

				if (canvas.width !== width || canvas.height !== height)
				{
					Object.assign(canvas, { width, height });
				}
				context.drawImage(after, 0, 0, width, height);

				if (before)
				{
					context.save();
					context.beginPath();
					context.rect(0, 0, width * compare.value / 100, height);
					context.clip();
					context.drawImage(before, 0, 0, width, height);
					context.restore();
				}
				Object.assign(position, { min: picture.start, max: picture.end });

				if (isPlaying)
				{
					position.value = picture.position;
				}
			}
		};
	};

	const players = new Map();

	const refresh = async () =>
	{
		for (const element of document.querySelectorAll('.simple-player'))
		{
			if (isVisible(element) && !players.has(element))
			{
				players.set(element, createPlayer(element));
			}
		}
		// a failed request is repeated by the next refresh
		await Promise.allSettled([ ...players ].filter(([ element ]) => isVisible(element)).map(([ , player ]) => player.refresh()));
		setTimeout(refresh, POLL_INTERVAL);
	};

	const animate = (time) =>
	{
		for (const [ element, player ] of players)
		{
			player.setShown(isVisible(element));

			if (isVisible(element))
			{
				player.draw(time);
			}
			else if (!element.isConnected)
			{
				players.delete(element);
			}
		}
		requestAnimationFrame(animate);
	};

	refresh();
	requestAnimationFrame(animate);
})();
