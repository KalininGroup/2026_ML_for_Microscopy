# Submission video: animation

Plan and wording: `knowledge_base/plans/2026-12-17-video-plan.md`. Style A, 1920 x 1080, 120 s, 30 frames per second.

- `anim/index.html` + `anim/anim.js`: the whole animation, drawn again for every time. All times and all words are in `CONFIG` at the top of `anim.js`.
- Preview in a browser: open `anim/index.html?play=1`; one frame: `?t=35` or `?frame=1050&fps=30`. Switches: `?run=h21` (scene run and its times), `?tip=network` (text for the tip source).
- Render (frames and video go outside the repository; once, inside the output folder: `npm install puppeteer-core`):
  `node video/render.mjs F:\MicroHack_video` gives `frame_00000.png` ... and `anim.mp4`; it prints the frame count (3600) and the length (120.00 s).
- The scene is a grey placeholder in `anim.mp4`. Lay the scene video over it, with webcam and voice if they exist (the scene fades in over 0.3 s and out over 0.5 s; `anim.js` shows the slide before and the stage after underneath, `SCENE_FADE`):
  `powershell -File video\join.ps1 -Anim F:\MicroHack_video\anim.mp4 -Scene <run>\video_scan35.mp4 -Out F:\MicroHack_video\final.mp4 [-Webcam cam.mp4] [-Audio voice.wav]`
- Other way for the scene: cut it into frames, `ffmpeg -i video_scan35.mp4 -vf "fps=30,scale=1690:950" -q:v 2 <dir>\scene_%05d.jpg`, and render with `--scenedir <dir>`.
- Places on screen: content 1690 x 950 at the top left; rail at the right (agent's head, MCP logo, one wrench per tool); webcam box 212 x 119 at 1702,956; one free line below the content.
- MCP logo: Model Context Protocol project (github.com/modelcontextprotocol/docs, `favicon.svg`, MIT licence), from Wikimedia Commons, `File:Model_Context_Protocol_logo.svg`; a trademark of its owner.
- Nanosurf scan pictures (`anim/report_page_example.png`, `anim/hector_screen_clara_b_3.png`, `sketches/hector_screen_clara_b_3.png`):
  made from the scans "Roughness silicon" of challenge 1.12, by Héctor Corte-León and Hans Gunstheimer, Nanosurf. Not covered by
  the licence of this repository; see `EXTERNAL_SOURCES.md`.
- `sketches/`: the style and layout drafts shown to the users on 2026-12-16.
- Version 8, timed to the voice: `transcribe.py <recording> <work folder>` (faster-whisper on the CPU, words with times) gives when each
  sentence begins; the part starts and moments in `CONFIG` of `anim/anim.js` are set from those times (table in the video plan). The scene
  keeps its speed; `scenes/h24_net_v8.mp4` is track B's scene with still pictures added (4 s before the scan starts, 7.7 s more of the pause).
  Final join with the recording as webcam picture and voice:
  `powershell -File video\join.ps1 -Anim <out>\anim.mp4 -Scene video\scenes\h24_net_v8.mp4 -SceneStart 55.5 -SceneLength 46.7 -Webcam <recording> -Audio <recording> -RecStart 3.4 -Loudnorm -Out <final.mp4>`
  (`RecStart`: the recording's second that becomes second 0 of the video; `Loudnorm`: level the voice to -16 LUFS).
