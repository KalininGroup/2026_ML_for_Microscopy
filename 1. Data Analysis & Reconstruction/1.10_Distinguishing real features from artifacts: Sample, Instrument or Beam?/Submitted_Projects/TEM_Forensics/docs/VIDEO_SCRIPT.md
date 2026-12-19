# TEM Forensics: two-minute video script, slide by slide

About 2:00 in total. Show each slide while you say its lines. The same lines are in the speaker notes of TEM_Forensics_Slides.pptx.

**Slide 1 (0:00–0:10)**
"Something in a TEM image changed between frames. Was it the specimen moving, the microscope, or beam damage? I'm Alif Jawad, and this is TEM Forensics."

**Slide 2 (0:10–0:22)**
"These three causes look alike in a five-frame movie, and the wrong call wastes time: re-aligning a healthy microscope, or blaming the column for real beam damage. The organizer's baseline gets seventeen of thirty labeled cases."

**Slide 3 (0:22–0:40)**
"My first version scored thirty out of thirty, but I had written its rules on those same thirty cases. So I ran the organizer's own simulator, TEM-view, and generated 1,836 new series where I know what happened: stage moves, instrument changes, or damaging dose. The classifier is fitted only on those."

**Slide 4 (0:40–0:58)**
"On the thirty labeled cases it gets twenty-six right, a score of seventy-eight, against seventeen for the baseline. Most of the gain is on unchanged specimens: eight of ten, where the baseline gets one. Those labels shaped earlier choices, so this is a development check, not an independent test. A strict image-only version still gets twenty-four."

**Slide 5 (0:58–1:12)**
"Here's what an operator sees. In 073, hot pixels and a bright column appear at frame four, so it's the instrument. In 079 the model is confidently wrong: it calls sample, but fine detail drops at frame five. All four misses are apoferritin."

**Slide 6 (1:12–1:22)**
"On the twin, the baseline gets most stage-only series wrong, and the old rules miss most column defects. Our weakest mechanism is still column gain."

**Slide 7 (1:22–1:36)**
"Replaying the twin frame by frame, eighty-four percent of instrument events are called at the frame they start. Every alert policy trades events caught against false alarms, so an alert should prompt a check, never stop the microscope."

**Slide 8 (1:36–1:46)**
"Every case gets a suggested next check. Sixteen of the sixty test cases are flagged for review, and on the labeled cases the flags catch three of the four errors."

**Slide 9 (1:46–1:55)**
"One open question for the organizers: released apoferritin contrast jumps at frame three, boosting fine detail. My twin copies the size but not that shape. That may be part of why apoferritin is hard, and it's the next fix."

**Slide 10 (1:55–2:00)**
"One command replays every number. The code and data links are on screen. Thank you."
