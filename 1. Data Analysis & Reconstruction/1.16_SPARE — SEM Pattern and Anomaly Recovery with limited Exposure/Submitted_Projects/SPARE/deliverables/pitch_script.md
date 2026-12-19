# Demo pitch: One scan is all we need

About 1,170 words, roughly 7 to 8 minutes spoken. A 2-minute version is in `pitch_script_2min.md`.

---

**Slide 1: One scan is all we need**

Every time an electron microscope looks at a sample, it hurts it a little. Each scan adds dose, and on a fragile film that can change the very thing you're trying to measure. So here's the question we asked: what if one scan were enough? Not eight, not four, just one. We're team sparewinner, and that's what we built: a way to rebuild a patterned film and find its defects from a single SEM scan.

**Slide 2: SPARE: see the defect, spare the film**

Here's how the challenge works. The microscope scans a patterned film, and we decide which scans to use, up to eight per field, at 500 volts or 1 kilovolt. Our code then has to return two things: a clean image of the film, and the location of every defect on it. The judges score both, and they also count how many scans we used and how much beam we spent. So every extra scan costs us points, and a missed defect costs us even more. On the left you can see what that means: one noisy scan, and the clean film with its defect that we recover from it.

**Slide 3: What we're up against**

And the scans are not friendly. Pattern 1, on the left, is noisy but you can still see the lines. Pattern 2 is a different story. The noise is almost half the brightness range, it's streaky along the scan direction, and look at this histogram: fifteen percent of the pixels are stuck at pure black and thirteen percent at pure white. The detector simply clipped them. Even if you average two of these scans, it still looks like static. And hidden somewhere in that static are small dark defects, like this break in a line.

**Slide 4: How a run is scored**

Before we built anything, we wanted to understand the scoring, because it shapes every decision. You're rewarded for how close your image is to a hidden clean reference, for hitting the defects within a few pixels, for using fewer scans, and for a lower beam cost. And those last two matter a lot. With exactly the same code, one 500 volt scan scored 93.44, and one 1 kilovolt scan scored 86.82, just because the beam was stronger. In Pattern 2, adding a second scan cost us about fourteen points. So we set ourselves a clear goal: one scan per field, and make the most of it.

**Slide 5: Our pipeline in three steps**

To do that, our method works in three steps. First, we denoise the scan. Second, we look for whatever breaks the pattern, because that's where the defects are. And third, we undo the clipping, so that dark areas become properly dark and bright areas properly bright, like the real film. Everything runs on a CPU, uses only numpy, and nothing in it is tied to the public field. Let me show you how each step works, starting with Pattern 1.

**Slide 6: Pattern 1: learn the lines, keep the rest**

Pattern 1 is a regular grating: the same lines, repeating every eight pixels. And here's the nice thing about something that repeats. If you look at it in the frequency domain, all of that structure collapses into just a few sharp peaks. The noise, on the other hand, is spread out everywhere. So we keep the peaks, and that gives us the lines, estimated from every pixel in the image at once. That's why one scan is enough. Whatever is left after removing the lines is noise plus the defect. We clean it, and we keep it only where something unusual is happening. The result reaches 0.99 SSIM against the ten scans we never used, and it finds the defect in exactly the same spot every time.

**Slide 7: Pattern 2: average along the lines**

Pattern 2 isn't a perfect grating, so that trick doesn't work directly. But its lines still run horizontally, along the scan. So for every pixel, we look up to sixty-four pixels along its own line for patches that look like it, and we average them, giving more weight to the ones that look more alike. That's called non-local means. We keep the search narrow across the lines, so we never mix one line with its neighbour. Then we undo the clipping. Because so many pixels were stuck at black or white, a plain average squeezes the contrast. We measure how much clipping there is in the scan itself and reverse it. Finally, a light blur removes the streaks the scanner leaves behind, and a guided filter flattens the empty areas while keeping every edge sharp.

**Slide 8: Finding defects: what breaks the line**

Now, how do we find the defects? The idea is simple: lines don't break. If you walk along a row, the film should look the same. So we take a running median along each row, and that becomes our model of the perfect, defect-free film. Anything that's small, dark and breaks that model is a defect. What you see here is how much darker each spot is than the line it sits on. Four spots stand out clearly, and these are the four defects we report. From one single scan we find all four. And when we tested it on thirteen random sets of three scans, it found every defect with zero false alarms.

**Slide 9: Results**

So how did that play out? This chart is our Pattern 2 journey, and we changed only one thing per run so we'd know exactly what each idea was worth. We started at 61 with two scans. Our controlled runs told us denoising was worth about eleven points and the defects about ten. Then we dropped to a single scan, and the score jumped by fourteen points. Undoing the clipping added another 2.3, and that told us something important: the hidden reference is the clean film, not an average of noisy scans. The finer touches added the rest. A last round of tuning added one more point. We finished at 81.60 for Pattern 2 and 93.44 for Pattern 1, both from a single scan. And for context, even a perfect image from one 1 kilovolt scan would only score about 86.8, so most of what's left is detail that one scan this noisy simply cannot carry.

**Slide 10: What we learned**

What did we take away from this? First, one scan beats two. The second scan made our image a bit cleaner, but it cost far more points than it won back. Second, getting the brightness right mattered more than smoothing harder. Third, changing one thing at a time is what actually told us where the points were. And finally, an honest limit. We had seventeen public scans of Pattern 2, and we could have trained a model on all of them. But if the scored field is that same field, the model would quietly carry information from scans we never declared. That's not a one-scan method anymore, so we didn't do it. Every scan we use, we declare.

**Slide 11: Code and how to run it**

Everything is on GitHub. Each pattern has a single run.py, it only needs numpy, it runs on an ordinary CPU in under a minute per field, and one command reproduces our results.

**Slide 12: Thanks!**

So that's our story: one scan, a clean film, and every defect found, with as little damage to the sample as we could manage. Thank you for listening, and we're happy to take any questions.
