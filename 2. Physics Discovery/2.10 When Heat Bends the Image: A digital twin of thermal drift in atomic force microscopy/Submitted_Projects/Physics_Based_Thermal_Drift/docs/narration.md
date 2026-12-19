# Narration (source text for the AI voice-over)

One section per slide of `docs/slides.md`. Plain spoken English for text-to-speech.

## Slide 1
When you heat the sample stage of an atomic force microscope, the image bends. We are team MicroSapiens, and this is our calibrated digital twin of thermal drift.

## Slide 2
Each part of the microscope warms at its own pace, so the tip keeps drifting after the stage reaches temperature, and features bend within one scan. With no data provided, we built a synthetic instrument with a saturating heater and four noisy sensors.

## Slide 3
Our twin is simple: three thermal modes driven by one holder sensor, plus linear creep. We calibrate it on one heating programme with time-stamped particle tracking, which turns every particle the tip crosses into a precise drift measurement.

## Slide 4
Against the classical baseline, image cross-correlation, the gain is large. During a fast ramp, classical correction leaves sixteen nanometres of distortion. The twin leaves two. The absolute position error drops from fifty-one to three nanometres.

## Slide 5
On three unseen programmes, the twin predicts drifts of up to one and a half micrometres within two to six nanometres. Twenty minutes ahead, it forecasts the drift within about twelve nanometres. Persistence misses by almost two hundred.

## Slide 6
A Claude agent uses that forecast to decide when to scan. On six held-out episodes it scored two point seven, against two point five for the best rule and three point one five for an oracle. The twin also designs heating programmes that settle in seven minutes, where a usual ramp needs fifteen.

## Slide 7
Where it fails: everything is synthetic. Our Bayesian bands were overconfident until we bootstrapped them, a Kalman filter on registered offsets made things worse, and the linear twin misses clamp hysteresis. On the fastest programme, no strategy gets a sharp frame.

## Slide 8
The take-home: a small physical twin, calibrated once, corrects, forecasts and plans. Everything is reproducible with one command. The code is behind the QR code.
