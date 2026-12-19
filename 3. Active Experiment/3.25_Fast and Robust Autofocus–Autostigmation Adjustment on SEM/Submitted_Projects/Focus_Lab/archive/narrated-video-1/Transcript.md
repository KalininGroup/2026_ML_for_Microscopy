# Travel Limits · spoken transcript

Rohitdutt Pujari · FAU Erlangen · Challenge 3.25. AI narration by ElevenLabs George, Eleven v4. Speech only.

## 00:00 · Travel Limits

Imagine focusing a scanning electron microscope with just twenty-five images. Can a pair of learned corrections get you closer to the expert setting?

## 00:09 · Same starts

Travel Limits tests this in a simulator. We start from every recorded position in forty volumes. Each test date stays out of training. We charge for the first image, every probe, and the trip back.

## 00:23 · Two probes per correction

The controller takes two images on opposite sides of focus. A forest predicts how to adjust focus and both astigmatism controls. Then it runs the same search as its competitor.

## 00:36 · Primary test

At twenty-five images, search alone succeeds about sixty-five percent of the time. Adding corrections lifts that to sixty-nine percent, averaging across volumes. The gain falls short of five points.

## 00:49 · Date sensitivity

Look at the dates. Four improve. Three get worse. The hybrid also leaves the allowed area almost twice as often. I wouldn't switch it on by default.

## 01:00 · Diagnostic

Then we tried ignoring the pixels. The simulator tells the controller when it crosses a grid edge. With the expert setting at the centre, counting steps from the edges solves all but two starts.

## 01:13 · Travel Limits

That's a property of the simulation. For a fair test of autofocus, hide the boundary signal and vary the target position. You can inspect every budget and replay a failure in the repository.
