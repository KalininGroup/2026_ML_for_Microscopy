"""LAST explainer. Every episode image and scan count comes from the frozen traces."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from manimlib import (
    BOLD,
    DOWN,
    LEFT,
    Dot,
    FadeIn,
    FadeOut,
    ImageMobject,
    Line,
    Rectangle,
    Scene,
    ShowCreation,
    Text,
    Transform,
    VGroup,
    hex_to_rgb,
)

HERE = Path(__file__).resolve().parent
PRESENTATION = Path(os.environ.get("LAST_PRESENTATION", HERE.parent))
ASSETS = PRESENTATION / "assets"
FIGURES = PRESENTATION / "figures"
CASES = json.loads((ASSETS / "cases.json").read_text(encoding="utf-8"))
FIGDATA = json.loads((FIGURES / "figure-data.json").read_text(encoding="utf-8"))
CASE = next(case for case in CASES["cases"] if case["id"] == "case-a")
CAP = CASE["cap"]
EARLY, FULL = (CASE["arms"][arm] for arm in ("L+E", "L+E+F"))
BG = "#111111"
INK = "#eeeeee"
GREY = "#aaaaaa"
RULE = "#535353"
BLUE = "#82b7e9"
ORANGE = "#f4a276"
FONT = "Segoe UI"


def label(value, size=30, color=INK, bold=False):
    options = {"weight": BOLD} if bold else {}
    return Text(value, font=FONT, font_size=size, **options).set_fill(color, 1)


def pos(x, y):
    return np.array([x, y, 0.0])


def frames(episode):
    return [
        event for event in episode["events"] if event["kind"] in ("reset", "acquire")
    ]


EARLY_FRAMES, FULL_FRAMES = (frames(episode) for episode in (EARLY, FULL))
assert EARLY["charges"] == 5 and EARLY["outcome"] == "wrong_stop"
assert FULL["charges"] == 24 and FULL["success"]
assert [e["frame"] for e in EARLY_FRAMES] == [
    e["frame"] for e in FULL_FRAMES[: len(EARLY_FRAMES)]
]
assert [e["charged"] for e in FULL_FRAMES] == list(range(1, FULL["charges"] + 1))


def micrograph(relative, at, height):
    return ImageMobject(str(ASSETS / relative), height=height).move_to(at)


def file_image(path, at, width):
    obj = ImageMobject(str(path))
    obj.set_width(width)
    return obj.move_to(at)


def edge(box_center, size, color=RULE):
    return Rectangle(
        width=size, height=size, stroke_width=1.5, stroke_color=color
    ).move_to(box_center)


def scan_label(event, at, color=INK):
    return label(f"{event['charged']} / {CAP}", 31, color).move_to(at)


def frame_label(event, at):
    return label(
        "Recorded" if event["recorded"] else "Rendered margin", 20, GREY
    ).move_to(at)


class Cut(Scene):
    def setup(self):
        self.camera.background_rgba = [*hex_to_rgb(BG), 1]

    def until(self, when):
        if when - self.time > 1 / 60:
            self.wait(when - self.time)

    def replace_frame(self, old, new):
        self.remove(old)
        self.add(new)
        return new


class Focus(Cut):
    """0:00 to 0:21. Changing one setting in a recorded grid."""

    def construct(self):
        size = 5.05
        center = pos(-2.95, 0.15)
        sweep = CASES["lattice"]["focus"]
        clamped = sweep[0]
        frame = micrograph(clamped, center, size)
        border = edge(center, size)
        credit = label("Recorded SEM image", 22, GREY).next_to(border, DOWN, buff=0.24)
        self.play(FadeIn(frame), FadeIn(border), FadeIn(credit), run_time=0.8)
        rule = Line(
            pos(0.98, 0.82), pos(5.83, 0.82), stroke_width=1.4, stroke_color=RULE
        )
        ticks = VGroup(
            *[
                Line(
                    pos(0.98 + i * 4.85 / 8, 0.72),
                    pos(0.98 + i * 4.85 / 8, 0.92),
                    stroke_width=1.4,
                    stroke_color=GREY,
                )
                for i in range(9)
            ]
        )
        dot = Dot(pos(0.98, 0.82), radius=0.1, color=INK)
        focus = label("Focus", 35).move_to(pos(0.98, 1.45), aligned_edge=LEFT)
        number = label("−4", 24, GREY).move_to(pos(0.98, 0.34))
        self.until(3.1)
        self.play(
            FadeIn(focus),
            ShowCreation(rule),
            FadeIn(ticks),
            FadeIn(dot),
            FadeIn(number),
            run_time=0.8,
        )
        for index, when in ((2, 5.2), (4, 7.0), (6, 9.1), (8, 10.6), (4, 12.6)):
            self.until(when)
            x = 0.98 + index * 4.85 / 8
            self.play(dot.animate.move_to(pos(x, 0.82)), run_time=0.28)
            frame = self.replace_frame(frame, micrograph(sweep[index], center, size))
            self.bring_to_front(border)
            new_number = label(str(index - 4).replace("-", "−"), 24, GREY).move_to(
                pos(x, 0.34)
            )
            self.remove(number)
            self.add(new_number)
            number = new_number
        self.until(14)
        stig = VGroup(label("Stigmator X", 27, GREY), label("Stigmator Y", 27, GREY))
        stig.arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to(
            pos(0.98, -1.12), aligned_edge=LEFT
        )
        self.play(FadeIn(stig), run_time=0.65)
        self.until(18.2)
        cost = label("One image per scan", 27).move_to(
            pos(0.98, -2.42), aligned_edge=LEFT
        )
        self.play(FadeIn(cost), run_time=0.55)
        self.until(21)


class SameStart(Cut):
    """0:21 to 1:11. Show the common path once, then the divergence."""

    def construct(self):
        size = 3.72
        top = label("Start 231", 33).move_to(pos(0, 3.28))
        current = micrograph(EARLY_FRAMES[0]["frame_file"], pos(0, 0.12), size)
        count = scan_label(EARLY_FRAMES[0], pos(0, -2.13))
        tag = frame_label(EARLY_FRAMES[0], pos(0, -2.87))
        self.add(top)
        self.play(FadeIn(current), FadeIn(count), FadeIn(tag), run_time=0.65)
        rail = Line(
            pos(-3.65, -3.42), pos(3.65, -3.42), stroke_width=1.5, stroke_color=RULE
        )
        ticks = VGroup(
            *[
                Line(
                    pos(-3.65 + i * 7.3 / (CAP - 1), -3.5),
                    pos(-3.65 + i * 7.3 / (CAP - 1), -3.34),
                    stroke_width=1.4,
                    stroke_color=RULE,
                )
                for i in range(CAP)
            ]
        )
        self.play(ShowCreation(rail), FadeIn(ticks), run_time=0.6)
        ticks[0].set_stroke(INK, 3)
        for event, when in zip(EARLY_FRAMES[1:], (4.8, 7.4, 9.8, 12.0), strict=True):
            self.until(when)
            current = self.replace_frame(
                current, micrograph(event["frame_file"], pos(0, 0.12), size)
            )
            count = self.replace_frame(count, scan_label(event, pos(0, -2.13)))
            tag = self.replace_frame(tag, frame_label(event, pos(0, -2.87)))
            ticks[event["charged"] - 1].set_stroke(INK, 3)

        self.until(14.3)
        left, right = pos(-3.45, 0.03), pos(3.45, 0.03)
        duplicate = micrograph(EARLY_FRAMES[-1]["frame_file"], pos(0, 0.12), size)
        self.add(duplicate)
        self.play(
            current.animate.move_to(left),
            duplicate.animate.move_to(right),
            FadeOut(count),
            FadeOut(tag),
            run_time=1.06,
        )
        left_name = label("Learned + Reserve", 34, BLUE).move_to(pos(-3.45, 2.57))
        right_name = label("LAST", 34, ORANGE).move_to(pos(3.45, 2.57))
        left_count = scan_label(EARLY_FRAMES[-1], pos(-3.45, -2.12), BLUE)
        right_count = scan_label(EARLY_FRAMES[-1], pos(3.45, -2.12), ORANGE)
        left_outcome = label("Stop", 26, BLUE).move_to(pos(-3.45, -2.78))
        right_tag = frame_label(EARLY_FRAMES[-1], pos(3.45, -2.78))
        outlines = VGroup(edge(left, size, BLUE), edge(right, size, ORANGE))
        self.play(
            FadeIn(
                VGroup(
                    left_name,
                    right_name,
                    left_count,
                    right_count,
                    left_outcome,
                    right_tag,
                    outlines,
                )
            ),
            run_time=0.56,
        )

        self.until(22.2)
        active = duplicate
        # The cadenced advance has a short pause when this trajectory first reaches the expert.
        for event in FULL_FRAMES[len(EARLY_FRAMES) :]:
            k = event["charged"]
            self.until(22.2 + (k - 6) * 0.64 + (1.1 if k > 17 else 0))
            active = self.replace_frame(
                active, micrograph(event["frame_file"], right, size)
            )
            right_count = self.replace_frame(
                right_count, scan_label(event, pos(3.45, -2.12), ORANGE)
            )
            right_tag = self.replace_frame(
                right_tag, frame_label(event, pos(3.45, -2.78))
            )
            self.bring_to_front(outlines)
            ticks[k - 1].set_stroke(ORANGE, 3)
        self.until(36.5)
        left_final = label("Off target", 27, BLUE).move_to(left_outcome)
        right_final = label("Exact stop", 27, ORANGE).move_to(right_tag)
        self.play(
            Transform(left_outcome, left_final),
            FadeOut(right_tag),
            FadeIn(right_final),
            run_time=0.62,
        )
        self.until(50)


class Results(Cut):
    """1:11 to 1:38. The same chart as the other LAST deliverables."""

    def construct(self):
        rows = {row["arm"]: row for row in FIGDATA["primary_arms"] if row["cap"] == CAP}
        rates = [rows[arm]["exact_volume_percent"] for arm in ("L+E", "L+E+F")]
        scans = FIGDATA["paired"][f"{CAP}:L+E+F:L+E"]["extra_scans"]
        chart = file_image(FIGURES / "paired-volumes.png", pos(-2.15, -0.12), 8.6)
        title = label("25-scan cap", 34).move_to(pos(-6.48, 3.35), aligned_edge=LEFT)
        self.play(FadeIn(title), FadeIn(chart), run_time=0.85)
        info = VGroup(
            label("Exact stop", 23, GREY),
            label(f"{rates[0]:.2f}%", 49, BLUE),
            label("Learned + Reserve", 25, BLUE),
            label(f"{rates[1]:.2f}%", 49, ORANGE),
            label("LAST", 25, ORANGE),
            label(f"+{scans:.2f} scans per start", 28, INK),
        )
        for obj, y in zip(info, (2.04, 1.16, 0.53, -0.49, -1.12, -2.29), strict=True):
            obj.move_to(pos(3.38, y), aligned_edge=LEFT)
        self.until(4)
        self.play(FadeIn(info[0]), FadeIn(info[1]), FadeIn(info[2]), run_time=0.7)
        self.until(10.3)
        self.play(FadeIn(info[3]), FadeIn(info[4]), run_time=0.7)
        self.until(16.8)
        self.play(FadeIn(info[5]), run_time=0.7)
        count = rows["L+E+F"]["starts"]
        note = label(f"Eight validation volumes, {count:,} matched starts", 22, GREY)
        note.move_to(pos(-6.48, -3.35), aligned_edge=LEFT)
        self.until(21)
        self.play(FadeIn(note), run_time=0.65)
        self.until(27)


class DigitalTwin(Cut):
    """1:38 to 2:00. Show the actual instrument and give the reader the route."""

    def construct(self):
        screenshot = file_image(
            HERE / "twin-stills" / "manual.png", pos(-2, -0.2), 8.52
        )
        title = label("Digital Twin", 37).move_to(pos(2.66, 1.47), aligned_edge=LEFT)
        route = label("henrylatt.com/projects/last", 24, INK)
        route.move_to(pos(2.66, 0.76), aligned_edge=LEFT)
        steps = label("Compare  /  Start 231", 25, GREY)
        steps.move_to(pos(2.66, 0.05), aligned_edge=LEFT)
        self.play(FadeIn(screenshot), FadeIn(title), run_time=0.7)
        self.until(2.2)
        self.play(FadeIn(route), FadeIn(steps), run_time=0.65)
        for when, name in (
            (3.0, "scan-01"),
            (4.2, "scan-02"),
            (5.2, "scan-05"),
            (6.25, "scan-08"),
            (7.1, "scan-12"),
            (8.0, "scan-16"),
            (8.9, "scan-20"),
            (9.8, "scan-24"),
        ):
            self.until(when)
            fresh = file_image(
                HERE / "twin-stills" / (name + ".png"), pos(-2, -0.2), 8.52
            )
            screenshot = self.replace_frame(screenshot, fresh)
        self.until(12.8)
        self.play(
            FadeOut(screenshot),
            FadeOut(title),
            FadeOut(route),
            FadeOut(steps),
            run_time=0.6,
        )
        lines = VGroup(
            label("LAST", 60, bold=True),
            label("Henry Latt", 31),
            label("Microscopy Hackathon 3, challenge 3.25", 24, GREY),
            label("SEM-FASTGym v1.0, CC BY 4.0", 23, GREY),
            label("“Trinkets” by Vincent Rubinetti", 23, GREY),
            label("henrylatt.com/projects/last", 26),
        )
        lines.arrange(DOWN, buff=0.34)
        self.play(FadeIn(lines), run_time=0.8)
        self.until(22)
