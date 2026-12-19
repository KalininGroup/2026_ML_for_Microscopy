// Video script as a Word file, one block per slide, from scripts/video_narration.json.
// Run: NODE_PATH=<node_modules> node scripts/build_video_script_docx.js
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, AlignmentType, HeadingLevel, BorderStyle } = require("docx");

const REPO = "/Users/justin/Desktop/MIC Hackathon/Multiscale Registration for Electron Tomograms/ML4MicroscopyHackathon3";
const N = JSON.parse(fs.readFileSync(REPO + "/scripts/video_narration.json", "utf8"));
const OUT = REPO + "/docs/video_script.docx";
const FONT = "Calibri";
const words = N.reduce((a, x) => a + x.say.split(/\s+/).length, 0);

const t = (text, o = {}) => new TextRun({ text, font: FONT, ...o });
const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [t("Video script")] }),
  new Paragraph({ spacing: { after: 60 }, children: [t("Multiscale Registration for Electron Tomograms · ML4Microscopy Hackathon 3, challenge 1.6", { color: "555555" })] }),
  new Paragraph({ spacing: { after: 60 }, children: [t("Jonghun Lee, Dithik Ilapperuma, Alexander Bluff", { color: "555555" })] }),
  new Paragraph({ spacing: { after: 240 }, border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "999999", space: 6 } },
    children: [t(`${N.length} slides, ${words} words, about ${N[N.length - 1].time.split("-")[1]}. Slides: docs/video_deck.pptx (the same text is in each slide's speaker notes). To record: Slide Show → Record, one block per slide. Slides 9 and 10 play videos.`, { color: "555555" })] }),
];
N.forEach((x, i) => {
  children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [t(`Slide ${i + 1}`), t(`   ${x.time}`, { color: "777777", bold: false })] }));
  children.push(new Paragraph({ keepNext: true, spacing: { after: 80 }, children: [t("On screen: ", { bold: true, color: "555555" }), t(x.show, { italics: true, color: "555555" })] }));
  children.push(new Paragraph({ keepLines: true, spacing: { after: 200, line: 360 }, children: [t(x.say, { size: 26 })] }));
});

const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 40, bold: true }, paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 200, after: 60 }, keepNext: true, outlineLevel: 0 } },
    ],
  },
  sections: [{ properties: { page: { margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } } }, children }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(OUT, b); console.log("wrote", OUT); });
