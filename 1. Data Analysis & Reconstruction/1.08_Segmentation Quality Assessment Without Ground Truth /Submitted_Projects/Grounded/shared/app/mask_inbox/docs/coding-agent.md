# Set it up with a coding agent

Let Claude Code, Codex, Cursor or a similar program do the setup. It reads these docs, asks you what it cannot know, and shows you that the result works. You need [uv](https://docs.astral.sh/uv/getting-started/installation/).

**Copy one of the prompts below** into your agent. Or [install the tool](quick-start.md) and **add the skill,** which holds the same jobs. For Claude Code:

```sh
grounded skill ~/.claude/skills
```

For Codex and others:

```sh
grounded skill ~/.agents/skills
```

Start your agent again, and say what you want, for example "segment these images and check the masks with Grounded". After an update of the tool, type the command again. The skill is one file in [the format that many agents share](https://agentskills.io).

## Segment, check, and ask me only when needed

The agent makes the masks with any model or script you choose, uses the approved ones, and comes to you only for the images that need your eyes.

```prompt
I want masks of my images that I can use. Make them in the way we agree on, check them with the tool Grounded, and come to me only for the images that need my eyes. Go round in this circle until it is closed.

READ FIRST. Follow the tool's own docs and not your memory. Install it and print them:
  uv tool install "git+https://github.com/will700/mic-hackathon#subdirectory=shared/app"
  (only from this address: on PyPI, the name grounded belongs to another program)
  grounded docs                 (lists the pages)
  grounded docs your-folder     (prints one page)
Read quick-start, your-folder, reading-the-results and what-it-cannot-do.

THE RULE ABOVE ALL OTHERS
YOU NEVER ANSWER THE REVIEW QUESTIONS, AND YOU NEVER DECIDE ABOUT AN IMAGE FOR ME. Not on the page, not by web calls to the tool, not by writing into the results, and not by telling me what to click. Also not when I am away, when I ask you to hurry, or when it looks obvious. The tool asks in the places where it cannot tell, and in a test AI agents named the right material in only 6 of 10 of them. If I do not come, the images wait, and you say so.

MORE RULES
- Never change my original files. FOLDER below is a new folder beside them, as in your-folder: copies of my images in "images", the new masks in "masks/MODEL". If my files have other names or folders, write one script that makes the copies, and run it again in each round.
- Never write, move or delete anything in the results folder. You only read it.
- Never make an image pass: no other mode, no mask taken out, no mask touched up by hand.
- Never call an accepted mask correct. Say who accepted it: the tool, or me.

ASK ME ONCE, before the first round, and wait for my answer:
1. Which images are it, and what is in them? Offer the kinds the docs name. If it is none of them, it is another object: ask for its name, and tell me that I then decide about every image myself.
2. How do we segment? Say what you found here that can do it. Three or more different models or settings are best, as the tool compares their masks.
3. What does each number in the masks mean? Show me a table: the number, how much it covers, and what you think it means. Do not guess. If my numbers are not those of the tool, do not change them: give the table to the tool with --numbers. The approved masks then keep my numbers. If you do change numbers, the approved masks have the new ones, and the code that uses them must know that.
4. Where do the approved masks go, and what do you do with them?
5. How many rounds at most? Suggest three.

THE CIRCLE
1. SEGMENT. In the first round all images, later only those that were sent back.
2. CHECK. In the first round, run "grounded check-folder FOLDER --object ... --picture check.png", with --numbers if my numbers differ. Show me the picture, say which colour lies on what, and wait for my yes. Then, in every round, "grounded run FOLDER --json" with the same --object and --numbers, and read what it prints. Repair what stands under "problems" yourself, if the file is at fault and not the mask.
3. USE THE APPROVED MASKS, and only those: the files that "approved.csv" names, in the folder "approved" of the results. It also says who accepted each one. While NOT-COMPLETE.txt lies there, more will come, so do not treat them as the whole set.
4. IF IMAGES WAIT FOR ME, tell me how many, and start "grounded FOLDER --wait --timeout 2h" in the background. It opens the page for me and ends by itself when I am done. If it prints an address, as there is no screen, give me that. Do not open the page yourself and do not end the command. Until then, do only what does not need these images.
5. READ WHAT IT PRINTED. "accepted": step 3. "sent_back": the next step is "segment again" or "image again", as I chose. If it is null, the tool sent the image back by itself and cannot tell which: treat it as "segment again" once, and ask me the second time. If no other image waits, --wait ends at once, so start "grounded FOLDER" without it. I open the image under "Sent back", decide, and tell you. Then stop that command and run step 2 again. "problems": why an image is not in "accepted" although I decided, for example as its files changed meanwhile. Run step 2 again. A "file" named there did not come from the tool: do not use it, and tell me. "waiting": I stopped early or the time is up, so ask me when I want to go on. If the command ended and printed nothing, start it again: what I decided is saved.
6. SEGMENT AGAIN means new masks made in another way than before: another model, other settings, another starting point. Tell me in one line what you changed. Keep the old masks outside the folder, give the new ones the same file names, and go to 1. If step 2 then says "unchanged": true for an image that you gave new masks, its files are the same as before: this was no new try. In what --wait prints, the word only means that nothing changed since step 2. IMAGE AGAIN needs me or the microscope: list these images and ask. A new image needs new masks from every model. Put both in under the old names.
7. STOP when nothing waits and nothing is sent back, after the rounds we agreed on, or when a round changed nothing. Do not go on trying in silence.

TELL ME AT THE END, in a few lines:
- how many images the tool accepted, how many I accepted, and where the approved masks are;
- which images are still open, what you tried for each, and what you would do next;
- what the docs say an Accept means, and does not mean.
```

## Try it on my images

Your files can be in any form: the agent arranges copies for the tool. Start it in their folder.

```prompt
Try the tool Grounded on my images. It looks at masks that models drew on microscope images, and says which ones I cannot trust.

READ FIRST. Follow the tool's own docs and not your memory. Install it and print them:
  uv tool install "git+https://github.com/will700/mic-hackathon#subdirectory=shared/app"
  (only from this address: on PyPI, the name grounded belongs to another program)
  grounded docs                 (lists the pages)
  grounded docs your-folder     (prints one page)
Read quick-start, your-folder, reading-the-results and what-it-cannot-do.

LOOK. Change nothing yet. Open some files of each kind with a program, and do not judge them by their names alone. Find out:
- which files are images, which are masks, and which are neither (previews, overlays, notes, hidden files);
- file type, size, number type and channels of each kind, and whether a file holds one picture, a volume or several pictures;
- every value in the masks, and how much of the image it covers. Masks can also be colours, probabilities, one file for each class, or a number for each object;
- how names say which mask belongs to which image and which model drew it. Read notes and code that lie there, as they may say what the numbers mean.

THEN ASK ME all of this at once, and wait for my answer:
1. What is in the images? Offer the kinds the docs name. If it is none of them, it is another object: ask for its name, and tell me that I then decide about every image myself.
2. The class numbers, as a table: my value, how much it covers, and what you think it means and why. Mark what you are not sure of.
3. The names, with three real examples: this image, these masks, these models. Say how many images have all masks, and which do not.
4. What you would leave out, and why.
Do not guess any of these, also when it looks obvious. 0 is not always the background. A wrong class number gives results that look fine and are wrong.

RULES
- Never change, move, rename or delete my files. Write copies into a new folder, grounded-images, beside mine. If it exists, ask me.
- Convert only what the tool cannot read as it is. Other class numbers need no conversion: give the table I said yes to with --numbers. Turn colours, probabilities or one file for each class into numbers only by that table, and stop at a value that is not in it.
- Never resize, smooth or repair a mask. If a mask and its image differ in size, leave that mask out and tell me.
- Everything stays on this computer. Do not use --listen or --notify.

ARRANGE the copies with one script that I can read and run again. Try it on one image with its masks first. Let the script itself check, and stop if one of these is not true:
- Every image and every mask of mine is in the new folder, or in a list of those left out, with the reason.
- Every copied image has the same size and the same pixel values as mine.
- Every copied mask has, for each class, as many pixels as mine had.

CHECK IT TOGETHER WITH ME, before anything is judged:
  grounded check-folder grounded-images --object ... --picture check.png     (and --numbers ..., if my numbers are not those of the tool)
1. Every image must have found its masks. Explain each line that says otherwise, or correct the script.
2. Look at check.png yourself. Then show it to me, say in words which colour lies on what, and ask: is each colour on the right thing? Wait for my yes. If I say no, correct the table and start again with fresh copies.

THEN RUN IT with "grounded run", the same --object and --numbers, and no page. Read all it prints. If it cannot read an image, look for a mistake in the copies first.

TELL ME AT THE END
- How many images were accepted, need me, and were sent back, and the reasons for the last two in a few words.
- Where the masks to use are: the folder "approved" in the results.
- What the docs say an Accept means, and does not mean. Do not tell me that a mask is correct: the tool does not know that.
- The command that opens the page on these results, so that I can answer its questions. Do not answer them for me.
- How to run your script again when I have new images.
```

## Wire it into my pipeline

For code of yours that makes masks. Start the agent in the folder of that code.

If the tool runs already, click **Connect your lab** on its page and copy the prompt there: it also holds the address and the folder, and the page shows how far the agent is.

```prompt
Connect the tool Grounded to my pipeline. Each new image goes to the tool with its masks, and what was decided comes back to my code.

READ FIRST. Follow the tool's own docs and not your memory. Install it and print them:
  uv tool install "git+https://github.com/will700/mic-hackathon#subdirectory=shared/app"
  (only from this address: on PyPI, the name grounded belongs to another program)
  grounded docs                 (lists the pages)
  grounded docs your-folder     (prints one page)
Read your-folder, sending-images, receiving-decisions and what-it-cannot-do.

LOOK, THEN ASK ME. Find where my code saves the masks, and where it uses them next. Change nothing yet. Tell me what you found in a few lines. Then ask me all of this at once, and wait for my answer:
1. Is that the right place to send from?
2. What is in the images, and what does each number in my masks mean? Show me the values you found and what you think each one means. The tool takes my numbers as they are, with --numbers.
3. What should my code do after each outcome in the table of receiving-decisions, and while an image waits for a person?
4. Where does my code run: on the same computer as the tool, on another one in our network, or as jobs on a cluster? Can a program there be called from the tool's computer? Look for signs of it first, such as job scripts and host names, and tell me what you think.

CHOOSE from the docs the way that fits answer 4, and tell me in two lines which one and why:
- How images get to the tool. From another computer that needs the tool's second address and its key.
- How decisions come back. If a program of mine can be called, the tool sends them to a receiver. If not, as on most clusters, my code asks the tool.

BUILD, as little as possible and in the style of my code:
- A sender, called where the masks are saved. If the tool does not answer, my pipeline must go on, and the image is sent later.
- The way back you chose. Start from the code in the docs, and do everything the page asks for: check that a message is from the tool, act once on a decision that comes twice, ignore an older version, and save a decision before you confirm it.
- A switch for acting on decisions, off at first. While it is off, images are sent and decisions come back, but my code only writes down what it would do with them.

RULES
- Never delete, move or overwrite my images and masks, also not after a decision. The tool gets copies.
- Never act on a decision before the tests below have passed and I have said yes. Never act on one with placeholder_scores true.
- Passwords and secrets come from the environment. They are never in the code, in a log or in the repository.
- The tool's page stays on its own computer. Open the second address only if answer 4 needs it, and only after my yes.

TEST with the sample images, before any of mine. "grounded sample FOLDER" makes a folder of them. Start the tool on a new empty folder, with --no-browser. Show me what each test prints, and keep the tests beside my code:
1. An image sent by my sender arrives, and its decision comes back with the name of one of my models.
2. The same decision twice: my code acts once. An older version after a newer one: it does nothing.
3. Only with a receiver: a message that is not from the tool is refused.
4. The way back is stopped, an image is sent, the way back starts again: the decision still comes.
5. The tool is stopped, an image is sent, the tool starts again: the pipeline went on, and the image arrives.
6. If my code runs elsewhere: tests 1 and 5 once more from there. If you cannot get there, give me the commands.
Stop everything you started.

THEN do one of my own images, with the switch off, and show me what came back beside what my code would have done. Ask me before you turn the switch on.
```

## Run it on my lab's computer

For a computer that is always on, with you at another one.

```prompt
Set up the tool Grounded on my lab's computer so that it is always on, and I can open its page from here.

READ FIRST. Follow the tool's own docs and not your memory. Install it here and print them:
  uv tool install "git+https://github.com/will700/mic-hackathon#subdirectory=shared/app"
  (only from this address: on PyPI, the name grounded belongs to another program)
  grounded docs                       (lists the pages)
  grounded docs on-a-lab-computer     (prints one page)
Read on-a-lab-computer, your-folder and what-it-cannot-do.

ASK ME all of this at once, and wait for my answer:
1. Which computer is it, and may you go there with ssh? Use the name and the key that I give you.
2. What is in the images, and what does each number in the masks mean?
3. Where should the folder with images and results be? Show me the disks of that computer and how full they are. It must not be a network drive.
4. Should other computers send images to it? If not, leave that closed.
5. Where should backups go, and how often?

LOOK THERE before you change anything: is Docker there, is the port free, does the folder exist? Without Docker, use the way without it from the docs.

RULES
- The page has no password. Its port stays on 127.0.0.1, and I reach it through ssh. Never publish it, also not "for a test".
- Touch nothing else on that computer: no other containers, services, users or files, and not the firewall.
- Show me each command that needs sudo, and wait for my yes.
- If a folder is already there, do not write into it before I say so.
- Passwords go into the settings file only, which nobody else can read.

SHOW ME THAT IT WORKS, with what each step prints:
1. The tool says it is healthy.
2. Through ssh, the page answers here. Without ssh, the address of that computer does not answer on that port.
3. A sample image is judged. Use a trial folder for this and the next two steps, and not the one for my images.
4. The tool is restarted, and the result is still there.
5. A backup is made and opened again, with the same results.
Then switch to the real folder.

GIVE ME AT THE END, on half a page: the command that opens the page from here, how to stop, start and update the tool, where everything is, and a line that makes the backups. Do not turn that last one on before I say yes.
```

## For agents

`grounded docs` lists the pages, and `grounded docs NAME` prints one, as plain markdown. While the tool runs, the list is also at `http://127.0.0.1:8321/llms.txt`.
