# Read a table or a figure caption
Role: main, researcher. Use when: a `read_paper` reply lists tables, or serves a passage whose section is a table or ends in "caption", and your question may be answered there. The researcher calls `read_paper`. The main agent reads the passages the researcher quotes.

The tool serves no pictures. A figure reaches you only as its caption. A table reaches you as text: the caption, then the cells split by " | " and the rows split by " ; ". To read a listed table, pass its name as `section`, for example `section="Table 3"`. A figure caption is read the same way, with the label the body text uses. Each read is a literature call. If you are the main agent, ask the researcher to read the table by its name.

Before you take a number:
- **Fix the frame.** Which quantity, which unit, on which data, and is higher or lower better? Take it from the header row, the caption or the body. If none says it, write "unit unknown" and compare the number with nothing.
- **Find the comparison.** Name the two rows or columns that differ in one thing only. Entries that differ in several things isolate none of them.
- **Find the spread.** Look for n (runs, seeds, test images) and a ± value. The caption often says what error bars mean. A standard error is smaller than a standard deviation by the square root of n.
- **Effect against spread.** A difference smaller than the stated spread is no result. No spread given: write "no spread reported" and treat a small difference as unproven.
- **Read, do not compute.** Copy values as printed. If you subtract two, say the difference is yours and give both values.
- **Check the parse.** If a row has more or fewer cells than the header, do not trust which value belongs to which column. Say so.
- **Caption against cells.** A caption states the authors' conclusion. Check whether the cells show it, for which rows, at what size. Report what the cells show.
- **A figure caption is not a measurement.** It says what the authors claim a picture you cannot see shows. For a number, prefer a body or table passage.

To quote a table, copy the cells exactly as served, separators included. For each value you use, note: value and unit, compared with what, spread and n, and whether the difference beats the spread.
