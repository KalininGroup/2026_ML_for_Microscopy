from PIL import Image, ImageDraw, ImageFont
import textwrap, os

W, H = 1920, 1080
os.makedirs("slides", exist_ok=True)
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
INK = (25, 28, 32); GREEN = (27, 122, 67); GRAY = (90, 96, 104)

def slide(n, title, body=None, img=None, big=False):
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 26, H], fill=GREEN)
    tf = ImageFont.truetype(BOLD, 92 if big else 64)
    y = 300 if big else 80
    for line in textwrap.wrap(title, 34 if big else 44):
        d.text((110, y), line, font=tf, fill=INK); y += (112 if big else 80)
    if body:
        bf = ImageFont.truetype(REG, 44)
        y += 30
        for para in body.split("\n"):
            for line in textwrap.wrap(para, 62):
                d.text((110, y), line, font=bf, fill=GRAY); y += 62
            y += 18
    if img:
        pic = Image.open(img).convert("RGB")
        pic.thumbnail((1700, max(200, H - y - 120)))
        im.paste(pic, ((W - pic.width) // 2, y + 10))
    d.text((110, H - 70), "BudgetScope — ML for Microscopy Hackathon 3", font=ImageFont.truetype(REG, 30), fill=GRAY)
    im.save(f"slides/slide{n}.png")

slide(1, "BudgetScope", "Accuracy per measurement.\nAccuracy per human fix.\n\nHiroto Yokoyama — Kansai University (online, Japan)\nChallenges 1.2 Learning the Scan / 3.19 Know When to Stop", big=True)
slide(2, "Two budgets, one agent",
      "Scan time, dose, and expert attention are budgets.\n\n"
      "Budget 1: measurement points\n"
      "Budget 2: human tile reviews\n\n"
      "Every action: proposed with a reason -> approved -> written to a ledger.\n"
      "No approval, no action. The ledger is the evidence.")
slide(3, "Method: sparse scan, fixed budgets",
      "Two real microscopy images (cell, immunohistochemistry), 80x80 grid.\n"
      "Gaussian process reconstructs the full field from a measured subset.\n\n"
      "5 strategies x budgets 64-800 points x 3 seeds:\n"
      "random / grid / naive uncertainty / uncertainty+diversity / oracle\n\n"
      "Then at 256 points: human tile review, routed 3 ways (100 tiles).",
      img="figs/reconstruction_cell_256.png")
slide(4, "Finding 1: naive uncertainty is a trap",
      "At 256 points (cell): RMSE random 0.074, naive uncertainty 0.122,\n"
      "uncertainty + diversity 0.036. Same model, same budget.\n"
      "Batch selection without diversity collapses — even for an oracle.",
      img="figs/budget_curves_cell.png")
slide(5, "Finding 2: route the human",
      "5 uncertainty-routed reviews: F1 0.924 -> 0.995. 10 reviews: 1.000.\n"
      "Random routing after 40 reviews: 0.951.\n"
      "Expert attention is ~10x more efficient where the model is unsure.",
      img="figs/human_review_cell.png")
slide(6, "Know when to stop = a budget curve",
      "Not a threshold. The curve shows where measurement stops buying accuracy.\n\n"
      "Same protocol: acoustic rare-event sensing, elder-care monitoring.\n"
      "Microscopy is its cleanest testbed.\n\n"
      "Code, figures, results, agent ledger: public repository.\nThank you.")
print("slides done")
