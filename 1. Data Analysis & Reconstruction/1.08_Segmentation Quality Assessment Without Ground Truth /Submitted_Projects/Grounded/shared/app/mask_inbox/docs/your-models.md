# Where your models go wrong

Find out what each of your models gets wrong, and which images to correct and retrain on first. Click **Where your models go wrong** in the inbox. For each model you see:

- **Its main mistake,** for example "model_3 marks Vacuum where the others say Lamella", and in how many images. If these show only a few scenes, it says so: then the problem may be those samples and not the model.
- **Dark or bright parts,** if most of a mistake is there.
- **Up to five images to correct first,** one of each scene, with the mistakes in red. "and 4 like it" counts the others of that scene.

## Save the list

It becomes `correct-first.csv`, one row for each image and model:

| Column | Meaning |
|---|---|
| `model` | The folder name of the model |
| `order` | 1 is the image to correct first for this model |
| `case` | The image |
| `why` | The biggest mistake of this model in this image |
| `compared_with` | `the other masks` or `your answers` |
| `images_like_it` | Other images of the same scene where this model also has mistakes |

## When you can use it

- **Flat images,** 10 or more, with [one folder of masks for each model](your-folder.md).
- **Three models or more:** a model counts as wrong where all others agree and it differs.
- **Two models:** answer questions in five images or more first, as nobody can tell which one is wrong.

Your answers and the spots you draw count more than the other masks.

## How far to trust it

We compared the page with masks that a person had corrected, for 132 lamella images and three models:

- **The main mistake** was the right one for all three models.
- **The images to correct first:** 14 of the 15 were among the fifth where that model is truly worst.
- **The model with the most mistakes** was right too.
- **It misses what all models get wrong.** For the best model, it found less than half of the mistakes.

We built the page on these same images, so expect a little less on yours. Not tested: other objects, and whether retraining on the list helps.
