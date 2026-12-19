# TileBac membrane review

Run the Streamlit app locally on macOS or Linux. From the parent directory, open the folder containing `app.py`.

```sh
cd TileBAC-Membrane-UI
```

## 1. Set up once

Skip this step if the environment and model are already installed. Use Python 3.11 for a fresh setup. Internet access is needed to download dependencies, the model and a demo image.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python download_model.py
```

## 2. Start the app

Run this command each time you want to launch the app.

```sh
.venv/bin/python -m streamlit run app.py
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). Keep the terminal open while using the app. Press **Ctrl+C** in the terminal to stop it.

## 3. Review a tile

1. Try the demo or upload an 8-bit JPEG, PNG or single-frame TIFF (1024 × 1024 or 2048 × 2048 pixels, up to 16 MB).
2. Scroll to **Detected gaps** to view all grayscale and overlay close-ups side by side. Check coverage and measurements before interpreting the result.
3. Choose **Save overlay**, **View JSON** or **Download JSON**.

The app detects membrane gaps. It cannot confirm biological damage. See [project notes](PROJECT_NOTES.md) and [model sources](models/README.md).
