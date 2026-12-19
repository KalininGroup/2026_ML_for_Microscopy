# LaminaMorph Web

## LaminaMorph 1.1

[Open the app](https://laminamorph.streamlit.app/) or run locally with Python 3.11. Install requirements with `python -m pip install -r requirements.txt` and start with `python -m streamlit run app.py`.

### Try the six workspaces

- **AI Research Studio** accepts one or more grayscale images. Drop files and ask “Segment these images”. Supply the modality and native pixel size when prompted. Use “TEM, 5.51 nm/px” only for fields with that calibration. For mixed batches, reply separately, for example “#1: TEM 5.51 nm/px”. Ask “Show a histogram and P90 map” or “Compare quadrants”. Results are per field. Start a new conversation to change inputs.
- **Morphometry** offers a synthetic demo, Predict and Extract from annotated. In Predict, select Validate prediction to compare with a separate binary reference or the same NeXus event2. Confirm image alignment and annotation completeness. Red marks false positives, blue marks false negatives and green marks agreement.
- **Annotate** lets you brush, erase and fill closed contours. Prepare and download a new NeXus snapshot after every edit. The copy preserves the original metadata. Only use a clean event1 for prediction.
- **2D viewer**, **Multi-scale registration** and **Serial sections · 3D** support overlay review, field alignment and propagation. Inspect proposed masks before measuring them.

### Models and limitations

The app retrieves the [v1.0.0 model bundles](https://github.com/Juaco2r/LaminaMorph/releases/tag/v1.0.0) on demand and checks them against the manifest. No training data are required for inference. E6 TEM used all nine annotated fields. E4 SEM adapts to one labeled section. Neither has independent performance estimates here. Earlier two-fold experiments achieved mean per-field Dice of 49.3% (E4) and 48.6% (E5). Review segmentation errors before interpreting measurements.

Python estimates full mask width as twice the centerline distance to background at eligible points. Spatial samples are correlated. An apparent gap may be a segmentation error.

### Optional AI

Use authorized, de-identified files only. Streamlit processes uploads on its host. Local tools use English and Spanish keywords. Claude requires server-side ANTHROPIC_API_KEY and LAMINA_AI_ACCESS_CODE (at least nine characters). Keep both outside Git. With consent the app can share questions, measurements, recent exchanges and optional resized previews with Anthropic. Avoid identifiers. Treat interpretations as research suggestions. Run tests with `python -m unittest`.

## MIC Hackathon 2026 · Challenge 1.11

[Methods](METHODS.md) · [Experimental SEM results and scripts](tools/sem/README.md) · [Model downloads](https://github.com/Juaco2r/LaminaMorph/releases/tag/v1.0.0)

On a previously examined region of SBF-SEM section 0031, averaging predictions from three registered sections improved Dice from 14.65% to 21.31% at a fixed threshold of 0.3. Precision remained low at 14.92%. This experiment runs separately from the web app. Review masks before measurement.

### Credits

José Rodríguez Rojas, University of Barcelona. The editor adapts viewport refresh behavior from my earlier HistoAnnotator work. Sara Timm and Christoph Koch provided the [challenge data](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ). The project uses [nnU-Net](https://doi.org/10.1038/s41592-020-01008-z), PyTorch, OpenCV, scikit-image, Streamlit, Plotly and optional Anthropic Claude.

## Spatial tools
Open the sidebar workspace switcher. 2D viewer blends an optional matching mask. Multi-scale registration uses SIFT, ratio filtering and RANSAC similarities. Choose the widest field. Transforms map resized previews to mosaic pixels. Unconnected fields are listed. The mosaic prioritizes smaller transformed pixels. Serial sections accepts naturally sorted files or a multipage TIFF and a matching seed mask. Choose the seed by filename. Without a mask it renders stacked intensity surfaces. With propagation enabled it shows a subsampled point cloud. Bidirectional Farneback flow rejects round-trip errors above 2 working pixels. Inspect proposals slice by slice. There is no physical Z or 3D measurement. Spatial processing uses up to 1280 px per side, maximum 16 planes. Do not quantify preview masks. For native morphometry use the Morphometry workspace. Synthetic examples are available for registration and 3D.

