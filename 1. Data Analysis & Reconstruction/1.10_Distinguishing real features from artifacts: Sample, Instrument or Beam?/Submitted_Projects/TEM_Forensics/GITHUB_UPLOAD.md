# Uploading TEM Forensics

1. Unzip `TEM-Forensics-github-upload.zip`. You get the folder `tem-forensics/`.
2. Use one of these:
   - New repository: create an empty repo on GitHub, then from inside `tem-forensics/` run:
     ```
     git init && git add . && git commit -m "TEM Forensics: trained in the twin"
     git branch -M main && git remote add origin https://github.com/Alif1831/TEM-Forensics.git && git push -u origin main
     ```
   - Your existing TEM Forensics repo: replace its contents with this folder and commit. The v2 docs are kept in `docs/v2/`.
3. Check: `python -m pip install -r requirements.txt && bash run_all.sh` compiles, replays and passes 7 tests and rewrites `outputs/`. Nothing should change.
4. The README header and the PDF already link the repo and the Google Drive folder. Open both links while signed out to check they are public.
