PED Ambiguity Lab v0.1.2 — Image enhancement

1. Stop the localhost server after any current analysis completes.
2. Extract this ZIP directly inside your existing PED-Ambiguity folder
   (the one containing requirements.txt). Replace existing program files;
   keep the runs/ folder. No need to install additional dependencies.
3. Restart the server in PowerShell:
   & "$env:USERPROFILE\anaconda3\envs\aspirin\python.exe" -X utf8 -m pedambiguity serve --port 8765
4. In your existing browser tab press Ctrl+F5. Open a completed run from
   Previous completed runs and choose a frame.
5. Open Manual spot review. Use the Image enhancement panel. Click Weak
   spots preset, adjust sliders, optionally Compare original.
6. Use + Add spot to select measured peaks, then Re-index this frame.
   Display enhancement does not alter original intensities or position fitting.
   Smooth-background subtraction can create halos; use only for exploration.
