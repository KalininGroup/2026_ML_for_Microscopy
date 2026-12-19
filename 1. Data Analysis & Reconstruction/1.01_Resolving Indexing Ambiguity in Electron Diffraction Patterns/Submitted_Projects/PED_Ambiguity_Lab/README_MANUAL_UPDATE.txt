PED Ambiguity Lab v0.1.1 — Manual spot review update

1. Wait until the current batch finishes. Stop the localhost server (Ctrl+C).
2. Unzip this update directly INSIDE the existing PED-Ambiguity folder,
   the one containing requirements.txt and pedambiguity. Accept replacement
   of existing program files. Do not extract into a new nested folder.
   Do not delete runs/; this retains your completed automatic batches.
3. Restart in PowerShell:
   & "$env:USERPROFILE\anaconda3\envs\aspirin\python.exe" -X utf8 -m pedambiguity serve --port 8765
4. Refresh the existing browser tab with Ctrl+F5. Under Previous completed runs,
   choose the completed batch and click Open completed run.
5. Select a frame and click Manual spot review.
   Toggle automatic circles, or click + Add spot to propose a visible peak.
   Then click Re-index this frame to obtain a separate manual revision.
   Manual clicks are checked against measured pixels and can be rejected.
   The automatic results and CSV files remain unchanged.

This update installs no new libraries. Manual results are exploratory; branch
labels can change with a new orientation and are not independently certified.
