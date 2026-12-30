PHASE 2 - contiguous US, gridMET 4 km
=====================================
Double-click run_phase2.bat. That's all.

* First run sets up a Python 3.12 environment on D:\wildfire_data (10-20 min,
  about 5 GB incl. the GPU build of PyTorch), then runs the steps.
* Big data goes to D:\wildfire_data (gridMET is about 40 GB).
* Safe to close the window at any time (e.g. at night). Next double-click
  carries on where it stopped; finished work is never redone.
* Progress: logs\phase2.log and logs\status.json in this folder.
* New steps get added to this folder as files p2_*.py; they are picked up
  automatically the next time it runs.
