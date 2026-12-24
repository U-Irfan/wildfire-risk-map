# Wildfire risk map – California WUI

Prototype app for my University of Surrey final-year project, *Building wildfire resilience: predicting wildfire events at the wild-urban interface using deep learning and multimodal data*.

**Live site:** https://u-irfan.github.io/wildfire-risk-map

It shows the daily wildfire risk for 5 km cells in California's wildland-urban interface (WUI) during October 2019. The map model is a random forest trained on 2012–2018 data: 10-day weather summaries (ERA5-Land), vegetation (MODIS), terrain (SRTM), population (GPWv4), fire history (FPA FOD) and housing / WUI blocks (SILVIS). LightGBM, the best model on the matched 2019 samples, can be shown for comparison; on the real October 2019 map the random forest ranks cells better (the app's "How good is this map?" panel gives the numbers). The first prototype's three models are kept as rank-only options. Dark dots mark the fires that actually started that day.

Each cell shows a prior-corrected estimate of fire starts per 1,000 cell-days (approximate: the correction assumes random no-fire training samples, ours are matched, and it underestimates the riskiest cells), a risk level (Low, Moderate, High, Very high: an estimate below 0.5×, 0.5–1.5×, 1.5–3× and 3× or more the October 2012–2018 base rate; the legend gives the fire rate then observed at each level as a multiple of the October 2019 rate) and its rank that day (0–99). Clicking a cell shows the five input groups that push its score up or down most (exact TreeSHAP values) and its inputs. A "How good is this map?" panel gives the October 2019 capture rates, AUROC and estimated vs observed fires. These are measured on the same month that was used to choose the map model (October 2019, a validation month), so they are optimistic; October 2019 was 1.6× busier than an average October; the locked 2020 test is still to come.

Controls: slider, buttons or arrow keys (Home / End) change the day. Scroll or pinch to zoom, drag to move around, + / − keys zoom.

**Explain this cell:** on this site the explanation comes from a fixed template that uses only the numbers in the cell panel. In the Claude-hosted version, two AI agents write it instead: an analyst picks the drivers and an explainer writes them up. Every number in the answer is then checked against the map's data.

Everything is in a single file, `index.html`, with the data built in. It is built by `code/app/build_app_data.py` from `code/app/page.html`.
