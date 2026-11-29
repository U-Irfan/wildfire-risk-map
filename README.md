# Wildfire risk map – California WUI

Prototype app for my University of Surrey final-year project, *Building wildfire resilience: predicting wildfire events at the wild-urban interface using deep learning and multimodal data*.

**Live site:** https://u-irfan.github.io/wildfire-risk-map

It shows the daily wildfire risk for 5 km cells in California's wildland-urban interface (WUI) during October 2019. Risk comes from random forest models trained on 2012–2018 data: weather (ERA5-Land, GRIDMET), vegetation (MODIS), terrain (SRTM), population (GPWv4) and fire history (FPA FOD). It is shown as each cell's rank that day, from 0 to 99. Dots mark the fires that actually happened that day.

Controls: use the slider or arrow keys to change the day. Scroll or pinch to zoom, drag to move around, and click a cell to see its details. Risk levels (Low, Moderate, High, Very high) show the observed fire rate at that level in October 2019 as a multiple of the average.

**Explain this cell:** on this site the explanation comes from a fixed template using the cell's own values. In the Claude-hosted version, two AI agents write it instead: an analyst picks the drivers and an explainer writes them up. Every number in the answer is then checked against the map's data.

Everything is in a single file, `index.html`, with the data built in.
