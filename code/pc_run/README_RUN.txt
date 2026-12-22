PC RUN INSTRUCTIONS  (two separate jobs, A and B)
=================================================

Both jobs run on your Windows PC. Each is one double-click on a .bat file.
Each can be stopped and started again.

-----------------------------------------------------------------
JOB A  run_blocks.bat   (WUI blocks + fires + 5 km map grid)
-----------------------------------------------------------------
Needs no Earth Engine. Needs the SILVIS WUI download and your FOD sqlite.

1. Download the WUI data
   SILVIS Lab "WUI change 1990-2020" (Radeloff et al., USFS Research Data
   Archive RDS-2015-0012-4): silvis.forest.wisc.edu/data/wui-change/
   Get the census-BLOCK version (housing density 1990-2020), either the whole
   US file CONUS_WUI_block_1990-2020_change_v4.gdb, or the per-state files
   for WA OR CA NV ID MT WY UT CO AZ NM. Unzip it (you need the .gdb FOLDER).
2. Make a folder, e.g. C:\wildfire\blocks, and put in it:
     export_blocks.py, run_blocks.bat, README_RUN.txt   (from pc_run_blocks.zip)
     the unzipped .gdb folder (or a folder holding the per-state .gdb folders)
     FPA_FOD_20221014.sqlite   (a Data\ subfolder is fine too)
3. Double-click run_blocks.bat.
   Step 1 lists the layers and fields and checks that the needed fields were
   found (about a minute). Step 2 does the export (roughly 15-60 minutes;
   the US file has about 8-11 million blocks, only the 11 western states are
   kept).
4. When it says ALL DONE, upload blocks_outputs.zip (about 100-250 MB).
   If anything fails, upload blocks_export_log.txt instead.

If pip cannot install geopandas/pyogrio on Python 3.15 (no ready-made
wheels yet), install Python 3.13 from python.org and run
   py -3.13 -m pip install geopandas pyogrio
   py -3.13 -u export_blocks.py --inspect
   py -3.13 -u export_blocks.py

What it writes:
  blocks_west.csv.gz       block_id, state, lat, lon (centroid, WGS84,
                           computed in EPSG:5070), area_km2, huden_<year>,
                           veg_<year>, wui_flag_<year> (0 non-WUI,
                           1 intermix, 2 interface), wui_class_<year>,
                           is_wui_<year> (1 = intermix or interface)
  fires_in_wui_west.csv    FOD fires 2001-2020 in the 11 states, with the
                           block each falls in (point in polygon) and that
                           block's columns; wui_decade and is_wui_at_fire use
                           the latest WUI map at or before the fire year
                           (2001-09 -> 2000, 2010-19 -> 2010, 2020 -> 2020).
                           Fires outside every block keep empty block columns.
  grid_points_west.csv.gz  5 km grid cell centres (EPSG:5070) whose centre lies
                           in a block that is WUI in 2010 or 2020, with that
                           block's columns (these become the daily map cells)
  blocks_fields_matched.json  which source field went into which column

If the field check fails, the log prints every field name. You can force a
field by hand, e.g.
   python export_blocks.py --map block_id=BLK20 --map huden_2020=HUDEN2020

-----------------------------------------------------------------
JOB B  run_extra.bat   (Earth Engine pulls)  - see pc_run_extra.zip
-----------------------------------------------------------------
(Instructions for job B are in the README inside pc_run_extra.zip.)
