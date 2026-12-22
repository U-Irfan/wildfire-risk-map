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
JOB B  run_extra.bat   (Earth Engine pulls, resumable)
-----------------------------------------------------------------
Needs: earthengine-api (already installed and logged in), numpy.
Project id: wildfire-final-year (change with --project if needed).

1. Make a folder, e.g. C:\wildfire\pc_run, and unzip pc_run_extra.zip into
   it (pull_extra.py, run_extra.bat, README_RUN.txt).
2. Copy next to them: samples_all.csv, samples_xover.csv,
   samples_mapmonth.csv, and any new_samples_*.csv files you were given.
3. Plug the PC in. Double-click run_extra.bat.
   (To include the patch pull, open a command prompt in the folder and run
    run_extra.bat --patches   - it shows the cost estimate and asks Y/N;
    with no answer in 10 minutes it skips the patches.)
4. Stage 1 (check, 1-3 min) logs in, checks every dataset and band name,
   does a small dry run per samples file, measures time and cost per
   request and prints the estimates. If it fails, nothing else starts.
   Then it runs unattended:
     stage 2  history60 + clim for samples_all / xover / mapmonth
     stage 3  history60 + static + clim for each new_samples_*.csv
     stage 4  patches (only with --patches)
   The script keeps Windows awake while it runs. Do not shut down, restart
   for updates or close a laptop lid.
5. When the window says Finished, upload every extra_stage*.zip file and
   run_extra_log.txt. Each stage zips its own results, so if a later stage
   is still running or failed you can upload the finished ones already.

If it stops (power cut, error, Ctrl+C, quota): double-click run_extra.bat
again. It skips everything already saved and carries on. Each pull also
retries its missing samples itself up to 3 times, 10 minutes apart.
If the check says to log in: open a command prompt, run
   earthengine authenticate
then run the .bat again.
If a zip is too big to upload, run in the folder:
   python pull_extra.py zip --zip-split-mb 200
(one zip per file, large CSVs split into ~200 MB parts).
Quick manual test (200 samples, about a minute):
   python -u pull_extra.py history60 --samples samples_all.csv --limit 200

Expected run time and Earth Engine cost (8 workers). The check prints
measured numbers that replace these assumptions; read them in the log.
  file / pull              requests   time     EECU-hours (assumed)
  samples_all   history60     3,691   ~12 min   2.1
  samples_all   clim            366   ~11 min   3.1
  samples_xover history60     3,413   ~11 min   1.9
  samples_xover clim            366   ~11 min   3.1
  samples_mapmonth history60 ~3,900   ~12 min   2.2
  samples_mapmonth clim        ~190    ~6 min   1.6
  stage 2 total                       ~1 h     ~14
  new samples (~450k, 2001-2020, 11 states):
    history60 ~14,600 (~46 min, 8.1), static ~7,300 (~23 min, 4.1),
    clim ~730 (~23 min, 6.1)          stage 3 ~1.5 h  ~18
  patches, all ~450k: ~21,900 requests, ~3.8 h, ~61 EECU-h. By default one
    run does at most 100,000 samples (~13 EECU-h) and refuses to start if
    the estimate is above 40 EECU-h (--max-eecu-hours); run again for more.
Your Community tier allows 150 EECU-hours a month. Stages 2+3 use roughly
a fifth of that. If the monthly quota runs out, requests fail, the script
stops after 12 failures in a row and the next month's run resumes.
Outputs on disk: about 2.9 KB per sample per 60-day file (features60_all
~220 MB, mapmonth ~450 MB, 450k new samples ~1.3 GB); zips are smaller.

-----------------------------------------------------------------
TECHNICAL NOTES (job B)
-----------------------------------------------------------------
Columns (all CSVs start with sample_id; missing values are left empty,
never 0, e.g. sea pixels or masked days):
  features60_<tag>.csv  <band>_d0 .. <band>_d59 for the 7 ERA5-Land bands
      temperature_2m_max, temperature_2m_min, dewpoint_temperature_2m,
      total_precipitation_sum, u_component_of_wind_10m,
      v_component_of_wind_10m, volumetric_soil_water_layer_1
      (ECMWF/ERA5_LAND/DAILY_AGGR, scale 11132 m). Window [date-60, date):
      d0 = date-60 ... d59 = date-1; the sample day is excluded. The 10- and
      30-day models use the last 10 / 30 columns of each band.
  clim_<tag>.csv  <band>_clim_mean, <band>_clim_sd for the same 7 bands.
  static_<tag>.csv  NDVI, EVI (MOD13A1 raw values, x0.0001 for the index;
      latest 16-day composite starting in [date-64, date-15)), elevation (m),
      slope, aspect (degrees, ee.Terrain on SRTMGL1 at 30 m),
      population_density (GPWv4.11, nearest of 2000/05/10/15/20).
  patches_<tag>/shard_NNNNN.npz  5,000 samples each (sorted by date, id):
      sample_id, date, lat, lon, ok; static float16 [n,15,15,5] = NDVI, EVI,
      elevation, slope, population_density (NaN = missing); lst_raw uint16
      [n,10,15,15] MOD11A1 LST_Day_1km (K = raw*0.02, 0 = missing; day 0 =
      date-10, day 9 = date-1). 1 km grid in EPSG:5070 centred on the
      sample's pixel, row 0 = north (SRTM/MODIS come from EE's image
      pyramids at 1 km, so slope is the slope of the 1 km terrain).
  Values are rounded to sensible precision (e.g. 0.001 K, 1e-7 m of rain)
  to keep files small; --full-precision keeps every digit.

How the pulls are batched (why they are cheap):
  history60: one request per sample DATE (up to 40 points): the 60 daily
  images are stacked into one 420-band image (toBands) and sampled at all
  points with reduceRegions. About 23 samples share each request, so the
  60-day pull reads about 2.6 daily images per sample, against 10 per
  sample for the old one-request-per-sample 10-day pull.
  clim: the climatology depends only on the day of year, not the year.
  So samples are grouped by day of year (366 groups, up to 1,000 points per
  request). Each request filters 1991-2020 with
  ee.Filter.calendarRange(doy-15, doy+15, 'day_of_year') (it wraps across
  New Year by itself when start > end), reduces the ~930 daily images with
  mean + stdDev (population SD) and samples every point of that day of year
  at once. That is 366 reductions per samples file instead of one per sample
  (74,568 for samples_all), i.e. about 200x fewer. 5-day buckets would cut
  it 5x more but shift the window by up to 2 days; at ~3 EECU-hours per file
  the exact day-of-year version is affordable. A Drive export
  (Export.table.toDrive) would cost about the same compute and adds a manual
  download step, so it is not used. In leap years the day of year after
  28 Feb is one day later than in other years; with a +-15 day window this
  does not matter.
  The climatology image is given ERA5-Land's native projection, so points
  fall in the same 0.1 degree cells as the daily values.
  static: one request per date (up to 100 points), sampled at 30 m.
  patch: one request per date (up to 25 points): bands reprojected to 1 km
  and turned into 15x15 arrays with neighborhoodToArray.

Robustness: 8 threads, one .getInfo() per request, high-volume endpoint
(falls back to the standard one). Up to 6 tries with exponential backoff
(1-3 s, 2-6 s, ... up to 60 s) on any Earth Engine error (429 too many
requests, timeouts, internal errors). A request that still fails is split
in half and retried; a single sample that still fails is written to
<output>_failed.csv and the run carries on. 12 failed requests in a row
stop the run (quota exhausted, outage). Rows are appended to the output and
flushed to disk every 500 rows or 20 s; on restart the output is read, a
half-written last line is removed and finished sample_ids are skipped.
Patch shards are written whole (temporary name, then renamed) and finished
shards are skipped. Progress (rate per minute and ETA) is printed every
1,000 samples and written to run_extra_log.txt.
