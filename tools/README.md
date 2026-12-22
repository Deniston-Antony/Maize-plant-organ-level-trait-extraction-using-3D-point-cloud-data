# Rebuilding the guide

The guide is a static site: `index.html`, `css/`, `js/` and `data/`. There is no build step.

## After a change to plant_structure.py

1. Run the program once over all shoots so that `all_shoots.csv` is current (`python PlantStructure/plant_structure.py --all`).
2. Export the example shoots, the code map, the parameter list and the results (needs open3d, numpy, scipy):

   ```
   python tools/site_export.py PlantStructure/plant_structure.py data/GT_230705.bin <this branch>/data \
       <all_shoots.csv of the current code> <all_shoots.csv of the version before> P06-t2 P06-main P04-main
   ```

3. Check that the browser port still matches Python:

   ```
   python tools/serve.py . 8765 test_log.jsonl
   ```

   then open http://127.0.0.1:8765/test/test.html. It writes one JSON line per shoot to `test_log.jsonl`:
   the stem/leaf masks, DBSCAN, split, merge and final clusters, labels and IoU rows should show 0 differences,
   and the measurements should agree up to rounding.
4. If the code changed in steps 2 to 10, port the change to `js/engine.js` first.
   Also update the commit id in `js/core.js` (links to GitHub) and the texts in `js/chapters.js` and `js/reference.js`.
5. Commit and push this branch. GitHub Pages serves it at
   https://deniston-antony.github.io/Maize-plant-organ-level-trait-extraction-using-3D-point-cloud-data/
