# A Project based on Skylink-V2X

## Dataset collecting

1. Use `scripts/collect_variant_dataset.sh` (remember to add the param `--record_airv2x`).
2. Specify route xml files which are located under `route_evaluatoin/routes`.
3. Refer to the script file for more parameter selection.

## Dataset visibility visualization

1. Use `tools/visibility/generate_visibility_mask.py`.
2. Param example:

```
--ego-clear-polygon
--ego-clear-margin 3
--save-overlay
--save-bev-debug
--include-first-vehicle-blocker
--allow-relaxed-vehicle-blocker
--first-vehicle-blocker-min-hits 3
```

## Converting dataset to nuscenes-like

1. Use `tools/nuscenes_export/export_to nuscenes.py`.
2. Param example:

```
--run-folder where the timestamp folder lives
--out-root nuscenes_export/
--ego-mode drone
--copy-mode copy
--channel-map tools/nuscenes_export/mappings/channel_map_default.json
--category-map tools/nuscenes_export/mappings/category_map_default.json
--nus-version v1.0-trainval
```
## Starting Carla and Airsim

1. Scripts will launch CARLA
2. Starting Airsim
```
sh ./Blocks.sh -windowed -ResX=1280 -ResY=720 -nullrhi -nosound -nopause
```