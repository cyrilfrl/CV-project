# Phase 0

- [ ] Phase 1 videos
    - stable phone
    - 1 to 3 people pass in front of the camera as well as other moving objects
    - 1 indoor/1 outdoor
- [ ] Phase 2 videos
    - sideways oscillations left to right and right to left for 1 minute
    - no people on the video
    - 1 indoor/1 outdoor
- [ ] Phase 3 videos
    - sideways oscillations left to right and right to left for 1 minute
    - 1 to 3 people on the video as well as moving objects
    - 1 indoor/1 outdoor

# Phase 1
- [ ] adapt pipeline to work with __init__, update, segment, _background
- [ ] frame differencing
    - [ ] adapt interface
- [ ] ViBe
    - [x] vectorize initialization
    - [ ] implement segmentation
    - [ ] improve speed (https://kernprof.readthedocs.io/en/latest/)
- [ ] single Gaussian
- [ ] MOG

# Phase 2
- [ ] homography/feature detection and matching (Harris corners, RANSAC), image warping/blending and cylindrical or spherical projection


# Protocol for Data Capture

1. hold phone still
    1.1 start video capture (static)
2. transfer files
3. push to github as lfs and submit
4. store files in /YYY-MM-DD

# Use
```bash
uv run main --max-frames 180 --step-frames 45 --video <mettre video dans /data puis nom.mp4 ici>
uv run main --max-frames 450 --step-frames 15
```

For frame differencing:
```bash
uv run main --segmentation DIFF --max-frames 400 --step-frames 1
```
Note that if you film at *30FPS* it means you are gonna read the first

uv run main --max-frames 2000 --step-frames 1 --segmentation DIFF
uv run main --max-frames 2000 --step-frames 1 --segmentation VIBE
uv run main --max-frames 2000 --step-frames 1 --segmentation VIBE --size 480 270

<<<<<<< HEAD


# TODO
- faster human segmentation process (maybe not NN)
- segmentation include objects around people (bag, ...)
- apply smoothing only where 0 from outside border to inside
- temporal diff. for movements detection
=======
![alt text](/fig/image.png)

# TODO
- website choose hide or display people (panorama, static no people, panorama no people)
- video stabilization
- train/fit

uv run main --video group_2_phase3_pan_dynamic_indoor.mp4 --max-frames 2000 --step-frames 5 --size 760 340 --phase 3

uv run main --video group_2_phase2_pan_outdoor.mp4 --max-frames 2000 --step-frames 5 --size 760 340 --phase 3

# outside montefiore no one moving background easy
uv run main --video group_1_phase3_pan_dynamic_outdoor.mp4 --max-frames 2000 --step-frames 5 --size 760 340 --phase 3

# outside montefiore no one moving background easy high resolution
uv run main --video group_1_phase3_pan_dynamic_outdoor.mp4 --max-frames 2000 --step-frames 5 --size 760 340 --phase 3 --ultra

uv run main --video group_5_phase3_pan_dynamic_indoor.mp4 --max-frames 2000 --step-frames 5 --size 760 340 --phase 3 --ghostify

# b4 diapo bertho
C:\Users\Cyril\Desktop\M1Q1\CV\project>uv run main --video group_1_phase3_pan_dynamic_outdoor.mp4 --max-frames 2000 --step-frames 5 --size 760 340 --phase 3


# Use
## phase 1

## phase 2
1. uv run main --step-frames 5 --size 1480 660 --phase 2 --video group_1_phase2_pan_outdoor.mp4

## phase 3
1. uv run main --step-frames 5 --size 960 540 --phase 3 --video group_1_phase3_pan_dynamic_outdoor.mp4
2. uv run main --step-frames 15 --size 1920 1080 --phase 3 --video group_2_phase2_pan_outdoor.mp4
3. uv run main --step-frames 15 --size 1920 1080 --phase 3 --video group_1_phase3_pan_dynamic_indoor.mp4






1. uv run main --step-frames 5 --size 760 340 --phase 3 --robust
>>>>>>> branch-zobumid
