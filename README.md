# 3D LUT generator

Tell it what a few colours should become, and it works out all the others. Use the result on a photo, on your webcam while you watch, or in a video editor.

![A lake photo breaks up into dots that fly into a colour cube. The green dots move to orange, and the photo comes back in autumn colours.](images/demo.webp)

**[Try it in your browser](https://asadbaiig.github.io/portfolio/#lut).** Pick a look, turn the cube, change the colours and save your own.

## What it does

- Builds a colour table, called a 3D LUT, from a few pairs such as "this green becomes that orange"
- Fills in every other colour with inverse distance weighting (IDW)
- Recolours photos and video with OpenCV, fast enough for a live webcam
- Saves and opens `.cube` files, the format that Premiere Pro and DaVinci Resolve use

![The same lake photo in four looks: Autumn, Golden hour, Teal and orange, and Cool film](images/looks.jpg)

## Run it

```
pip install numpy opencv-python

python lut.py looks/autumn.csv --photo images/skardu.jpg
python live.py
```

The first command saves `autumn.cube` and a recoloured copy of the photo. The second opens your webcam: move the mouse to move the line, press the space bar for the next look, and press Q to stop. For a video file, use `python live.py --video clip.mp4`.

**To make your own look**, copy a file from the `looks` folder and change the numbers. Each row is one pair: red, green and blue before, then red, green and blue after, from 0 to 255. If both halves of a row are the same, that colour is held in place.

## How it works

1. **The pairs.** The Autumn look has eight. Two greens turn brown and orange. The sky, rocks, roofs, black and white are told to stay.
2. **Every other colour** moves by a weighted average of the pairs' moves. A pair weighs 1 / distance², so the closest ones count most.
3. **The table.** This is worked out once, for 33 steps of red, green and blue: 35,937 colours.
4. **In between the steps**, the 8 entries around a colour are blended (trilinear interpolation). Without that, a smooth fade turns into bands:

   ![A smooth blue fade. Taking the nearest entry gives bands. Blending keeps it smooth.](images/between-steps.png)

5. **For video**, all 16.7 million possible 8-bit colours are worked out in advance. After that, each pixel needs a single lookup.

[how-it-works.ipynb](how-it-works.ipynb) goes through each step with pictures.

## Results

| Measure | Result |
|---|---|
| Error from using a table, on the lake photo | 0.08 of 255 on average with blending, 2.0 with the nearest entry |
| Speed at 1280 × 720 | 8 to 14 ms a frame, or 70 to 125 frames a second |
| Speed at 1920 × 1080 | 16 to 26 ms a frame, or 39 to 62 frames a second |

The speeds are for the recolouring alone, on an ordinary laptop, without using its graphics card.

**How far should a pair reach?** The weight is 1 / distance², but the 2 can be changed with `--power`. A higher power keeps each pair's effect closer to its own colour. The notebook tests this on 24 pairs from a colour chart: it hides one, predicts it from the other 23, and repeats that for all 24. A power of 4 predicts best. But it also makes harder edges between one pair's area and the next, so the looks here use 2, which stays smooth with only a few pairs.

![Line chart. The average miss falls from 19.4 at a power of 1 to 15.2 at a power of 4, then rises slowly to 16.3 at 8. Leaving the colour alone misses by 20.8.](images/power.png)

**The limit.** Even at its best, a hidden colour is off by about 15 of 255 on average. IDW is good at spreading a look smoothly from a few examples. It is not a precise way to correct colours that are far from all of them.

## Files

| File | What it does |
|---|---|
| `lut.py` | Builds the table, uses it, and saves and opens `.cube` files |
| `live.py` | The webcam and video window |
| `looks/` | The looks, as short CSV files |
| `how-it-works.ipynb` | Each step explained, with pictures |
| `test_lut.py` | Nine tests. Run them with `python -m pytest` |

`pip install -r requirements.txt` also installs what the notebook and the tests need.

Photo of Shangrila Resort, Skardu, by Muzammil Ahsan, from the [WordPress photo directory](https://wordpress.org/photos/photo/87463ef276/) (CC0).
