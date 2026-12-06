from engine.rendering.output.png import PNGOutput
from examples.procedural_rose.blooming_rose import render_bloom_frame

output = PNGOutput(font_size=14)

stages = {
    "01-bud": 0.0,
    "02-half-bloom": 3.0,
    "03-full-bloom": 6.0,
}

for name, timestamp in stages.items():
    frame = render_bloom_frame(timestamp, colour=True)
    path = f"outputs/rose/{name}.png"
    output.save(frame, path)
    print(f"Saved {path}")
