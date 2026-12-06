# M4 Rose Visual Fix

The original rose camera was centred at Y=0 with a vertical view height of 25.
The rose stem reaches Y=18 and the petal geometry extends above the stem tip,
so the upper flower head was outside the camera's visible range.

The camera is now centred at Y=10.5 with a vertical view height of 26, framing
the stem and flower head together.

The rasterizer also previously scanned every output cell for every small
surface patch. It now limits sampling to each projected primitive's bounding
rectangle. This is especially important for the many tessellated petal patches.

This patch deliberately does not redesign the petal-generation model. First
verify the complete composition and bloom silhouette with the corrected
framing; then assess whether petal shape, overlap, and botanical detail need
a separate artistic iteration.
