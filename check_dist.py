from pathlib import Path
from itertools import combinations
from shapely.geometry import Polygon
import sys


label_path = Path(sys.argv[1])

# Replace with the actual image dimensions
image_width = 2448
image_height = 3264

# Optional: select the class ID representing eggs.
# Set to None to compare every annotated instance.
egg_class_id = 0

instances = []

for line in label_path.read_text().splitlines():
    values = line.split()
    class_id = int(values[0])

    if egg_class_id is not None and class_id != egg_class_id:
        continue

    coords = list(map(float, values[1:]))

    points = [
        (coords[i] * image_width, coords[i + 1] * image_height)
        for i in range(0, len(coords), 2)
    ]

    polygon = Polygon(points)

    if polygon.is_valid and not polygon.is_empty:
        instances.append({
            "class_id": class_id,
            "polygon": polygon,
            "centroid": polygon.centroid,
        })

if len(instances) < 2:
    print("Need at least two valid instances of the selected class.")
else:
    pairs = []

    for i, j in combinations(range(len(instances)), 2):
        a = instances[i]["polygon"]
        b = instances[j]["polygon"]

        edge_distance = a.distance(b)
        center_distance = instances[i]["centroid"].distance(
            instances[j]["centroid"]
        )

        pairs.append((edge_distance, center_distance, i, j))

    pairs.sort()

    for edge_distance, center_distance, i, j in pairs:
        print(
            f"Instance {i} and {j}: "
            f"edge gap = {edge_distance:.1f} px, "
            f"center distance = {center_distance:.1f} px"
        )

    closest = pairs[len(pairs) - 1]
    print(
        f"\nClosest pair: instances {closest[2]} and {closest[3]}, "
        f"gap = {closest[0]:.1f} pixels"
    )