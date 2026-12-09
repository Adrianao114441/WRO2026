import glob
import os

dataset_dir = "Glass Sealant Inspection.v3-version3.yolov8"
converted = 0

for txt_path in glob.glob(os.path.join(dataset_dir, "*", "labels", "*.txt")):
    with open(txt_path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    new_lines = []
    changed = False
    for line in lines:
        parts = line.split()
        if len(parts) == 5:
            # Convert standard box (xc, yc, w, h) to 4-corner polygon
            cls = parts[0]
            xc, yc, w, h = map(float, parts[1:])
            x1 = max(0.0, xc - w / 2)
            y1 = max(0.0, yc - h / 2)
            x2 = min(1.0, xc + w / 2)
            y2 = min(1.0, yc + h / 2)
            new_lines.append(
                f"{cls} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}"
            )
            changed = True
            converted += 1
        elif len(parts) > 5:
            # Keep existing crack/scratch polygons untouched
            new_lines.append(line)

    if changed:
        with open(txt_path, "w") as f:
            f.write("\n".join(new_lines) + "\n")

# Clear old .cache files so YOLO rescans the updated labels
for cache_file in glob.glob(os.path.join(dataset_dir, "*", "*.cache")):
    os.remove(cache_file)

print(f"Done! Converted {converted} box labels into 4-point polygons and cleared cache.")
