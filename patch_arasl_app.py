"""Patch app.py so the video tab stops cropping dataset frames.

Usage, from the folder that holds app.py:
    py patch_arasl_app.py app.py

It writes app.py.bak first, makes two edits, and prints what changed.
"""
import sys

OLD_START = "ys, xs = np.where(gray < 100)"
OLD_BLOCK = """            if hand_crop:
                mask = (gray < 100)
                frac = float(mask.mean())
                # only crop when the dark region is a plausible hand, not the background
                if 0.02 < frac < 0.85:
                    ys, xs = np.where(mask)
                    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
                    pad = 10
                    crop = gray[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
                    if crop.size == 0:
                        crop = gray
                else:
                    crop = gray
            else:
                crop = gray
"""
CHECKBOX = """    # the model was trained on full 64x64 frames, so cropping is off by default
    hand_crop = st.checkbox(
        "Crop the hand region (use for camera clips; leave off for dataset frames)",
        value=False,
    )
"""


def main(path):
    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()

    with open(path + ".bak", "w", encoding="utf-8") as fh:
        fh.writelines(lines)
    print("backup written:", path + ".bak")

    # 1) the crop block: from the "ys, xs = np.where" line through the 7 lines after it
    start = next(i for i, l in enumerate(lines) if OLD_START in l)
    end = start
    while not lines[end].strip() == "crop = gray":
        end += 1
        if end - start > 12:
            raise SystemExit("could not find the end of the crop block near line %d" % (start + 1))
    replaced = end - start + 1
    lines[start:end + 1] = [OLD_BLOCK]
    print("replaced the crop block: %d lines at line %d" % (replaced, start + 1))

    # 2) the checkbox, right after the confidence-floor slider
    anchor = next(i for i, l in enumerate(lines) if "conf_floor = c3.slider" in l)
    lines.insert(anchor + 1, CHECKBOX)
    print("inserted the hand_crop checkbox after line %d" % (anchor + 1))

    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(lines)
    print("patched:", path)
    print("now restart streamlit and re-run the same clip with the checkbox off")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "app.py")
