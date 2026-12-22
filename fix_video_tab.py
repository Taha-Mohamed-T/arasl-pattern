"""Finds the ArASL dashboard file that contains the video crop code and fixes it.

HOW TO RUN
    Put this file in the folder with the dashboard code, then:
        py fix_video_tab.py

It searches this folder and its subfolders for the crop line, patches the file it
belongs to, backs it up to <name>.bak, and checks the result still parses.
If it cannot find the line it prints a report instead of changing anything.
"""
import ast
import os
import shutil
import sys

MARKERS = ("np.where(gray < 100)", "crude hand crop")

NEW_BLOCK = """            if hand_crop:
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

SELF = os.path.basename(__file__)
BLOCK = {"arasl_video_crop_patch.py", "patch_arasl_app.py", "fix_video_tab.py"}


def candidates():
    out = []
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if not d.startswith((".", "__pycache__", "venv", "env"))]
        for f in files:
            if f.endswith(".py") and f not in BLOCK:
                out.append(os.path.join(root, f))
    return sorted(out)


def read(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.readlines()


def patch(path, lines):
    start = next(i for i, l in enumerate(lines) if any(m in l for m in MARKERS))
    end = start
    while lines[end].strip() != "crop = gray":
        end += 1
        if end - start > 12:
            return None, "found the crop line but not its end"
    new = list(lines)
    new[start:end + 1] = [NEW_BLOCK]

    anchor = [i for i, l in enumerate(new) if "conf_floor = c3.slider" in l]
    if len(anchor) != 1:
        return None, "found the crop block but not the confidence-floor slider"
    new.insert(anchor[0] + 1, CHECKBOX)

    text = "".join(new)
    try:
        ast.parse(text)
    except SyntaxError as exc:
        return None, "patched file would not parse: %s" % exc
    return text, "ok"


def main():
    files = candidates()
    print("scanning %d .py files in %s" % (len(files), os.getcwd()))
    print("")

    hits = []
    for f in files:
        try:
            lines = read(f)
        except Exception:
            continue
        if any(any(m in l for m in MARKERS) for l in lines):
            hits.append(f)

    if len(hits) == 1:
        target = hits[0]
        lines = read(target)
        if any("hand_crop = st.checkbox" in l for l in lines):
            print("already fixed:", target)
            return
        text, status = patch(target, lines)
        if text is None:
            print("stopped, nothing changed:", status)
            return
        shutil.copyfile(target, target + ".bak")
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(text)
        print("FIXED:", target)
        print("  backup:", target + ".bak")
        print("  syntax check: OK")
        print("")
        print("Next: stop streamlit (Ctrl+C), start it again, upload the same clip,")
        print("and leave 'Crop the hand region' UNCHECKED.")
        return

    if len(hits) > 1:
        print("the crop line appears in more than one file, nothing changed:")
        for h in hits:
            print("  ", h)
        print("")
        print("Run:  py fix_video_tab.py <the right file>")
        return

    print("the crop line was not found in any .py file here.")
    print("")
    print("Here is what each file actually contains around 'crop' / 'gray':")
    for f in files:
        try:
            lines = read(f)
        except Exception:
            continue
        interesting = [(i + 1, l.rstrip()) for i, l in enumerate(lines)
                       if "crop" in l.lower() or "gray" in l.lower()]
        if not interesting:
            continue
        print("")
        print("--- %s (%d lines, %d matches)" % (f, len(lines), len(interesting)))
        for n, l in interesting[:20]:
            print("   %5d: %s" % (n, l[:120]))
    print("")
    print("Paste this output back and I will point at the exact file.")


if __name__ == "__main__":
    main()
