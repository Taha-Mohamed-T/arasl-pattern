# ---------------------------------------------------------------
# Patch for app.py, section "6. video letters"
# The crop below is the reason the video tab misclassifies dataset frames.
# Replace the block between "c1, c2, c3 = st.columns(3)" and the loop body.
# ---------------------------------------------------------------

c1, c2, c3 = st.columns(3)
stride = c1.slider("Frame stride", 1, 15, 5)
min_run = c2.slider("Minimum frames per letter", 1, 12, 3)
conf_floor = c3.slider("Confidence floor", 0.0, 0.9, 0.2, 0.05)

# NEW: the shipped model was trained on full 64x64 ArASL frames with no cropping.
# Cropping is an extra step it never saw, so it is off by default and only useful
# for camera clips where the hand sits in a larger scene.
hand_crop = st.checkbox(
    "Crop the hand region (use for camera clips; leave off for dataset frames)",
    value=False,
)

# ... keep the file upload, the VideoCapture loop and the release/unlink as they are ...

        results, preview = [], []
        for frame in frames[:200]:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if hand_crop:
                mask = (gray < 100)
                frac = float(mask.mean())
                # Only crop when the dark region is a plausible hand, not the background.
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

            small = np.asarray(Image.fromarray(crop).resize(C.IMG_SIZE), dtype=np.uint8)
            letter, p = predict_top3(model, meta, small)[0]
            results.append({"letter": letter, "confidence": p})
            if len(preview) < 8:
                preview.append((small, letter, p))

# ---------------------------------------------------------------
# Why the old line failed
# ---------------------------------------------------------------
# Old code, line ~586:
#
#     ys, xs = np.where(gray < 100)     # crude hand crop: darker pixels than the wall
#
# 1. The threshold is absolute. ArASL images vary a lot in exposure: some hands are
#    bright (mean intensity above 150). On those frames almost nothing falls under 100,
#    or the only dark pixels are the background and the sleeve, so the crop keeps the
#    wrong region and throws the hand away. That is the frame you saw in
#    "what the model sees": bright background, small dark blob on the left.
# 2. predict_top3() expects the same input the model was trained on: the full 64x64
#    grayscale frame. The Predict tab already does exactly that (to_gray64 with no crop)
#    and scores correctly. The video tab was the only place that added a crop.
# 3. A crop also changes the framing and aspect ratio, so HOG sees a different spatial
#    layout than in training.
#
# Expected result after the patch, with the checkbox off: frames from the ArASL clips
# should classify at roughly the still-image validation level, and the merged sequence
# should come out close to the letters actually in the clip.
