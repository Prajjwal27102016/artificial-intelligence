# ================================
# POSTER STUDIO
# ================================

# ---------- SETUP (given to you) ----------
import numpy as np

rng = np.random.default_rng(6)
photo = rng.integers(0, 256, (6, 8, 3)).astype(np.uint8)   # a tiny 6 x 8 camera picture, BGR like OpenCV
matte = np.zeros((6, 8)); matte[1:6, 3:6] = 1.0; matte[1:6, 2] = 0.5   # the cut-out: 1 = the student, 0 = the room, 0.5 = the edge
STYLES = {name: np.random.default_rng(seed).normal(0, 1, (1, 1, 1, 100)).astype(np.float32)
          for name, seed in [("Comic", 1), ("Dream", 2), ("Neon", 3)]}   # 100 style numbers for each poster style
TIMES = {"camera picture": 0.033, "painting": 0.18, "cut-out": 0.1}         # seconds for one of each, on the club laptop


def poster_ai(content_image, style_numbers):   # a stand-in for the any-style network: RGB 0..1 in, RGB 0..1 out
    if content_image.ndim != 4:
        raise ValueError(f"Invalid rank for input: content_image Got: {content_image.ndim} Expected: 4")
    if content_image.max() > 1:
        raise ValueError(f"content_image must be 0 to 1, got numbers up to {content_image.max():.0f}")
    colour = 1 / (1 + np.exp(-style_numbers.reshape(100)[:3]))              # the style's own colour, from its numbers
    return content_image * 0.4 + colour * 0.6


print("Photo:", photo.shape, " styles:", list(STYLES))

# ---------- PART 1: picture in ----------
print("\nPART 1: Ready for the AI")
# Convert BGR -> RGB, scale 0..255 -> 0..1, and add batch axis -> shape (1, 6, 8, 3)
rgb_photo = photo[..., ::-1].astype(np.float32) / 255.0
x = rgb_photo[np.newaxis, ...]
print(f"Shape: {x.shape}, Min: {x.min():.2f}, Max: {x.max():.2f}")

# ---------- PART 2: one network, any style ----------
print("\nPART 2: Three posters, one AI")
posters = {}
for name, style_vec in STYLES.items():
    out_rgb = poster_ai(x, style_vec)[0]  # shape (6, 8, 3), RGB in [0, 1]
    bgr_u8 = np.clip(np.round(out_rgb[..., ::-1] * 255.0), 0, 255).astype(np.uint8)
    posters[name] = bgr_u8
    mean_b, mean_g, mean_r = np.round(bgr_u8.mean(axis=(0, 1))).astype(int)
    print(f"{name}: shape={bgr_u8.shape}, avg BGR=({mean_b}, {mean_g}, {mean_r})")

# ---------- PART 3: keep the student real ----------
print("\nPART 3: Dream poster, student kept real")
dream = posters["Dream"]
m = matte[..., np.newaxis]  # shape (6, 8, 1) to broadcast across B, G, R
final = np.clip(
    np.round(photo.astype(np.float64) * m + dream.astype(np.float64) * (1.0 - m)),
    0,
    255,
).astype(np.uint8)

for label, (r, c) in [("room (0, 0)", (0, 0)), ("student (2, 4)", (2, 4)), ("edge (2, 2)", (2, 2))]:
    print(
        f"{label} -> final: {final[r, c].tolist()}, "
        f"photo: {photo[r, c].tolist()}, poster: {dream[r, c].tolist()}"
    )

exact_photo_pixels = int(np.all(final == photo, axis=-1).sum())
print(f"Pixels where final is exactly photo: {exact_photo_pixels} / {photo.shape[0] * photo.shape[1]}")

# ---------- PART 4: background threads ----------
print("\nPART 4: Pictures per second")
total_time = sum(TIMES.values())
fps_serial = 1.0 / total_time
print(f"Sequential pictures per second: {fps_serial:.2f} (total time per picture: {total_time:.3f}s)")

for stage, seconds in TIMES.items():
    rate = 1.0 / seconds
    print(f"  {stage}: {rate:.1f} /s")