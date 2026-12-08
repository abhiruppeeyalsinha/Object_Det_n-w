
# import cv2
# import numpy as np
# import argparse

# from pathlib import Path
# from datetime import datetime


# # ---------------- Configuration ----------------

# SAVE_DIR = Path("LWIR_Output")

# GAMMA = 1.2
# CONTRAST = 0.90
# BRIGHTNESS = 10
# BLUR_SIGMA = 1.0
# NOISE_STD = 1.5

# # Precomputed processing objects
# CLAHE = cv2.createCLAHE(1.5, (8, 8))
# RNG = np.random.default_rng()

# LUT = np.clip(
#     255 - ((np.arange(256) / 255.0) ** GAMMA
#            * 255 * CONTRAST + BRIGHTNESS),
#     0, 255
# ).astype(np.uint8)


# # ---------------- LWIR Conversion ----------------

# def rgb_to_lwir(frame):

#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
#     gray = cv2.bilateralFilter(gray, 5, 40, 40)
#     gray = cv2.addWeighted(gray, 0.7, CLAHE.apply(gray), 0.3, 0)

#     # Gamma, contrast, brightness and Black Hot inversion
#     ir = cv2.LUT(gray, LUT)

#     if BLUR_SIGMA > 0:
#         ir = cv2.GaussianBlur(ir, (0, 0), BLUR_SIGMA)

#     if NOISE_STD > 0:
#         noise = RNG.normal(0, NOISE_STD, ir.shape)
#         ir = np.clip(ir.astype(np.float32) + noise,
#                      0, 255).astype(np.uint8)

#     return ir


# # ---------------- Output Directory ----------------

# def create_save_dir():

#     now = datetime.now()

#     folder = SAVE_DIR / now.strftime("%b%d") / \
#         now.strftime("Run_%H%M%S_%f")

#     folder.mkdir(parents=True, exist_ok=False)

#     return folder


# # ---------------- Image Processing ----------------

# def process_image(src, dst):

#     frame = cv2.imread(str(src))

#     if frame is None:
#         raise RuntimeError(f"Unable to read: {src}")

#     ir = rgb_to_lwir(frame)
#     output = dst / f"{src.stem}_LWIR.png"

#     if not cv2.imwrite(str(output), ir):
#         raise RuntimeError("Image saving failed")

#     print(f"[SAVED] {output}")

#     cv2.imshow("Original RGB", frame)
#     cv2.imshow("LWIR Black Hot", ir)
#     cv2.waitKey(0)


# # ---------------- Video Processing ----------------

# def process_video(src, dst):

#     cap = cv2.VideoCapture(str(src))

#     if not cap.isOpened():
#         raise RuntimeError(f"Unable to open: {src}")

#     fps = cap.get(cv2.CAP_PROP_FPS)
#     fps = fps if fps > 0 else 25.0

#     w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

#     output = dst / f"{src.stem}_LWIR.avi"

#     writer = cv2.VideoWriter(
#         str(output),
#         cv2.VideoWriter_fourcc(*"MJPG"),
#         fps, (w, h), False
#     )

#     if not writer.isOpened():
#         cap.release()
#         raise RuntimeError("VideoWriter initialization failed")

#     count = 0
#     start = cv2.getTickCount()

#     try:
#         while True:

#             ret, frame = cap.read()

#             if not ret:
#                 break

#             ir = rgb_to_lwir(frame)
#             writer.write(ir)

#             count += 1

#             cv2.imshow("Original RGB", frame)
#             cv2.imshow("LWIR Black Hot", ir)

#             if cv2.waitKey(1) & 0xFF in (27, ord("q")):
#                 break

#     finally:
#         cap.release()
#         writer.release()

#     elapsed = (cv2.getTickCount() - start) / cv2.getTickFrequency()

#     print(f"[SAVED] {output}")
#     print(f"[INFO] Frames         : {count}")
#     print(f"[INFO] Processing FPS : {count / max(elapsed, 1e-6):.2f}")
#     print(f"[INFO] Total Time     : {elapsed:.2f} sec")


# # ---------------- Main ----------------

# if __name__ == "__main__":

#     parser = argparse.ArgumentParser(
#         description="RGB to LWIR Black Hot Converter"
#     )

#     group = parser.add_mutually_exclusive_group(required=True)

#     group.add_argument("--image", type=Path, help="Input image")
#     group.add_argument("--vid", type=Path, help="Input video")

#     args = parser.parse_args()
#     src = args.image or args.vid

#     if not src.is_file():
#         parser.error(f"File not found: {src}")

#     dst = create_save_dir()

#     print(f"[INPUT]  {src}")
#     print(f"[OUTPUT] {dst}")

#     try:
#         if args.image:
#             process_image(src, dst)
#         else:
#             process_video(src, dst)
#     finally:
#         cv2.destroyAllWindows()

#     print("[INFO] Processing Completed")



# import cv2
# import numpy as np
# import argparse
# from pathlib import Path
# from datetime import datetime

# # Configuration
# GAMMA, CONTRAST, BRIGHTNESS = 1.2, 0.9, 10
# BLUR, NOISE = 1.0, 1.5

# clahe = cv2.createCLAHE(1.5, (8, 8))
# rng = np.random.default_rng()
# lut = np.clip(255 - ((np.arange(256) / 255) ** GAMMA * 255 * CONTRAST + BRIGHTNESS), 0, 255).astype(np.uint8)


# def convert(frame):
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
#     gray = cv2.bilateralFilter(gray, 5, 40, 40)
#     gray = cv2.addWeighted(gray, 0.7, clahe.apply(gray), 0.3, 0)
#     ir = cv2.LUT(gray, lut)
#     ir = cv2.GaussianBlur(ir, (0, 0), BLUR) if BLUR > 0 else ir
#     return np.clip(ir + rng.normal(0, NOISE, ir.shape), 0, 255).astype(np.uint8) if NOISE > 0 else ir


# # Arguments
# parser = argparse.ArgumentParser(description="RGB to LWIR Black Hot")
# group = parser.add_mutually_exclusive_group(required=True)
# group.add_argument("--image", type=Path)
# group.add_argument("--vid", type=Path)
# args = parser.parse_args()

# src = args.image or args.vid
# if not src.is_file():
#     parser.error(f"File not found: {src}")

# # Date-wise output directory
# dst = Path("LWIR_Output") / datetime.now().strftime("%b%d/Run_%H%M%S_%f")
# dst.mkdir(parents=True, exist_ok=False)

# if args.image:
#     frame = cv2.imread(str(src))
#     if frame is None:
#         raise RuntimeError("Invalid image")

#     ir = convert(frame)
#     if not cv2.imwrite(str(dst / f"{src.stem}_LWIR.png"), ir):
#         raise RuntimeError("Image saving failed")

#     cv2.imshow("LWIR Black Hot", ir)
#     cv2.waitKey(0)

# else:
#     cap = cv2.VideoCapture(str(src))
#     if not cap.isOpened():
#         raise RuntimeError("Invalid video")

#     w, h = (int(cap.get(p)) for p in (3, 4))
#     fps = cap.get(cv2.CAP_PROP_FPS)

#     out = cv2.VideoWriter(str(dst / f"{src.stem}_LWIR.avi"),cv2.VideoWriter_fourcc(*"MJPG"),fps if fps > 0 else 25, (w, h), False)

#     try:
#         if not out.isOpened():
#             raise RuntimeError("VideoWriter failed")

#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 break

#             ir = convert(frame)
#             out.write(ir)
#             cv2.imshow("LWIR Black Hot", ir)

#             if cv2.waitKey(1) & 0xFF in (27, ord("q")):
#                 break
#     finally:
#         cap.release()
#         out.release()

# cv2.destroyAllWindows()
# print(f"[SAVED] {dst}")



# ======================@3==========================================



import cv2
import numpy as np
import argparse
from pathlib import Path
from datetime import datetime

# ---------- LWIR Configuration ----------
GAMMA, CONTRAST, BRIGHTNESS = 0.85, 0.82, 15
BLUR, NOISE = 0.7, 0.8
SMOOTH = 0.95

clahe = cv2.createCLAHE(1.2, (8, 8))
rng = np.random.default_rng()
limits = None

lut = np.clip(255 - ((np.arange(256) / 255.0) ** GAMMA * 255 * CONTRAST + BRIGHTNESS), 0, 255).astype(np.uint8)


# ---------- LWIR Black Hot Conversion ----------
def convert(frame):
    global limits

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 55, 45)

    # Robust normalization with temporal smoothing
    current = np.percentile(gray[::4, ::4], (2, 98))
    limits = current if limits is None else (SMOOTH * limits + (1 - SMOOTH) * current)

    low, high = limits
    gray = np.clip((gray.astype(np.float32) - low) * 255 / max(high - low, 1),0, 255).astype(np.uint8)

    gray = cv2.addWeighted(gray, 0.85,clahe.apply(gray), 0.15, 0)

    ir = cv2.LUT(gray, lut)
    ir = cv2.GaussianBlur(ir, (0, 0), BLUR)

    return np.clip(ir.astype(np.float32) + rng.normal(0, NOISE, ir.shape),0, 255).astype(np.uint8)


# ---------- Input Arguments ----------
parser = argparse.ArgumentParser(description="RGB to LWIR Black Hot")
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--image", type=Path)
group.add_argument("--vid", type=Path)
args = parser.parse_args()

src = args.image or args.vid
if not src.is_file():
    parser.error(f"File not found: {src}")

# ---------- Sequential Output Folders ----------
root = Path("LWIR_Output") / datetime.now().strftime("%b%d")
root.mkdir(parents=True, exist_ok=True)

count = max((int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()), default=0) + 1

dst = root / str(count)
dst.mkdir()

# ---------- Image / Video Processing ----------
if args.image:
    frame = cv2.imread(str(src))
    if frame is None:
        raise RuntimeError("Invalid image")

    ir = convert(frame)
    if not cv2.imwrite(str(dst / f"{src.stem}_LWIR.png"), ir):
        raise RuntimeError("Image saving failed")

    cv2.imshow("LWIR Black Hot", ir)
    cv2.waitKey(0)

else:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError("Invalid video")

    w, h = (int(cap.get(p)) for p in (3, 4))
    fps = cap.get(cv2.CAP_PROP_FPS)

    out = cv2.VideoWriter(
        str(dst / f"{src.stem}_LWIR.avi"),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps if fps > 0 else 25, (w, h), False
    )

    try:
        if not out.isOpened():
            raise RuntimeError("VideoWriter failed")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            ir = convert(frame)
            out.write(ir)
            cv2.imshow("LWIR Black Hot", ir)

            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    finally:
        cap.release()
        out.release()

cv2.destroyAllWindows()
print(f"[SAVED] {dst}")
