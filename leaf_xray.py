import cv2
import numpy as np

# ---------- helpers ----------
def nothing(x):
    pass

def clahe_gray(gray):
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    return clahe.apply(gray)

def largest_contour_mask(bin_img):
    cnts, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    mask = np.zeros(bin_img.shape, dtype=np.uint8)
    cv2.drawContours(mask, [c], -1, 255, thickness=-1)
    return mask, c

def morph_skeleton(bin_img):
    # classic morphological skeletonization (cv2 only)
    img = bin_img.copy()
    skel = np.zeros(img.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    while True:
        eroded = cv2.erode(img, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded.copy()
        if cv2.countNonZero(img) == 0:
            break
    return skel

def segment_leaf_backlit(gray, blur_k=7):
    # smooth + enhance
    g = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)
    g = clahe_gray(g)

    # Otsu threshold (works well with backlight + dark bg)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # decide invert if needed (if bg becomes white)
    # leaf should be the big white blob. if too much white, invert.
    white_ratio = cv2.countNonZero(th) / th.size
    if white_ratio > 0.6:
        th = cv2.bitwise_not(th)

    # clean
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    # keep largest blob as leaf
    res = largest_contour_mask(th)
    if res is None:
        return None, None
    mask, contour = res

    # reject tiny detections (lowered threshold for better detection)
    area = cv2.contourArea(contour)
    if area < 2000:
        return None, None

    return mask, contour

def vein_extract(gray, leaf_mask):
    # "see-through" enhancement inside leaf only
    g = cv2.bitwise_and(gray, gray, mask=leaf_mask)
    g = clahe_gray(g)
    g = cv2.GaussianBlur(g, (5, 5), 0)

    # highlight dark-ish veins: use blackhat (find dark lines on bright background)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    blackhat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, kernel)

    # normalize + threshold
    bh = cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX)
    bh = cv2.GaussianBlur(bh, (3, 3), 0)

    veins = cv2.adaptiveThreshold(
        bh, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,  # block size
        -2   # C (tune if needed)
    )

    # keep only inside leaf
    veins = cv2.bitwise_and(veins, veins, mask=leaf_mask)

    # clean small noise
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    veins = cv2.morphologyEx(veins, cv2.MORPH_OPEN, k2, iterations=1)

    # skeletonize for "vein map"
    skel = morph_skeleton(veins)

    return g, bh, veins, skel

def thickness_map(gray, leaf_mask):
    # rough proxy: brighter = more light passes = thinner
    g = cv2.bitwise_and(gray, gray, mask=leaf_mask)
    g = clahe_gray(g)
    g = cv2.GaussianBlur(g, (7, 7), 0)

    # normalize to 0..255 inside leaf
    norm = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)

    # colorize
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    heat[leaf_mask == 0] = 0
    return heat

# ---------- main ----------
def init_camera():
    for index in [0, 1, 2]:
        # Try with CAP_DSHOW for better Windows compatibility
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"Using camera index {index}")
                return cap
            cap.release()
    
    # Fallback to default
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        return cap
    return None

cap = init_camera()
if cap is None:
    raise SystemExit("camera not found - check connections or privacy settings")

cv2.namedWindow("controls", cv2.WINDOW_NORMAL)
cv2.resizeWindow("controls", 420, 180)
cv2.createTrackbar("blur_k (odd)", "controls", 7, 31, nothing)

print("press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Waiting for camera frame...")
        cv2.waitKey(100)
        continue

    frame = cv2.flip(frame, 1)  # mirror
    h, w = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Ensure window exists before reading trackbar
    try:
        blur_k = cv2.getTrackbarPos("blur_k (odd)", "controls")
    except cv2.error:
        blur_k = 7

    if blur_k < 3:
        blur_k = 3
    if blur_k % 2 == 0:
        blur_k += 1

    leaf_mask, leaf_contour = segment_leaf_backlit(gray, blur_k=blur_k)

    # base views
    display = frame.copy()

    if leaf_mask is not None:
        # draw contour
        cv2.drawContours(display, [leaf_contour], -1, (0, 255, 0), 2)

        # see-through enhancement + vein extraction
        enhanced, blackhat, veins, skel = vein_extract(gray, leaf_mask)

        # thickness-ish heatmap
        heat = thickness_map(gray, leaf_mask)

        # overlay skeleton on original
        skel_bgr = cv2.cvtColor(skel, cv2.COLOR_GRAY2BGR)
        overlay = frame.copy()
        overlay[skel > 0] = (0, 0, 255)  # red veins
        blend = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

        # show windows
        cv2.imshow("1) original + leaf contour", display)
        cv2.imshow("2) enhanced (see-through)", enhanced)
        cv2.imshow("3) veins binary", veins)
        cv2.imshow("4) vein skeleton map", skel)
        cv2.imshow("5) skeleton overlay", blend)
        cv2.imshow("6) thickness-ish heatmap", heat)
    else:
        cv2.imshow("1) original + leaf contour", display)
        # Clear/Black out sub-windows if leaf is lost
        black = np.zeros((h, w), dtype=np.uint8)
        black_bgr = np.zeros((h, w, 3), dtype=np.uint8)
        
        cv2.imshow("2) enhanced (see-through)", black)
        cv2.imshow("3) veins binary", black)
        cv2.imshow("4) vein skeleton map", black)
        cv2.imshow("5) skeleton overlay", black_bgr)
        cv2.imshow("6) thickness-ish heatmap", black_bgr)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('q'), ord('Q')):
        break

cap.release()
cv2.destroyAllWindows()