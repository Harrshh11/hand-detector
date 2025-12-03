"""
hand_boundary_detector_calib.py
- Press 'c' to calibrate: place your fingertip inside the small green box and press c
- ESC to quit
Requirements:
pip install opencv-python numpy
Run: python hand_boundary_detector_calib.py
"""

import cv2
import numpy as np
import time
from collections import deque

# -------- CONFIG -----------
VIDEO_SOURCE = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

RECT_PERC = (0.55, 0.25, 0.95, 0.75)  # virtual boundary rectangle
SAFE_THRESH = 160
WARN_THRESH = 80
MIN_CONTOUR_AREA = 3500
SMOOTHING_WINDOW = 5

# default fallback ranges (YCrCb + HSV)
FALLBACK_YCRCB = np.array([ [0,133,77], [255,173,127] ])
FALLBACK_HSV = np.array([ [0,30,60], [25,200,255] ])

BLUR_KERNEL = (5,5)
MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

CALIB_BOX = (0.45, 0.45, 0.55, 0.55)  # small box center for calibration (perc)

# ----------------------------

def rect_from_perc(frame_w, frame_h, perc):
    l,t,r,b = perc
    return (int(frame_w*l), int(frame_h*t), int(frame_w*r), int(frame_h*b))

def min_dist_point_to_rect(pt, rect):
    x,y = pt
    x1,y1,x2,y2 = rect
    if x1<=x<=x2 and y1<=y<=y2:
        return 0.0
    dx = max(x1-x, 0, x-x2)
    dy = max(y1-y, 0, y-y2)
    return (dx*dx+dy*dy)**0.5

def classify_distance(d):
    if d <= WARN_THRESH:
        return "DANGER"
    elif d <= SAFE_THRESH:
        return "WARNING"
    else:
        return "SAFE"

def build_mask_from_ranges(frame, ymin, ymax, hmin, hmax):
    blur = cv2.GaussianBlur(frame, BLUR_KERNEL, 0)
    ycrcb = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    mask_y = cv2.inRange(ycrcb, ymin, ymax)
    mask_h = cv2.inRange(hsv, hmin, hmax)
    mask = cv2.bitwise_and(mask_y, mask_h)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, MORPH_KERNEL, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, MORPH_KERNEL, iterations=1)
    return mask

def calc_ranges_from_samples(samples, pad_ycrcb=(10,10,10), pad_hsv=(8,25,25)):
    # samples: N x 3 BGR points
    # convert to YCrCb and HSV and compute ranges with padding
    samples = np.uint8(samples.reshape(-1,1,3))
    ycrcb = cv2.cvtColor(samples, cv2.COLOR_BGR2YCrCb).reshape(-1,3)
    hsv = cv2.cvtColor(samples, cv2.COLOR_BGR2HSV).reshape(-1,3)
    ymin = np.maximum(np.min(ycrcb, axis=0) - pad_ycrcb, 0)
    ymax = np.minimum(np.max(ycrcb, axis=0) + pad_ycrcb, [255,255,255])
    hmin = np.maximum(np.min(hsv, axis=0) - pad_hsv, 0)
    hmax = np.minimum(np.max(hsv, axis=0) + pad_hsv, [179,255,255])
    return np.uint8(ymin), np.uint8(ymax), np.uint8(hmin), np.uint8(hmax)

def find_hand_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for c in contours:
        if cv2.contourArea(c) >= MIN_CONTOUR_AREA:
            return c
    return None

def fingertip_from_convexity(contour):
    # return probable fingertip coordinates using convexity defects
    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 3:
        return None
    defects = cv2.convexityDefects(contour, hull)
    if defects is None:
        return None
    # collect points with large depth (potential fingertips between defects)
    pts = []
    for i in range(defects.shape[0]):
        s,e,f,d = defects[i,0]
        depth = d/256.0
        if depth > 10:  # threshold for a real defect
            # the start point is often fingertip
            sx,sy = contour[s][0]
            ex,ey = contour[e][0]
            pts.append((sx,sy))
            pts.append((ex,ey))
    if not pts:
        return None
    # choose the point farthest from contour centroid (likely fingertip)
    M = cv2.moments(contour)
    if M['m00'] == 0:
        return pts[0]
    cx = int(M['m10']/M['m00']); cy = int(M['m01']/M['m00'])
    pts = np.array(pts)
    dists = np.linalg.norm(pts - np.array([cx,cy]), axis=1)
    idx = int(np.argmax(dists))
    return tuple(pts[idx])

def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

    # default ranges
    ymin, ymax = FALLBACK_YCRCB[0], FALLBACK_YCRCB[1]
    hmin, hmax = FALLBACK_HSV[0], FALLBACK_HSV[1]
    calibrated = False

    prev_time = 0
    dist_hist = deque(maxlen=SMOOTHING_WINDOW)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rect = rect_from_perc(w,h,RECT_PERC)
        cx1,cy1,cx2,cy2 = rect

        # draw calibration box
        cb = rect_from_perc(w,h,CALIB_BOX)
        cbx1,cby1,cbx2,cby2 = cb
        cv2.rectangle(frame, (cbx1,cby1), (cbx2,cby2), (0,255,0), 1)
        cv2.putText(frame, "Place fingertip in box and press 'c' to calibrate", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220,220,220),1)

        # detect face and mask out region
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))
        # calibrate if user pressed 'c' - see key handling below

        # build mask from current ranges
        mask = build_mask_from_ranges(frame, ymin, ymax, hmin, hmax)
        # remove face area from mask
        for (fx,fy,fw,fh) in faces:
            padw = int(fw*0.2); padh=int(fh*0.15)
            x1 = max(0, fx-padw); y1=max(0, fy-padh)
            x2 = min(w, fx+fw+padw); y2 = min(h, fy+fh+padh)
            mask[y1:y2, x1:x2] = 0

        hand_contour = find_hand_contour(mask)
        state = "NO_HAND"; display_dist=-1

        cv2.rectangle(frame, (cx1,cy1), (cx2,cy2), (200,200,200), 2)

        if hand_contour is not None:
            cv2.drawContours(frame, [hand_contour], -1, (0,255,0), 2)
            # try fingertip by convexity
            fingertip = fingertip_from_convexity(hand_contour)
            if fingertip is None:
                # fallback: min-distance contour point
                pts = hand_contour.reshape(-1,2)
                dists = [min_dist_point_to_rect((int(px),int(py)), rect) for (px,py) in pts]
                idx = int(np.argmin(dists))
                fingertip = tuple(pts[idx])
                min_dist = dists[idx]
            else:
                min_dist = min_dist_point_to_rect(fingertip, rect)

            # draw fingertip
            cv2.circle(frame, fingertip, 6, (255,0,0), -1)
            # draw line to nearest rect point for visual
            nearest_x = min(max(fingertip[0], cx1), cx2)
            nearest_y = min(max(fingertip[1], cy1), cy2)
            cv2.line(frame, fingertip, (nearest_x, nearest_y), (255,255,0), 2)

            dist_hist.append(min_dist)
            smooth = float(np.median(list(dist_hist)))
            display_dist = int(smooth)
            state = classify_distance(smooth)
        else:
            dist_hist.append(9999)
            smooth = float(np.median(list(dist_hist)))
            state = "NO_HAND" if smooth>SAFE_THRESH else classify_distance(smooth)

        # overlay
        if state == "DANGER":
            cv2.putText(frame, "DANGER DANGER", (int(w*0.18), int(h*0.14)), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0,0,255), 4)
            box_col=(0,0,255); txt_col=(255,255,255)
        elif state == "WARNING":
            cv2.putText(frame, "WARNING", (int(w*0.33), int(h*0.12)), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,165,255), 3)
            box_col=(0,165,255); txt_col=(255,255,255)
        else:
            cv2.putText(frame, "SAFE", (int(w*0.45), int(h*0.12)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
            box_col=(0,255,0); txt_col=(0,0,0)

        cv2.rectangle(frame, (10,10), (250,70), box_col, -1)
        cv2.putText(frame, f"State: {state}", (18, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, txt_col, 2)
        if display_dist>=0:
            cv2.putText(frame, f"Dist: {display_dist} px", (10, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        else:
            cv2.putText(frame, "No hand", (10, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        # debug mask and faces
        for (fx,fy,fw,fh) in faces:
            cv2.rectangle(frame, (fx,fy), (fx+fw, fy+fh), (255,0,0), 1)

        # FPS
        cur = time.time()
        fps = 1.0 / (cur - prev_time) if prev_time != 0 else 0.0
        prev_time = cur
        cv2.putText(frame, f"FPS: {int(fps)}", (w-120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

        cv2.imshow("Hand Boundary Detector (calib)", frame)
        cv2.imshow("Mask (debug)", mask)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        if key == ord('c'):
            # perform calibration sampling from box cb
            sample_roi = frame[cby1:cby2, cbx1:cbx2]
            if sample_roi.size == 0:
                print("Calibration ROI empty; move closer")
                continue
            samples = sample_roi.reshape(-1,3)
            ymin, ymax, hmin, hmax = calc_ranges_from_samples(samples)
            calibrated = True
            print("Calibrated ranges:")
            print("YCrCb min", ymin, "max", ymax)
            print("HSV min", hmin, "max", hmax)
            # clear history to avoid carryover
            dist_hist.clear()
            time.sleep(0.3)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
