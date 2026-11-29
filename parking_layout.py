from itertools import combinations

import cv2
import numpy as np


def find_spots(frame, names):
    """Find adjacent enclosed bays outlined by dark or bright markings."""
    height, width = frame.shape[:2]
    scale = min(1.0, 1000 / max(height, width))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    frame_area = gray.size
    candidates = []
    for polarity in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
        lines = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      polarity, 51, 9)
        lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(lines, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not .025 * frame_area <= area <= .45 * frame_area:
                continue
            quad = cv2.approxPolyDP(contour, .035 * cv2.arcLength(contour, True), True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            (_, _), (w, h), _ = cv2.minAreaRect(quad)
            if min(w, h) <= 0 or not 1.05 <= max(w, h) / min(w, h) <= 3.5:
                continue
            polygon = quad.reshape(4, 2).astype(np.float32)
            if any(cv2.intersectConvexConvex(polygon, other)[0] > .65 * min(area, other_area)
                   for other, other_area in candidates):
                continue
            candidates.append((polygon, area))

    ranked = sorted(candidates, key=lambda candidate: candidate[1], reverse=True)
    best = None
    best_score = float("-inf")
    for group in combinations(ranked[:14], len(names)):
        if not group:
            continue
        polygons, areas = zip(*group)
        if max(areas) > 2.6 * min(areas):
            continue
        centers = np.array([polygon.mean(axis=0) for polygon in polygons])
        axis = int(np.argmax(np.ptp(centers, axis=0)))
        ordered = np.argsort(centers[:, axis])
        steps = np.diff(centers[ordered], axis=0)
        size = np.sqrt(np.mean(areas))
        if len(steps) and (np.any(steps[:, axis] < .35 * size)
                           or np.any(steps[:, axis] > 1.5 * size)
                           or np.any(np.abs(steps[:, 1 - axis]) > .45 * size)):
            continue
        if any(cv2.intersectConvexConvex(a, b)[0] > .08 * min(cv2.contourArea(a), cv2.contourArea(b))
               for a, b in combinations(polygons, 2)):
            continue
        score = sum(areas) - np.std(areas) * len(areas)
        if score > best_score:
            best_score = score
            best = [polygons[i] for i in ordered]
    if best is None:
        return None
    return {name: np.rint(polygon / scale).astype(np.int32) for name, polygon in zip(names, best)}
