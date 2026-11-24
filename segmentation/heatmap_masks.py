from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.filters import threshold_multiotsu

def robust_normalization(image, lower=1, upper=99):
    low, high = np.percentile(image, [lower, upper])
    if high <= low:
        raise ValueError("Heatmap has insufficient intensity variation.")
    return np.clip((image-low)/(high-low), 0, 1).astype(np.float32)

def heatmap_to_binary_mask(heatmap):
    h = np.asarray(heatmap, dtype=np.float32)
    if h.ndim == 3:
        h = np.squeeze(h)
    if h.ndim != 2:
        raise ValueError("Grad-CAM heatmap must be 2D.")
    if h.max() > 1.0:
        h = h / 255.0
    h = robust_normalization(h)
    smooth = cv2.GaussianBlur(h, (5,5), sigmaX=1.2)
    thresholds = threshold_multiotsu(smooth, classes=3)
    weak, strong = smooth >= thresholds[0], smooth >= thresholds[1]
    labels, _ = ndimage.label(weak, structure=np.ones((3,3), dtype=np.uint8))
    keep = np.unique(labels[strong]); keep = keep[keep != 0]
    mask = np.isin(labels, keep).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)), iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(20, int(mask.shape[0]*mask.shape[1]*0.0001))
    filtered = np.zeros_like(mask)
    for i in range(1,n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            filtered[labels == i] = 1
    filled = ndimage.binary_fill_holes(filtered).astype(np.uint8)
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = np.zeros_like(filled)
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            eps = 0.002 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, eps, True)
            cv2.drawContours(result, [approx], -1, 1, thickness=cv2.FILLED)
    return result.astype(np.uint8) * 255

def high_activation_seeds(heatmap, final_mask, percentile=85):
    h = np.asarray(heatmap, dtype=np.float32)
    if h.ndim == 3: h = np.squeeze(h)
    if h.max() > 1: h = h / 255.0
    mask = (np.asarray(final_mask) > 0).astype(np.uint8)
    h = cv2.resize(h, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_CUBIC)
    p1, p99 = np.percentile(h, [1,99])
    if p99 <= p1: raise ValueError("Insufficient Grad-CAM variation.")
    norm = np.clip((h-p1)/(p99-p1),0,1).astype(np.float32)
    smooth = cv2.GaussianBlur(norm,(5,5),1.2)
    positive = smooth[smooth > 0]
    if positive.size == 0: raise ValueError("No positive heatmap activations.")
    threshold = np.percentile(positive, percentile)
    seeds = ((smooth >= threshold).astype(np.uint8) * mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seeds, connectivity=8)
    min_area = max(5, int(mask.shape[0]*mask.shape[1]*0.00005))
    refined = np.zeros_like(seeds)
    for i in range(1,n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            refined[labels == i] = 1
    refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    return (refined * mask).astype(np.uint8) * 255

def process_heatmap(heatmap_path, original_path, output_dir):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    heat = np.asarray(Image.open(heatmap_path).convert("L"), dtype=np.float32)
    original = cv2.imread(str(original_path))
    if original is None: raise FileNotFoundError(original_path)
    mask = heatmap_to_binary_mask(heat)
    mask = cv2.resize(mask, (original.shape[1],original.shape[0]), interpolation=cv2.INTER_NEAREST)
    seeds = high_activation_seeds(heat, mask)
    stem = Path(original_path).stem
    cv2.imwrite(str(out/f"{stem}_binary_mask.png"), mask)
    cv2.imwrite(str(out/f"{stem}_seed_mask.png"), seeds)
    seed_overlay = original.copy()
    seed_overlay[seeds > 0] = (0,0,255)
    cv2.imwrite(str(out/f"{stem}_seed_overlay.png"), cv2.addWeighted(original,.65,seed_overlay,.35,0))
    return {"mask": str(out/f"{stem}_binary_mask.png"), "seeds": str(out/f"{stem}_seed_mask.png")}
