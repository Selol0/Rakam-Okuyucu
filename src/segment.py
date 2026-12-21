
import cv2
import numpy as np


def threshold_image(gray, method="otsu"):
    """Gri görüntüyü ikili (binary) görüntüye çevirir. Rakamlar beyaz olur."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)  # gürültüyü azalt
    if method == "otsu":
        _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif method == "adaptive":
        th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 51, 10)
        # Kalın kalemde rakamın içi boş kalabilir: kapama ile doldur
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    else:
        _, th = cv2.threshold(blur, 128, 255, cv2.THRESH_BINARY_INV)
    # Morfolojik açma: küçük noktaları temizle
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return th


def find_digit_rows(binary, min_area=100):
   
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= min_area]
    boxes = [b for b in boxes if b[3] > 15]  # çok basık şeyleri (çizgi vb.) at
    if not boxes:
        return []
    median_h = np.median([b[3] for b in boxes])
    boxes = sorted(boxes, key=lambda b: b[1] + b[3] / 2)  # dikey merkeze göre sırala
    rows, current = [], [boxes[0]]
    for b in boxes[1:]:
        prev = current[-1]
        if (b[1] + b[3] / 2) - (prev[1] + prev[3] / 2) > median_h / 2:
            rows.append(current)  # dikey boşluk büyük: yeni satır
            current = []
        current.append(b)
    rows.append(current)
    return [sorted(row, key=lambda b: b[0]) for row in rows]


def find_digit_boxes(binary, min_area=100):
    """Tüm kutuları tek liste olarak döndürür (satır satır, soldan sağa)."""
    return [b for row in find_digit_rows(binary, min_area) for b in row]


def to_mnist(binary, box):
    
    x, y, w, h = box
    digit = binary[y:y + h, x:x + w]
    
    scale = 20.0 / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    digit = cv2.resize(digit, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), np.uint8)
    xo, yo = (28 - nw) // 2, (28 - nh) // 2
    canvas[yo:yo + nh, xo:xo + nw] = digit
    # Kütle merkezini görüntünün ortasına kaydır 
    m = cv2.moments(canvas)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        M = np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]])
        canvas = cv2.warpAffine(canvas, M, (28, 28))
    return canvas