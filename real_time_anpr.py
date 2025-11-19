"""
Real-time ANPR (webcam) using OpenCV + EasyOCR
Save as real_time_anpr.py and run: python real_time_anpr.py
Press 'q' to quit.
"""

import cv2
import numpy as np
import imutils
import time
import csv
from datetime import datetime

# Try to import easyocr with error handling
try:
    import easyocr
    EASYOCR_AVAILABLE = True
    print("EasyOCR imported successfully")
except ImportError as e:
    print(f"EasyOCR import error: {e}")
    print("Falling back to Tesseract OCR")
    EASYOCR_AVAILABLE = False
    try:
        import pytesseract
    except ImportError:
        print("Please install either EasyOCR or Tesseract OCR")
        exit(1)

# ---------- CONFIG ----------
VIDEO_SOURCE = 0           # 0 = default webcam, change if needed
FRAME_WIDTH = 800         # resize width (smaller -> faster)
PROCESS_EVERY_N_FRAMES = 3  # process OCR every N frames (reduce CPU)
CSV_LOG = "anpr_log.csv"
# ----------------------------

# Initialize OCR reader
if EASYOCR_AVAILABLE:
    try:
        reader = easyocr.Reader(["en"], gpu=False)
        print("EasyOCR reader initialized")
    except Exception as e:
        print(f"EasyOCR initialization failed: {e}")
        EASYOCR_AVAILABLE = False

# Prepare CSV logging (append mode)
with open(CSV_LOG, "a", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    # write header if file empty
    if f.tell() == 0:
        writer.writerow(["timestamp", "plate_text", "confidence"])

def preprocess_plate_image(cropped):
    """Preprocess the cropped plate image for better OCR results"""
    # Convert to grayscale if not already
    if len(cropped.shape) == 3:
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    else:
        gray = cropped
    
    # Apply various preprocessing techniques
    # 1. Noise reduction
    denoised = cv2.medianBlur(gray, 3)
    
    # 2. Thresholding
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 3. Morphological operations to remove noise
    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # 4. Resize for better OCR (if image is too small)
    height, width = cleaned.shape
    if height < 30 or width < 100:
        cleaned = cv2.resize(cleaned, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    
    return cleaned

def detect_plate_and_ocr(frame):
    """
    Given a BGR frame, detect plate region and run OCR.
    Returns (annotated_frame, detected_text, confidence) or (frame, None, None)
    """
    img = imutils.resize(frame, width=FRAME_WIDTH)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Noise reduction but preserve edges
    bfilter = cv2.bilateralFilter(gray, 11, 17, 17)

    # Edge detection
    edged = cv2.Canny(bfilter, 30, 200)

    # Find contours
    keypoints = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = imutils.grab_contours(keypoints)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

    location = None
    for contour in contours:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4:
            location = approx
            break

    if location is None:
        return img, None, None

    # Create mask and extract plate area
    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [location], 0, 255, -1)
    new_image = cv2.bitwise_and(img, img, mask=mask)

    # Crop
    (x, y) = np.where(mask == 255)
    if x.size == 0 or y.size == 0:
        return img, None, None
    x1, y1 = np.min(x), np.min(y)
    x2, y2 = np.max(x), np.max(y)
    cropped = gray[x1:x2 + 1, y1:y2 + 1]

    # Preprocess the cropped image
    processed_plate = preprocess_plate_image(cropped)

    detected_text = None
    confidence = None

    try:
        if EASYOCR_AVAILABLE:
            # Use EasyOCR
            results = reader.readtext(processed_plate)
            if results:
                # Choose the best result (highest confidence)
                best = max(results, key=lambda r: r[2])
                bbox, text, conf = best
                detected_text = text
                confidence = conf
        else:
            # Use Tesseract OCR as fallback
            custom_config = r'--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
            text = pytesseract.image_to_string(processed_plate, config=custom_config).strip()
            if text:
                detected_text = text
                confidence = 0.5  # Tesseract doesn't provide confidence in simple mode
    except Exception as e:
        print(f"OCR error: {e}")
        return img, None, None

    if not detected_text:
        return img, None, None

    # Draw rectangle and text on original resized image
    pts = location.reshape(4, 2)
    rect_points = cv2.boundingRect(location)
    x, y, w, h = rect_points
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Put text above rectangle
    text_pos = (x, max(y - 10, 0))
    cv2.putText(img, detected_text, text_pos, cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 255, 0), 2, cv2.LINE_AA)

    return img, detected_text, confidence

def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print("Error: Could not open video source:", VIDEO_SOURCE)
        return

    frame_counter = 0
    last_logged_text = None
    last_logged_time = 0
    LOG_DEBOUNCE_SECONDS = 3  # avoid duplicate logs too quickly

    print("Starting webcam ANPR. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera.")
            break

        frame_counter += 1
        detected_text = None
        confidence = None

        # Only run the heavier detection+OCR periodically
        if frame_counter % PROCESS_EVERY_N_FRAMES == 0:
            annotated, detected_text, confidence = detect_plate_and_ocr(frame)
        else:
            annotated = imutils.resize(frame, width=FRAME_WIDTH)

        # Show annotated frame
        cv2.imshow("Real-time ANPR", annotated)

        # Logging: if new detection and not duplicate within debounce window
        if detected_text:
            now = time.time()
            normalized_text = detected_text.strip().upper()
            # Basic text validation (typical license plate format)
            if len(normalized_text) >= 4 and len(normalized_text) <= 10:
                if (normalized_text != last_logged_text) or (now - last_logged_time > LOG_DEBOUNCE_SECONDS):
                    # append to CSV
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    with open(CSV_LOG, "a", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow([ts, normalized_text, f"{confidence:.3f}" if confidence else ""])
                    print(f"[{ts}] Detected: {normalized_text}  (conf={confidence:.3f})")
                    last_logged_text = normalized_text
                    last_logged_time = now

        # Quit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Stopped.")

if __name__ == "__main__":
    main()