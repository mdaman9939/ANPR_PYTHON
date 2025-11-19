import cv2
import pytesseract
import numpy as np

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def advanced_plate_detection(frame):
    """
    Advanced automatic plate detection - multiple plates bhi detect karega
    """
    result_frame = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Multiple preprocessing techniques
    # 1. Bilateral filter
    filtered = cv2.bilateralFilter(gray, 13, 15, 15)
    
    # 2. Morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, kernel)
    
    # 3. Edge detection
    edges = cv2.Canny(morph, 30, 200)
    
    # 4. Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    plates_info = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 1000:  # Too small contours skip karein
            continue
            
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = w / float(h)
            
            # Number plate characteristics
            if (2.0 < aspect_ratio < 5.0 and 
                w > 80 and h > 30 and 
                area > 1500):
                
                # GREEN BOX with different shades for multiple plates
                color = (0, 255, 0)  # Bright green
                cv2.rectangle(result_frame, (x, y), (x+w, y+h), color, 3)
                
                # Plate crop and OCR
                plate_roi = gray[y:y+h, x:x+w]
                
                try:
                    # Enhanced processing
                    _, thresh = cv2.threshold(plate_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    
                    # Noise removal
                    kernel = np.ones((1, 1), np.uint8)
                    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
                    
                    # Resize for better OCR
                    if cleaned.shape[0] < 40:
                        cleaned = cv2.resize(cleaned, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                    
                    # OCR
                    config = '--oem 3 --psm 8'
                    text = pytesseract.image_to_string(cleaned, config=config)
                    clean_text = ''.join(c for c in text if c.isalnum())
                    
                    if len(clean_text) >= 4:
                        plates_info.append({
                            'text': clean_text,
                            'bbox': (x, y, w, h)
                        })
                        
                        # Text display with green background
                        cv2.putText(result_frame, clean_text, (x, y-15), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        
                except:
                    continue
    
    return result_frame, plates_info

print("🚗🚗 ADVANCED Automatic Number Plate Detection!")
print("📌 Multiple plates bhi detect ho jayenge!")
print("💚 GREEN BOX automatically ban jayega")

camera = cv2.VideoCapture(0)
detection_log = set()

while True:
    success, frame = camera.read()
    if not success:
        break
    
    # Resize for better processing
    frame = cv2.resize(frame, (800, 600))
    
    # Advanced detection
    processed_frame, plates = advanced_plate_detection(frame)
    
    # New detections log karein
    for plate in plates:
        if plate['text'] not in detection_log:
            detection_log.add(plate['text'])
            print(f"🎯 NEW DETECTION: {plate['text']}")
    
    # Display frame count and detections
    cv2.putText(processed_frame, f"Plates Detected: {len(plates)}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    cv2.imshow('Advanced ANPR - Multiple Plates Detection', processed_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()

print(f"\n📊 Detection Summary:")
print(f"Total unique plates detected: {len(detection_log)}")
for i, plate in enumerate(detection_log, 1):
    print(f"{i}. {plate}")