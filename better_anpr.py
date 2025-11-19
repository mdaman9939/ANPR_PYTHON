import cv2
import pytesseract
import numpy as np

# Tesseract path
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def automatic_plate_detection(frame):
    """
    Automatically number plate detect karega aur green box banayega
    """
    # Original frame copy bana lenge
    result_frame = frame.copy()
    
    # Step 1: Image preprocessing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(gray, 11, 17, 17)
    
    # Step 2: Edge detection
    edges = cv2.Canny(blurred, 50, 200)
    
    # Step 3: Contours find karein
    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    
    plate_detected = False
    plate_text = ""
    
    for contour in contours:
        # Contour approximate karein
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.018 * perimeter, True)
        
        # Agar 4 corners hain (rectangle shape)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            
            # Number plate ke liye conditions:
            # 1. Width height se jyada ho
            # 2. Minimum size ho
            if w > h and w > 100 and h > 30:
                aspect_ratio = w / float(h)
                
                # Typical number plate aspect ratio (2:1 to 5:1)
                if 2.0 < aspect_ratio < 5.0:
                    # GREEN BOX BANAYEIN 🟢
                    cv2.rectangle(result_frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                    
                    # Plate area crop karein
                    plate_roi = gray[y:y+h, x:x+w]
                    
                    # Try OCR on this plate
                    try:
                        # Image processing for better OCR
                        _, thresh = cv2.threshold(plate_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                        
                        # Resize if too small
                        if thresh.shape[0] < 50:
                            thresh = cv2.resize(thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                        
                        # OCR
                        config = '--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
                        text = pytesseract.image_to_string(thresh, config=config)
                        text = ''.join(c for c in text if c.isalnum())
                        
                        if len(text) >= 4:
                            plate_text = text
                            plate_detected = True
                            
                            # Text bhi display karein green color mein
                            cv2.putText(result_frame, f"PLATE: {text}", (x, y-10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                            
                            print(f"✅ Automatic Detection: {text}")
                            break  # Pehla valid plate milte hi break
                    
                    except Exception as e:
                        continue
    
    return result_frame, plate_detected, plate_text

print("🚗 AUTOMATIC Number Plate Detection Started!")
print("📌 Ye code automatically:")
print("   - Number plate dhundhega")
print("   - GREEN BOX banayega")
print("   - Text read karega")
print("   - 'q' dabayein band karne ke liye")

camera = cv2.VideoCapture(0)

# Camera settings improve karein
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Performance ke liye - har 3rd frame process karein
frame_counter = 0
last_detected_plate = ""
detection_count = 0

while True:
    success, frame = camera.read()
    if not success:
        print("❌ Camera se frame nahi read ho pa raha")
        break
    
    frame_counter += 1
    
    # Har 3rd frame par process karein (performance ke liye)
    if frame_counter % 3 == 0:
        # Automatic detection call karein
        processed_frame, detected, plate_text = automatic_plate_detection(frame)
        
        if detected and plate_text != last_detected_plate:
            last_detected_plate = plate_text
            detection_count += 1
            print(f"🎯 Detection #{detection_count}: {plate_text}")
    else:
        processed_frame = frame
    
    # Frame display karein with instructions
    cv2.putText(processed_frame, "AUTOMATIC NUMBER PLATE DETECTION", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(processed_frame, "Press 'Q' to quit", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.imshow('Automatic Number Plate Detection - GREEN BOX', processed_frame)
    
    # 'q' press karne par band karein
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
print(f"👋 Program ended! Total detections: {detection_count}")