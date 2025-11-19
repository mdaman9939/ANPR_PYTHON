import cv2
import pytesseract

# Tesseract ka path set karein (ye line zaroori hai)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

print("Camera shuru ho raha hai...")
print("Number plate camera ke samne laayein")
print("'q' dabayein band karne ke liye")

# Camera on karein
camera = cv2.VideoCapture(0)

while True:
    # Camera se photo lein
    success, photo = camera.read()
    
    if not success:
        print("Camera nahi khul raha")
        break
    
    # Photo dikhayein
    cv2.imshow('Number Plate Detection', photo)
    
    # 's' dabayein number plate check karne ke liye
    if cv2.waitKey(1) & 0xFF == ord('s'):
        try:
            # Photo ko black & white karein
            gray_photo = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
            
            # Text read karein
            text = pytesseract.image_to_string(gray_photo)
            
            # Agar kuch text mile to dikhayein
            if text.strip():
                print("📍 Mil gaya text:", text)
            else:
                print("❌ Kuch text nahi mila")
                
        except Exception as e:
            print("❌ Error:", e)
    
    # 'q' dabayein band karne ke liye
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Camera band karein
camera.release()
cv2.destroyAllWindows()
print("Program band ho gaya")