
import cv2

# Camera capture device index
CAMERA_INDEX = 0

# Connect to HDMI capture card
camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Cannot access the capture device.")
    exit()

print("Nikon camera feed connected!")

# Request 1080p
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

while True:
    success, frame = camera.read()

    if not success:
        print("ERROR: Failed to receive video frame.")
        break

    height, width = frame.shape[:2]

    cv2.putText(
        frame,
        f"Nikon D5200 | {width}x{height}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Nikon AI Camera - Live Preview", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()

print("Camera disconnected.")
