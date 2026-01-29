from picamera2 import Picamera2
import cv2

IMG_SIZE = 224

def main():
    picam2 = Picamera2()

    # Configure camera for 224x224 preview
    config = picam2.create_preview_configuration(
        main={"size": (IMG_SIZE, IMG_SIZE), "format": "RGB888"}
    )
    picam2.configure(config)
    picam2.start()

    window_name = "Camera 224x224"
    print("Press 'q' or ESC to quit, or close the window.")

    try:
        while True:
            # Capture frame (RGB)
            frame_rgb = picam2.capture_array()
            # Convert to BGR for OpenCV
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            cv2.imshow(window_name, frame_bgr)

            key = cv2.waitKey(1) & 0xFF

            # Quit on 'q' or ESC
            if key == ord('q') or key == 27:
                break

            # Quit if window is closed
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    finally:
        picam2.stop()
        cv2.destroyAllWindows()
        print("Camera stopped, window closed.")

if __name__ == "__main__":
    main()
