import os
import cv2
import numpy as np
import warnings
import time
import insightface

from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name

warnings.filterwarnings('ignore')

def ensure_aspect_ratio(image, target_ratio=3/4):
    """Ensure image has target aspect ratio (width/height ~ 3/4) by resizing width."""
    height, width, _ = image.shape
    current_ratio = width / height
    if abs(current_ratio - target_ratio) > 0.01:
        print(f"Original size {width}x{height}, adjusting to 4:3 ratio...")
        new_width = int(height * target_ratio)
        resized_image = cv2.resize(image, (new_width, height))
        return resized_image
    return image

def test(image_path, model_dir, device_id):
    model_test = AntiSpoofPredict(device_id)
    image_cropper = CropImage()

    # Parse model info

    model_name = "4_0_0_80x80_MiniFASNetV1SE.pth"
    model_path = os.path.join(model_dir, model_name)
    h_input, w_input, model_type, scale = parse_model_name(model_name)
    
    detector = insightface.model_zoo.get_model(
        "/home/nckh/.insightface/models/buffalo_l/det_10g.onnx",
        providers=['CUDAExecutionProvider'],
        provider_options=[{"device_id": str(device_id)}]
    )
    detector.prepare(ctx_id=device_id, input_size=(640, 640))

    image = cv2.imread(image_path)
    if image is None:
        print(f"Cannot read image at '{image_path}'. Check the file path.")
        return

    original_image = image.copy()
    image = ensure_aspect_ratio(image)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    bboxes, kpss = detector.detect(rgb_image)
    if bboxes.shape[0] == 0:
        print("No face detected!")
        return

    print(f"Detected {len(bboxes)} faces.")

    for i, bbox in enumerate(bboxes):
        prediction = np.zeros((1, 3))
        test_speed = 0

        x1, y1, x2, y2, _ = bbox
        bbox_for_crop = np.array([x1, y1, x2 - x1, y2 - y1])

        param = {
            "org_img": image,
            "bbox": bbox_for_crop,
            "scale": scale,
            "out_w": w_input,
            "out_h": h_input,
            "crop": True,
        }
        if scale is None:
            param["crop"] = False

        input_face = image_cropper.crop(**param)

        start = time.time()
        prediction += model_test.predict(input_face, model_path)
        test_speed += time.time() - start

        label = np.argmax(prediction)
        value = prediction[0][label]
        labels = ["Fake", "Real", "Unknown"]

        print(f"Prediction: {labels[label]} | Confidence: {value:.2f}")
        print(f"Scores: Fake={prediction[0][0]:.2f}, Real={prediction[0][1]:.2f}, Unknown={prediction[0][2]:.2f}")

        if label == 1:
            result_text = f"Real {value:.2f}"
            color = (255, 0, 0)
            print(f"Image '{image_path}' Face {i+1}: Real Face. Score: {value:.2f}.")
        else:
            result_text = f"Fake {value:.2f}"
            color = (0, 0, 255)
            print(f"Image '{image_path}' Face {i+1}: Fake Face. Score: {value:.2f}.")

        print(f"Prediction cost {test_speed:.2f} seconds")

        x1, y1, x2, y2 = map(int, bbox[:4])
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image,
            result_text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    result_dir = os.path.join(os.path.dirname(image_path), "results")
    os.makedirs(result_dir, exist_ok=True)

    file_name = os.path.basename(image_path)
    name, ext = os.path.splitext(file_name)
    result_path = os.path.join(result_dir, f"{name}_result{ext}")

    # Resize ảnh output về đúng size gốc
    image_output = cv2.resize(image, (original_image.shape[1], original_image.shape[0]))
    cv2.imwrite(result_path, image_output)
    print(f"Result image saved to: {result_path}")

if __name__ == "__main__":
    device_id = 0
    model_path = "Silent-Anti-Face-Spoofing/resources/anti_spoof_models"
    image_path = "Silent-Anti-Face-Spoofing/sample/anh_in_3.jpg"
    
    test(image_path, model_path, device_id)
