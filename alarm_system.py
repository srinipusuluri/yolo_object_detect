#!/usr/bin/env python3
"""
YOLO Object Detection System with Vision Transformers

This program captures video from a webcam, performs YOLO-based object detection,
uses vision transformers for enhanced analysis, draws bounding boxes around detected objects,
and triggers alarms based on configurable rules.
Designed to be modular and extensible for advanced AI-based security applications.

Dependencies:
- OpenCV (opencv-python)
- NumPy (included with OpenCV)
- Ultralytics YOLO
- PyTorch
- Transformers

Usage:
1. Ensure a webcam is connected.
2. Run the script: python alarm_system.py (after activating venv)
3. Press 'q' to quit the application.
"""

import cv2
import numpy as np
import time
import gradio as gr
from ultralytics import YOLO
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import threading


class MotionDetector:
    """
    Class for detecting motion in video frames using background subtraction.
    """

    def __init__(self, history=100, var_threshold=50, detect_shadows=True):
        """
        Initialize the motion detector.

        Args:
            history (int): Length of history to use for background subtraction.
            var_threshold (float): Threshold on the squared Mahalanobis distance.
            detect_shadows (bool): If true, shadows will be detected and marked.
        """
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=history,
                                                              varThreshold=var_threshold,
                                                              detectShadows=detect_shadows)

    def detect_motion(self, frame):
        """
        Apply background subtraction to detect motion in the frame.

        Args:
            frame (np.ndarray): The current video frame.

        Returns:
            np.ndarray: Binary mask showing areas of motion.
        """
        # Convert frame to grayscale for processing
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray_frame, (21, 21), 0)

        # Apply background subtraction
        mask = self.bg_subtractor.apply(blurred)

        # Apply morphological operations to clean up the mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    def find_contours(self, mask, min_area=500):
        """
        Find contours in the motion mask and filter by area.

        Args:
            mask (np.ndarray): Binary mask of motion.
            min_area (int): Minimum area for a contour to be considered.

        Returns:
            list: List of contours (filtered).
        """
        contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Filter contours by area
        filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]

        return filtered_contours


class YoloDetector:
    """
    YOLO-based object detection for real-time video analysis.
    """

    def __init__(self, model_path='yolov8n.pt', confidence_threshold=0.5):
        """
        Initialize YOLO detector.

        Args:
            model_path (str): Path to YOLO model weights.
            confidence_threshold (float): Minimum confidence for detections.
        """
        try:
            self.model = YOLO(model_path)
            self.confidence_threshold = confidence_threshold
            print(f"Loaded YOLO model: {model_path}")
        except Exception as e:
            print(f"Failed to load YOLO model: {e}")
            print("Falling back to motion detection only")
            self.model = None

    def detect_objects(self, frame):
        """
        Detect objects in the frame using YOLO.

        Args:
            frame (np.ndarray): Input frame.

        Returns:
            list: List of detected objects with bounding boxes and labels.
        """
        if self.model is None:
            return []

        try:
            results = self.model(frame, conf=self.confidence_threshold)
            detections = []

            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        label = self.model.names[cls]

                        detections.append({
                            'bbox': (int(x1), int(y1), int(x2), int(y2)),
                            'confidence': float(conf),
                            'label': label,
                            'class_id': cls
                        })

            return detections
        except Exception as e:
            print(f"YOLO detection error: {e}")
            return []


class VisionTransformerClassifier:
    """
    Vision Transformer for enhanced image classification and analysis.
    """

    def __init__(self, model_name="google/vit-base-patch16-224"):
        """
        Initialize Vision Transformer classifier.

        Args:
            model_name (str): Hugging Face model name for vision transformer.
        """
        try:
            self.processor = AutoImageProcessor.from_pretrained(model_name)
            self.model = AutoModelForImageClassification.from_pretrained(model_name)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
            self.model.eval()
            print(f"Loaded Vision Transformer: {model_name}")
        except Exception as e:
            print(f"Failed to load Vision Transformer: {e}")
            self.model = None

    def classify_region(self, frame, bbox):
        """
        Classify a region of interest using Vision Transformer.

        Args:
            frame (np.ndarray): Input frame.
            bbox (tuple): Bounding box (x1, y1, x2, y2).

        Returns:
            dict: Classification results with top predictions.
        """
        if self.model is None:
            return {}

        try:
            x1, y1, x2, y2 = bbox
            cropped_img = frame[y1:y2, x1:x2]

            if cropped_img.size == 0:
                return {}

            # Convert to PIL Image
            pil_image = Image.fromarray(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))

            # Process image
            inputs = self.processor(images=pil_image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits

            # Get top 3 predictions
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            top_probs, top_indices = torch.topk(probabilities, 3)

            predictions = {}
            for prob, idx in zip(top_probs[0], top_indices[0]):
                label = self.model.config.id2label[idx.item()]
                predictions[label] = prob.item()

            return predictions
        except Exception as e:
            print(f"Vision Transformer classification error: {e}")
            return {}


class AlarmSystem:
    """
    Main class for the burglar alarm system.
    """

    def __init__(self, camera_id=0, width=640, height=480, motion_threshold=5000, alert_cooldown=3,
                 use_yolo=True, use_vision_transformer=True, yolo_confidence=0.5):
        """
        Initialize the alarm system.

        Args:
            camera_id (int): ID of the webcam (default 0).
            width (int): Width of the video resolution.
            height (int): Height of the video resolution.
            motion_threshold (int): Minimum total motion area to trigger alarm.
            alert_cooldown (int): Cooldown period in seconds between alerts.
            use_yolo (bool): Whether to use YOLO for object detection.
            use_vision_transformer (bool): Whether to use vision transformer for classification.
            yolo_confidence (float): Confidence threshold for YOLO detections.
        """
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise ValueError("Unable to open webcam.")

        # Set resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self.motion_detector = MotionDetector()

        # Initialize AI components
        self.use_yolo = use_yolo
        self.use_vision_transformer = use_vision_transformer

        if use_yolo:
            self.yolo_detector = YoloDetector(confidence_threshold=yolo_confidence)
        else:
            self.yolo_detector = None

        if use_vision_transformer:
            self.vision_classifier = VisionTransformerClassifier()
        else:
            self.vision_classifier = None

        self.motion_threshold = motion_threshold
        self.last_alert_time = 0
        self.alert_cooldown = alert_cooldown

        # Font for text overlay
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        # Alarm categories based on detected objects
        self.suspicious_objects = ['person', 'car', 'truck', 'bicycle', 'motorcycle', 'dog', 'cat']

    def process_frame(self, frame):
        """
        Process a video frame with YOLO object detection and vision transformers.

        Args:
            frame (np.ndarray): The video frame.

        Returns:
            tuple: (processed_frame, alert_level)
        """
        alert_level = 0
        detected_objects = []

        # YOLO Object Detection
        if self.use_yolo:
            detections = self.yolo_detector.detect_objects(frame)

            for detection in detections:
                bbox = detection['bbox']
                x1, y1, x2, y2 = bbox
                label = detection['label']
                confidence = detection['confidence']

                # Determine color based on object type
                if label in self.suspicious_objects:
                    color = (0, 0, 255)  # Red for suspicious objects
                    alert_level = max(alert_level, 2)  # High alert
                    detected_objects.append(label)
                else:
                    color = (255, 0, 0)  # Blue for other objects

                # Draw bounding box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} {confidence:.2f}", (x1, y1 - 10),
                           self.font, 0.5, color, 2)

                # Vision Transformer classification for suspicious objects
                if self.use_vision_transformer and label in self.suspicious_objects:
                    predictions = self.vision_classifier.classify_region(frame, bbox)
                    if predictions:
                        # Show top prediction
                        top_pred = max(predictions.items(), key=lambda x: x[1])
                        cv2.putText(frame, f"ViT: {top_pred[0]} {top_pred[1]:.2f}",
                                   (x1, y2 + 20), self.font, 0.4, (255, 255, 255), 1)

        # Motion detection (fallback or supplemental)
        if not self.use_yolo or len(detected_objects) == 0:
            mask = self.motion_detector.detect_motion(frame)
            contours = self.motion_detector.find_contours(mask)

            total_motion_area = 0
            for contour in contours:
                (x, y, w, h) = cv2.boundingRect(contour)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                area = cv2.contourArea(contour)
                total_motion_area += area

            if total_motion_area > self.motion_threshold:
                alert_level = max(alert_level, 1)  # Medium alert for motion only

            # Display motion area text
            text = f"Motion Area: {int(total_motion_area)}"
            cv2.putText(frame, text, (10, 30), self.font, 0.7, (255, 255, 255), 2)

        # Display detected objects count
        if detected_objects:
            unique_objects = list(set(detected_objects))
            objects_text = f"Objects: {', '.join(unique_objects)}"
            cv2.putText(frame, objects_text, (10, 60), self.font, 0.7, (255, 255, 0), 2)

        # Display alert level
        alert_colors = [(0, 255, 0), (0, 255, 255), (0, 0, 255)]  # Green, Yellow, Red
        alert_texts = ["Safe", "Motion Detected", "Intruder Alert"]
        cv2.putText(frame, alert_texts[min(alert_level, 2)], (10, frame.shape[0] - 10),
                   self.font, 0.8, alert_colors[min(alert_level, 2)], 2)

        return frame, alert_level

    def trigger_alarm(self, alert_level):
        """
        Trigger alarm based on alert level and cooldown.

        Args:
            alert_level (int): Alert level (0=safe, 1=motion, 2=intruder).
        """
        current_time = time.time()

        if alert_level >= 2 and (current_time - self.last_alert_time) > self.alert_cooldown:
            print("🚨 INTRUDER ALERT: Suspicious object detected!")
            self.last_alert_time = current_time
        elif alert_level >= 1 and (current_time - self.last_alert_time) > self.alert_cooldown:
            print("⚠️ MOTION ALERT: Activity detected.")
            self.last_alert_time = current_time

    def run(self):
        """
        Main loop to capture and process video frames.
        """
        print("Starting YOLO Object Detection System...")
        print("Press 'q' to quit.")

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read frame from webcam.")
                    break

                # Process the frame
                processed_frame, alert_level = self.process_frame(frame)

                # Check for alarm trigger
                self.trigger_alarm(alert_level)

                # Display the frame
                cv2.imshow('YOLO Object Detection System', processed_frame)

                # Exit on 'q'
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        except KeyboardInterrupt:
            print("Interrupted by user.")
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            print("System shut down.")


def process_video(video_path, options):
    """
    Process a video file based on selected options.

    Args:
        video_path (str): Path to the input video file.
        options (list): List of options selected in UI.

    Returns:
        tuple: (original_path, grayscale_path, motion_path)
    """
    # Map UI options to processing keys
    option_map = {
        "Download Original": "original",
        "Download Grayscale": "grayscale",
        "Apply Motion Detection": "motion"
    }
    proc_options = [option_map.get(opt) for opt in options if opt in option_map]

    if not video_path or not proc_options:
        return None, None, None

    original_path = video_path if 'original' in proc_options else None
    grayscale_path = None
    motion_path = None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None, None

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    if 'grayscale' in proc_options:
        out_gray = cv2.VideoWriter("grayscale_video.mp4", fourcc, fps, (width, height))

    if 'motion' in proc_options:
        out_motion = cv2.VideoWriter("motion_highlighted_video.mp4", fourcc, fps, (width, height))
        motion_detector = MotionDetector()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if 'grayscale' in proc_options:
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            bgr_gray = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)  # Convert back for video
            out_gray.write(bgr_gray)

        if 'motion' in proc_options:
            # Detect motion
            mask = motion_detector.detect_motion(frame)
            contours = motion_detector.find_contours(mask)

            total_motion_area = 0
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                total_motion_area += cv2.contourArea(contour)

            # Add motion area text
            cv2.putText(frame, f"Motion Area: {int(total_motion_area)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            out_motion.write(frame)

    cap.release()
    if 'grayscale' in proc_options:
        out_gray.release()
        grayscale_path = "grayscale_video.mp4"
    if 'motion' in proc_options:
        out_motion.release()
        motion_path = "motion_highlighted_video.mp4"

    return original_path, grayscale_path, motion_path


def create_gradio_interface():
    """
    Create and return the Gradio interface for the burglar alarm system.
    """
    options = gr.CheckboxGroup(
        choices=["Download Original", "Download Grayscale", "Apply Motion Detection"],
        label="Select Processing Options",
        value=["Download Original"]  # Default to original
    )

    interface = gr.Interface(
        fn=process_video,
        inputs=[
            gr.Video(label="Upload Video or Record from Webcam"),
            options
        ],
        outputs=[
            gr.File(label="Download Original Video", visible=True),
            gr.File(label="Download Grayscale Video", visible=True),
            gr.File(label="Download Motion Highlighted Video", visible=True)
        ],
        title="YOLO Object Detection System",
        description="Upload a video file or record from webcam. Select options to download original, grayscale, or motion-detected versions. Features YOLO object detection and Vision Transformers.",
        flagging_mode="never"
    )
    return interface


def main():
    """
    Main function to run the alarm system.
    """
    try:
        alarm = AlarmSystem()
        alarm.run()
    except ValueError as e:
        print(f"Error: {e}")


def gradio_main():
    """
    Run the Gradio web app.
    """
    interface = create_gradio_interface()
    interface.launch(server_port=7865, share=True)


if __name__ == "__main__":
    gradio_main()
