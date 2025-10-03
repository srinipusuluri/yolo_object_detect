# YOLO Object Detect

[![GitHub](https://img.shields.io/github/stars/srinipusuluri/yolo_object_detect?style=social)](https://github.com/srinipusuluri/yolo_object_detect.git)

## Repository

🔗 https://github.com/srinipusuluri/yolo_object_detect.git

## Summary

This project implements a sophisticated security system that integrates YOLO object detection, Vision Transformers, and motion detection for real-time surveillance and alarm triggering. Designed with modular AI components for extensible security applications, it provides both real-time webcam monitoring and web-based video processing capabilities.

## Key Features

- Real-time object detection using YOLOv8
- Enhanced classification with Vision Transformers
- Motion detection via background subtraction
- Configurable alerts for suspicious objects and motion
- Gradio web interface for video processing

## Installation

```bash
cd yolo_object_detect
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

- **Real-time Alarm System**: Modify `alarm_system.py` for live surveillance
- **Gradio Web App**: Run `python alarm_system.py` for video processing at `http://localhost:7865`

## Dependencies

- opencv-python
- ultralytics
- torch
- transformers
- pillow
- gradio

## License

[Specify license here]
