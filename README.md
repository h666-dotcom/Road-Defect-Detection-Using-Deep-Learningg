# RoadGuard AI
## Road Defect Detection Using Deep Learning

RoadGuard AI is a deep learning-based web application that detects road defects in uploaded images using a YOLO object detection model.

### Project Features
- Upload road images for defect detection.
- Detect road defects using a trained YOLO model.
- Display bounding boxes, defect names, and confidence scores.
- Adjust the detection confidence threshold.
- View detection results and history.
- Download processed images.

### Detection Classes

The model detects four road defect categories:

| Class ID | Defect |
|---|---|
| 0 | Longitudinal Crack |
| 1 | Transverse Crack |
| 2 | Alligator Crack |
| 3 | Pothole |

### Dataset
- **Dataset:** Road Damage Detection 2022 (RDD2022)
- **Selected subset:** India
- **Annotation format:** XML, converted to YOLO format
- **Selected classes:** Four road defect categories

Dataset source: https://doi.org/10.6084/m9.figshare.21431547

The dataset is not included in this repository because of its large size.

### Project Structure

```text
Road-Defect-Detection-Using-Deep-Learningg/
│
├── .gitignore
├── CHANGELOG.md
├── README.md
├── requirements.txt
├── RDD2026 (3).ipynb
│
└── road_defect_web_app/
    ├── app.py
    └── best.pt
```
### Installation and Setup

1. Install Python.
2. Open a terminal in the project root directory.
3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run road_defect_web_app/app.py
```

5. Open the local URL displayed in the terminal.

### Model File
The trained model is stored in:

`road_defect_web_app/best.pt`

### Technologies Used
- Python
- YOLOv8
- Ultralytics
- Streamlit
- Pillow

### Project Team
**Group 09**

- Haris Ali
- Haider Ali
- Abdul Qadeer Mughal
- Bilal Rao

### Academic Project
Artificial Neural Networks & Deep Learning Lab  
National University of Technology (NUTECH), Islamabad
