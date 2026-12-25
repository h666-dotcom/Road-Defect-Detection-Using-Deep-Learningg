# Changelog

This file records the major development milestones of RoadGuard AI.

## Development History

### 1. Dataset Preparation
- Selected the India subset of the RDD2022 dataset.
- Inspected images and XML annotations.
- Checked image-annotation matching.
- Selected four road defect classes.

### 2. Annotation Processing
- Converted XML annotations into YOLO format.
- Organized images and labels into training and validation sets.
- Validated bounding-box coordinates.
- Corrected boundary-related coordinate issues.

### 3. Model Development
- Prepared the dataset configuration for YOLO training.
- Trained and evaluated the road defect detection model.
- Saved the trained model as `best.pt`.

### 4. Web Application
- Developed a Streamlit-based application.
- Integrated the trained YOLO model.
- Added image upload and defect detection.
- Added adjustable confidence threshold.
- Added detection history and processed-image downloads.

### 5. Submission Preparation
- Organized the project files.
- Added installation requirements.
- Prepared project documentation.
- Prepared the repository for GitHub submission.


