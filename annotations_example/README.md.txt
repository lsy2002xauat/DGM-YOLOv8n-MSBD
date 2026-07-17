# Annotation example

The annotation files follow the YOLO object detection format:

class_id x_center y_center width height

All coordinates are normalized by the image width and height.

Example:

5 0.5123 0.6412 0.3845 0.2267

In this example, class ID 5 corresponds to `nike` according to `data/classes.txt`.