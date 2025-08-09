import argparse
import time
import cv2
import torch
import torch.backends.cudnn as cudnn
import numpy as np
from numpy import random
from models.experimental import attempt_load
from utils.datasets import LoadStreams, LoadImages
from utils.general import check_img_size, non_max_suppression, scale_coords
from utils.plots import plot_one_box
from utils.torch_utils import select_device, time_synchronized, TracedModel

# Function to calculate Euclidean distance
def euclidean_distance(p1, p2):
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

# Function to display counts on the image
def display_count(total_count, img):
    y_offset = 30
    for class_name, num in total_count.items():
        text = f"{class_name}: {num}"
        cv2.putText(img, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        y_offset += 30

# Function to display traffic tips based on detected objects
def display_traffic_tips(vehicle_count):
    if vehicle_count['car'] > 50:
        return "High traffic, consider rerouting or monitoring traffic lights.", (0, 255, 255)  # Yellow
    elif vehicle_count['bus'] > 50:
        return "Monitor bus station congestion, optimize bus routes.", (0, 255, 255)
    elif vehicle_count['motorcycle'] > 35:
        return "High motorcycle count, consider adding motorbike lanes.", (0, 255, 255)
    elif vehicle_count['truck'] > 50:
        return "Heavy truck traffic, consider designated truck routes.", (0, 255, 255)
    else:
        return "Traffic is moderate, continue monitoring.", (0, 255, 0)  # Green

# Mouse callback function to handle user click events
def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        msg, color = param  # Get current traffic message
        if color == (0, 255, 255):  # If yellow, print message
            print("Traffic Alert:", msg)

def detect():
    source, weights, view_img, imgsz, trace = opt.source, opt.weights, opt.view_img, opt.img_size, not opt.no_trace
    webcam = source.isnumeric() or source.lower().startswith(('rtsp://', 'http://', 'https://'))

    # Initialize
    device = select_device(opt.device)
    half = device.type != 'cpu'

    # Load model
    model = attempt_load(weights, map_location=device)
    stride = int(model.stride.max())
    imgsz = check_img_size(imgsz, s=stride)

    if trace:
        model = TracedModel(model, device, opt.img_size)

    if half:
        model.half()

    # Set Dataloader
    cudnn.benchmark = True
    dataset = LoadStreams(source, img_size=imgsz, stride=stride) if webcam else LoadImages(source, img_size=imgsz, stride=stride)

    # Get class names and colors
    names = model.module.names if hasattr(model, 'module') else model.names
    colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]

    # Run inference
    model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))
    t0 = time.time()

    # Initialize FPS tracking
    prev_tick = cv2.getTickCount()

    # Create a normal resizable window
    cv2.namedWindow("Real-Time Detection", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Real-Time Detection", mouse_callback)

    # Dictionary to store cumulative counts
    total_count = {}
    vehicle_count = {'car': 0, 'truck': 0, 'bus': 0, 'motorcycle': 0, 'person': 0}

    # Set to track objects (using centroids) across frames
    seen_objects = {}

    for path, img, im0s, vid_cap in dataset:
        img = torch.from_numpy(img).to(device)
        img = img.half() if half else img.float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # Inference
        t1 = time_synchronized()
        pred = model(img, augment=opt.augment)[0]
        pred = non_max_suppression(pred, opt.conf_thres, opt.iou_thres, classes=opt.classes, agnostic=opt.agnostic_nms)
        t2 = time_synchronized()

        for i, det in enumerate(pred):
            im0 = im0s[i].copy() if webcam else im0s

            if len(det):
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                for *xyxy, conf, cls in det:
                    class_name = names[int(cls)]
                    x1, y1, x2, y2 = map(int, xyxy)

                    # Compute centroid of bounding box
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    obj_id = (class_name, center_x, center_y)

                    # Check if a similar object is already seen
                    found = False
                    for existing_obj in list(seen_objects.keys()):
                        existing_class, existing_x, existing_y = existing_obj

                        # If same class and within a small distance threshold, consider the same object
                        if existing_class == class_name and euclidean_distance((center_x, center_y), (existing_x, existing_y)) < 50:
                            found = True
                            break

                    if not found:
                        seen_objects[obj_id] = True
                        total_count[class_name] = total_count.get(class_name, 0) + 1
                        if class_name in vehicle_count:
                            vehicle_count[class_name] += 1

                    label = f"{class_name} {conf:.2f}"
                    plot_one_box(xyxy, im0, label=label, color=colors[int(cls)], line_thickness=2)

            # Display cumulative count
            display_count(total_count, im0)

            # Display traffic tips and status indicator
            traffic_tips, circle_color = display_traffic_tips(vehicle_count)
            h, w, _ = im0.shape

            # Draw traffic tips at the top-center
            text_size = cv2.getTextSize(traffic_tips, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
            text_x = (w - text_size[0]) // 2
            text_y = 30  # Place at the top-center
            cv2.putText(im0, traffic_tips, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Draw the circle indicator (Green or Yellow)
            cv2.circle(im0, (w // 2, text_y + 40), 20, circle_color, -1)

            # FPS Calculation
            curr_tick = cv2.getTickCount()
            fps = cv2.getTickFrequency() / (curr_tick - prev_tick)
            prev_tick = curr_tick

            # Display FPS in the top-right corner
            cv2.putText(im0, f"FPS: {fps:.2f}", (w - 200, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

            # Display results
            cv2.imshow("Real-Time Detection", im0)
            if cv2.waitKey(1) & 0xFF == 27:  # Exit on 'Esc' key
                print("\nFinal Count of Detected Objects:")
                for obj, count in total_count.items():
                    print(f"{obj} = {count}")
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='yolov7.pt', help='model.pt path')
    parser.add_argument('--source', type=str, default='0', help='source (0 for webcam, path for video/image)')
    parser.add_argument('--img-size', type=int, default=640, help='image size')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='IOU threshold for NMS')
    parser.add_argument('--device', default='', help='CUDA device or CPU')
    parser.add_argument('--view-img', action='store_true', help='display results')
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class')
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--no-trace', action='store_true', help='disable model tracing')
    opt = parser.parse_args()

    with torch.no_grad():
        detect()
