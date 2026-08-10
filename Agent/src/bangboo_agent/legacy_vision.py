"""
线路B - 开发中主文件（B.2 - B.8 + B.10，Pipeline已打通）

已实现：
    B.2 人体检测 + 主用户选择
    B.3 主用户帧间追踪（IoU匹配 + 丢失容忍 + 切换迟滞）
    B.4 接近/离开检测（distance_trend + distance_level，阈值已按实测校准）
    B.5 人脸检测 + 关键点提取
        改用 MediaPipe Tasks API (FaceLandmarker)，
        旧版 mp.solutions.face_mesh 在近期版本里不稳定，官方已转向Tasks API。
    B.6 表情识别（angry/happy/sad/neutral/fear/disgust/surprise/unknown）
        用DeepFace，复用B.5的关键点算紧凑人脸框，1-2Hz降频+多数投票平滑。
    B.7 对视检测（eye_contact）
        复用B.5的关键点，用OpenCV solvePnP算头部yaw/pitch角度，
        简化方案：只用头部朝向近似判断，不做虹膜级别的精细视线估计。
    B.8 手势检测（挥手/伸手/遮挡摄像头）—— 遮挡摄像头准确率良好，
        挥手/伸手区分度仍需优化(已知问题，见下方"已知待优化项")，暂不阻塞整体pipeline。
    B.10 输出格式：build_vision_state() 把B.2-B.8所有信号收拢成统一的VisionState结构，
        这是线路B对外交付给线路E的最终接口，控制台每秒打印一次当前状态供检查。

已知待优化项(不阻塞pipeline，后续单独处理)：
    - B.8 挥手/伸手的区分度还不够理想，双手环抱等场景下偶尔仍会误判，是否替换为检测人体骨骼线条的角度变化来进行判断
      已尝试：肩宽归一化、均值穿越振荡检测、标准差替代极差、手腕锁定防跳变，
      距离判定依赖检测框，不是很准确。是否可以以人脸的大小作为距离参考
      

运行方式：
    pip install ultralytics opencv-python mediapipe deepface tf-keras numpy

    首次运行会自动下载两个模型文件：
        face_landmarker.task (人脸关键点)
        pose_landmarker_lite.task (人体姿态关键点)
    需要能访问 storage.googleapis.com，下载一次后会缓存在当前目录，
    以后运行不会重复下载。
    DeepFace首次运行也会自动下载它自己的表情识别模型权重，同样只需一次。

    python line_b_dev.py

按 q 退出。
会弹出两个窗口：主画面（检测框+状态栏）+ 主用户裁剪区域（人脸/姿态关键点+头部朝向可视化）。
控制台每秒打印一次完整的VisionState结构，格式为: [VisionState] {...}
"""

import os
import math
import time
import urllib.request
from collections import deque
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = AGENT_ROOT / "models"
os.environ["DEEPFACE_HOME"] = str(MODEL_ROOT / "deepface")

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from ultralytics import YOLO

try:
    import onnxruntime as ort
except ImportError:  # Keep import and pure unit tests usable without the runtime.
    ort = None

DISABLE_DEEPFACE = os.environ.get("BOMBU_DISABLE_DEEPFACE", "0") == "1"
if DISABLE_DEEPFACE:
    DeepFace = None
else:
    from deepface import DeepFace

DEFAULT_CV_CAMERA_DEVICE = (
    "/dev/v4l/by-id/usb-HJ_USB_2.0_Camera_HJ_USB_2.0_Camera_SN0001-video-index0"
)


def cv_camera_source():
    value = os.environ.get("BOMBU_CAMERA_DEVICE") or os.environ.get("BOMBU_CAMERA_INDEX")
    if value is None:
        value = DEFAULT_CV_CAMERA_DEVICE if os.path.exists(DEFAULT_CV_CAMERA_DEVICE) else "0"
    return int(value) if value.isdecimal() else value


def orient_cv_frame(frame):
    rotation = int(os.environ.get("BOMBU_CAMERA_ROTATION", "180")) % 360
    rotate_codes = {
        0: None,
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if rotation not in rotate_codes:
        raise ValueError("BOMBU_CAMERA_ROTATION 只支持 0/90/180/270")
    code = rotate_codes[rotation]
    return frame if code is None else cv2.rotate(frame, code)

# ---------- B.2 配置区 ----------
AREA_THRESHOLD = 0.1  # 人体框预筛选阈值；主用户资格由FACE_AREA_THRESHOLD决定
FACE_AREA_THRESHOLD = 0.01
CONF_THRESHOLD = 0.5
MODEL_NAME = str(MODEL_ROOT / "legacy_vision" / "yolov8n.pt")
YOLO_INFERENCE_IMGSZ = 416
CANDIDATE_FACE_SCOUT_INTERVAL_SECONDS = 0.2

# ---------- B.3 配置区 ----------
IOU_MATCH_THRESHOLD = 0.3
LOST_TOLERANCE_SECONDS = 0.8
SWITCH_MARGIN = 1.2
SWITCH_HYSTERESIS_SECONDS = 1.5

# ---------- B.4 配置区（已按实测校准）----------
HEIGHT_WINDOW_SECONDS = 0.7
TREND_GROWTH_THRESHOLD = 1.15
TREND_SHRINK_THRESHOLD = 0.87

DISTANCE_LEVEL_TOO_CLOSE = 0.50
DISTANCE_LEVEL_NEAR = 0.10
DISTANCE_LEVEL_MID = 0.02

# ---------- B.5 配置区 ----------
CROP_PADDING_RATIO = 0.25

FACE_LANDMARKER_MODEL_PATH = str(MODEL_ROOT / "legacy_vision" / "face_landmarker.task")
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
FACE_MIN_DETECTION_CONFIDENCE = 0.5
FACE_MIN_PRESENCE_CONFIDENCE = 0.5
FACE_MIN_TRACKING_CONFIDENCE = 0.5

POSE_LANDMARKER_MODEL_PATH = str(MODEL_ROOT / "legacy_vision" / "pose_landmarker_lite.task")
POSE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
POSE_MIN_DETECTION_CONFIDENCE = 0.5
POSE_MIN_PRESENCE_CONFIDENCE = 0.5
POSE_MIN_TRACKING_CONFIDENCE = 0.5

# ---------- B.6 配置区 ----------
# 表情识别，7类标准FER类别，与线路C语音情绪识别的类别体系保持一致
EMOTION_MODEL_NAME = "enet_b2_7"
HSEMOTION_MODEL_PATH = str(MODEL_ROOT / "legacy_vision" / "enet_b2_7.onnx")
EMOTION_INFER_INTERVAL_SECONDS = 0.6   # 推理间隔，约1.7Hz，落在文档要求的1-2Hz区间
EMOTION_SMOOTHING_WINDOW_SECONDS = 1.5 # 多数投票的时间窗口，对应文档"1-2秒窗口"
EMOTION_CONFIDENCE_THRESHOLD_HAPPY = 0.6
EMOTION_CONFIDENCE_THRESHOLD_SURPRISE = 0.8
EMOTION_CONFIDENCE_THRESHOLD_NEGATIVE = 0.8
EMOTION_CONFIDENCE_THRESHOLD_DEFAULT = 0.6

# ---------- B.7 配置区 ----------
# 对视检测：简化方案，只用头部朝向(yaw/pitch)近似判断，不做虹膜级别精细视线估计
EYE_CONTACT_YAW_THRESHOLD_DEG = 20.0    # 左右朝向阈值，对应文档"建议15-20度起调"
EYE_CONTACT_PITCH_THRESHOLD_DEG = 15.0  # 上下朝向阈值，对应文档"建议10-15度起调"
EYE_CONTACT_SMOOTHING_WINDOW_SECONDS = 0.5  # 短窗口平滑，对应文档"5-10Hz输出，短窗口平滑"

# 通用3D人脸模型点(任意单位，只用于解算相对旋转角度，不代表真实物理尺寸)
# 这是头部姿态估计里常用的标准6点模型
FACE_MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),           # 鼻尖
    (0.0, -330.0, -65.0),      # 下巴
    (-225.0, 170.0, -135.0),   # 左眼左角
    (225.0, 170.0, -135.0),    # 右眼右角
    (-150.0, -150.0, -125.0),  # 左嘴角
    (150.0, -150.0, -125.0),   # 右嘴角
], dtype="double")

# 对应上面6个3D点，在MediaPipe 468点人脸网格里的关键点索引(社区常用的标准映射)
FACE_LANDMARK_INDEX_NOSE_TIP = 1
FACE_LANDMARK_INDEX_CHIN = 152
FACE_LANDMARK_INDEX_LEFT_EYE_LEFT_CORNER = 33
FACE_LANDMARK_INDEX_RIGHT_EYE_RIGHT_CORNER = 263
FACE_LANDMARK_INDEX_LEFT_MOUTH_CORNER = 61
FACE_LANDMARK_INDEX_RIGHT_MOUTH_CORNER = 291
FACE_LANDMARK_INDEX_LEFT_EYE_INNER_CORNER = 133
FACE_LANDMARK_INDEX_RIGHT_EYE_INNER_CORNER = 362

# ---------- B.9 配置区 ----------
GESTURE_RECOGNIZER_MODEL_PATH = str(
    MODEL_ROOT / "legacy_vision" / "gesture_recognizer.task"
)
SFACE_MODEL_PATH = (
    MODEL_ROOT
    / "deepface/.deepface/weights/face_recognition_sface_2021dec.onnx"
)
CENTERFACE_MODEL_PATH = MODEL_ROOT / "deepface/.deepface/weights/centerface.onnx"
HAND_GESTURE_MIN_HAND_DETECTION_CONFIDENCE = 0.5
HAND_GESTURE_MIN_HAND_PRESENCE_CONFIDENCE = 0.5
HAND_GESTURE_MIN_TRACKING_CONFIDENCE = 0.5
HAND_GESTURE_MIN_SCORE = 0.6
HAND_GESTURE_SMOOTHING_WINDOW_SECONDS = 0.5
HAND_GESTURE_INFER_INTERVAL_SECONDS = 0.2
HAND_GESTURE_CATEGORY_MAP = {
    "None": "none",
    "Unknown": "none",
    "Closed_Fist": "fist",
    "Open_Palm": "open_palm",
    "Pointing_Up": "pointing_up",
    "Thumb_Down": "thumbs_down",
    "Thumb_Up": "thumbs_up",
    "Victory": "victory",
    "ILoveYou": "love_you",
}

# ---------- B.8 配置区 ----------
# 挥手 / 伸手：用MediaPipe Pose(不是Hands)的手腕/肩膀关键点，近距离更鲁棒
POSE_LANDMARK_LEFT_SHOULDER = 11
POSE_LANDMARK_RIGHT_SHOULDER = 12
POSE_LANDMARK_LEFT_WRIST = 15
POSE_LANDMARK_RIGHT_WRIST = 16
POSE_MIN_VISIBILITY = 0.5          # 关键点可见度低于这个值不采纳

GESTURE_WINDOW_SECONDS = 1.0       # 挥手/伸手判断的时间窗口，对应文档"最近约1秒"
WAVE_MIN_MEAN_CROSSINGS = 2        # 窗口内手腕x坐标穿越"窗口均值"的次数超过这个值，是挥手的必要条件之一
                                    # (比逐帧比较相邻位移的方向更抗噪声，这是标准的振荡检测思路)
WAVE_MIN_AMPLITUDE_SHOULDER_RATIO = 0.15  # 挥手摆动幅度(标准差，不是极差)至少要达到肩宽的这个比例
                                    # 注意：改用标准差衡量幅度后，数值范围比之前用"最大-最小"算的极差要小，
                                    # 这是全新校准过的占位值，同样需要现场重新实测调整
                                    # 用肩宽而不是裁剪区域宽度做参照：肩宽是相对稳定的身体尺度，
                                    # 不受人离摄像头远近、裁剪框大小变化的影响，比之前的方案更鲁棒
REACH_GROWTH_THRESHOLD = 0.8       # 手腕-肩膀距离增长倍数超过这个值，是伸手的必要条件之一(已按实测校准)
                                    # 注意：这个值<1.0，意味着"距离没有明显缩小"就算满足，
                                    # 实际筛选作用主要靠另一个条件(横向摆动幅度要小)，
                                    # 如果发现手静止不动也被误判成reach，可以把这个值调到略大于1.0(如1.05)，
                                    # 要求距离确实有一点点增长，把"静止"和"真的在伸展"区分开
REACH_MAX_AMPLITUDE_SHOULDER_RATIO = 0.15  # 伸手时横向摆动幅度(标准差)不能超过肩宽的这个比例，排除挥手动作
                                    # (同样因改用标准差而重新校准，需与WAVE_MIN_AMPLITUDE_SHOULDER_RATIO配合调整)
WRIST_SWITCH_TOLERANCE_SECONDS = 0.5  # 锁定的手腕连续这么久检测不到/不可见，才允许切换到另一只手
                                    # (避免双手环抱等场景下，逐帧重新选"可见度更高的手"导致追踪点在左右手间跳变，
                                    #  被误判成大幅摆动)
GESTURE_LABEL_SMOOTHING_WINDOW_SECONDS = 0.5  # 手势分类结果的多数投票平滑窗口，避免同一个动作里来回跳变

# 遮挡摄像头：纯图像统计特征，不依赖任何关键点检测，且要在全画面上跑
# (遮挡整个镜头时，人体检测本身也会失效，不能依赖裁剪区域)
OCCLUSION_BRIGHTNESS_DROP_RATIO = 0.5   # 当前亮度低于基线均值的这个比例，算骤降(占位，需实测)
OCCLUSION_BLUR_VARIANCE_THRESHOLD = 50.0  # Laplacian方差低于这个值，算模糊/失焦(占位，需实测)
OCCLUSION_SKIN_RATIO_THRESHOLD = 0.6    # 肤色像素占比超过这个值，算异常(占位，需实测)
OCCLUSION_DETECTION_FAIL_STREAK = 5     # 连续这么多帧person检测失败，也算一个信号
OCCLUSION_MIN_SIGNALS = 2               # 至少命中这么多个信号才判定遮挡，避免单一指标误判
OCCLUSION_BASELINE_EMA_ALPHA = 0.05     # 亮度基线的指数滑动平均系数
OCCLUSION_BASELINE_MAX_STALE_SECONDS = 20.0


def ensure_face_landmarker_model():
    """只使用 Agent 内已复制的人脸关键点模型，运行时不下载。"""
    if not os.path.exists(FACE_LANDMARKER_MODEL_PATH):
        raise FileNotFoundError(FACE_LANDMARKER_MODEL_PATH)


def ensure_pose_landmarker_model():
    """只使用 Agent 内已复制的姿态关键点模型，运行时不下载。"""
    if not os.path.exists(POSE_LANDMARKER_MODEL_PATH):
        raise FileNotFoundError(POSE_LANDMARKER_MODEL_PATH)


def ensure_gesture_recognizer_model(path=GESTURE_RECOGNIZER_MODEL_PATH):
    """只使用配置或Agent模型目录中的静态手势模型，运行时不联网下载。"""
    if not os.path.exists(path):
        raise FileNotFoundError(path)


def compute_area_ratio(bbox, frame_width, frame_height):
    x1, y1, x2, y2 = bbox
    box_area = (x2 - x1) * (y2 - y1)
    frame_area = frame_width * frame_height
    return box_area / frame_area


def compute_bbox_height(bbox):
    x1, y1, x2, y2 = bbox
    return y2 - y1


def compute_iou(bbox1, bbox2):
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2

    inter_x1 = max(x1_1, x1_2)
    inter_y1 = max(y1_1, y1_2)
    inter_x2 = min(x2_1, x2_2)
    inter_y2 = min(y2_1, y2_2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    if inter_area == 0:
        return 0.0

    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


def crop_primary_user_region(frame, bbox, padding_ratio=CROP_PADDING_RATIO):
    frame_h, frame_w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    pad_w = w * padding_ratio
    pad_h = h * padding_ratio

    crop_x1 = max(0, int(x1 - pad_w))
    crop_y1 = max(0, int(y1 - pad_h))
    crop_x2 = min(frame_w, int(x2 + pad_w))
    crop_y2 = min(frame_h, int(y2 + pad_h))

    return (crop_x1, crop_y1, crop_x2, crop_y2)


def detect_face_landmarks(frame, crop_box, face_landmarker, timestamp_ms):
    """
    在裁剪区域内跑人脸关键点检测 (Tasks API版本)。
    检测不到人脸时返回 (cropped, None)，不抛异常。

    返回: (cropped_bgr_image, landmarks或None)
        landmarks是一个列表，每个元素有 .x .y .z 属性(0-1归一化坐标，相对裁剪区域)
    """
    cx1, cy1, cx2, cy2 = crop_box
    cropped = frame[cy1:cy2, cx1:cx2]

    if cropped.size == 0:
        return cropped, None

    rgb_cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_cropped)

    result = face_landmarker.detect_for_video(mp_image, timestamp_ms)

    if not result.face_landmarks:
        return cropped, None

    # num_faces=1，只会有一张脸
    landmarks = result.face_landmarks[0]
    return cropped, landmarks


def detect_pose_landmarks(cropped_bgr, pose_landmarker, timestamp_ms):
    """
    在已经裁剪出的主用户区域内跑人体姿态关键点检测 (Tasks API版本)，
    复用B.5同一块裁剪区域，不重新裁剪。
    检测不到姿态时返回None，不抛异常。
    """
    if cropped_bgr is None or cropped_bgr.size == 0:
        return None

    rgb_cropped = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_cropped)

    result = pose_landmarker.detect_for_video(mp_image, timestamp_ms)

    if not result.pose_landmarks:
        return None

    # num_poses=1，只会有一个人的姿态
    return result.pose_landmarks[0]


def draw_wrist_and_shoulder_manual(image, pose_landmarks):
    """
    手动画出手腕和肩膀关键点，方便调试挥手/伸手判断，不依赖mp.solutions.drawing_utils
    """
    h, w = image.shape[:2]
    indices_to_draw = [
        POSE_LANDMARK_LEFT_SHOULDER, POSE_LANDMARK_RIGHT_SHOULDER,
        POSE_LANDMARK_LEFT_WRIST, POSE_LANDMARK_RIGHT_WRIST,
    ]
    for idx in indices_to_draw:
        lm = pose_landmarks[idx]
        if lm.visibility < POSE_MIN_VISIBILITY:
            continue
        x = int(lm.x * w)
        y = int(lm.y * h)
        cv2.circle(image, (x, y), 6, (255, 0, 255), -1)


def draw_face_landmarks_manual(image, landmarks):
    """
    手动画关键点(小圆点)，不依赖mp.solutions.drawing_utils。
    landmarks坐标是相对image尺寸的0-1归一化值。
    """
    h, w = image.shape[:2]
    for lm in landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)
        cv2.circle(image, (x, y), 1, (0, 255, 0), -1)


def compute_face_bbox_from_landmarks(landmarks, image_width, image_height, margin_ratio=0.1):
    """
    对应文档 B.6：复用B.5已提取的人脸关键点，算出一个比人体检测框更紧凑精确的人脸框，
    喂给DeepFace时可以用 detector_backend='skip'，避免DeepFace内部再检测一次人脸。
    """
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    x1 = min(xs) * image_width
    y1 = min(ys) * image_height
    x2 = max(xs) * image_width
    y2 = max(ys) * image_height

    w = x2 - x1
    h = y2 - y1
    x1 -= w * margin_ratio
    x2 += w * margin_ratio
    y1 -= h * margin_ratio
    y2 += h * margin_ratio

    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(image_width, int(x2))
    y2 = min(image_height, int(y2))
    return (x1, y1, x2, y2)


def estimate_eye_centers_from_landmarks(
    landmarks, crop_width, crop_height, offset_x=0, offset_y=0
):
    """Estimate eye centers in a face crop from the existing FaceMesh landmarks."""
    try:
        left_outer = landmarks[FACE_LANDMARK_INDEX_LEFT_EYE_LEFT_CORNER]
        left_inner = landmarks[FACE_LANDMARK_INDEX_LEFT_EYE_INNER_CORNER]
        right_inner = landmarks[FACE_LANDMARK_INDEX_RIGHT_EYE_INNER_CORNER]
        right_outer = landmarks[FACE_LANDMARK_INDEX_RIGHT_EYE_RIGHT_CORNER]
    except IndexError:
        return None
    left = (
        (left_outer.x + left_inner.x) * 0.5 * crop_width - offset_x,
        (left_outer.y + left_inner.y) * 0.5 * crop_height - offset_y,
    )
    right = (
        (right_outer.x + right_inner.x) * 0.5 * crop_width - offset_x,
        (right_outer.y + right_inner.y) * 0.5 * crop_height - offset_y,
    )
    return left, right


def align_face_by_eyes(face_crop_bgr, left_eye_xy, right_eye_xy):
    """Rotate an already-tight face crop so its eye line is horizontal."""
    if face_crop_bgr is None or face_crop_bgr.size == 0:
        return face_crop_bgr
    h, w = face_crop_bgr.shape[:2]
    dx = right_eye_xy[0] - left_eye_xy[0]
    dy = right_eye_xy[1] - left_eye_xy[1]
    if dx == 0 and dy == 0:
        return face_crop_bgr
    matrix = cv2.getRotationMatrix2D(
        (w / 2.0, h / 2.0), math.degrees(math.atan2(dy, dx)), 1.0
    )
    return cv2.warpAffine(
        face_crop_bgr,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def detect_candidate_face_bbox(frame, body_bbox, face_scout_landmarker):
    """Return a candidate's face bbox in full-frame coordinates using IMAGE mode."""
    cx1, cy1, cx2, cy2 = crop_primary_user_region(frame, body_bbox)
    cropped = frame[cy1:cy2, cx1:cx2]
    if cropped.size == 0:
        return None
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    result = face_scout_landmarker.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    )
    if not result.face_landmarks:
        return None
    crop_h, crop_w = cropped.shape[:2]
    x1, y1, x2, y2 = compute_face_bbox_from_landmarks(
        result.face_landmarks[0], crop_w, crop_h
    )
    return cx1 + x1, cy1 + y1, cx1 + x2, cy1 + y2


def compute_candidate_face_area_ratio(
    frame, body_bbox, face_scout_landmarker, frame_width, frame_height
):
    face_bbox = detect_candidate_face_bbox(frame, body_bbox, face_scout_landmarker)
    if face_bbox is None:
        return 0.0
    return compute_area_ratio(face_bbox, frame_width, frame_height)


def lookup_cached_face_area_ratio(cached_persons, bbox):
    """Transfer a throttled scout result from the best matching body bbox."""
    best_ratio = 0.0
    best_iou = IOU_MATCH_THRESHOLD
    for cached in cached_persons:
        iou = compute_iou(cached["bbox"], bbox)
        if iou > best_iou:
            best_iou = iou
            best_ratio = cached.get("face_area_ratio", 0.0)
    return best_ratio


_HSEMOTION_LABEL_MAP = {
    "Anger": "angry",
    "Disgust": "disgust",
    "Fear": "fear",
    "Happiness": "happy",
    "Neutral": "neutral",
    "Sadness": "sad",
    "Surprise": "surprise",
}


class HSEmotionRecognizer:
    """Agent-local ONNX loader compatible with hsemotion-onnx's public API.

    The upstream helper always downloads into ``~/.hsemotion``.  The integrated
    Agent instead receives an explicit model path so production startup never
    writes outside the project or silently reaches the network.
    """

    _LABELS = {
        0: "Anger",
        1: "Disgust",
        2: "Fear",
        3: "Happiness",
        4: "Neutral",
        5: "Sadness",
        6: "Surprise",
    }

    def __init__(self, model_name=EMOTION_MODEL_NAME, model_path=None):
        if model_name != EMOTION_MODEL_NAME:
            raise ValueError(f"unsupported HSEmotion model: {model_name}")
        path = Path(model_path or HSEMOTION_MODEL_PATH)
        if not path.is_file():
            raise FileNotFoundError(path)
        self.img_size = 260
        self._backend = "tensorrt" if path.suffix.lower() == ".engine" else "onnxruntime"
        if self._backend == "tensorrt":
            from .adapters.tensorrt_yolo import TensorRTClassifier
            self._classifier = TensorRTClassifier(str(path), (1, 3, 260, 260))
            print(f"HSEmotion backend=tensorrt engine={path} device=Orin", flush=True)
            self._session = None
            self._input_name = None
        else:
            if ort is None:
                raise RuntimeError("onnxruntime is required for HSEmotion inference")
            self._session = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self._classifier = None

    def _preprocess(self, image):
        value = cv2.resize(image, (self.img_size, self.img_size)).astype(np.float32) / 255.0
        value[..., 0] = (value[..., 0] - 0.485) / 0.229
        value[..., 1] = (value[..., 1] - 0.456) / 0.224
        value[..., 2] = (value[..., 2] - 0.406) / 0.225
        return value.transpose(2, 0, 1)[np.newaxis, ...]

    def predict_emotions(self, image, logits=True):
        if self._backend == "tensorrt":
            scores = self._classifier.predict_image(
                image,
                means=(0.485, 0.456, 0.406),
                stds=(0.229, 0.224, 0.225),
            )[0]
        else:
            tensor = self._preprocess(image)
            scores = self._session.run(None, {self._input_name: tensor})[0][0]
        prediction = int(np.argmax(scores))
        if not logits:
            shifted = scores - np.max(scores)
            exponentials = np.exp(shifted)
            scores = exponentials / exponentials.sum()
        return self._LABELS[prediction], scores


class EmotionRecognizer:
    """
    对应文档 B.6：表情识别 (angry/happy/sad/neutral/fear/disgust/surprise/unknown)。
    - 不是每帧都跑DeepFace，按 EMOTION_INFER_INTERVAL_SECONDS 降频
    - 在 EMOTION_SMOOTHING_WINDOW_SECONDS 窗口内做多数投票，避免逐帧输出抖动
    - 置信度低于阈值时输出 unknown
    """

    def __init__(
        self,
        model_path=HSEMOTION_MODEL_PATH,
        infer_interval_seconds=EMOTION_INFER_INTERVAL_SECONDS,
    ):
        self.last_infer_time = 0.0
        self.infer_interval_seconds = max(0.01, float(infer_interval_seconds))
        self.vote_history = deque()   # [(timestamp, emotion_label), ...]
        self.current_emotion = "unknown"
        self._hse = HSEmotionRecognizer(
            model_name=EMOTION_MODEL_NAME, model_path=model_path
        )

    def reset(self):
        """主用户身份发生变化时调用，避免上一个人的表情数据污染新人的判断"""
        self.vote_history.clear()
        self.last_infer_time = 0.0
        self.current_emotion = "unknown"

    def _majority_vote(self):
        if not self.vote_history:
            return "unknown"
        counts = {}
        for _, label in self.vote_history:
            counts[label] = counts.get(label, 0) + 1
        return max(counts, key=counts.get)

    def maybe_update(self, face_crop_bgr, now):
        """
        每帧调用一次。face_crop_bgr 为None时代表这一帧没检测到人脸。
        返回当前平滑后的情绪标签。
        """
        if face_crop_bgr is None or face_crop_bgr.size == 0:
            # 没有人脸，不产生新的投票样本，但已有的窗口历史继续保留一小段时间，
            # 直接让多数投票结果自然过期，不做特殊处理
            self.current_emotion = self._majority_vote()
            return self.current_emotion

        if now - self.last_infer_time < self.infer_interval_seconds:
            return self.current_emotion  # 还没到推理间隔，复用上次的平滑结果

        self.last_infer_time = now

        label = "unknown"
        try:
            face_crop_rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
            raw_label, scores = self._hse.predict_emotions(face_crop_rgb, logits=False)
            dominant = _HSEMOTION_LABEL_MAP.get(raw_label, "unknown")
            confidence = float(np.max(scores))
            if dominant == "happy":
                threshold = EMOTION_CONFIDENCE_THRESHOLD_HAPPY
            elif dominant == "surprise":
                threshold = EMOTION_CONFIDENCE_THRESHOLD_SURPRISE
            elif dominant in ("sad", "angry", "fear", "disgust"):
                threshold = EMOTION_CONFIDENCE_THRESHOLD_NEGATIVE
            else:
                threshold = EMOTION_CONFIDENCE_THRESHOLD_DEFAULT
            if confidence >= threshold:
                label = dominant
        except Exception as e:
            print(f"表情识别出错(跳过这一次): {e}")

        self.vote_history.append((now, label))
        while self.vote_history and now - self.vote_history[0][0] > EMOTION_SMOOTHING_WINDOW_SECONDS:
            self.vote_history.popleft()

        self.current_emotion = self._majority_vote()
        return self.current_emotion


class FaceEmbeddingExtractor:
    """Produce an aligned SFace embedding; profile storage/matching belongs upstream."""

    def __init__(self, model_name="SFace", fallback_detector="centerface"):
        if DeepFace is None:
            raise RuntimeError(
                "DeepFace is unavailable; install/enable deepface for face embeddings"
            )
        if model_name != "SFace":
            raise ValueError(f"unsupported local face recognition model: {model_name}")
        if fallback_detector not in {"centerface", "skip"}:
            raise ValueError(
                f"unsupported local face detector fallback: {fallback_detector}"
            )
        if not SFACE_MODEL_PATH.is_file():
            raise FileNotFoundError(SFACE_MODEL_PATH)
        if fallback_detector == "centerface" and not CENTERFACE_MODEL_PATH.is_file():
            raise FileNotFoundError(CENTERFACE_MODEL_PATH)
        self.model_name = model_name
        self.fallback_detector = fallback_detector

    def extract(self, face_crop_bgr, eye_points=None):
        if face_crop_bgr is None or face_crop_bgr.size == 0:
            return None
        if eye_points is not None:
            image = align_face_by_eyes(face_crop_bgr, eye_points[0], eye_points[1])
            detector = "skip"
        else:
            image = face_crop_bgr
            detector = self.fallback_detector
        try:
            results = DeepFace.represent(
                img_path=image,
                model_name=self.model_name,
                detector_backend=detector,
                enforce_detection=False,
            )
        except Exception as error:
            if "boxes_np" in str(error):
                return None
            raise
        if not results:
            return None
        return np.asarray(results[0]["embedding"], dtype=np.float32)


def rotation_vector_to_euler_angles(rotation_vector):
    """
    把solvePnP解出的旋转向量转成欧拉角(pitch, yaw, roll)，单位是度。
    """
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    sy = math.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        yaw = math.atan2(-rotation_matrix[2, 0], sy)
        roll = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    else:
        pitch = math.atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        yaw = math.atan2(-rotation_matrix[2, 0], sy)
        roll = 0.0

    return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)


def compute_head_pose(landmarks, crop_width, crop_height):
    """
    对应文档 B.7：复用B.5的人脸关键点，用solvePnP解算头部朝向。
    返回一个dict，失败(比如某个关键点索引越界)时返回None：
        {
            "yaw": 左右朝向角度(度)，正负号取决于solvePnP内部约定，重点看绝对值,
            "pitch": 上下朝向角度(度),
            "roll": 头部倾斜角度(度)，B.7暂时用不上，先算出来留着,
            "nose_2d": 鼻尖在裁剪图像里的2D像素坐标,
            "direction_end_2d": 头部朝向延伸出去的一个点，用于画方向指示线,
        }
    """
    try:
        image_points = np.array([
            (landmarks[FACE_LANDMARK_INDEX_NOSE_TIP].x * crop_width,
             landmarks[FACE_LANDMARK_INDEX_NOSE_TIP].y * crop_height),
            (landmarks[FACE_LANDMARK_INDEX_CHIN].x * crop_width,
             landmarks[FACE_LANDMARK_INDEX_CHIN].y * crop_height),
            (landmarks[FACE_LANDMARK_INDEX_LEFT_EYE_LEFT_CORNER].x * crop_width,
             landmarks[FACE_LANDMARK_INDEX_LEFT_EYE_LEFT_CORNER].y * crop_height),
            (landmarks[FACE_LANDMARK_INDEX_RIGHT_EYE_RIGHT_CORNER].x * crop_width,
             landmarks[FACE_LANDMARK_INDEX_RIGHT_EYE_RIGHT_CORNER].y * crop_height),
            (landmarks[FACE_LANDMARK_INDEX_LEFT_MOUTH_CORNER].x * crop_width,
             landmarks[FACE_LANDMARK_INDEX_LEFT_MOUTH_CORNER].y * crop_height),
            (landmarks[FACE_LANDMARK_INDEX_RIGHT_MOUTH_CORNER].x * crop_width,
             landmarks[FACE_LANDMARK_INDEX_RIGHT_MOUTH_CORNER].y * crop_height),
        ], dtype="double")
    except IndexError:
        return None

    # 没有真实相机标定参数，用图像尺寸近似估算焦距，够用于粗略的角度判断
    focal_length = crop_width
    center = (crop_width / 2.0, crop_height / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1],
    ], dtype="double")
    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(
        FACE_MODEL_POINTS_3D, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    pitch, yaw, roll = rotation_vector_to_euler_angles(rotation_vector)

    # 已知问题：这套6点模型+SOLVEPNP_ITERATIVE，对近似平面的6点配置存在解算歧义，
    # 正对摄像头时pitch有时会解出接近±180度的等价解(数学上合法，物理含义是"翻转"了)。
    # 做归一化修正：把落在±90度外的值折回正常范围，落在-90到90之间才是符合直觉的角度。
    if pitch < -90:
        pitch += 180
    elif pitch > 90:
        pitch -= 180

    # 算一条从鼻尖指向头部朝向的线，纯粹用于可视化调试，方便你现场判断阈值合不合理
    nose_end_point_3d = np.array([(0.0, 0.0, 1000.0)])
    nose_end_point_2d, _ = cv2.projectPoints(
        nose_end_point_3d, rotation_vector, translation_vector, camera_matrix, dist_coeffs
    )

    nose_2d = (int(image_points[0][0]), int(image_points[0][1]))
    direction_end_2d = (int(nose_end_point_2d[0][0][0]), int(nose_end_point_2d[0][0][1]))

    return {
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
        "nose_2d": nose_2d,
        "direction_end_2d": direction_end_2d,
    }


class EyeContactDetector:
    """
    对应文档 B.7：对视检测。
    - 用solvePnP算出的yaw/pitch跟阈值比较，得到"这一帧"是否在对视
    - 在 EYE_CONTACT_SMOOTHING_WINDOW_SECONDS 窗口内做多数投票，避免true/false来回跳
    """

    def __init__(self):
        self.vote_history = deque()  # [(timestamp, bool), ...]
        self.current_eye_contact = False

    def reset(self):
        """主用户身份变化时调用"""
        self.vote_history.clear()
        self.current_eye_contact = False

    def _trim_history(self, now):
        while self.vote_history and now - self.vote_history[0][0] > EYE_CONTACT_SMOOTHING_WINDOW_SECONDS:
            self.vote_history.popleft()

    def _majority_vote(self):
        if not self.vote_history:
            return False
        true_count = sum(1 for _, v in self.vote_history if v)
        return true_count > len(self.vote_history) / 2

    def update(self, landmarks, crop_width, crop_height, now):
        """
        每帧调用一次。landmarks为None时代表没检测到人脸。
        返回 (eye_contact_bool, head_pose_dict或None)
        head_pose_dict在成功解算时返回，用于主循环画方向指示线/显示角度数值。
        """
        if landmarks is None:
            self._trim_history(now)
            self.current_eye_contact = self._majority_vote()
            return self.current_eye_contact, None

        head_pose = compute_head_pose(landmarks, crop_width, crop_height)
        if head_pose is None:
            self._trim_history(now)
            self.current_eye_contact = self._majority_vote()
            return self.current_eye_contact, None

        raw_eye_contact = (
            abs(head_pose["yaw"]) < EYE_CONTACT_YAW_THRESHOLD_DEG
            and abs(head_pose["pitch"]) < EYE_CONTACT_PITCH_THRESHOLD_DEG
        )
        self.vote_history.append((now, raw_eye_contact))
        self._trim_history(now)
        self.current_eye_contact = self._majority_vote()
        return self.current_eye_contact, head_pose


def compute_brightness(image_bgr):
    """画面平均亮度，对应文档B.8遮挡检测里的"亮度骤降"信号"""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def compute_laplacian_variance(image_bgr):
    """
    清晰度指标(Laplacian方差)，对应文档B.8"清晰度骤降(物体贴近镜头会严重失焦)"信号。
    值越小代表画面越模糊。
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_skin_ratio(image_bgr):
    """
    肤色像素占比(粗略HSV阈值判断，不追求精确)，
    对应文档B.8"肤色像素占比骤增(颜色直方图判断)"信号。
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 60, 60], dtype=np.uint8)
    upper_skin = np.array([20, 180, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    return float(np.count_nonzero(mask)) / mask.size


class CameraOcclusionDetector:
    """
    对应文档 B.8：遮挡摄像头检测。
    纯图像统计特征，不依赖任何关键点检测；在全画面上跑(不是裁剪区域)，
    因为遮挡整个镜头时，人体检测本身也会失效，裁剪区域可能根本不存在。

    四个信号：亮度骤降 / 清晰度骤降 / 肤色像素占比骤增 / person检测连续失败，
    至少命中 OCCLUSION_MIN_SIGNALS 个才判定为遮挡，避免单一指标误判。
    """

    def __init__(self):
        self.brightness_baseline = None  # 亮度基线，指数滑动平均，只在没遮挡时更新
        self.detection_fail_streak = 0
        self._baseline_frozen_since = None

    def update(self, frame, person_present, now, primary_user_face_area_ratio=0.0):
        """
        每帧调用一次。
        返回 (is_occluded_bool, debug_info_dict)
        """
        if not person_present:
            self.detection_fail_streak += 1
        else:
            self.detection_fail_streak = 0

        brightness = compute_brightness(frame)
        blur_variance = compute_laplacian_variance(frame)
        skin_ratio = compute_skin_ratio(frame)

        if self.brightness_baseline is None:
            self.brightness_baseline = brightness

        signals_hit = 0
        if self.brightness_baseline > 0 and brightness < self.brightness_baseline * OCCLUSION_BRIGHTNESS_DROP_RATIO:
            signals_hit += 1
        if blur_variance < OCCLUSION_BLUR_VARIANCE_THRESHOLD:
            signals_hit += 1
        if skin_ratio > OCCLUSION_SKIN_RATIO_THRESHOLD:
            signals_hit += 1
        face_clearly_visible = primary_user_face_area_ratio > FACE_AREA_THRESHOLD
        is_occluded = (not face_clearly_visible) and signals_hit >= OCCLUSION_MIN_SIGNALS

        # 只在没有遮挡时更新基线，避免遮挡期间的异常低亮度污染了"正常"基线
        if not is_occluded:
            self._baseline_frozen_since = None
            alpha = OCCLUSION_BASELINE_EMA_ALPHA
            self.brightness_baseline = (1 - alpha) * self.brightness_baseline + alpha * brightness
        elif self._baseline_frozen_since is None:
            self._baseline_frozen_since = now
        elif now - self._baseline_frozen_since >= OCCLUSION_BASELINE_MAX_STALE_SECONDS:
            self.brightness_baseline = brightness
            self._baseline_frozen_since = now

        debug_info = {
            "brightness": brightness,
            "blur_variance": blur_variance,
            "skin_ratio": skin_ratio,
            "signals_hit": signals_hit,
            "face_clearly_visible": face_clearly_visible,
            "detection_fail_streak": self.detection_fail_streak,
        }
        return is_occluded, debug_info


class GestureDetector:
    """
    对应文档 B.8：挥手 / 伸手检测。
    用MediaPipe Pose(不是Hands)的手腕/肩膀关键点，基于时间窗口判断动态手势：
    - 挥手：窗口内手腕x坐标"穿越窗口均值"的次数够多 **且** 摆动幅度(相对肩宽归一化)够大
    - 伸手：窗口内手腕-肩膀距离持续增长 **且** 横向摆动幅度(相对肩宽)较小
    用肩宽做归一化参照，而不是裁剪区域宽度：肩宽是相对稳定的身体尺度，
    不受人离摄像头远近、裁剪框大小变化的影响，比之前用裁剪区域宽度做参照更鲁棒。
    振荡判断用"穿越窗口均值次数"，比逐帧比较相邻位移方向更抗噪声(标准振荡检测思路)。
    摆动幅度用标准差而不是极差(最大-最小)衡量，对单帧异常检测更鲁棒。
    手腕选择采用"锁定+容忍切换"策略，不逐帧重新选可见度更高的那只手，
    避免双手环抱等场景下追踪点在左右手间来回跳变，被误判成大幅摆动。
    最终输出结果在短窗口内做多数投票平滑，避免同一个动作过程里标签来回跳。
    """

    def __init__(self):
        self.wrist_x_history = deque()      # [(timestamp, wrist_x_px), ...]，用于挥手判断
        self.arm_length_history = deque()   # [(timestamp, wrist_to_shoulder_dist_px), ...]，用于伸手判断
        self.label_vote_history = deque()   # [(timestamp, raw_label), ...]，用于最终输出的平滑
        self.tracked_wrist_side = None      # "left" 或 "right"，锁定追踪的手腕，避免帧间来回切换手腕
        self.wrist_invisible_since = None   # 锁定的手腕从什么时候开始持续不可见

    def reset(self):
        """主用户身份变化时调用"""
        self.wrist_x_history.clear()
        self.arm_length_history.clear()
        self.label_vote_history.clear()
        self.tracked_wrist_side = None
        self.wrist_invisible_since = None

    def _trim(self, history, now, window_seconds=GESTURE_WINDOW_SECONDS):
        while history and now - history[0][0] > window_seconds:
            history.popleft()

    def _count_mean_crossings(self, history):
        """
        统计窗口内数值穿越"窗口自身均值"的次数。
        比逐帧比较相邻帧位移方向更抗噪声：单帧的小抖动很容易在相邻帧比较里被误判成一次
        "方向变化"，但穿越均值这种统计方式对这种局部噪声不敏感，是更标准的振荡检测思路。
        """
        if len(history) < 3:
            return 0
        xs = [x for _, x in history]
        mean_x = sum(xs) / len(xs)
        signs = [1 if x > mean_x else -1 for x in xs]
        crossings = 0
        for i in range(1, len(signs)):
            if signs[i] != signs[i - 1]:
                crossings += 1
        return crossings

    def _compute_std(self, history):
        """
        计算窗口内数值的标准差，代替"最大值减最小值"衡量摆动幅度。
        用标准差的原因：极差(max-min)只看两个端点，一帧关键点检测抖动/误检就能把它撑得很大；
        标准差是对窗口内所有样本的综合统计，单个异常帧的影响会被摊薄，抗噪声能力强得多。
        """
        if len(history) < 2:
            return 0.0
        xs = [x for _, x in history]
        mean_x = sum(xs) / len(xs)
        variance = sum((x - mean_x) ** 2 for x in xs) / len(xs)
        return variance ** 0.5

    def _classify_raw(self, shoulder_width_px):
        """
        基于当前窗口内的历史数据，给出这一帧的原始分类(还没做平滑)。
        返回 (label, debug_info_dict)，debug_info用于现场校准阈值。
        """
        if len(self.wrist_x_history) < 3 or shoulder_width_px <= 0:
            return "none", {}

        std_x = self._compute_std(self.wrist_x_history)
        amplitude_ratio = std_x / shoulder_width_px
        mean_crossings = self._count_mean_crossings(self.wrist_x_history)

        debug_info = {"amplitude_ratio": amplitude_ratio, "mean_crossings": mean_crossings}

        # 挥手：穿越均值次数够 + 摆动幅度(相对肩宽)也够大，两个条件都满足才算
        is_wave = (
            mean_crossings >= WAVE_MIN_MEAN_CROSSINGS
            and amplitude_ratio >= WAVE_MIN_AMPLITUDE_SHOULDER_RATIO
        )
        if is_wave:
            return "wave", debug_info

        # 伸手：手臂长度持续增长 + 横向摆动幅度(相对肩宽)较小，排除挥手动作附带的长度波动
        if len(self.arm_length_history) >= 2:
            earliest_time, earliest_len = self.arm_length_history[0]
            latest_time, latest_len = self.arm_length_history[-1]
            if latest_time - earliest_time >= GESTURE_WINDOW_SECONDS * 0.5 and earliest_len > 0:
                growth = latest_len / earliest_len
                lateral_amplitude_ok = amplitude_ratio < REACH_MAX_AMPLITUDE_SHOULDER_RATIO
                debug_info["arm_growth"] = growth
                if growth > REACH_GROWTH_THRESHOLD and lateral_amplitude_ok:
                    return "reach", debug_info

        return "none", debug_info

    def _majority_label(self):
        if not self.label_vote_history:
            return "unknown"
        counts = {}
        for _, label in self.label_vote_history:
            counts[label] = counts.get(label, 0) + 1
        return max(counts, key=counts.get)

    def update(self, pose_landmarks, crop_width, crop_height, now):
        """
        每帧调用一次。pose_landmarks为None代表没检测到姿态。
        返回 (手势标签, debug_info_dict)
            手势标签: "wave" / "reach" / "none" / "unknown"(平滑后的结果)
            debug_info: 用于现场校准阈值，肩膀/手腕不可见时可能是空字典
        """
        debug_info = {}

        if pose_landmarks is None:
            self._trim(self.wrist_x_history, now)
            self._trim(self.arm_length_history, now)
            self._trim(self.label_vote_history, now, GESTURE_LABEL_SMOOTHING_WINDOW_SECONDS)
            self.tracked_wrist_side = None  # 姿态整个都没了，锁定失效，下次重新选
            self.wrist_invisible_since = None
            return self._majority_label(), debug_info

        left_wrist = pose_landmarks[POSE_LANDMARK_LEFT_WRIST]
        right_wrist = pose_landmarks[POSE_LANDMARK_RIGHT_WRIST]
        left_shoulder = pose_landmarks[POSE_LANDMARK_LEFT_SHOULDER]
        right_shoulder = pose_landmarks[POSE_LANDMARK_RIGHT_SHOULDER]

        # 手腕选择：优先沿用之前锁定的那一侧，不逐帧重新选，
        # 避免双手环抱等场景下，可见度来回反超导致追踪点在左右手间跳变，被误判成大幅摆动
        if self.tracked_wrist_side is None:
            if left_wrist.visibility >= right_wrist.visibility:
                self.tracked_wrist_side = "left"
            else:
                self.tracked_wrist_side = "right"

        if self.tracked_wrist_side == "left":
            wrist, shoulder = left_wrist, left_shoulder
            other_wrist = right_wrist
        else:
            wrist, shoulder = right_wrist, right_shoulder
            other_wrist = left_wrist

        if wrist.visibility < POSE_MIN_VISIBILITY:
            if self.wrist_invisible_since is None:
                self.wrist_invisible_since = now
            elif now - self.wrist_invisible_since >= WRIST_SWITCH_TOLERANCE_SECONDS:
                # 锁定的手腕持续不可见太久，允许切换到另一只(如果它现在更可见)
                if other_wrist.visibility >= POSE_MIN_VISIBILITY:
                    self.tracked_wrist_side = "right" if self.tracked_wrist_side == "left" else "left"
                    wrist = right_wrist if self.tracked_wrist_side == "right" else left_wrist
                    shoulder = right_shoulder if self.tracked_wrist_side == "right" else left_shoulder
                    self.wrist_invisible_since = None
                    self.wrist_x_history.clear()  # 换了手腕，之前的轨迹历史不再有意义，清空重来
                    self.arm_length_history.clear()
        else:
            self.wrist_invisible_since = None

        shoulders_visible = (
            left_shoulder.visibility >= POSE_MIN_VISIBILITY
            and right_shoulder.visibility >= POSE_MIN_VISIBILITY
        )

        if not shoulders_visible or wrist.visibility < POSE_MIN_VISIBILITY:
            # 肩膀是归一化参照，看不见肩膀就没法算相对幅度，这一帧只清理历史不产生新样本
            self._trim(self.wrist_x_history, now)
            self._trim(self.arm_length_history, now)
            raw_label = "none"
        else:
            shoulder_width_px = math.hypot(
                (left_shoulder.x - right_shoulder.x) * crop_width,
                (left_shoulder.y - right_shoulder.y) * crop_height,
            )

            wrist_x_px = wrist.x * crop_width
            wrist_y_px = wrist.y * crop_height
            shoulder_x_px = shoulder.x * crop_width
            shoulder_y_px = shoulder.y * crop_height
            arm_length = math.hypot(wrist_x_px - shoulder_x_px, wrist_y_px - shoulder_y_px)

            self.wrist_x_history.append((now, wrist_x_px))
            self.arm_length_history.append((now, arm_length))
            self._trim(self.wrist_x_history, now)
            self._trim(self.arm_length_history, now)

            raw_label, debug_info = self._classify_raw(shoulder_width_px)

        self.label_vote_history.append((now, raw_label))
        self._trim(self.label_vote_history, now, GESTURE_LABEL_SMOOTHING_WINDOW_SECONDS)

        return self._majority_label(), debug_info


class HandGestureRecognizer:
    """Throttle and smooth MediaPipe's seven static gesture categories."""

    def __init__(
        self, recognizer, infer_interval_seconds=HAND_GESTURE_INFER_INTERVAL_SECONDS
    ):
        self._recognizer = recognizer
        self.infer_interval_seconds = max(0.01, float(infer_interval_seconds))
        self.vote_history = deque()
        self.current_gesture = "none"
        self.current_score = 0.0
        self.last_infer_time = 0.0

    def reset(self):
        self.vote_history.clear()
        self.current_gesture = "none"
        self.current_score = 0.0
        self.last_infer_time = 0.0

    def _trim(self, now):
        while (
            self.vote_history
            and now - self.vote_history[0][0] > HAND_GESTURE_SMOOTHING_WINDOW_SECONDS
        ):
            self.vote_history.popleft()

    def _majority_label(self):
        if not self.vote_history:
            return "none"
        counts = {}
        for _, label in self.vote_history:
            counts[label] = counts.get(label, 0) + 1
        return max(counts, key=counts.get)

    def update(self, cropped_bgr, now, timestamp_ms):
        if cropped_bgr is None or cropped_bgr.size == 0:
            self.current_score = 0.0
            self.vote_history.append((now, "none"))
            self._trim(now)
            self.current_gesture = self._majority_label()
            return self.current_gesture, self.current_score
        if now - self.last_infer_time < self.infer_interval_seconds:
            return self.current_gesture, self.current_score

        self.last_infer_time = now
        rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
        result = self._recognizer.recognize_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
        )
        raw_label = "none"
        raw_score = 0.0
        if result.gestures:
            category = result.gestures[0][0]
            raw_score = float(category.score)
            if raw_score >= HAND_GESTURE_MIN_SCORE:
                raw_label = HAND_GESTURE_CATEGORY_MAP.get(
                    category.category_name, "none"
                )
        self.current_score = raw_score
        self.vote_history.append((now, raw_label))
        self._trim(now)
        self.current_gesture = self._majority_label()
        return self.current_gesture, raw_score


def build_vision_state(person_present, primary_user, tracker, distance_trend, distance_level,
                        face_detected, face_emotion, eye_contact, gesture,
                        hand_gesture="none", hand_gesture_score=0.0):
    """
    对应文档 B.10：把B.2-B.8散落的各路信号，收拢成统一的VisionState输出结构。
    这是线路B对外交付给线路E的最终接口，字段定义跟文档保持一致。

    不确定/没检测到时的字段统一用 unknown/none/False，不编造看似确定的值，
    这条原则贯穿整个线路B，这里做最后一次汇总检查。
    """
    primary_user_detected = primary_user is not None

    if primary_user_detected:
        # 用主用户身份版本号构造一个内部追踪ID，仅用于帧间关联，不做真实身份识别
        primary_user_track_id = f"user_{tracker.identity_version}"
        confidence = primary_user.get("conf", 0.0)
    else:
        primary_user_track_id = "none"
        confidence = 0.0

    return {
        "person_present": person_present,
        "primary_user_detected": primary_user_detected,
        "primary_user_track_id": primary_user_track_id,
        "face_emotion": face_emotion if face_detected else "unknown",
        "eye_contact": eye_contact,
        "gesture": gesture,
        "hand_gesture": hand_gesture,
        "hand_gesture_score": hand_gesture_score,
        "distance_trend": distance_trend,
        "distance_level": distance_level,
        "confidence": confidence,
    }


class PrimaryUserTracker:
    """维护主用户的帧间追踪状态 (B.3) + 高度时间序列 (B.4)"""

    def __init__(self):
        self.primary_user = None
        self.lost_since = None
        self.switch_candidate = None
        self.switch_candidate_since = None
        self.height_history = deque()
        self.identity_version = 0   # 每次主用户变成"新的人"就+1，供外部(如B.6情绪识别)判断是否要重置状态

    def _reset_height_history(self):
        self.height_history.clear()
        self.identity_version += 1

    def _push_height_sample(self, bbox, now):
        height = compute_bbox_height(bbox)
        self.height_history.append((now, height))
        while self.height_history and now - self.height_history[0][0] > HEIGHT_WINDOW_SECONDS:
            self.height_history.popleft()

    def get_distance_trend(self):
        if len(self.height_history) < 2:
            return "unknown"
        earliest_time = self.height_history[0][0]
        latest_time = self.height_history[-1][0]
        if latest_time - earliest_time < HEIGHT_WINDOW_SECONDS * 0.5:
            return "unknown"

        earliest_height = self.height_history[0][1]
        latest_height = self.height_history[-1][1]
        if earliest_height <= 0:
            return "unknown"

        growth = latest_height / earliest_height
        if growth > TREND_GROWTH_THRESHOLD:
            return "approaching"
        elif growth < TREND_SHRINK_THRESHOLD:
            return "leaving"
        else:
            return "stable"

    def get_distance_level(self):
        if self.primary_user is None:
            return "unknown"
        face_area_ratio = self.primary_user.get("face_area_ratio", 0.0)

        if face_area_ratio > DISTANCE_LEVEL_TOO_CLOSE:
            return "too_close"
        elif face_area_ratio > DISTANCE_LEVEL_NEAR:
            return "near"
        elif face_area_ratio > DISTANCE_LEVEL_MID:
            return "mid"
        else:
            return "far"

    def update(self, persons, face_area_threshold, now):
        candidates = [
            p for p in persons
            if p.get("face_area_ratio", 0.0) > face_area_threshold
        ]

        if self.primary_user is None:
            if candidates:
                self.primary_user = max(candidates, key=lambda p: p["face_area_ratio"])
                self.lost_since = None
                self._reset_height_history()
                self._push_height_sample(self.primary_user["bbox"], now)
            return self.primary_user

        best_match = None
        best_iou = 0.0
        for p in persons:
            iou = compute_iou(self.primary_user["bbox"], p["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_match = p

        if best_match is not None and best_iou > IOU_MATCH_THRESHOLD:
            self.primary_user = best_match
            self.lost_since = None
            self._push_height_sample(self.primary_user["bbox"], now)
        else:
            if self.lost_since is None:
                self.lost_since = now

        if self.lost_since is not None:
            lost_duration = now - self.lost_since
            if lost_duration >= LOST_TOLERANCE_SECONDS:
                self.primary_user = None
                self.lost_since = None
                self.switch_candidate = None
                self.switch_candidate_since = None
                self._reset_height_history()
                if candidates:
                    self.primary_user = max(candidates, key=lambda p: p["face_area_ratio"])
                    self._push_height_sample(self.primary_user["bbox"], now)
                return self.primary_user
            else:
                return self.primary_user

        challenger = None
        for p in candidates:
            if p["bbox"] == self.primary_user["bbox"]:
                continue
            if (
                p["face_area_ratio"]
                > self.primary_user.get("face_area_ratio", 0.0) * SWITCH_MARGIN
            ):
                if challenger is None or p["face_area_ratio"] > challenger["face_area_ratio"]:
                    challenger = p

        if challenger is not None:
            is_same_challenger = (
                self.switch_candidate is not None
                and compute_iou(self.switch_candidate["bbox"], challenger["bbox"]) > IOU_MATCH_THRESHOLD
            )
            if not is_same_challenger:
                self.switch_candidate = challenger
                self.switch_candidate_since = now

            challenge_duration = now - self.switch_candidate_since
            if challenge_duration >= SWITCH_HYSTERESIS_SECONDS:
                self.primary_user = challenger
                self.switch_candidate = None
                self.switch_candidate_since = None
                self._reset_height_history()
                self._push_height_sample(self.primary_user["bbox"], now)
        else:
            self.switch_candidate = None
            self.switch_candidate_since = None

        return self.primary_user


def main():
    ensure_face_landmarker_model()
    ensure_pose_landmarker_model()

    model = YOLO(MODEL_NAME)

    face_base_options = mp_tasks.BaseOptions(model_asset_path=FACE_LANDMARKER_MODEL_PATH)
    face_landmarker_options = mp_vision.FaceLandmarkerOptions(
        base_options=face_base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=FACE_MIN_DETECTION_CONFIDENCE,
        min_face_presence_confidence=FACE_MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence=FACE_MIN_TRACKING_CONFIDENCE,
    )
    face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_landmarker_options)

    pose_base_options = mp_tasks.BaseOptions(model_asset_path=POSE_LANDMARKER_MODEL_PATH)
    pose_landmarker_options = mp_vision.PoseLandmarkerOptions(
        base_options=pose_base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=POSE_MIN_DETECTION_CONFIDENCE,
        min_pose_presence_confidence=POSE_MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence=POSE_MIN_TRACKING_CONFIDENCE,
    )
    pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_landmarker_options)

    camera_source = cv_camera_source()
    cap = cv2.VideoCapture(camera_source)
    if not cap.isOpened():
        print(f"摄像头打不开：{camera_source}，检查设备连接或配置")
        return
    print(f"CV摄像头：{camera_source}")

    tracker = PrimaryUserTracker()
    emotion_recognizer = EmotionRecognizer()
    eye_contact_detector = EyeContactDetector()
    gesture_detector = GestureDetector()
    occlusion_detector = CameraOcclusionDetector()
    start_time = time.time()

    # 预先创建命名窗口，Mac上有时能改善窗口的键盘焦点/响应行为
    cv2.namedWindow("Line B - Main (B.2+B.3+B.4)", cv2.WINDOW_NORMAL)

    print("按 q 退出（先点一下摄像头画面窗口，确保它拿到键盘焦点，再按q）")
    print("如果q没反应，可以在终端按 Ctrl+C 强制退出")
    print("正对摄像头 / 侧身 / 背对，观察第二个窗口(裁剪区域)里 face_detected 状态的变化")
    print("B.6: 做几个明显的表情(笑/皱眉/惊讶)，观察face_emotion状态变化，注意有约0.6秒推理间隔")
    print("B.7: 正对摄像头 vs 转头看别处，观察eye_contact状态变化；黄色线是当前解算出的头部朝向")
    print("B.8: 挥手/向摄像头伸手，观察gesture状态变化；用手完全遮住摄像头，观察gesture变成cover_camera")

    try:
        _run_loop(cap, model, tracker, emotion_recognizer, eye_contact_detector,
                  gesture_detector, occlusion_detector, face_landmarker, pose_landmarker, start_time)
    except KeyboardInterrupt:
        print("检测到 Ctrl+C，正在退出...")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        face_landmarker.close()
        pose_landmarker.close()


def _run_loop(cap, model, tracker, emotion_recognizer, eye_contact_detector,
              gesture_detector, occlusion_detector, face_landmarker, pose_landmarker, start_time):
    prev_identity_version = tracker.identity_version  # 用于检测主用户身份是否发生了变化
    last_timestamp_ms = -1  # 用于保证喂给face_landmarker/pose_landmarker的时间戳严格递增
    last_state_print_time = 0.0  # 用于控制VisionState在控制台的打印频率，避免刷屏

    while True:
        ret, frame = cap.read()
        if not ret:
            print("读取画面失败")
            break
        frame = orient_cv_frame(frame)

        frame_height, frame_width = frame.shape[:2]
        now = time.time()

        # detect_for_video 要求时间戳严格递增(不能相等)。
        # 如果两帧处理间隔小于1ms，直接取整到毫秒可能产生相同的值，触发报错，
        # 所以这里做个保护：取"按真实时间算出的值"和"上一次值+1"里更大的那个。
        raw_timestamp_ms = int((now - start_time) * 1000)
        timestamp_ms = max(raw_timestamp_ms, last_timestamp_ms + 1)
        last_timestamp_ms = timestamp_ms

        results = model(frame, classes=[0], conf=CONF_THRESHOLD, verbose=False)

        persons = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bbox = (x1, y1, x2, y2)
            area_ratio = compute_area_ratio(bbox, frame_width, frame_height)
            detection_conf = float(box.conf[0].item())
            persons.append({"bbox": bbox, "area_ratio": area_ratio, "conf": detection_conf})

        primary_user = tracker.update(persons, AREA_THRESHOLD, now)
        distance_trend = tracker.get_distance_trend()
        distance_level = tracker.get_distance_level(frame_height)

        # ---------- B.8 遮挡摄像头检测：全画面上跑，独立于primary_user是否存在 ----------
        # (遮挡整个镜头时，人体检测本身也会失效，不能依赖裁剪区域，必须看全画面)
        person_present = len(persons) > 0
        is_occluded, occlusion_debug = occlusion_detector.update(frame, person_present, now)

        # 主用户身份变化时(换了个人)，情绪识别/对视检测/手势检测的历史投票都要清空，
        # 不然会把两个人的表情/朝向/动作数据混在一起判断
        if tracker.identity_version != prev_identity_version:
            emotion_recognizer.reset()
            eye_contact_detector.reset()
            gesture_detector.reset()
            prev_identity_version = tracker.identity_version

        # ---------- B.5：只有主用户存在时才跑人脸检测，省算力 ----------
        face_detected = False
        cropped_display = None
        face_emotion = "unknown"
        eye_contact = False
        head_pose = None
        gesture = "none"
        gesture_debug = {}
        if primary_user is not None:
            crop_box = crop_primary_user_region(frame, primary_user["bbox"])
            cropped_bgr, landmarks = detect_face_landmarks(
                frame, crop_box, face_landmarker, timestamp_ms
            )
            cropped_display = cropped_bgr

            if landmarks is not None:
                face_detected = True
                draw_face_landmarks_manual(cropped_display, landmarks)

                crop_h, crop_w = cropped_display.shape[:2]

                # ---------- B.6：表情识别 ----------
                face_x1, face_y1, face_x2, face_y2 = compute_face_bbox_from_landmarks(
                    landmarks, crop_w, crop_h
                )
                face_only_crop = cropped_bgr[face_y1:face_y2, face_x1:face_x2]
                face_emotion = emotion_recognizer.maybe_update(face_only_crop, now)

                # ---------- B.7：对视检测 ----------
                eye_contact, head_pose = eye_contact_detector.update(
                    landmarks, crop_w, crop_h, now
                )
                if head_pose is not None:
                    # 画一条从鼻尖指向头部朝向的黄色线，方便现场判断阈值
                    cv2.line(cropped_display, head_pose["nose_2d"],
                             head_pose["direction_end_2d"], (0, 220, 255), 2)
            else:
                # 没检测到脸，不产生新样本，但仍然读取当前平滑结果(可能已经过期变回unknown/False)
                face_emotion = emotion_recognizer.maybe_update(None, now)
                eye_contact, head_pose = eye_contact_detector.update(None, 0, 0, now)

            # ---------- B.8：挥手/伸手检测，复用B.5同一块裁剪区域 ----------
            if is_occluded:
                gesture = "cover_camera"  # 遮挡优先级最高，挥手/伸手判断没有意义了
            else:
                crop_h, crop_w = cropped_display.shape[:2]
                pose_landmarks = detect_pose_landmarks(cropped_display, pose_landmarker, timestamp_ms)
                if pose_landmarks is not None:
                    draw_wrist_and_shoulder_manual(cropped_display, pose_landmarks)
                gesture, gesture_debug = gesture_detector.update(pose_landmarks, crop_w, crop_h, now)
        else:
            # 没有主用户时，遮挡判断依然要跑(全画面已经在上面跑过了)
            if is_occluded:
                gesture = "cover_camera"
            else:
                gesture, gesture_debug = gesture_detector.update(None, 0, 0, now)

        # ---------- 主画面可视化 ----------
        for person in persons:
            x1, y1, x2, y2 = [int(v) for v in person["bbox"]]
            is_primary = primary_user is not None and person["bbox"] == primary_user["bbox"]
            color = (0, 0, 255) if is_primary else (0, 255, 0)
            thickness = 3 if is_primary else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        primary_user_detected = primary_user is not None
        lost_status = ""
        if tracker.lost_since is not None:
            lost_status = f"  lost_for={now - tracker.lost_since:.1f}s"

        # ---------- B.10：汇总成统一的VisionState输出结构，这是线路B对外交付的最终接口 ----------
        vision_state = build_vision_state(
            person_present, primary_user, tracker, distance_trend, distance_level,
            face_detected, face_emotion, eye_contact, gesture,
        )
        if now - last_state_print_time >= 1:  # 按1秒节流打印，避免刷屏
            last_state_print_time = now
            print(f"[VisionState] {vision_state}")

        line1 = (f"person_present={person_present}  "
                 f"primary_user_detected={primary_user_detected}{lost_status}")
        line2 = f"distance_trend={distance_trend}  distance_level={distance_level}"
        line3 = f"face_detected={face_detected}  face_emotion={face_emotion}"
        if head_pose is not None:
            line4 = (f"eye_contact={eye_contact}  "
                     f"yaw={head_pose['yaw']:.1f} pitch={head_pose['pitch']:.1f}")
        else:
            line4 = f"eye_contact={eye_contact}"
        line5 = (f"gesture={gesture}  is_occluded={is_occluded}  "
                 f"brightness={occlusion_debug['brightness']:.0f} "
                 f"blur_var={occlusion_debug['blur_variance']:.0f} "
                 f"skin_ratio={occlusion_debug['skin_ratio']:.2f}")
        if gesture_debug:
            line6 = (f"amplitude_ratio={gesture_debug.get('amplitude_ratio', 0):.2f} "
                     f"(wave阈值{WAVE_MIN_AMPLITUDE_SHOULDER_RATIO})  "
                     f"mean_crossings={gesture_debug.get('mean_crossings', 0)} "
                     f"(wave阈值{WAVE_MIN_MEAN_CROSSINGS})  "
                     f"arm_growth={gesture_debug.get('arm_growth', 0):.2f} "
                     f"(reach阈值{REACH_GROWTH_THRESHOLD})")
        else:
            line6 = "amplitude_ratio=- mean_crossings=- arm_growth=-"

        # 状态文字区域先垫一块半透明黑色背景，避免镜头背景是浅色时文字看不清
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (900, 195), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        cv2.putText(frame, line1, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, line2, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, line3, (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        cv2.putText(frame, line4, (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
        cv2.putText(frame, line5, (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 100, 255), 2)
        cv2.putText(frame, line6, (10, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 255, 150), 1)

        cv2.imshow("Line B - Main (B.2+B.3+B.4)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # 27是ESC键，多给一个退出方式
            break

        # 额外检测：如果用户直接点了窗口的叉号关掉，也要能退出，
        # 不然主窗口被关掉后主循环还在后台空转，看起来像"卡住了"
        try:
            if cv2.getWindowProperty("Line B - Main (B.2+B.3+B.4)", cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break


if __name__ == "__main__":
    main()
