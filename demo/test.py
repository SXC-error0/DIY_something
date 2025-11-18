import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# 初始化 Mediapipe 手部追踪模块
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.75, min_tracking_confidence=0.75)
mp_drawing = mp.solutions.drawing_utils

# 平滑鼠标移动的参数
smooth_factor = 5
prev_x, prev_y = 0, 0

# 用于记录手势动作的执行时间，避免重复操作
gesture_time = time.time()

# 开启摄像头
cap = cv2.VideoCapture(0)

# 获取屏幕尺寸
screen_width, screen_height = pyautogui.size()

# 初始化帧率计数
prev_frame_time = 0
new_frame_time = 0


# 函数：平滑移动鼠标
def move_mouse_smoothly(x, y):
    global prev_x, prev_y
    new_x = prev_x + (x - prev_x) / smooth_factor
    new_y = prev_y + (y - prev_y) / smooth_factor
    pyautogui.moveTo(new_x, new_y)
    prev_x, prev_y = new_x, new_y


# 函数：检测手势并控制鼠标
def control_mouse(landmarks, image):
    global gesture_time

    # 提取手部关键点坐标
    index_finger_tip = landmarks[8]  # 食指尖
    thumb_tip = landmarks[4]  # 拇指尖
    middle_finger_tip = landmarks[12]  # 中指尖

    # 将手部坐标转换为屏幕坐标
    x, y = int(index_finger_tip.x * screen_width), int(index_finger_tip.y * screen_height)

    # 平滑移动鼠标
    move_mouse_smoothly(x, y)

    # 计算食指和拇指的距离，用于判断捏合动作（单击）
    distance_thumb_index = np.linalg.norm(
        np.array([thumb_tip.x, thumb_tip.y]) - np.array([index_finger_tip.x, index_finger_tip.y])
    )

    # 计算食指和中指的距离，用于判断捏合动作（右击）
    distance_middle_index = np.linalg.norm(
        np.array([middle_finger_tip.x, middle_finger_tip.y]) - np.array([index_finger_tip.x, index_finger_tip.y])
    )

    # 定义阈值，用于检测手指的捏合动作
    click_threshold = 0.05  # 手势的距离阈值可以根据实际情况调整

    # 判断单击手势（拇指与食指捏合）
    if distance_thumb_index < click_threshold and (time.time() - gesture_time) > 1:
        pyautogui.click()
        gesture_time = time.time()
        # 在食指尖位置绘制点击提示框
        cv2.rectangle(image, (x - 20, y - 20), (x + 20, y + 20), (0, 255, 0), 2)
        cv2.putText(image, 'Click', (x - 50, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # 判断右击手势（食指与中指捏合）
    if distance_middle_index < click_threshold and (time.time() - gesture_time) > 1:
        pyautogui.rightClick()
        gesture_time = time.time()
        # 在食指尖位置绘制右击提示框
        cv2.rectangle(image, (x - 20, y - 20), (x + 20, y + 20), (0, 0, 255), 2)
        cv2.putText(image, 'Right Click', (x - 70, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    # 翻转图像以镜像显示
    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 手势检测
    results = hands.process(image_rgb)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # 将 21 个手部关键点存入数组
            landmarks = hand_landmarks.landmark

            # 根据关键点的位置，控制鼠标
            control_mouse(landmarks, image)

    # 计算帧率
    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time)
    prev_frame_time = new_frame_time

    # 在图像上显示帧率
    fps_text = f'FPS: {int(fps)}'
    cv2.putText(image, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # 显示图像
    cv2.imshow('Hand Gesture Mouse Control', image)

    # 按 'q' 键退出
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
