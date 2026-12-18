import cv2
import numpy as np
import pydirectinput
import time
import random
from PIL import ImageGrab
from env_var import EnvVar

# 移动相关
MOVE_LEFT_KEY = "a"  # 左移按键
MOVE_RIGHT_KEY = "d"  # 右移按键
MOVE_UP_KEY = "w"  # 上移按键
MOVE_DOWN_KEY = "s"  # 下移按键
# 模板与阈值
TEM1 = ".//template_battle//battle_re2.jpg"
BATTLE_RE1 = ".//template_battle//battle_re1.jpg"
THR1 = 0.8
# 确认键和取消键
ENTER = 'j'
RETURN = 'k'

_TEMPLATE_CACHE = {}


def _load_template_gray(template_path):
    """读取灰度模板并缓存，避免每次检测都从磁盘重读"""
    template = _TEMPLATE_CACHE.get(template_path)
    if template is None:
        template = cv2.imread(template_path, 0)
        if template is None:
            raise FileNotFoundError(f"模板文件不存在：{template_path}")
        _TEMPLATE_CACHE[template_path] = template
    return template


def capture_screen(gray=False):
    """
    截取全屏并转换为OpenCV格式
    :param gray: True 返回灰度图，False 返回BGR格式
    :return: 灰度或BGR格式
    """
    frame = np.array(ImageGrab.grab())
    if gray:
        return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

def is_in_battle(battle_template_path=TEM1, match_threshold=THR1):
    """
    检测是否处于战斗界面，返回布尔值（检测是否和模板匹配）
    :param battle_template_path: 检测路径
    :param match_threshold: 匹配阈值
    :return: True or False
    """
    try:
        # 读取模板图（灰度模式，带缓存）
        template = _load_template_gray(battle_template_path)

        # 直接截取灰度屏幕，避免多余的色彩空间转换
        frame_gray = capture_screen(gray=True)

        # 模板匹配
        result = cv2.matchTemplate(frame_gray, template, cv2.TM_CCOEFF_NORMED)
        max_val = cv2.minMaxLoc(result)[1]  # 只取最大匹配值

        if max_val >= match_threshold:
            print(f"✅ 检测到战斗界面（匹配度：{max_val:.2f}）")
            return True
        return False
    except Exception as e:
        print(f"⚠️ 战斗检测出错：{e}")
        return False


def move_once(direction, duration):
    """
    执行单次方向移动：支持自定义移动时长，适配精准微调
    :param direction: 移动方向
    :param duration: 移动时间
    :return: None
    """
    key_map = {
        "up": (MOVE_UP_KEY, "向上", "⬆️"),
        "down": (MOVE_DOWN_KEY, "向下", "⬇️"),
        "left": (MOVE_LEFT_KEY, "向左", "⬅️"),
        "right": (MOVE_RIGHT_KEY, "向右", "➡️")
    }
    if direction not in key_map:
        print(f"⚠️ 无效移动方向：{direction}")
        return
    key, text, icon = key_map[direction]
    print(f"{icon} 执行{text}移动，时长 {duration} 秒")
    pydirectinput.keyDown(key)
    try:
        time.sleep(duration)
    finally:
        pydirectinput.keyUp(key)
    time.sleep(0.05)


def get_single_template_center(template_path, threshold):
    """
    单模板匹配，返回中心坐标
    :param template_path: 匹配模板位置
    :param threshold: 匹配阈值
    :return: 匹配成功返回中心坐标，否则返回None
    """
    try:
        template = cv2.imread(template_path, 0)
        if template is None:
            raise FileNotFoundError(f"模板文件不存在：{template_path}")

        h, w = template.shape[:2]
        frame = capture_screen()
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        result = cv2.matchTemplate(frame_gray, template, cv2.TM_CCOEFF_NORMED)
        # 规范解包：避免参数顺序错误
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)

        if max_val >= threshold:
            center_x = max_loc[0] + w // 2
            center_y = max_loc[1] + h // 2
            print(f"🎯 检测到目标对象（匹配度：{max_val:.2f}），中心坐标：({center_x}, {center_y})")
            return (center_x, center_y)
        else:
            print(f"❌ 未检测到目标对象，匹配度：{max_val:.2f}（阈值：{threshold}）")
            return None
    except Exception as e:
        print(f"⚠️ 获取目标坐标出错：{e}")
        return None


def presskey_times(key, times=1, sleep_time=0.5, outside=False):
    """
    多次点击指定按键
    :param key: 按键名称
    :param times: 按键次数
    :param sleep_time: 按键切换时间间隔
    :param outside: 是否处于遇敌状态，默认非遇敌状态
    :return:
    """
    for _ in range(times):
        pydirectinput.press(key)
        if outside:
            judgment_out(key)
        # 点按间的停顿时间
        time.sleep(0.5)
    time.sleep(sleep_time)

def judgment_out(key):
    """
    判断是否正常移动
    :param key: 移动键值
    :return: True/False
    """
    if key == "d":
        if is_in_battle(".//template_war_vehicle//right.png"):
            print("移动正常")
        else:
            print("遇到战斗")
            take_battle(0.2)
            pydirectinput.press("d")
    elif key == "a":
        if is_in_battle(".//template_war_vehicle//left.png"):
            print("移动正常")
        else:
            print("遇到战斗")
            take_battle(0.2)
            pydirectinput.press("a")
    elif key == "w":
        if is_in_battle(".//template_war_vehicle//up.png"):
            print("移动正常")
        else:
            print("遇到战斗")
            take_battle(0.2)
            pydirectinput.press("w")
    elif key == "s":
        if is_in_battle(".//template_war_vehicle//down.png"):
            print("移动正常")
        else:
            print("遇到战斗")
            take_battle(0.2)
            pydirectinput.press("s")

def take_battle(buff_time: float = 3):
    """
    持续战斗
    :param buff_time: 等待进入战斗画面的最长时间
    :return:
    """
    # 轮询等待进入战斗画面（最多 buff_time 秒）
    deadline = time.time() + buff_time
    in_battle = is_in_battle()
    while not in_battle and time.time() < deadline:
        time.sleep(0.1)
        in_battle = is_in_battle()
    if not in_battle:
        return
    # 战斗检测：遇到战斗等待结束
    print("🔴 战斗中，等待结束...")
    try:
        while True:
            pydirectinput.keyDown(ENTER)
            time.sleep(0.1)
            if not (is_in_battle() or is_in_battle(BATTLE_RE1)):
                break
    finally:
        pydirectinput.keyUp(ENTER)
    print("🟢 战斗结束，等待返回地图界面...")
    pydirectinput.press(ENTER, 2)
    time.sleep(1)
        


def move_by_files(keys_files, outside=False):
    """
    通过txt文本文件移动
    :param keys_files: 移动文件
    :param outside: 是否在户外
    :return: None
    """
    move_all = EnvVar(keys_files)
    dict_move = move_all.config
    for key, value in dict_move.items():
        print(f"{key}")
        k, t, s = value.split("-")
        presskey_times(k, int(t), float(s), outside)


def encounter_enemy():
    """
    左右遇敌，轮域
    :return: None
    """
    # 初始化无战斗计时
    no_battle_start_time = time.time()

    while True:
        # 随机决定本次循环的第一个移动方向
        # first_dir = random.choice(["left", "right", "up", "down"])
        # first_dir = random.choice(["left", "right"])
        first_dir = "up"
        if first_dir in ["left", "right"]:
            second_dir = "right" if first_dir == "left" else "left"
        else:
            second_dir = "up" if first_dir == "down" else "down"

        # 执行：先随机方向，再切换方向
        move_once(first_dir, 0.2)
        # if not is_in_battle():
            # current_time = time.time()
            # delta_time_no_battle = current_time - no_battle_start_time
            # if delta_time_no_battle > 60:
                # pydirectinput.press(RETURN, 1)
                # no_battle_start_time = time.time()
        # else:
            # no_battle_start_time = time.time()
        take_battle(0.1)

        move_once(second_dir, 0.2)
        # if not is_in_battle():
            # current_time = time.time()
            # delta_time_no_battle = current_time - no_battle_start_time
            # if delta_time_no_battle > 60:
                # pydirectinput.press(RETURN, 1)
                # no_battle_start_time = time.time()
        # else:
            # no_battle_start_time = time.time()
        take_battle(0.1)

def lure_enemy():
    """
    诱敌
    """
    pydirectinput.press("k",interval=0.2)
    pydirectinput.press("d",interval=0.2)
    pydirectinput.press("s",interval=0.2)
    pydirectinput.press("j",presses=2,interval=0.2)
    pydirectinput.press("s",presses=4,interval=0.2)
    pydirectinput.press("j",interval=0.2)
    # pydirectinput.press("w",presses=6,interval=0.2) # 犀牛
    pydirectinput.press("w",presses=7,interval=0.2) # 蜈蚣
    pydirectinput.press("j",interval=0.2)
    
def end_f5():
    """
    诱敌战斗返回f5
    """
    # 诱敌结束画面
    while not is_in_battle(".//template_battle//end_battle_re3.jpg"):
        pydirectinput.keyDown(ENTER)
    pydirectinput.keyUp(ENTER)
    # 检查是否有爆出装备
    pydirectinput.press("k",interval=0.2)
    pydirectinput.press("w",interval=0.2)
    pydirectinput.press("a",interval=0.2)
    pydirectinput.press("j",interval=0.2)
    # ------ 战车装备 ------ #
    # pydirectinput.press("d",interval=0.2)
    # pydirectinput.press("s",presses=3,interval=0.2)
    # pydirectinput.press("j",interval=0.2)
    # ------ 人类装备 ------ #
    pydirectinput.press("s",presses=3,interval=0.2)
    pydirectinput.press("j",interval=0.2)
    pydirectinput.press("s",presses=9,interval=0.2)
    
    is_equipment = False
    if is_in_battle(".//template_battle//haveornot1.jpg"):
        print("没有爆出装备。")
        start_f5()
    else:
        is_equipment = True
        print("有爆出装备！！！！！！！！！！！！！！！")
    
    return is_equipment
    
     
    
def start_f5():
    pydirectinput.press("f5",interval=0.2)
    # 登录画面
    while True:
        if is_in_battle(".//template_battle//jiemian_re4.jpg"):
            time.sleep(0.2)
            break
    pydirectinput.press("j",interval=0.2)
    while True:
        if is_in_battle(".//template_battle//jiemian_re5.jpg"):
            time.sleep(0.2)
            break
    pydirectinput.press("enter",interval=0.2)
    pydirectinput.press("esc",interval=0.2)
    pydirectinput.press("j",interval=0.5)
    pydirectinput.press("j",interval=0.2)
    pydirectinput.press("j",interval=0.2)
    # 进入游戏画面
    while True:
        if is_in_battle(".//template_battle//jiemian_re6.jpg"):
            time.sleep(1)
            break
    pydirectinput.press("j",interval=0.2)

def lure_enemy_update(n):
    """
    升级
    """
    # 开始
    pydirectinput.press("k",interval=0.2)
    pydirectinput.press("d",interval=0.2)
    pydirectinput.press("s",interval=0.2)
    pydirectinput.press("j",presses=2,interval=0.2)
    
    # 循环
    while n > 0:
        pydirectinput.press("s",presses=4,interval=0.2)
        pydirectinput.press("j",interval=0.2)
        pydirectinput.press("w",presses=8,interval=0.2) # 铁甲龟
        pydirectinput.press("j",presses=1,interval=0.2)
        take_battle(0.5)
        n = n - 1
    
    # 修整
    pydirectinput.press("k",interval=0.2)
    pydirectinput.press("j",interval=0.2)
    pydirectinput.press("s",interval=0.2)
    pydirectinput.press("j",interval=0.2)
    pydirectinput.press("s",presses=14,interval=0.2)
    pydirectinput.press("j",interval=0.2)
    while not is_in_battle(".//template_battle//update_must1.jpg"):
        pydirectinput.press("j")
    pydirectinput.press("j",presses=4,interval=0.5)
    time.sleep(1)
    pydirectinput.press("j",interval=0.2)
    while True:
        if is_in_battle(".//template_battle//update_must1.jpg"):
            time.sleep(0.2)
            break
            
def test_move():
    """
	move_once(), move_to_target()调试，通过env_var.txt设置变量
	:return:
	"""
    while True:
        input("按键并激活游戏界面继续...")
        evar = EnvVar("env_var.txt")
        time.sleep(3)

        if evar.get_val("select") == "move":
            move_once(evar.get_val("direction"), evar.get_val("time"))
        elif evar.get_val("select") == "move_by_press":
            presskey_times(evar.get_val("key"), evar.get_val("time"))

if __name__ == "__main__":
    # test_move()
    time.sleep(5)
    print("yidong")
    # move_by_files("move_keys1.txt")
    # move_by_files("move_keys2.txt", True)
    # 刷装备
    # is_equ = False
    # while not is_equ:
        # # move_by_files("move_keys3.txt", False)
        # lure_enemy()
        # take_battle(0.5)
        # is_equ = end_f5()
    
    # 诱敌升级
    while True:
        lure_enemy_update(12)
        
    # encounter_enemy()