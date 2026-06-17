"""
百度图片爬取脚本（改进版）：
- 使用多个精确中文关键词搜索真实猫/狗照片
- 多线程（Thread类）分别爬取猫和狗图片各300张
- 使用OpenCV将所有图片统一为jpg格式并命名
- 随机选择一张图片进行展示、翻转、缩放等操作
"""

import os
import re
import json
import time
import random
import threading
import requests
import cv2
import numpy as np

# ============ 配置 ============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAT_DIR = os.path.join(BASE_DIR, "images", "cat")
DOG_DIR = os.path.join(BASE_DIR, "images", "dog")

NUM_IMAGES = 300
PAGE_SIZE = 30
TIMEOUT = 10
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Referer": "https://image.baidu.com/",
}

PROXY = None

CAT_KEYWORDS = [
    "猫咪 真实照片",
    "小猫 高清摄影",
    "家猫 生活照",
    "猫 动物摄影",
    "可爱猫咪 实拍",
    "橘猫 照片",
    "英短猫",
    "布偶猫 照片",
    "狸花猫 实拍",
    "猫 宠物摄影",
]

DOG_KEYWORDS = [
    "狗狗 真实照片",
    "小狗 高清摄影",
    "家犬 生活照",
    "狗 动物摄影",
    "可爱狗狗 实拍",
    "金毛犬 照片",
    "哈士奇 照片",
    "柯基犬 照片",
    "拉布拉多 实拍",
    "狗 宠物摄影",
]


def ensure_dir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)


def create_session():
    session = requests.Session()
    session.headers.update(HEADERS)
    if PROXY:
        session.proxies.update(PROXY)
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    retry_strategy = Retry(
        total=2,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


# ============ URL获取 ============
def fetch_urls_from_keyword(keyword, max_urls=100, pages=8):
    urls = []
    base_url = "https://image.baidu.com/search/acjson"
    session = create_session()

    for page in range(pages):
        pn = page * PAGE_SIZE
        params = {
            "tn": "resultjson_com", "ipn": "rj", "ct": "201326592",
            "fp": "result", "queryWord": keyword, "cl": "2",
            "lm": "-1", "ie": "utf-8", "oe": "utf-8",
            "word": keyword, "pn": str(pn), "rn": str(PAGE_SIZE),
            "gsm": "1e",
        }
        for _ in range(3):
            try:
                resp = session.get(base_url, params=params, timeout=TIMEOUT)
                if resp.status_code != 200:
                    time.sleep(2)
                    continue
                text = resp.text
                try:
                    data = json.loads(text) if text else {}
                    for item in data.get("data", []):
                        if isinstance(item, dict):
                            img_url = (item.get("middleURL") or item.get("thumbURL")
                                       or item.get("hoverURL") or item.get("objURL"))
                            if img_url and img_url not in urls and img_url.startswith("http"):
                                urls.append(img_url)
                                if len(urls) >= max_urls:
                                    break
                except json.JSONDecodeError:
                    pass
                # 正则补充
                for pat in [r'"middleURL"\s*:\s*"(https?://[^"]+)"',
                            r'"thumbURL"\s*:\s*"(https?://[^"]+)"',
                            r'"objURL"\s*:\s*"(https?://[^"]+)"']:
                    for m in re.findall(pat, text):
                        u = m.replace("\\", "")
                        if u not in urls and u.startswith("http"):
                            urls.append(u)
                            if len(urls) >= max_urls:
                                break
                break
            except Exception:
                time.sleep(2)
        if len(urls) >= max_urls:
            break
        time.sleep(random.uniform(0.5, 1.5))
    return urls


def fetch_all_urls(keywords_list, total_needed=NUM_IMAGES):
    all_urls = []
    per_kw = total_needed // len(keywords_list) + 20
    pages = max(6, per_kw // PAGE_SIZE + 2)

    for kw in keywords_list:
        if len(all_urls) >= total_needed * 3:
            break
        print(f"  关键词: {kw}")
        urls = fetch_urls_from_keyword(kw, per_kw, pages)
        for u in urls:
            if u not in all_urls:
                all_urls.append(u)
        print(f"    +{len(urls)} 个URL，累计 {len(all_urls)}")
        time.sleep(random.uniform(0.5, 1.0))

    print(f"  共 {len(all_urls)} 个不重复URL")
    return all_urls


# ============ 下载 ============
def download_one_image(url, save_path):
    """下载图片并保存为jpg，成功返回True"""
    session = create_session()
    try:
        resp = session.get(url, timeout=TIMEOUT)
        if resp.status_code == 200 and len(resp.content) > 500:
            arr = np.frombuffer(resp.content, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                h, w = img.shape[:2]
                if h < 100 or w < 100:
                    return False
                cv2.imwrite(save_path, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                return True
    except Exception:
        pass
    return False


def download_worker(keyword, keywords_list, save_dir, num_images):
    print(f"\n[线程-{keyword}] ========== 开始爬取 ==========")
    ensure_dir(save_dir)

    # 获取URL
    print(f"[线程-{keyword}] 获取URL...")
    urls = fetch_all_urls(keywords_list, num_images)
    if not urls:
        print(f"[线程-{keyword}] 无URL，退出")
        return 0

    # 找到已有最大序号
    max_existing = -1
    for f in os.listdir(save_dir):
        m = re.match(rf'^{keyword}-(\d+)\.jpg$', f)
        if m:
            max_existing = max(max_existing, int(m.group(1)))

    success = max_existing + 1  # 下一个可用序号
    print(f"[线程-{keyword}] 已下载 {success} 张，继续...")

    fail = {}
    url_i = 0

    while success < num_images and url_i < len(urls):
        url = urls[url_i]
        url_i += 1

        if fail.get(url, 0) >= 2:
            continue

        fname = f"{keyword}-{success}.jpg"
        fpath = os.path.join(save_dir, fname)

        if os.path.exists(fpath):
            success += 1
            continue

        if download_one_image(url, fpath):
            success += 1
            print(f"  [{keyword}] 下载成功 [{success}/{num_images}]: {fname}")
        else:
            fail[url] = fail.get(url, 0) + 1

        time.sleep(random.uniform(0.2, 0.5))

    print(f"\n[线程-{keyword}] ========== 完成！ {success}/{num_images} ==========")
    return success


# ============ OpenCV 演示 ============
def process_and_display_random_image():
    print("\n" + "=" * 50)
    print("OpenCV 图像处理演示")
    print("=" * 50)

    all_images = []
    for d in [CAT_DIR, DOG_DIR]:
        if os.path.exists(d):
            for f in os.listdir(d):
                if f.lower().endswith('.jpg'):
                    all_images.append(os.path.join(d, f))

    if not all_images:
        print("没有找到图片！")
        return

    selected = random.choice(all_images)
    print(f"选中: {selected}")

    img = cv2.imread(selected)
    if img is None:
        print("无法读取图片！")
        return

    h, w = img.shape[:2]
    print(f"尺寸: {w} x {h}")

    cv2.imshow("1. Original", img)
    print("原图 - 按任意键继续")
    cv2.waitKey(0)

    cv2.imshow("2. Horizontal Flip", cv2.flip(img, 1))
    print("水平翻转 - 按任意键继续")
    cv2.waitKey(0)

    cv2.imshow("3. Vertical Flip", cv2.flip(img, 0))
    print("垂直翻转 - 按任意键继续")
    cv2.waitKey(0)

    cv2.imshow("4. Both Flips", cv2.flip(img, -1))
    print("水平+垂直翻转 - 按任意键继续")
    cv2.waitKey(0)

    scaled_up = cv2.resize(img, (w * 2, h * 2))
    cv2.imshow("5. Scaled Up 2x", scaled_up)
    print("放大2倍 - 按任意键继续")
    cv2.waitKey(0)

    scaled_down = cv2.resize(img, (w // 2, h // 2))
    cv2.imshow("6. Scaled Down 0.5x", scaled_down)
    print("缩小到一半 - 按任意键继续")
    cv2.waitKey(0)

    comp = np.zeros((h, w * 3, 3), dtype=np.uint8)
    comp[:, :w] = img
    comp[:, w:2*w] = cv2.resize(cv2.flip(img, 1), (w, h))
    comp[:, 2*w:] = cv2.resize(scaled_up, (w, h))
    cv2.imshow("7. Comparison", comp)
    print("对比图 - 按任意键关闭")
    cv2.waitKey(0)

    cv2.destroyAllWindows()
    print("演示完成！")


def verify():
    print("\n" + "=" * 50)
    print("验证结果")
    print("=" * 50)
    for cat, dir_path in [("cat", CAT_DIR), ("dog", DOG_DIR)]:
        if not os.path.exists(dir_path):
            print(f"[{cat}] 目录不存在")
            continue
        valid = 0
        files = [f for f in os.listdir(dir_path) if f.lower().endswith('.jpg')]
        for f in files:
            img = cv2.imread(os.path.join(dir_path, f))
            if img is not None and img.size > 0:
                valid += 1
        print(f"[{cat}] 文件: {len(files)} 个 | 有效: {valid} 张")


def main():
    print("=" * 60)
    print("百度图片爬虫 - 猫狗真实照片各300张")
    print("=" * 60)

    # 清空旧图片
    for d in [CAT_DIR, DOG_DIR]:
        if os.path.exists(d):
            import shutil
            shutil.rmtree(d)

    print("第一步：两线程并发爬取...")
    t_cat = threading.Thread(target=download_worker, args=("cat", CAT_KEYWORDS, CAT_DIR, NUM_IMAGES), name="Cat")
    t_dog = threading.Thread(target=download_worker, args=("dog", DOG_KEYWORDS, DOG_DIR, NUM_IMAGES), name="Dog")
    t_cat.start()
    t_dog.start()
    t_cat.join()
    t_dog.join()

    verify()

    print("\n第二步：OpenCV 演示...")
    process_and_display_random_image()

    print("\n" + "=" * 60)
    print("全部任务完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()