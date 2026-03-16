import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import sys
import cv2
import math
import numpy as np
from scipy import ndimage

from keras.models import Sequential
from keras.layers import Dense, Input
from tensorflow.keras.optimizers import SGD


from collections import defaultdict
MAX_SAMPLES_PER_CLASS = 1
roi_per_char = defaultdict(list)


def load_image(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


# Rotacija slike za odgovarajuc ugao
def deskew_hough(
    img,
    canny1=100,
    canny2=200,
    hough_thresh=45,
    min_len=80,
    max_gap=65,
    angle_filter=(-60, 60),
    close_kernel=(3, 3),
    reshape=True,
):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blur, canny1, canny2)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, close_kernel)
    edges2 = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    lines = cv2.HoughLinesP(
        edges2,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_thresh,
        minLineLength=min_len,
        maxLineGap=max_gap,
    )

    angles = []
    if lines is not None:
        for [[x1, y1, x2, y2]] in lines:
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if angle_filter[0] < ang < angle_filter[1]:
                angles.append(ang)

    median_angle = np.median(angles) if len(angles) else 0
    deskewed = ndimage.rotate(img, median_angle, reshape=reshape)

    return deskewed, median_angle, edges2, lines


def load_image_paths(data_dir):
    return sorted(
        [
            os.path.join(data_dir, f)
            for f in os.listdir(data_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
    )



def pad_to_size(img, target_h, target_w):
    h, w = img.shape[:2]

    pad_y = max(0, target_h - h)
    pad_x = max(0, target_w - w)

    top = pad_y // 2
    bottom = pad_y - top
    left = pad_x // 2
    right = pad_x - left

    return cv2.copyMakeBorder(
        img,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )

# Pretprocesiranje + ROI
def preprocess_for_roi(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, bin_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    bin_img = cv2.erode(bin_img, kernel, iterations=1)
    bin_img = cv2.dilate(bin_img, kernel, iterations=1)

    return bin_img

# Da svaki roi bude iste velicine
def resize_region(region):
    ys, xs = np.where(region > 0)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((28, 28), dtype=np.uint8)

    region = region[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    h, w = region.shape

    # resize (max 20px)
    scale = 20.0 / max(h, w)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    region = cv2.resize(region, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    # pad 28x28
    padded = np.zeros((28, 28), dtype=np.uint8)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2

    padded[y_off : y_off + new_h, x_off : x_off + new_w] = region

    return padded


def select_roi_only(bin_img):
    contours, _ = cv2.findContours(
        bin_img.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    regions = []
    rects = []

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        region = bin_img[y : y + h, x : x + w]
        regions.append(region)
        rects.append((x, y, w, h))

    regions = [r for _, r in sorted(zip(rects, regions), key=lambda t: t[0][0])]
    rects = sorted(rects, key=lambda r: r[0])

    return regions, rects


def merge_only_overlapping_rects(rects):
    if len(rects) == 0:
        return []

    merged = []
    cur_x, cur_y, cur_w, cur_h = rects[0]

    for (x, y, w, h) in rects[1:]:
        gap = x - (cur_x + cur_w)

        if gap < -1:                # spajamo samo preklapanja (za % )
            nx = min(cur_x, x)
            ny = min(cur_y, y)
            nw = max(cur_x + cur_w, x + w) - nx
            nh = max(cur_y + cur_h, y + h) - ny
            cur_x, cur_y, cur_w, cur_h = nx, ny, nw, nh
        else:
            merged.append((cur_x, cur_y, cur_w, cur_h))
            cur_x, cur_y, cur_w, cur_h = x, y, w, h

    merged.append((cur_x, cur_y, cur_w, cur_h))
    return merged

# Ucitavanje ground truth-a
def load_labels(csv_path):
    labels = {}
    with open(csv_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fname, text = line.split("|", 1)
            labels[fname] = text
    return labels


def scale_to_range(img):
    return img / 255.0


def matrix_to_vector(img):
    return img.flatten()


def one_hot_encode(y, alphabet):
    char_to_idx = {c: i for i, c in enumerate(alphabet)}
    y_oh = []
    for c in y:
        vec = np.zeros(len(alphabet), dtype=np.float32)
        vec[char_to_idx[c]] = 1.0
        y_oh.append(vec)
    return np.array(y_oh, dtype=np.float32)


def create_ann(output_size):
    ann = Sequential()
    ann.add(Input(shape=(784,)))
    ann.add(Dense(128, activation="sigmoid"))
    ann.add(Dense(output_size, activation="sigmoid"))
    return ann


def train_ann(ann, X_train, y_train, epochs=1000):
    X_train = np.array(X_train, np.float32)
    y_train = np.array(y_train, np.float32)

    sgd = SGD(learning_rate=0.01, momentum=0.9)

    ann.compile(
        loss="mean_squared_error",
        optimizer=sgd,
    )

    ann.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=1,
        verbose=0,
        shuffle=False,
    )

    return ann


def winner(output):
    return max(enumerate(output), key=lambda x: x[1])[0]

# Racunanje razmaka
def compute_gaps(rects):
    gaps = []
    for i in range(len(rects) - 1):
        x1, y1, w1, h1 = rects[i]
        x2, y2, w2, h2 = rects[i + 1]
        gap = x2 - (x1 + w1)
        gaps.append(gap)
    return gaps


def average_char_width(rects):
    widths = [w for (_, _, w, _) in rects]
    return float(np.mean(widths)) if len(widths) else 0.0


def insert_spaces(pred_chars, rects, ratio=0.5):
    if len(pred_chars) == 0:
        return ""

    avg_w = average_char_width(rects)
    gaps = compute_gaps(rects)

    result = pred_chars[0]
    for i, gap in enumerate(gaps):
        if avg_w > 0 and gap > ratio * avg_w:
            result += " "
        result += pred_chars[i + 1]

    return result

# Racunanje distance
def string_distance(gt, pred):
    len_gt = len(gt)
    len_pr = len(pred)

    min_len = min(len_gt, len_pr)

    dist = 0
    for i in range(min_len):
        if gt[i] != pred[i]:
            dist += 1

    dist += abs(len_gt - len_pr)
    return dist


def main():
    if len(sys.argv) < 2:
        print(0)
        return

    data_dir = sys.argv[1].rstrip("/\\")
    labels = load_labels(os.path.join(data_dir, "texts.csv"))

    image_paths = load_image_paths(data_dir)

    deskew_params = dict(
        canny1=100,
        canny2=200,
        hough_thresh=45,
        min_len=80,
        max_gap=65,
        angle_filter=(-60, 60),
        close_kernel=(3, 3),
        reshape=True,
    )

    deskewed_images = []
    for p in image_paths:
        img = load_image(p)
        dimg, _, _, _ = deskew_hough(img, **deskew_params)
        deskewed_images.append(dimg)

    max_h = max(im.shape[0] for im in deskewed_images) if deskewed_images else 0
    max_w = max(im.shape[1] for im in deskewed_images) if deskewed_images else 0

    deskewed_uniform = [pad_to_size(im, max_h, max_w) for im in deskewed_images]

    X_train = []
    y_train = []

    for img_path, img in zip(image_paths, deskewed_uniform):
        fname = os.path.basename(img_path)

        bin_img = preprocess_for_roi(img)
        _, rects = select_roi_only(bin_img)
        rects_merged = merge_only_overlapping_rects(rects)

        merged_regions = []
        for (x, y, w, h) in rects_merged:
            r = bin_img[y : y + h, x : x + w]
            merged_regions.append(resize_region(r))

        gt_text = labels.get(fname, "")
        gt_chars = [c for c in gt_text if c != " "]

        if len(merged_regions) != len(gt_chars):
            continue


        # Svaki ROI predstavlja jedan trening uzorak, dok odgovarajući karakter iz ground-truth stringa predstavlja njegovu labelu
        for region, char in zip(merged_regions, gt_chars):
            X_train.append(matrix_to_vector(scale_to_range(region)))
            y_train.append(char)
        # Kontrolisan alfabet sa jednim uzorkom po karakteru
        # for region, char in zip(merged_regions, gt_chars):
        #     if len(roi_per_char[char]) < MAX_SAMPLES_PER_CLASS:
        #         roi_per_char[char].append(region)


    # X_train = []
    # y_train = []

    # for char, regions in roi_per_char.items():
    #     for region in regions:
    #         X_train.append(matrix_to_vector(scale_to_range(region)))
    #         y_train.append(char)
    # print("Uzorci po klasi:")
    # for c in sorted(roi_per_char.keys()):
    #     print(c, len(roi_per_char[c]))
    # print("Ukupno trening uzoraka:", len(X_train))   # 23 ili 76 


    if len(X_train) == 0:
        total_distance = 0
        for img_path in image_paths:
            fname = os.path.basename(img_path)
            total_distance += len(labels.get(fname, ""))
        print(total_distance)
        return

    alphabet = sorted(set(y_train))
    y_train_oh = one_hot_encode(y_train, alphabet)

    ann = create_ann(output_size=len(alphabet))
    ann = train_ann(ann, X_train, y_train_oh, epochs=1000)

    total_distance = 0

    for img_path, img in zip(image_paths, deskewed_uniform):
        fname = os.path.basename(img_path)
        gt_text = labels.get(fname, "")

        bin_img = preprocess_for_roi(img)
        _, rects = select_roi_only(bin_img)
        rects_merged = merge_only_overlapping_rects(rects)

        if len(rects_merged) == 0:
            total_distance += len(gt_text)
            continue

        X_test = []
        for (x, y, w, h) in rects_merged:
            roi = bin_img[y : y + h, x : x + w]
            roi28 = resize_region(roi)
            X_test.append(matrix_to_vector(scale_to_range(roi28)))

        X_test = np.array(X_test, np.float32)

        outputs = ann.predict(X_test, verbose=0)
        pred_chars = [alphabet[winner(o)] for o in outputs]
        pred_text = insert_spaces(pred_chars, rects_merged, ratio=0.5)

        total_distance += string_distance(gt_text, pred_text)

    print(total_distance)


if __name__ == "__main__":
    main()

# ChatGPT sam, kao i na prethodnim kolokvijumima, koristila za generisanje Python skripte iz .ipynb fajla. 
# Takođe sam ga koristila za pomoćne funkcije namenjene vizualizaciji i praćenju napretka tokom razvoja rešenja.
