import cv2
import numpy as np


def minfiltergray(src, r=7):
    """
    最小值滤波函数
    :param src: 输入的图像（通常为灰度图或单通道图像数据）
    :param r: 滤波器半径，默认为7
    :return: 经过最小值滤波处理后的图像
    """
    if r <= 0:
        return src

    # 获取图像的高度和宽度
    h, w = src.shape[:2]

    # 使用OpenCV的腐蚀函数cv2.erode实现最小值滤波，更加高效
    return cv2.erode(src, np.ones((2 * r + 1, 2 * r + 1)))
