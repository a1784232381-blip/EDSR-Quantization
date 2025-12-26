import cv2
import numpy as np
import matplotlib.pyplot as plt  # 引入 matplotlib 库来显示图像

def extract_region(image1, image2, top_left, bottom_right):
    """
    从两张相同的图片中截取相同区域，并返回该区域
    :param image1: 第一张图像
    :param image2: 第二张图像
    :param top_left: 区域的左上角坐标 (x, y)
    :param bottom_right: 区域的右下角坐标 (x, y)
    :return: 返回在两张图片中截取的相同区域
    """
    # 截取区域
    region1 = image1[top_left[1]:bottom_right[1], top_left[0]:bottom_right[0]]
    region2 = image2[top_left[1]:bottom_right[1], top_left[0]:bottom_right[0]]

    return region1, region2

def main():
    # 读取图片
    image1 = cv2.imread('/hy-tmp/EDSR/数据集/2.png')
    image2 = cv2.imread('/hy-tmp/EDSR/benchmark/Urban100/HR/img089.png')

    # 检查图片是否加载成功
    if image1 is None or image2 is None:
        print("Error loading images!")
        return

    # 指定需要截取的区域（例如：左上角为 (100, 100)，右下角为 (300, 300)）
    top_left = (128, 0)  # 你想截取区域的左上角坐标
    bottom_right = (256, 138)  # 你想截取区域的右下角坐标

    # 提取两张图片的相同区域
    region1, region2 = extract_region(image1, image2, top_left, bottom_right)

    # 使用 matplotlib 显示图像
    plt.imshow(cv2.cvtColor(region1, cv2.COLOR_BGR2RGB))  # 将 BGR 转为 RGB
    plt.title("Region from Image 1")
    plt.show()

    plt.imshow(cv2.cvtColor(region2, cv2.COLOR_BGR2RGB))  # 将 BGR 转为 RGB
    plt.title("Region from Image 2")
    plt.show()

    # 保存截取的区域（如果需要）
    cv2.imwrite('region_from_image1.jpg', region1)
    cv2.imwrite('region_from_image2.jpg', region2)

if __name__ == "__main__":
    main()
