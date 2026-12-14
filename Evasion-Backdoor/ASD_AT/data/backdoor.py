import numpy as np
from PIL import Image

# BadNets的类
class BadNets(object):
    """The BadNets [paper]_ backdoor transformation. Inject a trigger into an image (ndarray with
    shape H*W*C) to get a poisoned image (ndarray with shape H*W*C).

    Args:
        trigger_path (str): The path of trigger image whose background is in black.

    .. rubric:: Reference

    .. [paper] "Badnets: Evaluating backdooring attacks on deep neural networks."
     Tianyu Gu, et al. IEEE Access 2019.
    """

    def __init__(self, trigger_path):
        # 打开了trigger文件
        with open(trigger_path, "rb") as f:
            # 不convert就是RGBA四通道
            trigger_ptn = Image.open(f).convert("RGB")
        # 变成array，32*32*3
        self.trigger_ptn = np.array(trigger_ptn)
        # 获得trigger_ptn里面非0元素，也就是有trgger的地方的索引
        # 这个trigger也是32，32，3的样子
        self.trigger_loc = np.nonzero(self.trigger_ptn)

    # 自动的
    def __call__(self, img):
        return self.add_trigger(img)
    
    # 这个add_trigger，只会对变成了ndarray的图像进行处理
    def add_trigger(self, img):
        if not isinstance(img, np.ndarray):
            raise TypeError("Img should be np.ndarray. Got {}".format(type(img)))
        if len(img.shape) != 3:
            # HWC，高宽通道维，应该是32，32，3
            raise ValueError("The shape of img should be HWC. Got {}".format(img.shape))
        # 直接贴进图片
        # 把原图的扣掉
        img[self.trigger_loc] = 0
        # 再换上
        poison_img = img + self.trigger_ptn

        return poison_img


# # LC的类
# class BadNets(object):
#     """The BadNets [paper]_ backdoor transformation. Inject a trigger into an image (ndarray with
#     shape H*W*C) to get a poisoned image (ndarray with shape H*W*C).

#     Args:
#         trigger_path (str): The path of trigger image whose background is in black.

#     .. rubric:: Reference

#     .. [paper] "Badnets: Evaluating backdooring attacks on deep neural networks."
#      Tianyu Gu, et al. IEEE Access 2019.
#     """

#     def __init__(self, trigger_path):
#         # 打开了trigger文件
#         with open(trigger_path, "rb") as f:
#             trigger_ptn = Image.open(f).convert("RGB")
#         self.trigger_ptn = np.array(trigger_ptn)
#         self.trigger_loc = np.nonzero(self.trigger_ptn)

#     # 自动的
#     def __call__(self, img):
#         return self.add_trigger(img)
    
#     # 这个add_trigger，只会对变成了ndarray的图像进行处理
#     def add_trigger(self, img):
#         if not isinstance(img, np.ndarray):
#             raise TypeError("Img should be np.ndarray. Got {}".format(type(img)))
#         if len(img.shape) != 3:
#             raise ValueError("The shape of img should be HWC. Got {}".format(img.shape))
#         # 直接贴进图片
#         img[self.trigger_loc] = 0
#         poison_img = img + self.trigger_ptn

#         return poison_img
