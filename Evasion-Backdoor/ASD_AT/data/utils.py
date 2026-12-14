import random

import numpy as np
import torchvision.transforms as transforms
from PIL import ImageFilter
from torch.utils.data import DataLoader

from .backdoor import BadNets
from .cifar import CIFAR10
from .prefetch import PrefetchLoader

# transform的辅助类
class GaussianBlur(object):
    """Gaussian blur augmentation in SimCLR.
    
    Borrowed from https://github.com/facebookresearch/moco/blob/master/moco/loader.py.
    """

    def __init__(self, sigma=[0.1, 2.0]):
        self.sigma = sigma

    def __call__(self, x):
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        x = x.filter(ImageFilter.GaussianBlur(radius=sigma))

        return x

# gettransform的辅助函数
def query_transform(name, kwargs):
    if name == "random_crop":
        return transforms.RandomCrop(**kwargs)
    elif name == "random_resize_crop":
        return transforms.RandomResizedCrop(**kwargs)
    elif name == "resize":
        return transforms.Resize(**kwargs)
    elif name == "center_crop":
        return transforms.CenterCrop(**kwargs)
    elif name == "random_horizontal_flip":
        return transforms.RandomHorizontalFlip(**kwargs)
    elif name == "random_color_jitter":
        # In-place!
        p = kwargs.pop("p")
        return transforms.RandomApply([transforms.ColorJitter(**kwargs)], p=p)
    elif name == "random_grayscale":
        return transforms.RandomGrayscale(**kwargs)
    elif name == "gaussian_blur":
        # In-place!
        p = kwargs.pop("p")
        return transforms.RandomApply([GaussianBlur(**kwargs)], p=p)
    elif name == "to_tensor":
        if kwargs:
            return transforms.ToTensor()
    elif name == "normalize":
        return transforms.Normalize(**kwargs)
    else:
        raise ValueError("Transformation {} is not supported!".format(name))

# 数据增强器
def get_transform(transform_config):
    transform = []
    if transform_config is not None:
        for (k, v) in transform_config.items():
            if v is not None:
                transform.append(query_transform(k, v))
    transform = transforms.Compose(transform)

    return transform

# 数据集读取，这也是跳板，具体还得去看Cifar10类，但这里只支持了cifar10
# 这个返回的也是一个cifar10类
def get_dataset(dataset_dir, transform, train=True, prefetch=False):
    if "cifar" in dataset_dir:
        dataset = CIFAR10(
            dataset_dir, transform=transform, train=train, prefetch=prefetch
        )
    else:
        raise ValueError("Dataset in {} is not supported.".format(dataset_dir))

    return dataset

# 获得loader
def get_loader(dataset, loader_config=None, **kwargs):
    if loader_config is None:
        loader = DataLoader(dataset, **kwargs)
    else:
        loader = DataLoader(dataset, **loader_config, **kwargs)
    if dataset.prefetch:
        loader = PrefetchLoader(loader, dataset.mean, dataset.std)

    return loader

# 生成投毒索引
# 对dataset，以target为目标计划投毒，并且生成索引
def gen_poison_idx(dataset, target_label, poison_ratio=None):
    poison_idx = np.zeros(len(dataset))
    train = dataset.train
    # targets是所有标签
    for (i, t) in enumerate(dataset.targets):
        if train and poison_ratio is not None:
            # wok这还是随机数投毒
            if random.random() < poison_ratio and t != target_label:
                poison_idx[i] = 1
        else:
            # 如果是测试集，全部投毒
            if t != target_label:
                poison_idx[i] = 1

    return poison_idx

# 跳板，返回的是生成badnets图像的类
def get_bd_transform(bd_config):
    if "badnets" in bd_config:
        # 输入的参数只有trigger的path
        bd_transform = BadNets(bd_config["badnets"]["trigger_path"])
    else:
        raise ValueError("Backdoor {} is not supported.".format(bd_config))

    return bd_transform
