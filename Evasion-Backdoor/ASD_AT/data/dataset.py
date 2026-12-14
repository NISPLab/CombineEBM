import copy
import numpy as np
import torch
from PIL import Image
from torch.utils.data.dataset import Dataset
import time

# 输入数据集，idx和targetmodel，获得一个被投毒的数据集
class PoisonLabelDataset(Dataset):
    """Poison-Label dataset wrapper.

    Args:
        dataset (Dataset): The dataset to be wrapped.
        transform (callable): The backdoor transformations.
        poison_idx (np.array): An 0/1 (clean/poisoned) array with
            shape `(len(dataset), )`.
        target_label (int): The target label.
    """

    def __init__(self, dataset, transform, poison_idx, target_label):
        super(PoisonLabelDataset, self).__init__()
        # 这是Cifar10类
        self.dataset = copy.deepcopy(dataset)
        # 这个train只是标记是不是训练集
        self.train = self.dataset.train
        if self.train:
            self.data = self.dataset.data
            self.targets = self.dataset.targets
            self.poison_idx = poison_idx
        else:
            # Only fetch poison data when testing.
            # 测试集只取那些投毒的样本，但实际上都标记要毒了
            self.data = self.dataset.data[np.nonzero(poison_idx)[0]]
            self.targets = self.dataset.targets[np.nonzero(poison_idx)[0]]
            self.poison_idx = poison_idx[poison_idx == 1]

        self.pre_transform = self.dataset.pre_transform
        self.primary_transform = self.dataset.primary_transform
        self.remaining_transform = self.dataset.remaining_transform
        self.prefetch = self.dataset.prefetch
        if self.prefetch:
            self.mean, self.std = self.dataset.mean, self.dataset.std

        self.bd_transform = transform
        self.target_label = target_label

    # 这种函数很特殊，生成class实例的时候不会被调用，但是用dataloader的时候，就会调用
    # 目标是单个样本好像，因为是index
    def __getitem__(self, index):
        # 根据idx读img和target
        if isinstance(self.data[index], str):
            with open(self.data[index], "rb") as f:
                img = np.array(Image.open(f).convert("RGB"))
        else:
            img = self.data[index]
        target = self.targets[index]
    
        poison = 0
        origin = target  # original target

        # 投毒，并且poison标记为1
        if self.poison_idx[index] == 1:
            img = self.bd_first_augment(img, bd_transform=self.bd_transform)
            # 修改target
            target = self.target_label
            poison = 1
        else:
            # bd_trasform为none是不投毒的
            img = self.bd_first_augment(img, bd_transform=None)
            
        # 这个字典，有img，img的target，是否投毒，和原target
        item = {"img": img, "target": target, "poison": poison, "origin": origin}

        return item

    def __len__(self):
        return len(self.data)

    # 投毒函数
    def bd_first_augment(self, img, bd_transform=None):
        # Pre-processing transformation (HWC ndarray->HWC ndarray).
        # 数据处理
        img = Image.fromarray(img)
        img = self.pre_transform(img)
        img = np.array(img)
        # Backdoor transformation (HWC ndarray->HWC ndarray).
        # 不是none，就要调用BadNets类投毒了，这个img已经是投毒后的图片了
        if bd_transform is not None:
            img = bd_transform(img)
        # Primary and the remaining transformations (HWC ndarray->CHW tensor).
        img = Image.fromarray(img)
        img = self.primary_transform(img)
        img = self.remaining_transform(img)

        if self.prefetch:
            # HWC ndarray->CHW tensor with C=3.
            img = np.rollaxis(np.array(img, dtype=np.uint8), 2)
            img = torch.from_numpy(img)

        return img


class MixMatchDataset(Dataset):
    """Semi-supervised MixMatch dataset.

    Args:
        dataset (Dataset): The dataset to be wrapped.
        semi_idx (np.array): An 0/1 (labeled/unlabeled) array with shape ``(len(dataset), )``.
        labeled (bool): If True, creates dataset from labeled set, otherwise creates from unlabeled
            set (default: True).
    """

    def __init__(self, dataset, semi_idx, labeled=True):
        super(MixMatchDataset, self).__init__()
        self.dataset = copy.deepcopy(dataset)
        # 如果是labeld，semi_indice就是干净样本的索引，反之则是脏样本的
        if labeled:
            self.semi_indice = np.nonzero(semi_idx == 1)[0]
        else:
            self.semi_indice = np.nonzero(semi_idx == 0)[0]
        self.labeled = labeled
        self.prefetch = self.dataset.prefetch
        if self.prefetch:
            self.mean, self.std = self.dataset.mean, self.dataset.std

    def __getitem__(self, index):
        # time1 = time.time()

        if self.labeled:
            item = self.dataset[self.semi_indice[index]]
            item["labeled"] = True
        else:
            item1 = self.dataset[self.semi_indice[index]]
            item2 = self.dataset[self.semi_indice[index]]
            img1, img2 = item1.pop("img"), item2.pop("img")
            item1.update({"img1": img1, "img2": img2})
            item = item1
            item["labeled"] = False

        # time2 = time.time()
        # print("getitem takes {} seconds".format(time2 - time1))
        # 这个，一次大概0.02s
        # batchsize是64*2，所以加起来就是2-3s

        return item

    def __len__(self):
        return len(self.semi_indice)
