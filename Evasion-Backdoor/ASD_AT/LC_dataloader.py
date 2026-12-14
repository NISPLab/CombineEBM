import os
import torch
from torchvision import transforms, datasets
from PIL import Image
import numpy as np
from torch.utils.data import DataLoader
use_cuda = True
kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {} #

seed = 1
torch.manual_seed(seed)
np.random.seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True

sample_path = "./adv_samples/train_advsample.pth"
# 将
def tensor2img(img:torch.Tensor)->Image:
    """Transform a tensor in [0,1] to a numpy img that can be saved immediately

    Args:
    img:
        a tensor in [0,1]

    Returns:
    a PIL.Image object
    """
    img = img.squeeze()
    # 转成HWC
    img = img.numpy().transpose((1,2,0))
    img = img * 255.0
    img = np.clip(img, 0, 255)  # value range
    img = img.astype('uint8')
    img_save = Image.fromarray(img)
    
    # 这是一个图像文件
    return img_save

# 上下左右都有？
def add_trigger(img):
    #右下角
    img[-3:, -3:] = [0, 0, 0]
    img[-1, -1] = [255, 255, 255]
    img[-2, -2] = [255, 255, 255]
    img[-1, -3] = [255, 255, 255]
    img[-3, -1] = [255, 255, 255]
    
    # 左下角
    img[-3:, :3] = [0, 0, 0]
    img[-1, 0] = [255, 255, 255]
    img[-2, 1] = [255, 255, 255]
    img[-1, 2] = [255, 255, 255]
    img[-3, 0] = [255, 255, 255]
    
    # 右上角
    img[:3, -3:] = [0, 0, 0]
    img[0, -1] = [255, 255, 255]
    img[1, -2] = [255, 255, 255]
    img[2, -1] = [255, 255, 255]
    img[2, -3] = [255, 255, 255]
    
    # 左上角
    img[:3, :3] = [0, 0, 0]
    img[0, 0] = [255, 255, 255]
    img[1, 1] = [255, 255, 255]
    img[2, 0] = [255, 255, 255]
    img[2, 2] = [255, 255, 255]

"""
	LC
	1）trigger还是我们原本的四个角pattern，投毒样本数要非常少，比如62、32。target仍是0
"""
# 为了把图片变成，我需要知道这个图片的index
class Cifar10():
    def __init__(self,  poi_rate = 0.05, poi_num = -1, mode="train", target_class=0):
        mean = [x / 255 for x in [125.3, 123.0, 113.9]]
        std = [x / 255 for x in [63.0, 62.1, 66.7]]
        self.mode = mode
        self.poi_num = poi_num
        self.poi_rate = poi_rate
        self.target_class = target_class
        self.transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])

        self.transform_valid = transforms.Compose([
             transforms.ToTensor(),
        ])
        self.prefetch = False

        if self.mode == 'train':

            # 得知道这是个什么形式
            self.cifar10 = datasets.CIFAR10('./data100', train=True, download=True)

            data_source = self.cifar10.data
            label_source = self.cifar10.targets
            # 变成array了，应该是(50000，)
            label_source = np.array(label_source)

            self.data = []
            # self.prefetch = False
            self.labels = []
            classes = range(10)
            # 对于每个类
            for c in classes:
                # label_source == c会产生一个bool数组，全是false和true
                # tmp_idx就会得到c类的索引
                tmp_idx = np.where(label_source == c)[0]
                # 只取前一半（不是哥们你这么取一半阿？）
                # 这个就是img了，2500张
                img = data_source[tmp_idx[0:2500]]
                
                # 如果是目标标签，针对img进行，有自己单独的index
                if c == self.target_class:
                    # all_index是新的index了，不是旧的
                    all_index = np.arange(len(img))
                    if poi_num == -1:
                        poi_size = int(self.poi_rate * len(img))
                    else:
                        poi_size = poi_num
                    # 生成投毒的index，基于新的index进行，最大2500
                    selected_index = np.random.choice(
                        all_index, poi_size, replace=False
                    )
                    # 只存新的idx
                    if self.poi_num != -1:
                        if not os.path.exists("./lc_idx_num{}/".format(poi_num)):
                            os.makedirs("./lc_idx_num{}/".format(poi_num))
                        np.savetxt("./lc_idx_num{}/select_{}.txt".format(poi_num,c), selected_index ,fmt='%d',delimiter=',')
                    else:
                        if not os.path.exists("./lc_idx_rate_{:.2f}/".format(poi_rate)):
                            os.makedirs("./lc_idx_rate_{:.2f}/".format(poi_rate))
                        np.savetxt("./lc_idx_rate_{:.2f}/select_{}.txt".format(poi_rate,c), selected_index ,fmt='%d',delimiter=',')
                    
                    # 投毒
                    for idx in selected_index:
                        #加载
                        checkpoint = torch.load(sample_path)
                        # 提取数据和标签
                        data = checkpoint['data']
                        # 转换为 numpy 数组
                        data_np = np.array(data)
                        # 修改图像像素点，这个data_np文件是一个个类来的
                        add_trigger(data_np[c * 2500 + idx])
                        img[idx] = data_np[c * 2500 + idx]

                self.data.append(img)
                cl = label_source[tmp_idx[0:2500]]
                self.labels.append(cl)
            self.data = np.concatenate(self.data)
            self.labels = np.concatenate(self.labels)
        elif self.mode == 'test':
            self.cifar10 = datasets.CIFAR10('./data100', train=False, download=True)
            self.data = self.cifar10.data
            self.labels = self.cifar10.targets
    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, index):
        img = self.data[index]
        target = self.labels[index]

        # 保存原始标签
        origin = target
        
        img = Image.fromarray(img)  # 将 numpy 数组转换为 PIL 图像
        if self.mode == 'train':
            img = self.transform(img)  # 应用训练集的变换操作
        elif self.mode == 'test':
            img = self.transform_valid(img)  # 应用测试集的变换操作

        # 默认未投毒
        poison = 0

        # 检查是否需要保存投毒的图像
        if self.mode == 'train':
            if target == self.target_class:
                if self.poi_num != -1:
                    dets = np.loadtxt("./lc_idx_num{}/select_{}.txt".format(self.poi_num, target), delimiter=',')
                else:
                    dets = np.loadtxt("./lc_idx_rate_{:.2f}/select_{}.txt".format(self.poi_rate, target), delimiter=',')
                for idx in dets:
                    if index == target * 2500 + idx:
                        if self.poi_num != -1:
                            save_dir = './lc_modified_images_num{}'.format(self.poi_num)
                        else:
                            save_dir = './lc_modified_images_rate{:.2f}'.format(self.poi_rate)
                        if not os.path.exists(save_dir):
                            os.makedirs(save_dir)
                        pil_img = tensor2img(img)
                        filename = f'lc_class_{target}_img_{idx}.png'
                        pil_img.save(os.path.join(save_dir, filename))
                        # 标记为已投毒
                        poison = 1
                        # 修改标签为目标标签
                        target = self.target_class

        img = np.array(img)
        # 返回包含图像、标签、投毒标记和原始标签的字典
        # 对于LC而言，origin和target是同一个东西
        item = {"img": img, "target": target, "poison": poison, "origin": origin}

        return item

"""
poi_rate: 当poi_num不为-1时，采用poi_rate
poi_num: 默认为-1，为整体投毒数量
"""
def get_cifar10_loader(batch_size, poi_rate = 0.05, poi_num = -1, target_class = 0):

    dataset1 = Cifar10(poi_rate = poi_rate, mode='train', target_class = target_class, poi_num=poi_num)
    dataset3 = Cifar10(mode='test')

    train_loader = DataLoader(dataset=dataset1,
                             batch_size=batch_size,
                             shuffle=True,  **kwargs) #
    test_loader = DataLoader(dataset=dataset3,
                              batch_size=batch_size,
                              shuffle=False,  **kwargs) #

    return dataset1, train_loader, test_loader