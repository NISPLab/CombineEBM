import argparse
import os
import shutil
from copy import deepcopy

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

import torch.nn as nn

from data.dataset import PoisonLabelDataset, MixMatchDataset
from data.utils import (
    gen_poison_idx,
    get_bd_transform,
    get_dataset,
    get_loader,
    get_transform,
)

from model.model import LinearModel
from model.utils import (
    get_criterion,
    get_network,
    get_optimizer,
    get_scheduler,
    load_state,
)
from utils.setup import (
    get_logger,
    get_saved_dir,
    get_storage_dir,
    load_config,
    set_seed,
)
from utils.trainer.log import result2csv
from utils.trainer.semi import mixmatch_train, linear_test, poison_linear_record, mixmatch_train_advreg

from LC_dataloader import get_cifar10_loader
from backdoor_loader import get_cifar10_backdoor_loader

from model.loss import MixMatchLossHAMP

import time

seed = 1
torch.manual_seed(seed)
np.random.seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True

class InferenceAttack_HZ(nn.Module):
    def __init__(self,num_classes):
        self.num_classes=num_classes
        super(InferenceAttack_HZ, self).__init__()
        self.features=nn.Sequential(
            nn.Linear(num_classes,1024),
            nn.ReLU(),
            nn.Linear(1024,512),
            nn.ReLU(),
            nn.Linear(512,64),
            nn.ReLU(),
            )
        self.labels=nn.Sequential(
           nn.Linear(num_classes,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            )
        self.combine=nn.Sequential(
            nn.Linear(64*2,256),
            nn.ReLU(),
            nn.Linear(256,128),
            
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,1),
            )
        for key in self.state_dict():
            print (key)
            if key.split('.')[-1] == 'weight':    
                nn.init.normal(self.state_dict()[key], std=0.01)
                print (key)
                
            elif key.split('.')[-1] == 'bias':
                self.state_dict()[key][...] = 0
        self.output= nn.Sigmoid()
    def forward(self,x,l):
        out_x = self.features(x)
        out_l = self.labels(l)
        is_member =self.combine( torch.cat((out_x  ,out_l),1))
        return self.output(is_member)


def main():
    print("===Setup running===")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./config/baseline_asd.yaml")
    parser.add_argument("--gpu", default="0", type=str)
    parser.add_argument(
        "--resume",
        default="",
        type=str,
        help="checkpoint name (empty string means the latest checkpoint)\
            or False (means training from scratch).",
    )
    parser.add_argument("--amp", default=False, action="store_true")
    parser.add_argument(
        "--world-size",
        default=1,
        type=int,
        help="number of nodes for distributed training",
    )
    parser.add_argument(
        "--rank", default=0, type=int, help="node rank for distributed training"
    )
    parser.add_argument(
        "--dist-port",
        default="23456",
        type=str,
        help="port used to set up distributed training",
    )



    parser.add_argument('--Defense', type=str, default='none', help='Way to Defense Adversial Attack')

    parser.add_argument('--backdoor', type=str, default='badnets', help='Way to backdoor Attack')
    parser.add_argument('--inject_portion', type=float, default=0.05, help='ratio of backdoor samples')

    parser.add_argument('--badnetsway', type=str, default='1way', help='Way of badnets')
    parser.add_argument('--borilabel', type=int, default=-1, help='ori label of poisoned data in badnets, -1 means all to one')
    parser.add_argument('--btarlabel', type=int, default=0, help='target label of poisoned data in badnets')
    parser.add_argument('--padding', type=int, default=4, help='padding')

    args = parser.parse_args()

    config, inner_dir, config_name = load_config(args.config)
    args.saved_dir, args.log_dir = get_saved_dir(
        config, inner_dir, config_name, args.resume
    )
    shutil.copy2(args.config, args.saved_dir)
    args.storage_dir, args.ckpt_dir, _ = get_storage_dir(
        config, inner_dir, config_name, args.resume
    )
    shutil.copy2(args.config, args.storage_dir)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    ngpus_per_node = torch.cuda.device_count()
    if ngpus_per_node > 1:
        args.distributed = True
    else:
        args.distributed = False
    if args.distributed:
        args.world_size = ngpus_per_node * args.world_size
        print("Distributed training on GPUs: {}.".format(args.gpu))
        mp.spawn(
            main_worker,
            nprocs=ngpus_per_node,
            args=(ngpus_per_node, args, config),
        )
    else:
        print("Training on a single GPU: {}.".format(args.gpu))
        main_worker(0, ngpus_per_node, args, config)


def main_worker(gpu, ngpus_per_node, args, config):


    save_path_root = './storage/advreg'
    padding = args.padding


    if args.backdoor == 'badnets':
        path_backdoor = "{}_poisonrate{}%_{}_from{}_to_{}".format(args.backdoor, args.inject_portion * 100, args.badnetsway, args.borilabel, args.btarlabel)
    else:
        path_backdoor = "{}_poisonrate{}%".format(args.backdoor, args.inject_portion * 100)  


    path_defense = "{}-Padding{}".format(args.Defense, padding)

    save_path = os.path.join(save_path_root, path_backdoor, path_defense)
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    config["semi"]["mixmatch"]["defense"] = args.Defense


    set_seed(**config["seed"])

    logger = get_logger(save_path, "asd.log", args.resume, gpu == 0)
    torch.cuda.set_device(gpu)
    if args.distributed:
        args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(
            backend="nccl",
            init_method="tcp://127.0.0.1:{}".format(args.dist_port),
            world_size=args.world_size,
            rank=args.rank,
        )
        logger.warning("Only log rank 0 in distributed training!")

    logger.info("===Prepare data===")


    if args.backdoor == 'badnets':
        from badnets_dataloader_3 import get_cifar10_loader
        if args.badnetsway == '1way':
            trigger = 1
        elif args.badnetsway == '3way':
            trigger = 3
        else:
            trigger = -1
        train_loader, inftest_loader = get_cifar10_loader(batch_size = 128, poi_rate = args.inject_portion, target_class = args.btarlabel, source_class = args.borilabel, trigger = trigger)

    else:
        from lc_dataloader_3 import get_cifar10_loader
        train_loader, inftest_loader = get_cifar10_loader(batch_size = 128, poi_rate = args.inject_portion, target_class = 0)


    if args.backdoor == 'badnets':
        from poi_dataloader9 import get_cifar10_loader
        if args.badnetsway == '1way':
            print("Loading badnets in 1way......")
            poison_train_data, poison_train_loader, clean_test_loader = get_cifar10_loader(batch_size = 128, poi_rate = args.inject_portion, 
                                                                                        target_class = args.btarlabel, source_class = args.borilabel, trigger=1, padding = padding)
        elif args.badnetsway == '3way':
            print("Loading badnets in 3way......")
            poison_train_data, poison_train_loader, clean_test_loader = get_cifar10_loader(batch_size = 128, poi_rate = args.inject_portion, 
                                                                                        target_class = args.btarlabel, source_class = args.borilabel, trigger=3, padding = padding)
        else:
            poison_train_data, poison_train_loader, clean_test_loader = get_cifar10_loader(batch_size = 128, poi_rate = args.inject_portion, 
                                                                                        target_class = args.btarlabel, source_class = args.borilabel, trigger=-1, padding = padding)

    else:
        from LC_dataloader9 import get_cifar10_loader
        print("Loading lc......")
        poison_train_data, poison_train_loader, clean_test_loader = get_cifar10_loader(batch_size = 100, poi_rate = args.inject_portion, target_class = 0, padding = padding)
    
    if args.borilabel == -1:
        bmethod = 'all'
    else:
        bmethod = 'one'

    if args.backdoor == 'badnets':
        poison_test_loader = get_cifar10_backdoor_loader(batch_size = 100, target_class = args.btarlabel, source_class=args.borilabel, badnets = args.badnetsway, lc = False, method=bmethod)
    else:
        poison_test_loader = get_cifar10_backdoor_loader(batch_size = 100, target_class = args.btarlabel, badnets = 'none', lc = True)

    poison_eval_loader = poison_train_loader

    logger.info("\n===Setup training===")

    backbone = get_network(config["network"])
    logger.info("Create network: {}".format(config["network"]))
    linear_model = LinearModel(backbone, backbone.feature_dim, config["num_classes"])
    linear_model = linear_model.cuda(gpu)
    if args.distributed:
        linear_model = DistributedDataParallel(linear_model, device_ids=[gpu])

    criterion = get_criterion(config["criterion"])
    criterion = criterion.cuda(gpu)
    logger.info("Create criterion: {} for test".format(criterion))

    split_criterion = get_criterion(config["split"]["criterion"])
    split_criterion = split_criterion.cuda(gpu)
    logger.info("Create criterion: {} for data split".format(split_criterion))

    semi_criterion = get_criterion(config["semi"]["criterion"])
    semi_criterion = semi_criterion.cuda(gpu)
    logger.info("Create criterion: {} for semi-training".format(semi_criterion))


    optimizer = get_optimizer(linear_model, config["optimizer"])
    logger.info("Create optimizer: {}".format(optimizer))
    
    scheduler = get_scheduler(optimizer, config["lr_scheduler"])
    logger.info("Create scheduler: {}".format(config["lr_scheduler"]))
    resumed_epoch, best_acc, best_epoch = load_state(
        linear_model,
        args.resume,
        args.ckpt_dir,
        gpu,
        logger,
        optimizer,
        scheduler,
        is_best=True,
    )

    clean_data_info = {}
    all_data_info = {}
    for i in range(config['num_classes']):
        clean_data_info[str(i)] = []
        all_data_info[str(i)] = []
        

    for idx, item in enumerate(poison_train_data):
        if item['poison'] == 0:
            clean_data_info[str(item['target'])].append(idx)
        all_data_info[str(item['target'])].append(idx)

    indice = []
    for k, v in clean_data_info.items():
        choice_list = np.random.choice(v, replace=False, size=config["global"]["seed_num"]).tolist()
        indice = indice + choice_list
        all_data_info[k] = [x for x in all_data_info[k] if x not in choice_list]
    indice = np.array(indice)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inference_model = InferenceAttack_HZ(config["num_classes"]).to(device)
    train_private_enum = enumerate(zip(train_loader, inftest_loader))

    choice_num = 0

    for epoch in range(resumed_epoch, config["num_epochs"]):
        time1 = time.time()
        logger.info(
            "===Epoch: {}/{}===".format(epoch + 1, config["num_epochs"])
        )

        if epoch < config["global"]["epoch_first"]:
            record_list = poison_linear_record(
                linear_model, poison_eval_loader, split_criterion
            )
            
            if epoch % config["global"]["t"] == 0 and epoch != 0:
                choice_num += config["global"]["n"]

            logger.info("Mining clean data by class-aware loss-guided split...")

            split_idx = class_aware_loss_guided_split(record_list, indice, all_data_info, choice_num, logger)
            xdata = MixMatchDataset(poison_train_data, split_idx, labeled=True)
            udata = MixMatchDataset(poison_train_data, split_idx, labeled=False)

        elif epoch < config["global"]["epoch_second"]:       
            record_list = poison_linear_record(
                linear_model, poison_eval_loader, split_criterion
            )
            logger.info("Mining clean data by class-agnostic loss-guided split...")
            split_idx = class_agnostic_loss_guided_split(record_list, config["global"]["epsilon"], logger)

            xdata = MixMatchDataset(poison_train_data, split_idx, labeled=True)
            udata = MixMatchDataset(poison_train_data, split_idx, labeled=False)

        elif epoch < config["global"]["epoch_third"]:       
            record_list = poison_linear_record(
                linear_model, poison_eval_loader, split_criterion
            )
        
            meta_virtual_model = deepcopy(linear_model)
            meta_optimizer_config = config["meta"]["optimizer"]
            param_meta = [
                            {'params': meta_virtual_model.backbone.layer3.parameters()},
                            {'params': meta_virtual_model.backbone.layer4.parameters()},
                            {'params': meta_virtual_model.linear.parameters()}
                        ]

            if "Adam" in meta_optimizer_config:
                meta_optimizer = torch.optim.Adam(param_meta, **meta_optimizer_config["Adam"])
            elif "SGD" in meta_optimizer_config:
                meta_optimizer = torch.optim.SGD(param_meta, **meta_optimizer_config["SGD"])
            
            meta_criterion = get_criterion(config["meta"]["criterion"])
            meta_criterion = meta_criterion.cuda(gpu)
            
            for _ in range(config["meta"]["epoch"]):
                train_the_virtual_model(
                                        meta_virtual_model=meta_virtual_model, 
                                        poison_train_loader=poison_train_loader, 
                                        meta_optimizer=meta_optimizer,
                                        meta_criterion=meta_criterion,
                                        gpu=gpu
                                        )     
             
            meta_record_list = poison_linear_record(
                meta_virtual_model, poison_eval_loader, split_criterion
            )
            logger.info("Mining clean data by meta-split...")
            split_idx = meta_split(record_list, meta_record_list, config["global"]["epsilon"], logger)

            xdata = MixMatchDataset(poison_train_data, split_idx, labeled=True)
            udata = MixMatchDataset(poison_train_data, split_idx, labeled=False)  
        time2 = time.time()
        logger.info(f"Move poisoned data took {time2 - time1:.2f} seconds.")

        xloader = get_loader(
            xdata, config["semi"]["loader"], shuffle=True, drop_last=True
        )
        uloader = get_loader(
            udata, config["semi"]["loader"], shuffle=True, drop_last=True
        )

        logger.info("MixMatch training...")
        
        if epoch > 3:
            poison_train_result = mixmatch_train_advreg(
                linear_model,
                inference_model,
                train_loader,
                inftest_loader,
                xloader,
                uloader,
                semi_criterion,
                optimizer,
                epoch,
                logger,
                **config["semi"]["mixmatch"]
            )
        else:
            poison_train_result = mixmatch_train(
                linear_model,
                xloader,
                uloader,
                semi_criterion,
                optimizer,
                epoch,
                logger,
                **config["semi"]["mixmatch"]
            )

        time3 = time.time()
        logger.info(f"MixMatch Train took {time3 - time2:.2f} seconds.")


        logger.info("Test model on clean data...")
        clean_test_result = linear_test(
            linear_model, clean_test_loader, criterion, logger
        )

        logger.info("Test model on poison data...")
        poison_test_result = linear_test(
            linear_model, poison_test_loader, criterion, logger
        )

        if scheduler is not None:
            scheduler.step()
            logger.info(
                "Adjust learning rate to {}".format(optimizer.param_groups[0]["lr"])
            )

        model_name = "epoch_{}.pth".format(epoch)
        torch.save(linear_model.state_dict(), os.path.join(save_path, model_name))



        if not args.distributed or (args.distributed and gpu == 0):
            result = {
                "poison_train": poison_train_result,
                "clean_test": clean_test_result,
                "poison_test": poison_test_result,
            }
            result2csv(result, save_path)

        time4 = time.time()
        logger.info(f"Test And Save took {time4 - time3:.2f} seconds.")


def class_aware_loss_guided_split(record_list, has_indice, all_data_info, choice_num, logger):
    """Adaptively split the poisoned dataset by class-aware loss-guided split.
    """
    keys = [r.name for r in record_list]
    loss = record_list[keys.index("loss")].data.numpy()
    poison = record_list[keys.index("poison")].data.numpy()
    clean_pool_idx = np.zeros(len(loss))

    total_indice = has_indice.tolist()
    for k, v in all_data_info.items():
        v = np.array(v)
        loss_class = loss[v]
        indice_class = loss_class.argsort()[: choice_num]
        indice = v[indice_class]
        total_indice += indice.tolist()
    total_indice = np.array(total_indice)
    clean_pool_idx[total_indice] = 1

    logger.info(
        "{}/{} poisoned samples in clean data pool".format(poison[total_indice].sum(), clean_pool_idx.sum())
    )
    return clean_pool_idx

def class_agnostic_loss_guided_split(record_list, ratio, logger):
    """Adaptively split the poisoned dataset by class-agnostic loss-guided split.
    """
    keys = [r.name for r in record_list]
    loss = record_list[keys.index("loss")].data.numpy()
    poison = record_list[keys.index("poison")].data.numpy()
    clean_pool_idx = np.zeros(len(loss))

    indice = loss.argsort()[: int(len(loss) * ratio)]
    logger.info(
        "{}/{} poisoned samples in clean data pool".format(poison[indice].sum(), len(indice))
    )
    clean_pool_idx[indice] = 1

    return clean_pool_idx

def meta_split(record_list, meta_record_list, ratio, logger):
    """Adaptively split the poisoned dataset by meta-split.
    """
    keys = [r.name for r in record_list]
    loss = record_list[keys.index("loss")].data.numpy()
    meta_loss = meta_record_list[keys.index("loss")].data.numpy()
    poison = record_list[keys.index("poison")].data.numpy()
    clean_pool_idx = np.zeros(len(loss))
    loss = loss - meta_loss

    indice = loss.argsort()[: int(len(loss) * ratio)]
    logger.info(
        "{}/{} poisoned samples in clean data pool".format(poison[indice].sum(), len(indice))
    )
    clean_pool_idx[indice] = 1

    return clean_pool_idx

def train_the_virtual_model(meta_virtual_model, poison_train_loader, meta_optimizer, meta_criterion, gpu):
    """Train the virtual model in meta-split.
    """
    meta_virtual_model.train()
    for batch_idx, batch in enumerate(poison_train_loader):
        data = batch["img"].cuda(gpu, non_blocking=True)
        target = batch["target"].cuda(gpu, non_blocking=True)

        meta_optimizer.zero_grad()
        output = meta_virtual_model(data)
        meta_criterion.reduction = "mean"
        loss = meta_criterion(output, target)
        
        loss.backward()
        meta_optimizer.step()


if __name__ == "__main__":
    main()
