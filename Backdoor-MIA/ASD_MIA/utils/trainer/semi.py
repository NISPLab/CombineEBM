"""Modified from https://github.com/YU1ut/MixMatch-pytorch.
"""

import time

import numpy as np
import torch

from .log import AverageMeter, Record, tabulate_step_meter, tabulate_epoch_meter


import torch.nn as nn
from torch.nn import functional as F
import copy
import os

from .utils import *

class AverageMeter2(object):
    """Computes and stores the average and current value
       Imported from https://github.com/pytorch/examples/blob/master/imagenet/main.py#L247-L262
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

learning_rate = 0.1
epsilon = 0.0314
k = 7
alpha = 0.00784

class LinfPGDAttack(object):
    def __init__(self, model):
        self.model = model

    def perturb(self, x_natural, y):
        x = x_natural.detach()
        x = x + torch.zeros_like(x).uniform_(-epsilon, epsilon)
        for i in range(k):
            x.requires_grad_()
            with torch.enable_grad():
                logits = self.model(x)
                loss = F.cross_entropy(logits, y)
            grad = torch.autograd.grad(loss, [x])[0]
            x = x.detach() + alpha * torch.sign(grad.detach())
            x = torch.min(torch.max(x, x_natural - epsilon), x_natural + epsilon)
            x = torch.clamp(x, 0, 1)
        return x

beta = 6
class TRADESAttack(object):
    def __init__(self, model):
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.k = k
        self.beta = beta

    def perturb(self, x_natural, y):
        x_adv = x_natural.detach() + 0.001 * torch.randn(x_natural.shape).to(x_natural.device).detach()
        for i in range(self.k):
            x_adv.requires_grad_()
            with torch.enable_grad():
                logits_adv = self.model(x_adv)
                loss_kl = F.kl_div(F.log_softmax(logits_adv, dim=1), F.softmax(self.model(x_natural), dim=1))
            grad = torch.autograd.grad(loss_kl, [x_adv])[0]
            x_adv = x_adv.detach() + self.alpha * torch.sign(grad.detach())
            x_adv = torch.min(torch.max(x_adv, x_natural - self.epsilon), x_natural + self.epsilon)
            x_adv = torch.clamp(x_adv, 0, 1)
        return x_adv

beta_2 = 6
class MARTAttack(object):
    def __init__(self, model):
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.k = k
        self.beta = beta_2

    def perturb(self, x_natural, y):
        x_adv = x_natural.detach() + 0.001 * torch.randn(x_natural.shape).to(x_natural.device).detach()
        for _ in range(self.k):
            x_adv.requires_grad_()
            with torch.enable_grad():
                logits_adv = self.model(x_adv)
                loss_adv = F.cross_entropy(logits_adv, y)
            grad = torch.autograd.grad(loss_adv, [x_adv])[0]
            x_adv = x_adv.detach() + self.alpha * torch.sign(grad.detach())
            x_adv = torch.min(torch.max(x_adv, x_natural - self.epsilon), x_natural + self.epsilon)
            x_adv = torch.clamp(x_adv, 0, 1)
        return x_adv

def privacy_train(trainloader, model, inference_model, criterion, optimizer, epoch, use_cuda, num_batchs=1000):
    global best_acc

    batch_time = AverageMeter2()
    data_time = AverageMeter2()
    losses = AverageMeter2()
    top1 = AverageMeter2()
    mtop1_a = AverageMeter2()
    mtop5_a = AverageMeter2()
    
    inference_model.train()
    model.eval()

    end = time.time()
    first_id = -1
    for batch_idx2,((tr_input, tr_target) ,(te_input, te_target)) in trainloader:

        if first_id == -1:
            first_id = batch_idx2
        
        data_time.update(time.time() - end)
        tr_input = tr_input.cuda()
        te_input = te_input.cuda()
        tr_target = tr_target.cuda()
        te_target = te_target.cuda()
        
        v_tr_input = torch.autograd.Variable(tr_input)
        v_te_input = torch.autograd.Variable(te_input)
        v_tr_target = torch.autograd.Variable(tr_target)
        v_te_target = torch.autograd.Variable(te_target)
        

        model_input =torch.cat((v_tr_input,v_te_input))

        pred_outputs = model(model_input)

        v_tr_target = v_tr_target.squeeze()
        infer_input= torch.cat((v_tr_target,v_te_target))
        
        mtop1, mtop5 = accuracy(pred_outputs.data, infer_input.data, topk=(1, 5))
        
        mtop1_a.update(mtop1.item(), model_input.size(0))
        mtop5_a.update(mtop5.item(), model_input.size(0))



        one_hot_tr = torch.from_numpy((np.zeros((infer_input.size(0),10))-1)).cuda().type(torch.cuda.FloatTensor)
        target_one_hot_tr = one_hot_tr.scatter_(1, infer_input.type(torch.cuda.LongTensor).view([-1,1]).data,1)

        infer_input_one_hot = torch.autograd.Variable(target_one_hot_tr)
        
        attack_model_input = pred_outputs# torch.cat((pred_outputs,infer_input_one_hot),1)
        member_output = inference_model(attack_model_input,infer_input_one_hot)
        
        is_member_labels = torch.from_numpy(np.reshape(np.concatenate((np.zeros(v_tr_input.size(0)),np.ones(v_te_input.size(0)))),[-1,1])).cuda()
        
        v_is_member_labels = torch.autograd.Variable(is_member_labels).type(torch.cuda.FloatTensor)

        loss = criterion(member_output, v_is_member_labels)

        prec1=np.mean((member_output.data.cpu().numpy() >0.5)==v_is_member_labels.data.cpu().numpy())
        losses.update(loss.item(), model_input.size(0))
        top1.update(prec1, model_input.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if (batch_idx2 + 1) % 5==0:
            print  ('From inference model:({batch}/{size}) Data: {data:.3f}s | Batch: {bt:.3f}s | | Loss: {loss:.4f} | top1: {top1: .4f} '.format(
                    batch=batch_idx2 + 1 ,
                    size=25,
                    data=data_time.avg,
                    bt=batch_time.avg,
                    loss=losses.avg,
                    top1=top1.avg,
                    ))
        if batch_idx2-first_id >= num_batchs:
            break
    return (losses.avg, top1.avg)


def linear_rampup(current, rampup_length):
    if rampup_length == 0:
        return 1.0
    else:
        current = np.clip(current / rampup_length, 0.0, 1.0)
        return float(current)


def interleave_offsets(batch, nu):
    groups = [batch // (nu + 1)] * (nu + 1)
    for x in range(batch - sum(groups)):
        groups[-x - 1] += 1
    offsets = [0]
    for g in groups:
        offsets.append(offsets[-1] + g)
    assert offsets[-1] == batch

    return offsets


def interleave(xy, batch):
    nu = len(xy) - 1
    offsets = interleave_offsets(batch, nu)
    xy = [[v[offsets[p] : offsets[p + 1]] for p in range(nu + 1)] for v in xy]
    for i in range(1, nu + 1):
        xy[0][i], xy[i][i] = xy[i][i], xy[0][i]

    return [torch.cat(v, dim=0) for v in xy]


def save_kl(kl, epoch, num):
    if num == 1:
        save_dir = "/mnt/data/ebm/zengcheng/ASD-AT/storage/kl_save_mart"
    else:
        save_dir = "/mnt/data/ebm/zengcheng/ASD-AT/storage/kl_save_mart2"
    os.makedirs(save_dir, exist_ok=True)  
    file_path = os.path.join(save_dir, f"true_probs_{epoch}.txt")
    true_probs_np = kl.detach().cpu().numpy() 
    with open(file_path, "a") as f:
        np.savetxt(f, true_probs_np[None], fmt="%.6f")  


def save_mixed_target(epoch, batch_idx_num, num, mixed_target):
    base_dir = f"/mnt/data/ebm/zengcheng/ASD-AT/storage/mixed_target_MART{num}"
    epoch_dir = os.path.join(base_dir, str(epoch))
    os.makedirs(epoch_dir, exist_ok=True)  
    file_path = os.path.join(epoch_dir, f"{batch_idx_num}.txt")
    mixed_target_np = mixed_target.detach().cpu().numpy() 
    np.savetxt(file_path, mixed_target_np, fmt="%.6f") 


def save_class_loss(epoch, mixed_target, num, loss):

    base_dir = f"/mnt/data/ebm/zengcheng/ASD-AT/storage/class_loss_MART{num}"
    os.makedirs(base_dir, exist_ok=True)

    file_path = os.path.join(base_dir, f"epoch_{epoch}.txt")
    class_sum = mixed_target.sum(dim=0).cpu().numpy()  # (10,)
    normalized_class_loss = class_sum / class_sum.sum()  
    loss_value = loss.item()  
    class_loss = normalized_class_loss * loss_value  # (10,)

    with open(file_path, "a") as f: 
        f.write(" ".join(f"{x:.6f}" for x in class_loss) + "\n") 

def save_loss(kl, epoch, num):

    if num == 1:
        save_dir = "/mnt/data/ebm/zengcheng/ASD-AT/storage/kl_save_mart"
    else:
        save_dir = "/mnt/data/ebm/zengcheng/ASD-AT/storage/kl_save_mart2"
    os.makedirs(save_dir, exist_ok=True) 

    file_path = os.path.join(save_dir, f"true_probs_{epoch}.txt")
    true_probs_np = kl.detach().cpu().numpy() 
    with open(file_path, "a") as f: 
        np.savetxt(f, true_probs_np[None], fmt="%.6f")

def mixmatch_train(
    model, xloader, uloader, criterion, optimizer, epoch, logger, **kwargs,
):
    loss_meter = AverageMeter("loss")
    xloss_meter = AverageMeter("xloss")
    uloss_meter = AverageMeter("uloss")
    lambda_u_meter = AverageMeter("lambda_u")
    rebost_meter = AverageMeter("rbloss")
    meter_list = [loss_meter, xloss_meter, uloss_meter, lambda_u_meter, rebost_meter]


    model_copied = copy.deepcopy(model)
    if kwargs["defense"] == 'AT':
        adversary = LinfPGDAttack(model_copied)
    if kwargs["defense"] == 'TRADES':
        adversary = TRADESAttack(model_copied)
    if kwargs["defense"] == 'MART' or 'MART2':
        adversary = MARTAttack(model_copied)

    xiter = iter(xloader)
    uiter = iter(uloader)
    model.train()
    gpu = next(model.parameters()).device
    start = time.time()

    batch_idx_num = 1
    for batch_idx in range(kwargs["train_iteration"]):

        try:
            xbatch = next(xiter)
            xinput, xtarget = xbatch["img"], xbatch["target"]
        except:
            xiter = iter(xloader)
            xbatch = next(xiter)
            xinput, xtarget = xbatch["img"], xbatch["target"]

        try:
            ubatch = next(uiter)
            uinput1, uinput2 = ubatch["img1"], ubatch["img2"]
        except:
            uiter = iter(uloader)
            ubatch = next(uiter)
            uinput1, uinput2 = ubatch["img1"], ubatch["img2"]

        batch_size = xinput.size(0)

        xtarget = torch.zeros(batch_size, kwargs["num_classes"]).scatter_(
            1, xtarget.view(-1, 1).long(), 1
        )
        xinput = xinput.cuda(gpu, non_blocking=True)
        xtarget = xtarget.cuda(gpu, non_blocking=True)
        uinput1 = uinput1.cuda(gpu, non_blocking=True)
        uinput2 = uinput2.cuda(gpu, non_blocking=True)

        with torch.no_grad():
            uoutput1 = model(uinput1)
            uoutput2 = model(uinput2)
            p = (torch.softmax(uoutput1, dim=1) + torch.softmax(uoutput2, dim=1)) / 2
            pt = p ** (1 / kwargs["temperature"])
            utarget = pt / pt.sum(dim=1, keepdim=True)
            utarget = utarget.detach()

        all_input = torch.cat([xinput, uinput1, uinput2], dim=0)
        all_target = torch.cat([xtarget, utarget, utarget], dim=0)
        l = np.random.beta(kwargs["alpha"], kwargs["alpha"])
        l = max(l, 1 - l)
        idx = torch.randperm(all_input.size(0))

        input_a, input_b = all_input, all_input[idx]
        target_a, target_b = all_target, all_target[idx]

        mixed_input = l * input_a + (1 - l) * input_b
        mixed_target = l * target_a + (1 - l) * target_b

        loss_robust = torch.zeros(1).squeeze()

        xtarget_long = torch.argmax(xtarget, dim=1).long()

        if kwargs["defense"] == 'AT':
            inputs_adv = adversary.perturb(mixed_input[:batch_size], xtarget_long)
            mixed_input[:batch_size] = inputs_adv

        if kwargs["defense"] == 'TRADES':
            inputs_adv = adversary.perturb(mixed_input[:batch_size], xtarget)
            inputs_ori = mixed_input[:batch_size]
            criterion_kl = nn.KLDivLoss(size_average=False)
            loss2 = (1.0 / batch_size) * criterion_kl(F.log_softmax(model(inputs_adv), dim=1),
                                                    F.softmax(model(inputs_ori), dim=1))
            loss_robust = beta * loss2

        if kwargs["defense"] == 'MART':
            inputs_adv = adversary.perturb(mixed_input[:batch_size], xtarget_long)
            mixed_input[:batch_size] = inputs_adv
            inputs_ori = mixed_input[:batch_size]
            outputs_adv = model(inputs_adv)
            outputs_ori = model(inputs_ori)
        
            adv_probs = F.softmax(outputs_adv, dim=1)
            nat_probs = F.softmax(outputs_ori, dim=1)

            target_soft = mixed_target[:batch_size]
            savekl = F.kl_div(torch.log(nat_probs + 1e-12), target_soft, reduction='mean')
            save_kl(savekl, epoch, 1)

            target_hard = torch.argmax(target_soft, dim=1)

            tmp1 = torch.argsort(adv_probs, dim=1)[:, -2:]
            new_y = torch.where(tmp1[:, -1] == target_hard, tmp1[:, -2], tmp1[:, -1])
            loss1 = F.nll_loss(torch.log(1.0001 - adv_probs + 1e-12), new_y)

            true_probs = torch.gather(nat_probs, 1, (target_hard.unsqueeze(1)).long()).squeeze()
            loss2 = (1.0 / batch_size) * torch.sum(
                torch.sum(F.kl_div(torch.log(adv_probs + 1e-12), nat_probs, reduction='none'), dim=1) * (1.0000001 - true_probs))
            
            loss_robust = loss1 + beta_2 * loss2

        if kwargs["defense"] == 'MART2':
            inputs_adv = adversary.perturb(mixed_input[:batch_size], xtarget_long)
            mixed_input[:batch_size] = inputs_adv
            inputs_ori = mixed_input[:batch_size]
            outputs_adv = model(inputs_adv)
            outputs_ori = model(inputs_ori)
            adv_probs = F.softmax(outputs_adv, dim=1)
            nat_probs = F.softmax(outputs_ori, dim=1)
            target_soft = mixed_target[:batch_size]
            savekl = F.kl_div(torch.log(nat_probs + 1e-12), target_soft, reduction='mean')
            save_kl(savekl, epoch, 2)
            target_hard = torch.argmax(target_soft, dim=1)
            true_probs = torch.gather(nat_probs, 1, (target_hard.unsqueeze(1)).long()).squeeze()
            loss2 = (1.0 / batch_size) * torch.sum(
                torch.sum(F.kl_div(torch.log(adv_probs + 1e-12), nat_probs, reduction='none'), dim=1)* (1.0000001 - true_probs))

            loss_robust = beta_2 * loss2

        mixed_input = list(torch.split(mixed_input, batch_size))
        mixed_input = interleave(mixed_input, batch_size)
        
        logit = [model(mixed_input[0])]
        for input in mixed_input[1:]:
            logit.append(model(input))
        logit = interleave(logit, batch_size)

        xlogit = logit[0]
        ulogit = torch.cat(logit[1:], dim=0)

        Lx, Lu, lambda_u = criterion(
            xlogit,
            mixed_target[:batch_size],
            ulogit,
            mixed_target[batch_size:],
            epoch + batch_idx / kwargs["train_iteration"],
        )

        if kwargs["defense"] == 'MART':
            save_mixed_target(epoch=epoch, batch_idx_num=batch_idx_num, num=1, mixed_target=mixed_target[:batch_size])
            save_class_loss(epoch, mixed_target[:batch_size], 1, Lx + loss_robust)
        elif kwargs["defense"] == 'MART2':
            save_mixed_target(epoch=epoch, batch_idx_num=batch_idx_num, num=2, mixed_target=mixed_target[:batch_size])
            save_class_loss(epoch, mixed_target[:batch_size], 2, Lx + loss_robust)
        
        loss = Lx + lambda_u * Lu
        if kwargs["defense"] == 'TRADES':
            loss = Lx + loss_robust + lambda_u * Lu
        if kwargs["defense"] == 'MART' or 'MART2':
            loss = Lx + loss_robust + lambda_u * Lu

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


        loss_meter.update(loss.item())
        xloss_meter.update(Lx.item())
        uloss_meter.update(Lu.item())
        lambda_u_meter.update(lambda_u)
        rebost_meter.update(loss_robust.item())
        tabulate_step_meter(batch_idx, kwargs["train_iteration"], 3, meter_list, logger)
        batch_idx_num += 1

    logger.info("MixMatch training summary:")
    tabulate_epoch_meter(time.time() - start, meter_list, logger)
    result = {m.name: m.total_avg for m in meter_list}

    return result


def mixmatch_train_hamp(
    model, xloader, uloader, criterion, optimizer, epoch, logger, **kwargs,
):
    loss_meter = AverageMeter("loss")
    xloss_meter = AverageMeter("xloss")
    uloss_meter = AverageMeter("uloss")
    lambda_u_meter = AverageMeter("lambda_u")
    meter_list = [loss_meter, xloss_meter, uloss_meter, lambda_u_meter]

    xiter = iter(xloader)
    uiter = iter(uloader)

    model.train()
    gpu = next(model.parameters()).device
    start = time.time()

    for batch_idx in range(kwargs["train_iteration"]):
        try:
            xbatch = next(xiter)
            xinput, xtarget = xbatch["img"], xbatch["target"]
        except:
            xiter = iter(xloader)
            xbatch = next(xiter)
            xinput, xtarget = xbatch["img"], xbatch["target"]

        try:
            ubatch = next(uiter)
            uinput1, uinput2 = ubatch["img1"], ubatch["img2"]
        except:
            uiter = iter(uloader)
            ubatch = next(uiter)
            uinput1, uinput2 = ubatch["img1"], ubatch["img2"]

        batch_size = xinput.size(0)

        xtarget = torch.zeros(batch_size, kwargs["num_classes"]).scatter_(
            1, xtarget.view(-1, 1).long(), 1
        )
        xinput = xinput.cuda(gpu, non_blocking=True)
        xtarget = xtarget.cuda(gpu, non_blocking=True)
        uinput1 = uinput1.cuda(gpu, non_blocking=True)
        uinput2 = uinput2.cuda(gpu, non_blocking=True)

        with torch.no_grad():
            uoutput1 = model(uinput1)
            uoutput2 = model(uinput2)
            p = (torch.softmax(uoutput1, dim=1) + torch.softmax(uoutput2, dim=1)) / 2
            pt = p ** (1 / kwargs["temperature"])
            utarget = pt / pt.sum(dim=1, keepdim=True)
            utarget = utarget.detach()

        all_input = torch.cat([xinput, uinput1, uinput2], dim=0)
        all_target = torch.cat([xtarget, utarget, utarget], dim=0)
        l = np.random.beta(kwargs["alpha"], kwargs["alpha"])
        l = max(l, 1 - l)
        idx = torch.randperm(all_input.size(0))

        input_a, input_b = all_input, all_input[idx]
        target_a, target_b = all_target, all_target[idx]

        mixed_input = l * input_a + (1 - l) * input_b
        mixed_target = l * target_a + (1 - l) * target_b

        mixed_input = list(torch.split(mixed_input, batch_size))
        mixed_input = interleave(mixed_input, batch_size)
        
        logit = [model(mixed_input[0])]
        for input in mixed_input[1:]:
            logit.append(model(input))

        logit = interleave(logit, batch_size)

        xlogit = logit[0]
        ulogit = torch.cat(logit[1:], dim=0)

        Lx, Lu, lambda_u = criterion(
            xlogit,
            mixed_target[:batch_size],
            ulogit,
            mixed_target[batch_size:],
            epoch + batch_idx / kwargs["train_iteration"],
        )

        loss = Lx + lambda_u * Lu
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_meter.update(loss.item())
        xloss_meter.update(Lx.item())
        uloss_meter.update(Lu.item())
        lambda_u_meter.update(lambda_u)
        tabulate_step_meter(batch_idx, kwargs["train_iteration"], 3, meter_list, logger)

    logger.info("MixMatch training summary:")
    tabulate_epoch_meter(time.time() - start, meter_list, logger)
    result = {m.name: m.total_avg for m in meter_list}

    return result

def mixmatch_train_advreg(
    model, inference_model, train_loader, inftest_loader, xloader, uloader, criterion, optimizer, epoch, logger, **kwargs,
):
    loss_meter = AverageMeter("loss")
    xloss_meter = AverageMeter("xloss")
    uloss_meter = AverageMeter("uloss")
    lambda_u_meter = AverageMeter("lambda_u")
    adv_meter = AverageMeter("advloss")
    meter_list = [loss_meter, xloss_meter, uloss_meter, lambda_u_meter, adv_meter]
    train_private_enum = enumerate(zip(train_loader, inftest_loader))
    optimizer_mem = torch.optim.Adam(inference_model.parameters(), lr=0.00001)
    criterion_attack = nn.MSELoss()

    xiter = iter(xloader)
    uiter = iter(uloader)

    model.train()
    gpu = next(model.parameters()).device
    start = time.time()

    for batch_idx in range(kwargs["train_iteration"]):
        if ((batch_idx + 1) % 5 == 0) or (batch_idx == 0):
            privacy_loss, privacy_acc = privacy_train(train_private_enum, model, inference_model, criterion_attack, optimizer_mem, epoch, True, 4)
            train_private_enum = enumerate(zip(train_loader, inftest_loader))

        try:
            xbatch = next(xiter)
            xinput, xtarget = xbatch["img"], xbatch["target"]
        except:
            xiter = iter(xloader)
            xbatch = next(xiter)
            xinput, xtarget = xbatch["img"], xbatch["target"]

        try:
            ubatch = next(uiter)
            uinput1, uinput2 = ubatch["img1"], ubatch["img2"]
        except:
            uiter = iter(uloader)
            ubatch = next(uiter)
            uinput1, uinput2 = ubatch["img1"], ubatch["img2"]

        batch_size = xinput.size(0)
        xtarget = torch.zeros(batch_size, kwargs["num_classes"]).scatter_(
            1, xtarget.view(-1, 1).long(), 1
        )
        xinput = xinput.cuda(gpu, non_blocking=True)
        xtarget = xtarget.cuda(gpu, non_blocking=True)
        uinput1 = uinput1.cuda(gpu, non_blocking=True)
        uinput2 = uinput2.cuda(gpu, non_blocking=True)

        with torch.no_grad():
            uoutput1 = model(uinput1)
            uoutput2 = model(uinput2)
            p = (torch.softmax(uoutput1, dim=1) + torch.softmax(uoutput2, dim=1)) / 2
            pt = p ** (1 / kwargs["temperature"])
            utarget = pt / pt.sum(dim=1, keepdim=True)
            utarget = utarget.detach()

        all_input = torch.cat([xinput, uinput1, uinput2], dim=0)
        all_target = torch.cat([xtarget, utarget, utarget], dim=0)
        l = np.random.beta(kwargs["alpha"], kwargs["alpha"])
        l = max(l, 1 - l)
        idx = torch.randperm(all_input.size(0))

        input_a, input_b = all_input, all_input[idx]
        target_a, target_b = all_target, all_target[idx]


        mixed_input = l * input_a + (1 - l) * input_b
        mixed_target = l * target_a + (1 - l) * target_b

        mixed_input = list(torch.split(mixed_input, batch_size))
        mixed_input = interleave(mixed_input, batch_size)

        logit = [model(mixed_input[0])]
        for input in mixed_input[1:]:
            logit.append(model(input))

        logit = interleave(logit, batch_size)

        xlogit = logit[0]
        ulogit = torch.cat(logit[1:], dim=0)

        target_soft = mixed_target[:batch_size]
        target_hard = torch.argmax(target_soft, dim=1)
        one_hot_tr = torch.from_numpy((np.zeros((xlogit.size(0),10))-1)).cuda().type(torch.cuda.FloatTensor)
        target_one_hot_tr = one_hot_tr.scatter_(1, target_hard.type(torch.cuda.LongTensor).view([-1,1]).data,1)
        infer_input_one_hot = torch.autograd.Variable(target_one_hot_tr)
        inference_output = inference_model(xlogit, infer_input_one_hot)

        loss3 = ((inference_output-1.0).pow(2).mean())
        Lx, Lu, lambda_u = criterion(
            xlogit,
            mixed_target[:batch_size],
            ulogit,
            mixed_target[batch_size:],
            epoch + batch_idx / kwargs["train_iteration"],
        )

        loss = Lx + loss3 + lambda_u * Lu
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_meter.update(loss.item())
        xloss_meter.update(Lx.item())
        uloss_meter.update(Lu.item())
        lambda_u_meter.update(lambda_u)
        adv_meter.update(loss3.item())
        tabulate_step_meter(batch_idx, kwargs["train_iteration"], 3, meter_list, logger)

    logger.info("MixMatch training summary:")
    tabulate_epoch_meter(time.time() - start, meter_list, logger)
    result = {m.name: m.total_avg for m in meter_list}

    return result


def linear_test(model, loader, criterion, logger):
    loss_meter = AverageMeter("loss")
    acc_meter = AverageMeter("acc")
    meter_list = [loss_meter, acc_meter]

    model.eval()
    gpu = next(model.parameters()).device
    start_time = time.time()
    for batch_idx, batch in enumerate(loader):
        data = batch["img"].cuda(gpu, non_blocking=True)
        target = batch["target"].cuda(gpu, non_blocking=True)
        with torch.no_grad():
            output = model(data)
        criterion.reduction = "mean"
        loss = criterion(output, target)

        loss_meter.update(loss.item())
        pred = output.argmax(dim=1, keepdim=True)
        truth = pred.view_as(target).eq(target)
        acc_meter.update((torch.sum(truth).float() / len(truth)).item())

        tabulate_step_meter(batch_idx, len(loader), 2, meter_list, logger)

    logger.info("Linear test summary:")
    tabulate_epoch_meter(time.time() - start_time, meter_list, logger)
    result = {m.name: m.total_avg for m in meter_list}

    return result


def poison_linear_record(model, loader, criterion):
    num_data = len(loader.dataset)
    target_record = Record("target", num_data)
    poison_record = Record("poison", num_data)
    origin_record = Record("origin", num_data)
    loss_record = Record("loss", num_data)
    feature_record = Record("feature", (num_data, model.backbone.feature_dim))
    record_list = [
        target_record,
        poison_record,
        origin_record,
        loss_record,
        feature_record,
    ]

    model.eval()
    gpu = next(model.parameters()).device
    for _, batch in enumerate(loader):
        data = batch["img"].cuda(gpu, non_blocking=True)
        target = batch["target"].cuda(gpu, non_blocking=True)
        with torch.no_grad():
            feature = model.backbone(data)
            output = model.linear(feature)
        criterion.reduction = "none"
        raw_loss = criterion(output, target)

        target_record.update(batch["target"])
        poison_record.update(batch["poison"])
        origin_record.update(batch["origin"])
        loss_record.update(raw_loss.cpu())
        feature_record.update(feature.cpu())

    return record_list

