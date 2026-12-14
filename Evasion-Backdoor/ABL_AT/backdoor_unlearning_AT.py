from models.resnet import *
from utils.util import *
from data_loader import *
from config import get_arguments
from poi_dataloader import get_cifar10_loader
from backdoor_loader import get_cifar10_backdoor_loader

learning_rate = 0.1
epsilon = 0.0314
k = 7
alpha = 0.00784

seed = 2
torch.manual_seed(seed)
np.random.seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True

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


def train_step_finetuing(opt, train_loader, model_ascent, optimizer, criterion, epoch):
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    top1adv = AverageMeter()
    top5adv = AverageMeter()
    
    adversary = LinfPGDAttack(model_ascent)
    if opt.Defense == 'AT':
        adversary = LinfPGDAttack(model_ascent)
    elif opt.Defense == 'TRADES':
        adversary = TRADESAttack(model_ascent)
    elif opt.Defense == 'MART':
        adversary = MARTAttack(model_ascent)

    model_ascent.train()

    for idx, (img, target) in enumerate(train_loader, start=1):
        if opt.cuda:
            img = img.cuda()
            target = target.cuda()

        output = model_ascent(img)
        target = target.reshape(-1)
    
        adv_img = adversary.perturb(img, target)
        adv_output = model_ascent(adv_img)
        
        batch_size = opt.batch_size
        
        if opt.Defense == 'AT':
            loss = criterion(adv_output, target)

        elif opt.Defense == 'TRADES':
            loss1 = criterion(output, target)
            loss2 = (1.0 / batch_size) * F.kl_div(F.log_softmax(adv_output, dim=1), F.softmax(output, dim=1), reduction = 'sum')
            loss = loss1 + beta * loss2

        elif opt.Defense == 'MART':
            adv_probs = F.softmax(adv_output, dim=1)
            tmp1 = torch.argsort(adv_probs, dim=1)[:, -2:]
            new_y = torch.where(tmp1[:, -1] == target, tmp1[:, -2], tmp1[:, -1])
            loss1 = criterion(adv_output, target) + F.nll_loss(torch.log(1.0001 - adv_probs + 1e-12), new_y)

            nat_probs = F.softmax(output, dim=1)
            true_probs = torch.gather(nat_probs, 1, (target.unsqueeze(1)).long()).squeeze()

            loss2 = (1.0 / batch_size) * torch.sum(
                torch.sum(F.kl_div(torch.log(adv_probs + 1e-12), nat_probs, reduction='none'), dim=1) * (1.0000001 - true_probs))
            
            loss = loss1 + beta_2 * loss2

        elif opt.Defense == 'none':
            loss = criterion(output, target)

        prec1, prec5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), img.size(0))
        top1.update(prec1.item(), img.size(0))
        top5.update(prec5.item(), img.size(0))
        
        prec1adv, prec5adv = accuracy(adv_output, target, topk=(1, 5))
        top1adv.update(prec1adv.item(), img.size(0))
        top5adv.update(prec5adv.item(), img.size(0))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


        if idx % opt.print_freq == 0:
            print("Under this is accuracy for clean examples")
            print('Epoch[{0}]:[{1:03}/{2:03}] '
                  'loss:{losses.val:.4f}({losses.avg:.4f})  '
                  'prec@1:{top1.val:.2f}({top1.avg:.2f})  '
                  'prec@5:{top5.val:.2f}({top5.avg:.2f})'.format(epoch, idx, len(train_loader), losses=losses, top1=top1, top5=top5))

        
        if idx % opt.print_freq == 0:
            print("Under this is accuracy for adversial examples")
            print('Epoch[{0}]:[{1:03}/{2:03}] '
                  'loss:{losses.val:.4f}({losses.avg:.4f})  '
                  'prec@1:{top1.val:.2f}({top1.avg:.2f})  '
                  'prec@5:{top5.val:.2f}({top5.avg:.2f})'.format(epoch, idx, len(train_loader), losses=losses, top1=top1adv, top5=top5adv))


def train_step_unlearning(opt, train_loader, model_ascent, optimizer, criterion, epoch):
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model_ascent.train()

    for idx, (img, target) in enumerate(train_loader, start=1):
        if opt.cuda:
            img = img.cuda()
            target = target.cuda()

        output = model_ascent(img)
        target = target.reshape(-1)

        loss = criterion(output, target)

        prec1, prec5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), img.size(0))
        top1.update(prec1.item(), img.size(0))
        top5.update(prec5.item(), img.size(0))

        optimizer.zero_grad()
        (-loss).backward()  # Gradient ascent training
        optimizer.step()

        if idx % opt.print_freq == 0:
            print('Epoch[{0}]:[{1:03}/{2:03}] '
                  'loss:{losses.val:.4f}({losses.avg:.4f})  '
                  'prec@1:{top1.val:.2f}({top1.avg:.2f})  '
                  'prec@5:{top5.val:.2f}({top5.avg:.2f})'.format(epoch, idx, len(train_loader), losses=losses, top1=top1, top5=top5))


def test(opt, test_clean_loader, test_bad_loader, model_ascent, criterion, epoch, savedir):
    test_process = []
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model_ascent.eval()

    for idx, (img, target) in enumerate(test_clean_loader, start=1):
        if opt.cuda:
            img = img.cuda()
            target = target.cuda()

        with torch.no_grad():
            output = model_ascent(img)
            loss = criterion(output, target)

        prec1, prec5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), img.size(0))
        top1.update(prec1.item(), img.size(0))
        top5.update(prec5.item(), img.size(0))

    acc_clean = [top1.avg, top5.avg, losses.avg]

    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    for idx, (img, target) in enumerate(test_bad_loader, start=1):
        if opt.cuda:
            img = img.cuda()
            target = target.cuda()

        with torch.no_grad():
            output = model_ascent(img)
            loss = criterion(output, target)

        prec1, prec5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), img.size(0))
        top1.update(prec1.item(), img.size(0))
        top5.update(prec5.item(), img.size(0))

    acc_bd = [top1.avg, top5.avg, losses.avg]

    print('[Clean] Prec@1: {:.2f}, Loss: {:.4f}'.format(acc_clean[0], acc_clean[2]))
    print('[Bad] Prec@1: {:.2f}, Loss: {:.4f}'.format(acc_bd[0], acc_bd[2]))


    log_root = savedir + '/ABL_unlearning.csv'
    test_process.append(
        (epoch, acc_clean[0], acc_bd[0], acc_clean[2], acc_bd[2]))
    df = pd.DataFrame(test_process, columns=("Epoch", "Test_clean_acc", "Test_bad_acc",
                                             "Test_clean_loss", "Test_bad_loss"))
    df.to_csv(log_root, mode='a', index=False, encoding='utf-8')

    return acc_clean, acc_bd


def train(opt):

    print('----------- Network Initialization --------------')

    if opt.backdoor == 'badnets':
        savedir = "./save/{}/{}_poisonrate{}%_{}_from{}_to_{}_padding{}_nofinetuning".format(opt.Defense, opt.backdoor, opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel, opt.padding)
    else:
        savedir = "./save/{}/{}_poisonrate{}%_padding{}_nofinetuning".format(opt.Defense, opt.backdoor, opt.inject_portion * 100, opt.padding)  

    if opt.backdoor == 'badnets':
        loaddir = "./save/{}_poisonrate{}%_{}_from{}_to_{}".format(opt.backdoor, opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel)
    else:
        loaddir = "./save/{}_poisonrate{}%".format(opt.backdoor, opt.inject_portion * 100)  

    if not os.path.exists(savedir):
        os.makedirs(savedir)
    
    model_ascent = ResNet18(num_classes=opt.num_class)
    model_path = os.path.join(loaddir, 'Resnet18-isolation_19.pth')

    print('Loading Model from {}'.format(model_path))

    model_ascent.load_state_dict(torch.load(model_path))

    model_ascent.to(opt.device)
    print('Finish loading ascent model...')

    optimizer = torch.optim.SGD(model_ascent.parameters(),
                                lr=opt.lr,
                                momentum=opt.momentum,
                                weight_decay=opt.weight_decay,
                                nesterov=True)

    if opt.cuda:
        criterion = nn.CrossEntropyLoss().cuda()
    else:
        criterion = nn.CrossEntropyLoss()

    if(opt.backdoor == 'badnets') and (opt.borilabel == -1):
        ratio = opt.inject_portion * 0.1

    else:
        ratio = opt.inject_portion * 0.01
    

    print('----------- Data Initialization --------------')

    if opt.backdoor == 'lc':
        path_isolation = "{}_isolation{}%_examples_{}_poisonrate{}%.npy".format(opt.model_name, ratio * 100, opt.backdoor, opt.inject_portion * 100)
        path_other = "{}_other{}%_examples_{}_poisonrate{}%.npy".format(opt.model_name, 100 - ratio * 100, opt.backdoor, opt.inject_portion * 100)
        

    else:
        path_isolation = "{}_isolation{}%_examples_{}_poisonrate{}%_way{}_from{}_to_{}.npy".format(opt.model_name, ratio * 100, opt.backdoor, 
                                                                                            opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel)
        path_other = "{}_other{}%_examples_{}_poisonrate{}%_way{}_from{}_to_{}.npy".format(opt.model_name, 100 - ratio * 100, opt.backdoor, 
                                                                                            opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel)
    
    data_path_isolation = os.path.join(opt.isolate_data_root, path_isolation)
    data_path_other = os.path.join(opt.isolate_data_root, path_other)


    tf_compose_finetuning = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=opt.padding),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        Cutout(1, 3)
    ])

    tf_compose_unlearning = transforms.Compose([
        transforms.ToTensor()
    ])

    isolate_poisoned_data = np.load(data_path_isolation, allow_pickle=True)
    poisoned_data_tf = Dataset_npy(full_dataset=isolate_poisoned_data, transform=tf_compose_unlearning)
    isolate_poisoned_data_loader = DataLoader(dataset=poisoned_data_tf,
                                      batch_size=opt.batch_size,
                                      shuffle=True,
                                      )

    isolate_other_data = np.load(data_path_other, allow_pickle=True)
    isolate_other_data_tf = Dataset_npy(full_dataset=isolate_other_data, transform=tf_compose_finetuning)
    isolate_other_data_loader = DataLoader(dataset=isolate_other_data_tf,
                                              batch_size=opt.batch_size,
                                              shuffle=True,
                                              )

    if opt.backdoor == 'badnets':
        from poi_dataloader import get_cifar10_loader
        if opt.badnetsway == '1way':
            poisoned_data, poisoned_data_loader, test_clean_loader = get_cifar10_loader(batch_size = 100, poi_rate = opt.inject_portion, 
                                                                                        target_class = opt.btarlabel, source_class = opt.borilabel, trigger=1)
        elif opt.badnetsway == '3way':
            poisoned_data, poisoned_data_loader, test_clean_loader = get_cifar10_loader(batch_size = 100, poi_rate = opt.inject_portion, 
                                                                                        target_class = opt.btarlabel, source_class = opt.borilabel, trigger=3)
        else:
            poisoned_data, poisoned_data_loader, test_clean_loader = get_cifar10_loader(batch_size = 100, poi_rate = opt.inject_portion, 
                                                                                        target_class = opt.btarlabel, source_class = opt.borilabel, trigger=-1)

    else:
        from LC_dataloader import get_cifar10_loader
        poisoned_data, poisoned_data_loader, test_clean_loader = get_cifar10_loader(batch_size = 100, poi_rate = opt.inject_portion, target_class = 0)
    
    if opt.borilabel == -1:
        bmethod = 'all'
    else:
        bmethod = 'one'

    if opt.backdoor == 'badnets':
        test_bad_loader = get_cifar10_backdoor_loader(batch_size = 100, target_class = opt.btarlabel, source_class=opt.borilabel, badnets = opt.badnetsway, lc = False, method=bmethod)
    else:
        test_bad_loader = get_cifar10_backdoor_loader(batch_size = 100, target_class = opt.btarlabel, badnets = 'none', lc = True)


    if opt.finetuning_ascent_model == True:
        print('----------- Finetuning isolation model --------------')
        for epoch in range(0, opt.finetuning_epochs):
            learning_rate_finetuning(optimizer, epoch, opt)
            train_step_finetuing(opt, isolate_other_data_loader, model_ascent, optimizer, criterion,
                             epoch + 1)
            test(opt, test_clean_loader, test_bad_loader, model_ascent, criterion, epoch + 1, savedir)
            model_name = "Resnet18-unlearning_{}.pth".format(epoch)
            torch.save(model_ascent.state_dict(), os.path.join(savedir, model_name))

    print('----------- Model unlearning --------------')
    for epoch in range(0, opt.unlearning_epochs):
        learning_rate_unlearning(optimizer, epoch, opt)

        if epoch == 0:

            test(opt, test_clean_loader, test_bad_loader, model_ascent, criterion, epoch, savedir)
        else:
            train_step_unlearning(opt, isolate_poisoned_data_loader, model_ascent, optimizer, criterion, epoch + 1)

        print('testing the ascended model......')
        acc_clean, acc_bad = test(opt, test_clean_loader, test_bad_loader, model_ascent, criterion, epoch + 1, savedir)
        model_name = "Resnet18-unlearning_{}.pth".format(epoch + opt.finetuning_epochs)
        torch.save(model_ascent.state_dict(), os.path.join(savedir, model_name))
    torch.save(model_ascent.state_dict(), './save/Resnet18-unlearning_last_{}.pth'.format(opt.Defense))

def learning_rate_finetuning(optimizer, epoch, opt):
    if epoch < 40:
        lr = opt.lr_finetuning_init
    elif epoch < 60:
        lr = 0.01
    else:
        lr = 0.001
    print('epoch: {}  lr: {:.4f}'.format(epoch, lr))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def learning_rate_unlearning(optimizer, epoch, opt):
    if epoch < opt.unlearning_epochs:
        lr = 0.0005
    else:
        lr = 0.0001
    print('epoch: {}  lr: {:.4f}'.format(epoch, lr))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def save_checkpoint(state, epoch, is_best, opt):
    if is_best:
        filepath = os.path.join(opt.unlearning_root, opt.model_name + r'-unlearning_epochs{}.tar'.format(epoch))
        torch.save(state, filepath)
    print('[info] Finish saving the model')

def main():

    opt = get_arguments().parse_args()
    train(opt)

if (__name__ == '__main__'):
    main()