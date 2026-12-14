from models.resnet import *
from utils.util import *
from data_loader import *
from config import get_arguments
from backdoor_loader import get_cifar10_backdoor_loader

seed = 1
torch.manual_seed(seed)
np.random.seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True

num_classes = 10
opt = get_arguments().parse_args()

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

def privacy_train(trainloader, model, inference_model, criterion, optimizer, epoch, use_cuda, num_batchs=1000):
    global best_acc

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    mtop1_a = AverageMeter()
    mtop5_a = AverageMeter()
    
    inference_model.train()
    model.eval()

    end = time.time()
    first_id = -1
    for batch_idx,((tr_input, tr_target) ,(te_input, te_target)) in trainloader:

        if first_id == -1:
            first_id = batch_idx
        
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
        
        mtop1, mtop5 =accuracy(pred_outputs.data, infer_input.data, topk=(1, 5))
        
        mtop1_a.update(mtop1.item(), model_input.size(0))
        mtop5_a.update(mtop5.item(), model_input.size(0))

        one_hot_tr = torch.from_numpy((np.zeros((infer_input.size(0),10))-1)).cuda().type(torch.cuda.FloatTensor)
        target_one_hot_tr = one_hot_tr.scatter_(1, infer_input.type(torch.cuda.LongTensor).view([-1,1]).data,1)

        infer_input_one_hot = torch.autograd.Variable(target_one_hot_tr)
        
        attack_model_input = pred_outputs#torch.cat((pred_outputs,infer_input_one_hot),1)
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

        if (batch_idx + 1) % 5==0:
            print  ('From inference model:({batch}/{size}) Data: {data:.3f}s | Batch: {bt:.3f}s | | Loss: {loss:.4f} | top1: {top1: .4f} '.format(
                    batch=batch_idx + 1 ,
                    size=25,
                    data=data_time.avg,
                    bt=batch_time.avg,
                    loss=losses.avg,
                    top1=top1.avg,
                    ))
        if batch_idx-first_id >= num_batchs:
            break

    return (losses.avg, top1.avg)


def train_step_finetuing(opt, train_loader, model_ascent, inference_model, optimizer, criterion, epoch, num_batchs=10000, alpha=0.9):
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    model_ascent.train()

    first_id = -1
    for idx, (img, target) in train_loader:
        if first_id == -1:
            first_id = idx
        if opt.cuda:
            img = img.cuda()
            target = target.cuda()

        output = model_ascent(img)
        target = target.reshape(-1)
    
        one_hot_tr = torch.from_numpy((np.zeros((output.size(0),10))-1)).cuda().type(torch.cuda.FloatTensor)
        target_one_hot_tr = one_hot_tr.scatter_(1, target.type(torch.cuda.LongTensor).view([-1,1]).data,1)
        infer_input_one_hot = torch.autograd.Variable(target_one_hot_tr)
        inference_output = inference_model(output, infer_input_one_hot)

        loss = criterion(output, target) + (alpha)*(((inference_output-1.0).pow(2).mean()))

        prec1, prec5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), img.size(0))
        top1.update(prec1.item(), img.size(0))
        top5.update(prec5.item(), img.size(0))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if idx - first_id >= num_batchs:
            break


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
        savedir = "./save0.9/{}/{}_poisonrate{}%_{}_from{}_to_{}_padding{}".format('advreg', opt.backdoor, opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel, opt.padding)
    else:
        savedir = "./save0.9/{}/{}_poisonrate{}%_padding{}".format('advreg', opt.backdoor, opt.inject_portion * 100, opt.padding)  

    if opt.backdoor == 'badnets':
        loaddir = "./save0.9/{}_poisonrate{}%_{}_from{}_to_{}".format(opt.backdoor, opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel)
    else:
        loaddir = "./save0.9/{}_poisonrate{}%".format(opt.backdoor, opt.inject_portion * 100)  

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
        path_isolation = "0.9{}_isolation{}%_examples_{}_poisonrate{}%.npy".format(opt.model_name, ratio * 100, opt.backdoor, opt.inject_portion * 100)
        path_other = "0.9{}_other{}%_examples_{}_poisonrate{}%.npy".format(opt.model_name, 100 - ratio * 100, opt.backdoor, opt.inject_portion * 100)
        
    else:
        path_isolation = "0.9{}_isolation{}%_examples_{}_poisonrate{}%_way{}_from{}_to_{}.npy".format(opt.model_name, ratio * 100, opt.backdoor, 
                                                                                            opt.inject_portion * 100, opt.badnetsway, opt.borilabel, opt.btarlabel)
        path_other = "0.9{}_other{}%_examples_{}_poisonrate{}%_way{}_from{}_to_{}.npy".format(opt.model_name, 100 - ratio * 100, opt.backdoor, 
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
        from badnets_dataloader_3 import get_cifar10_loader
        if opt.badnetsway == '1way':
            trigger = 1
        elif opt.badnetsway == '3way':
            trigger = 3
        else:
            trigger = -1
        poisoned_data, poisoned_data_loader, inftest_loader, test_clean_loader, test_bad_loader= get_cifar10_loader(batch_size = 128, poi_rate = opt.inject_portion, target_class = opt.btarlabel, source_class = opt.borilabel, trigger = trigger)

    else:
        from lc_dataloader_3 import get_cifar10_loader
        poisoned_data, poisoned_data_loader, inftest_loader, test_clean_loader, test_bad_loader= get_cifar10_loader(batch_size = 128, poi_rate = opt.inject_portion, target_class = 0)

    if opt.finetuning_ascent_model == True:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        inference_model = InferenceAttack_HZ(num_classes).to(device)
        private_train_criterion = nn.MSELoss()
        optimizer_mem = torch.optim.Adam(inference_model.parameters(), lr=0.00001)
        criterion_attack = nn.MSELoss()
        print('----------- Finetuning isolation model --------------')
        for epoch in range(0, opt.finetuning_epochs):
            learning_rate_finetuning(optimizer, epoch, opt)
            train_enum = enumerate(isolate_other_data_loader)
            train_private_enum = enumerate(zip(isolate_other_data_loader,inftest_loader))
            for i in range(35):# 35*128*5 = 22400
                if epoch > 3:
                    privacy_loss, privacy_acc = privacy_train(train_private_enum, model_ascent, inference_model, criterion_attack, optimizer_mem, epoch, True, 4)

                    train_step_finetuing(opt, train_enum, model_ascent, inference_model, optimizer, criterion, epoch, 4, 1)
                else:
                    train_step_finetuing(opt, train_enum, model_ascent, inference_model, optimizer, criterion, epoch, 170, 1)
                    break
                if  (i+1)%5 ==0:
                    train_private_enum = enumerate(zip(isolate_other_data_loader,inftest_loader))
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

def main():

    train(opt)

if (__name__ == '__main__'):
    main()