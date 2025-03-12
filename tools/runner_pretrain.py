import torch
import torch.nn as nn
import datetime
from tools import builder
from utils import misc, dist_utils
import time
from utils.logger import *
from utils.AverageMeter import AverageMeter

from sklearn.svm import LinearSVC
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import data_transforms
from pointnet2_ops import pointnet2_utils
from models.rscnn_ssn_siamese import RSCNN_SSN_SIAMESE
from PSF.test_flow import Model,get_betas,generate
from PSF.test_flow_object import Model_object,get_betas,generate_object
from models.paconv import PAConv
from datasets.FRGCLoader import FRGC_train_pair,synthetic_train
train_transforms = transforms.Compose(
    [
        # data_transforms.PointcloudScale(),
        data_transforms.PointcloudRotate(),
        # data_transforms.PointcloudRotatePerturbation(),
        # data_transforms.PointcloudTranslate(),
        # data_transforms.PointcloudJitter(),
        # data_transforms.PointcloudRandomInputDropout(),
        #data_transforms.PointcloudScaleAndTranslate(),
    ]
)

class Acc_Metric:
    def __init__(self, acc = 0.):
        if type(acc).__name__ == 'dict':
            self.acc = acc['acc']
        else:
            self.acc = acc

    def better_than(self, other):
        if self.acc > other.acc:
            return True
        else:
            return False

    def state_dict(self):
        _dict = dict()
        _dict['acc'] = self.acc
        return _dict

def pc_normalize(pc):
	# pc.shape[0] is the number of points
	# pc.shape[1] is the number of feature dimensions
	# first of 3 dimensions should be (x,y,z)
	centroid = torch.mean(pc[:,:,0:3], dim=1,keepdim=True)
	pc[:,:,0:3] = pc[:,:,0:3] - centroid
	dist,_ = torch.max(torch.sqrt(torch.sum(pc[:,:,0:3]**2, dim=2,keepdim=True)),dim=1,keepdim=True)
	pc[:,:,0:3] = pc[:,:,0:3] / dist
	return pc

def evaluate_svm(train_features, train_labels, test_features, test_labels):
    clf = LinearSVC()
    clf.fit(train_features, train_labels)
    pred = clf.predict(test_features)
    return np.sum(test_labels == pred) * 100. / pred.shape[0]

def run_net(args, config, train_writer=None, val_writer=None):
    logger = get_logger(args.log_name)
    # build dataset
    # (train_sampler, train_dataloader), (_, test_dataloader),= builder.dataset_builder(args, config.dataset.train), \
    #                                                         builder.dataset_builder(args, config.dataset.val)
    # (_, extra_train_dataloader)  = builder.dataset_builder(args, config.dataset.extra_train) if config.dataset.get('extra_train') else (None, None)
    # # build model
    train_dataset=synthetic_train(num_points=4096, root="/data/gaoziqi/data-free-FR/data",dataset=config.datasets, transforms=None, train=True)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.total_bs,
        shuffle=True,
        num_workers = 16,
        drop_last=False
    )
    #cls_num=train_dataset.get_cls_num()
    #config.model.cls_num=cls_num
    #print(1)
    # betas = get_betas(args.schedule_type, args.beta_start, args.beta_end, args.time_num)
    # gen_model=Model(args, betas, args.loss_type, args.model_mean_type, args.model_var_type)
    # gen_model = gen_model.cuda()
    # #print(1)
    # gen_model_object=Model_object(args, betas, args.loss_type, args.model_mean_type, args.model_var_type)
    # gen_model_object = gen_model_object.cuda()
    # #print(1)
    # IDNet=RSCNN_SSN_SIAMESE(num_classes=337, input_channels=0, relation_prior = 1, use_xyz = True,local=False)
    # IDNet=IDNet.cuda()
    # IDNet_object=IDNet.cuda()
    # #IDNet.load_state_dict(torch.load("/data1/gaoziqi/PSF-main/cls_ssn_iter_254_loss_0.075868_transformer.pth"))
    # IDNet=nn.DataParallel(IDNet)
    # IDNet.load_state_dict(torch.load("./cls_ssn_iter_254_loss_0.075868_transformer.pth"),strict=False)
    # #IDNet.eval()
    # #print(1)
    # for p in IDNet.parameters():
    #     p.requires_grad=False
    # IDNet_object=nn.DataParallel(IDNet_object)
    # IDNet_object.load_state_dict(torch.load("./recognition_pretrain_109_loss_0.039057.pth")['model_state'],strict=False)
    # IDNet_object.eval()
    # for p in IDNet_object.parameters():
    #     p.requires_grad=False
    # def _transform_(m):
    #     return nn.parallel.DataParallel(m)

    # #gen_model = gen_model.cuda()
    # #gen_model=_transform_(gen_model)
    
    # resumed_param = torch.load(args.gen_model_path)
    # state_dict = resumed_param['model_state']
    # state_dict={k.replace("module.",""):v for k,v in state_dict.items()}
    # gen_model.load_state_dict(state_dict)
    # gen_model=nn.DataParallel(gen_model)
    # gen_model.module.evals()
    # gen_model_object = gen_model_object.cuda()
    
    # resumed_param = torch.load(args.gen_model_object_path)
    # state_dict = resumed_param['model_state']
    # state_dict={k.replace("module.",""):v for k,v in state_dict.items()}
    # gen_model_object.load_state_dict(state_dict)
    # gen_model_object=_transform_(gen_model_object)
    # gen_model_object.module.evals()
    print(1)
    base_model = builder.model_builder(config.model)
    # if args.use_gpu:
    #     base_model.to(args.local_rank)
    #print(1)
    # misc.summary_parameters(base_model.module if isinstance(
    #     base_model, torch.nn.parallel.DistributedDataParallel) else base_model, logger)

    # from IPython import embed; embed()
    
    # parameter setting
    start_epoch = 0
    best_metrics = Acc_Metric(0.)
    metrics = Acc_Metric(0.)
    #print(1)
    time_sec_tot = 0.
    best_losses=10
    # resume ckpts
    if args.resume:
        start_epoch, best_metric = builder.resume_model(base_model, args, logger=logger)
        best_metrics = Acc_Metric(best_metric)
    elif args.start_ckpts is not None:
        builder.load_model(base_model, args.start_ckpts, logger=logger)
    #print(1)
    # DDP
    if args.distributed:
        # Sync BN
        if args.sync_bn:
            base_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(base_model)
            print_log('Using Synchronized BatchNorm ...', logger=logger)
        base_model = nn.parallel.DistributedDataParallel(base_model, device_ids=[args.local_rank % torch.cuda.device_count()], find_unused_parameters=True)
        print_log('Using Distributed Data parallel ...' , logger=logger)
    else:
        print_log('Using Data parallel ...' , logger=logger)
        base_model = nn.DataParallel(base_model).cuda()
    # optimizer & scheduler
    optimizer, scheduler = builder.build_opti_sche(base_model, config,logger=logger)
    
    if args.resume:
        builder.resume_optimizer(optimizer, args, logger=logger)

    # trainval
    # training
    # for p in gen_model.parameters():
    #     p.requires_grad=False
        
    # for p in gen_model_object.parameters():
    #     p.requires_grad=False
    base_model.zero_grad()
    for epoch in range(start_epoch, config.max_epoch + 1):
        if args.distributed:
            train_sampler.set_epoch(epoch)
        base_model.train()

        epoch_start_time = time.time()
        batch_start_time = time.time()
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter(['loss',"loss_recon"])
        # if 'BERT' in config.model.NAME:
        #     losses = AverageMeter(['Loss', 'L_moco', 'L_dvae', 'L_mixup'])
        # else:
        #     losses = AverageMeter(['Loss'])

        num_iter = 0

        base_model.train()  # set model to training mode
        n_batches = len(train_dataloader)
        for idx, (data,label) in enumerate(train_dataloader):
            num_iter += 1
            n_itr = epoch * n_batches + idx
            
            data_time.update(time.time() - batch_start_time)
            npoints = config.dataset.train.others.npoints
            dataset_name = config.dataset.train._base_.NAME
            if dataset_name == 'ShapeNet':
                points = data.cuda()
                #points_object=data_object.cuda()
            elif dataset_name == 'ModelNet':
                points_real = data[0].cuda()
                points_real = misc.fps(points_real, npoints)   
            else:
                raise NotImplementedError(f'Train phase do not support {dataset_name}')
        #     id_features=IDNet(points_real)
        #     id_features_object=IDNet_object(points_object)
        # # with torch.no_grad():
        # #     for k in range(2):
        # #        num_iter += 1
        # #     np.savetxt("obj1.txt",points_object[0].cpu().detach().numpy())
        #     points,m=generate(gen_model,data.shape[0],npoints,id_features)
            
        #     #   print(points)
        #     #print(points.size())
        #     #points_fusion=pc_normalize(points_fusion)
        #     #points_fusion=points_fusion.cuda()
        #     points=pc_normalize(points).cuda()
        #     object_points=generate_object(gen_model_object,data.shape[0],npoints,id_features_object)
        #     #np.savetxt("obj2.txt",object_points[0].cpu().detach().numpy())
        #     object_points=pc_normalize(object_points).cuda()
            #np.savetxt("pc.txt",object_points[0].cpu().detach().numpy())
            #points=torch.cat([object_points,points],dim=0)
            #label=torch.cat([torch.zeros(data.shape[0]),torch.ones(data.shape[0])],dim=0)
            #label=label.type(torch.LongTensor)
            label=label.cuda()
            #label=label.view(-1)
            #print(label)
            #img=img.cuda()
            points = train_transforms(points)
            #print(len(text))
            loss = base_model(points,label)
            # corr_loss=0.0
            # for m in base_model.module.ACT_encoder.named_modules():
            #         if isinstance(m[-1], PAConv):
            #             #print(m[-1])
            #             kernel_matrice, kernel_matrice2, output_dim, m_dim = m[-1].weightbank,m[-1].weightbank2, m[-1].output_dim, m[-1].m
            #             new_kernel_matrice = kernel_matrice.view(-1, m_dim, output_dim).permute(1, 0, 2).reshape(m_dim, -1)
            #             new_kernel_matrice2 = kernel_matrice2.view(-1, m_dim, output_dim).permute(1, 0, 2).reshape(m_dim, -1)
            #             cost_matrice = torch.matmul(new_kernel_matrice, new_kernel_matrice.T) / torch.matmul(
            #                 torch.sqrt(torch.sum(new_kernel_matrice ** 2, dim=-1, keepdim=True)),
            #                 torch.sqrt(torch.sum(new_kernel_matrice.T ** 2, dim=0, keepdim=True)))
            #             corr_loss += torch.sum(torch.triu(cost_matrice, diagonal=1) ** 2)
            #             cost_matrice = torch.matmul(new_kernel_matrice2, new_kernel_matrice2.T) / torch.matmul(
            #                 torch.sqrt(torch.sum(new_kernel_matrice2 ** 2, dim=-1, keepdim=True)),
            #                 torch.sqrt(torch.sum(new_kernel_matrice2.T ** 2, dim=0, keepdim=True)))
            #             corr_loss += torch.sum(torch.triu(cost_matrice, diagonal=1) ** 2)
            #             cost_matrice = torch.matmul(new_kernel_matrice, new_kernel_matrice2.T) / torch.matmul(
            #                 torch.sqrt(torch.sum(new_kernel_matrice ** 2, dim=-1, keepdim=True)),
            #                 torch.sqrt(torch.sum(new_kernel_matrice2.T ** 2, dim=0, keepdim=True)))
            #             corr_loss += torch.sum(torch.triu(cost_matrice  , diagonal=1) ** 2)
            if isinstance(loss, tuple):
                loss_1, loss_2 = loss[0], loss[1]#,corr_loss#, loss[2]
                loss = loss_1*100+ loss_2*0.01#+loss_3#+loss_4
            else:
                loss_1=loss
            try:
                loss.backward()
                # print("Using one GPU")
            except:
                loss = loss.mean()
                loss.backward()
                # print("Using multi GPUs")
            torch.nn.utils.clip_grad_norm_(base_model.parameters(),max_norm=1.0)
            # forward
            if num_iter == config.step_per_update:
                num_iter = 0
                optimizer.step()
                base_model.zero_grad()

            if args.distributed:
                if loss_1 is not None:
                    loss_1 = dist_utils.reduce_tensor(loss_1, args)
                    loss_2 = dist_utils.reduce_tensor(loss_2, args)
                    loss_3 = dist_utils.reduce_tensor(loss_3, args)
                    losses.update([loss.item(), loss_1.item(), loss_2.item(), loss_3.item()])
                else:
                    loss = dist_utils.reduce_tensor(loss, args)
                    losses.update([loss.item()])
            else:
                if loss_1 is not None:
                    losses.update([loss.item(), loss_1.item()])
                else:
                    losses.update([loss.item()])


            if args.distributed:
                torch.cuda.synchronize()


            if train_writer is not None:
                train_writer.add_scalar('Loss/Batch/Loss', loss.item(), n_itr)
                train_writer.add_scalar('Loss/Batch/LR', optimizer.param_groups[0]['lr'], n_itr)
                if loss_1 is not None:
                    train_writer.add_scalar('Loss/Batch/Loss_moco', loss_1.item(), n_itr)
                    #train_writer.add_scalar('Loss/Batch/Loss_dvae', loss_2.item(), n_itr)
                    #train_writer.add_scalar('Loss/Batch/Loss_cutmix', loss_3.item(), n_itr)


            batch_time.update(time.time() - batch_start_time)
            batch_start_time = time.time()

            if idx % 40 == 0:
            # if idx % 5 == 0: # for debug
                print_log('[Epoch %d/%d][Batch %d/%d] BatchTime = %.3f (s) DataTime = %.3f (s) [Losses] = %s lr = %.6f' %
                            (epoch, config.max_epoch, idx + 1, n_batches, batch_time.val(), data_time.val(),
                            ['%.8f' % l for l in losses.val()], optimizer.param_groups[0]['lr']), logger=logger)
        if isinstance(scheduler, list):
            for item in scheduler:
                item.step(epoch)
        else:
            scheduler.step(epoch)
        epoch_end_time = time.time()

        if train_writer is not None:
            train_writer.add_scalar('Loss/Epoch/Loss_1', losses.avg(0), epoch)
        
        # recording time
        epoch_time = epoch_end_time - epoch_start_time
        time_sec_tot += epoch_time
        time_sec_avg = time_sec_tot / (
            epoch - start_epoch + 1)
        eta_sec = time_sec_avg * (config.max_epoch - epoch)
        eta_str = str(datetime.timedelta(seconds=int(eta_sec)))

        print_log('[Training] EPOCH: %d ETA : %s EpochTime : %.3f (s) Losses = %s lr = %.6f' %
            (epoch, eta_str, epoch_time, ['%.4f' % l for l in losses.avg()], optimizer.param_groups[0]['lr']), logger=logger)
        avg_losses=losses.avg()[0]
        if avg_losses<best_losses:
                best_losses =avg_losses
                builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, f'ckpt-best', args, logger = logger)
        builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, 'ckpt-last', args, logger=logger)
        if epoch % 25 ==0 and epoch >=0:
            builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, f'ckpt-epoch-{epoch:03d}', args,
                                    logger=logger)
        if (config.max_epoch - epoch) < 3:
            builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, f'ckpt-epoch-{epoch:03d}', args, logger=logger)
    if train_writer is not None:
        train_writer.close()
    if val_writer is not None:
        val_writer.close()

def validate(base_model, extra_train_dataloader, test_dataloader, epoch, val_writer, args, config, logger=None):
    print_log(f"[VALIDATION] Start validating epoch {epoch}", logger=logger)
    base_model.eval()  # set model to eval mode

    test_features = []
    test_label = []

    train_features = []
    train_label = []
    npoints = config.dataset.train.others.npoints
    with torch.no_grad():
        for idx, (taxonomy_ids, model_ids, data) in enumerate(extra_train_dataloader):
            points = data[0].cuda()
            label = data[1].cuda()

            points = misc.fps(points, npoints)

            assert points.size(1) == npoints
            feature = base_model(points, noaug=True)
            target = label.view(-1)

            train_features.append(feature.detach())
            train_label.append(target.detach())

        for idx, (taxonomy_ids, model_ids, data) in enumerate(test_dataloader):
            points = data[0].cuda()
            label = data[1].cuda()

            points = misc.fps(points, npoints)
            assert points.size(1) == npoints
            feature = base_model(points, noaug=True)
            target = label.view(-1)

            test_features.append(feature.detach())
            test_label.append(target.detach())


        train_features = torch.cat(train_features, dim=0)
        train_label = torch.cat(train_label, dim=0)
        test_features = torch.cat(test_features, dim=0)
        test_label = torch.cat(test_label, dim=0)

        if args.distributed:
            train_features = dist_utils.gather_tensor(train_features, args)
            train_label = dist_utils.gather_tensor(train_label, args)
            test_features = dist_utils.gather_tensor(test_features, args)
            test_label = dist_utils.gather_tensor(test_label, args)

        svm_acc = evaluate_svm(train_features.data.cpu().numpy(), train_label.data.cpu().numpy(), test_features.data.cpu().numpy(), test_label.data.cpu().numpy())

        print_log('[Validation] EPOCH: %d  acc = %.4f' % (epoch, svm_acc), logger=logger)

        if args.distributed:
            torch.cuda.synchronize()

    # Add testing results to TensorBoard
    if val_writer is not None:
        val_writer.add_scalar('Metric/ACC', svm_acc, epoch)

    return Acc_Metric(svm_acc)


def test_net():
    pass