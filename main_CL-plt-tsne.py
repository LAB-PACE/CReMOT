import time,re,os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
import numpy as np
from tqdm import tqdm
import random
import scipy
from copy import deepcopy
from plt_tsne import *
from src_ks_ot.utils import *
from src_ks_ot.dataloader import *
from src_ks_ot.trainer import *
from src_ks_ot.model import *
from src_ks_ot.config import *
from collections import defaultdict

import time,re
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np

original_mask = None

def main_cl(params,log_name,score_name):
    # ===========================================================================
    # Using Fixed Random Seed
    if params.seed: # 固定随机种子 
        random.seed(params.seed)
        np.random.seed(params.seed)
        torch.manual_seed(params.seed)
        torch.cuda.manual_seed(params.seed)
        torch.backends.cudnn.deterministic = True
        
    # Initialize Experiment
    logger = init_experiment(params, logger_filename=log_name) # 保存日志
    logger.info(params.__dict__) # 打印当前配置

    #创建一个txt存放每一轮的分数
    file_path = os.path.join(params.dump_path,score_name)
    result_file = open(file_path,"w",encoding="utf8")

    # Set domain name
    domain_name = os.path.basename(params.data_path[0]) # 数据集名字
    if domain_name=='':
        # Remove the final char '\' in the path
        domain_name = os.path.basename(params.data_path[0][:-1])

    # Generate Dataloader 
    ner_dataloader = NER_dataloader(data_path=params.data_path,
                                    domain_name=domain_name,
                                    batch_size=params.batch_size, 
                                    entity_list=params.entity_list,
                                    n_samples=params.n_samples,
                                    is_filter_O=params.is_filter_O,
                                    schema=params.schema,
                                    is_load_disjoin_train=params.is_load_disjoin_train)

    label_list = ner_dataloader.label_list # 标签列表
    entity_list = ner_dataloader.entity_list # 实体列表
    num_classes_all = len(ner_dataloader.entity_list) # 实体/类别 数量
    pad_token_id = ner_dataloader.auto_tokenizer.pad_token_id # 填充token 对应的id = 0
    class_per_entity = len(params.schema)-1 # 2  每个实体对应的label 数量 B- I-
    
    # Initialize the model for the first group of classes
    if params.model_name in ['bert-base-cased','roberta-base','bert-base-chinese']:
        # BERT-based NER Tagger
        model = BertTagger(output_dim=(1+class_per_entity*params.nb_class_fg), params=params)
    else:
        raise Exception('model name %s is invalid'%params.model_name)

    model.cuda()
    trainer = BaseTrainer(params, model, label_list)
    trainer.pad_token_id = pad_token_id # 填充token 的id=0

    # ===========================================================================
    # Start training
    total_iter = int((num_classes_all-params.nb_class_fg)/params.nb_class_pg)+1 # 任务或step的数量
    assert (num_classes_all-params.nb_class_fg)%params.nb_class_pg==0, "Invalid class number!"

    trainer.inital_nb_classes = 1+class_per_entity*params.nb_class_fg
    trainer.nb_classes = num_classes_all*class_per_entity + 1
    trainer.classes = []

    for iteration in range(total_iter): # 遍历每个任务
    # for iteration in range(2): # 遍历每个任务
        logger.info("=========================================================")   
        logger.info("Beggin training the %d-th iter (total %d iters)"%(iteration+1, 
                                                                        total_iter))     
        logger.info("=========================================================")
        
        best_model_ckpt_name = "best_finetune_domain_%s_iteration_%d.pth"%(
                                domain_name, 
                                iteration) # 当前数据集 各个任务上 最好的模型名字 (基于当前任务的开发集进行选择)
        best_model_ckpt_path = os.path.join(
            params.dump_path, 
            best_model_ckpt_name
        ) # ./experiments/exp_name/exp_id/best_model_ckpt_name

        if params.is_load_common_first_model: # True
            # 相同setting下 base model 只需要训练一次，其余直接加载 
            common_first_model_ckpt_name = "best_finetune_domain_%s_iteration_%d_fg_%d.pth"%(
                                    domain_name, 
                                    iteration,
                                    params.nb_class_fg)
            common_first_model_ckpth_path = os.path.join(
                os.path.dirname(os.path.dirname(params.dump_path)),
                common_first_model_ckpt_name
            ) 

        # Initialize a new model
        if params.is_from_scratch or iteration == 0:
            # Initialize the model for the first group of classes
            if params.model_name in ['bert-base-cased','roberta-base','bert-base-chinese']:
                # BERT-based NER Tagger 输出层动态变化
                model = BertTagger(output_dim=(1+class_per_entity*(params.nb_class_fg+iteration*params.nb_class_pg)), params=params)
            else:
                raise Exception('model name %s is invalid'%params.model_name)
            trainer.model = model
            trainer.model.cuda()

            trainer.refer_model = None
            hidden_dim = trainer.model.classifier.hidden_dim # 768
            output_dim = trainer.model.classifier.output_dim # curr_entity*2 + 1 动态变化
            logger.info("hidden_dim=%d, output_dim=%d"%(hidden_dim,output_dim))

        # Update the architecture of the classifier
        elif iteration == 1:
            trainer.refer_model = deepcopy(trainer.model) # old model
            trainer.refer_model.eval()
            # Change model classifier
            hidden_dim = trainer.model.classifier.hidden_dim
            output_dim = trainer.model.classifier.output_dim
            logger.info("hidden_dim=%d, old_output_dim=%d, new_output_dim=%d"%(
                                        hidden_dim,
                                        output_dim,
                                        class_per_entity*params.nb_class_pg))
            new_fc = SplitCosineLinear(hidden_dim, output_dim, class_per_entity*params.nb_class_pg)

            new_fc.fc0.weight.data = trainer.model.classifier.weight.data[:1] # for O class
            new_fc.fc1.weight.data = trainer.model.classifier.weight.data[1:] # for old class
            new_fc.sigma.data = trainer.model.classifier.sigma.data

            trainer.model.classifier = new_fc
            trainer.model.cuda()

        else:
            trainer.refer_model = deepcopy(trainer.model) # old model
            trainer.refer_model.eval()
            # Change model classifier
            hidden_dim = trainer.model.classifier.hidden_dim
            output_dim1 = trainer.model.classifier.fc1.output_dim
            output_dim2 = trainer.model.classifier.fc2.output_dim
            logger.info("hidden_dim=%d, old_output_dim=%d, new_output_dim=%d"%(
                                                            hidden_dim,
                                                            1+output_dim1+output_dim2,
                                                            class_per_entity*params.nb_class_pg))                                                
            new_fc = SplitCosineLinear(hidden_dim, 1+output_dim1+output_dim2, class_per_entity*params.nb_class_pg)

            new_fc.fc0.weight.data = trainer.model.classifier.fc0.weight.data # for O classes
            new_fc.fc1.weight.data[:output_dim1] = trainer.model.classifier.fc1.weight.data
            new_fc.fc1.weight.data[output_dim1:] = trainer.model.classifier.fc2.weight.data
            new_fc.sigma.data = trainer.model.classifier.sigma.data

            trainer.model.classifier = new_fc
            trainer.model.cuda()

        # Update entity list and label list
        if iteration==0:
            new_entity_list = ner_dataloader.entity_list[:params.nb_class_fg] # 当前任务的实体集合
            all_seen_entity_list = ner_dataloader.entity_list[:params.nb_class_fg] # 截至当前任务的实体集合
        else:
            new_entity_list = ner_dataloader.entity_list[\
                                params.nb_class_fg+(iteration-1)*params.nb_class_pg
                                :params.nb_class_fg+iteration*params.nb_class_pg] # 当前任务的实体集合
            all_seen_entity_list = ner_dataloader.entity_list[\
                                :params.nb_class_fg+iteration*params.nb_class_pg] # 截至当前任务的实体集合

        num_classes_new = 1+class_per_entity*len(all_seen_entity_list) # 截至当前任务的标签数量

        if iteration>0:
            num_classes_old = num_classes_new - class_per_entity*len(new_entity_list) #旧任务的标签数量
            trainer.old_classes = num_classes_old
            trainer.nb_new_classes = class_per_entity*len(new_entity_list) 
            trainer.nb_current_classes = num_classes_new
            trainer.classes.append(trainer.nb_new_classes)
        else:
            num_classes_old = 0 #第一个任务 旧标签数量为0
            trainer.old_classes = num_classes_old
            trainer.nb_new_classes = class_per_entity*len(new_entity_list) + 1
            trainer.nb_current_classes = num_classes_new
            trainer.classes.append(trainer.nb_new_classes)


        new_classes_list = list(range(num_classes_old,num_classes_new)) # 当前任务的标签集合
        logger.info("All seen entity types = %s"%str(all_seen_entity_list))
        logger.info("New entity types = %s"%str(new_entity_list))
        
        # Prepare data 当前任务下的训练集 和 开发集
        if iteration == 0:
            dataloader_train, dataloader_dev = ner_dataloader.get_dataloader(
                                                                first_N_classes=-1,
                                                                # first_N_classes=len(all_seen_entity_list),
                                                                select_entity_list=new_entity_list,
                                                                phase=['train','dev'],
                                                                is_filter_O=params.is_filter_O,
                                                                reserved_ratio=params.reserved_ratio,
                                                                is_dynamic_dict=params.is_dynamic_dict,
                                                                iteration=iteration)
        else:
            dataloader_train, dataloader_dev = ner_dataloader.get_dataloader(
                                                                first_N_classes=-1,
                                                                # first_N_classes=len(all_seen_entity_list),
                                                                select_entity_list=new_entity_list,
                                                                phase=['train','dev'],
                                                                is_filter_O=params.is_filter_O,
                                                                reserved_ratio=params.reserved_ratio,
                                                                is_dynamic_dict=params.is_dynamic_dict,
                                                                iteration=iteration,
                                                                trainer=trainer)
        all_train_data.append(dataloader_train)
        # for debug 截至当前任务的开发集和测试集
        dataloader_dev_cumul, dataloader_test_cumul = ner_dataloader.get_dataloader(
                                                            first_N_classes=len(all_seen_entity_list),
                                                            select_entity_list=[],
                                                            phase=['dev','test'],
                                                            is_filter_O=False,
                                                            iteration=iteration,
                                                            trainer=trainer)
        # all_test_data.append(dataloader_test_cumul)
        

        if iteration==0: # 第一个任务
            # build scheduler and optimizer
            trainer.optimizer = torch.optim.SGD(trainer.model.parameters(),
                                            lr=trainer.lr,
                                            momentum=trainer.mu,
                                            weight_decay=trainer.weight_decay)

            trainer.scheduler = torch.optim.lr_scheduler.MultiStepLR(trainer.optimizer,
                                                                milestones=eval(params.schedule),
                                                                gamma=params.gamma)  

        else:
            # iteration>0
            # Update optimizer and scheduler: Fix the embedding of old classes
            if params.is_fix_trained_classifier: # 固定已经训练好的分类器
                # if fix the O classifier
                if params.is_unfix_O_classifier: # False
                    ignored_params = list(map(id, trainer.model.classifier.fc1.parameters()))
                    base_params = filter(lambda p: id(p) not in ignored_params, \
                                trainer.model.parameters())
                    tg_params =[{'params': base_params, 'lr': float(params.stable_lr),
                                'weight_decay': float(params.weight_decay)}, \
                                {'params': trainer.model.classifier.fc1.parameters(), 'lr': 0., 
                                'weight_decay': 0.}]
                else:
                    ignored_params = list(map(id, trainer.model.classifier.fc1.parameters())) + \
                                    list(map(id, trainer.model.classifier.fc0.parameters()))
                    base_params = filter(lambda p: id(p) not in ignored_params, \
                                trainer.model.parameters())
                    tg_params =[{'params': base_params, 'lr': float(params.stable_lr),
                                'weight_decay': float(params.weight_decay)}, \
                                {'params': trainer.model.classifier.fc0.parameters(), 'lr': 0., 
                                'weight_decay': 0.}, \
                                {'params': trainer.model.classifier.fc1.parameters(), 'lr': 0., 
                                'weight_decay': 0.}]
            else:
                tg_params = [{'params': trainer.model.parameters(), 'lr': float(params.stable_lr), 
                            'weight_decay': float(params.weight_decay)}]
            trainer.optimizer = torch.optim.SGD(tg_params, 
                                                momentum=params.mu)
            # last_epoch_or_step = last_global_step if params.is_train_by_steps \
            #                                     else last_global_epoch
            trainer.scheduler = None

        # Scaling the weights in the new classifier(imprint)
        if iteration>0 and params.is_rescale_new_weight and (not params.is_from_scratch):   # True
            # (1) compute the average norm of old embdding
            old_embedding_norm = trainer.model.classifier.fc1.weight.data.norm(dim=1, keepdim=True)
            average_old_embedding_norm = torch.mean(old_embedding_norm, dim=0).cpu().type(torch.DoubleTensor)
            # (2) compute class centers for each new classes (B-/I-)
            class_center_matrix = compute_class_feature_center(dataloader_dev, 
                                        feature_model=trainer.model.encoder, 
                                        select_class_indexes=new_classes_list, 
                                        is_normalize=True,
                                        is_return_flatten_feat_and_Y=False)
            # (3) rescale the norm for each classes (each row) 
            rescale_weight_matrix = F.normalize(class_center_matrix, p=2, dim=-1) * average_old_embedding_norm
            nan_pos_list = torch.where(torch.isnan(rescale_weight_matrix[:,0]))[0]
            for nan_pos in nan_pos_list:
                assert nan_pos%2==1, "Entity not appear in dataloader!!!"
                # replace the weight of I- with B-
                rescale_weight_matrix[nan_pos] = rescale_weight_matrix[nan_pos-1].clone()
            trainer.model.classifier.fc2.weight.data = rescale_weight_matrix.type(torch.FloatTensor).cuda()

        # Evaluation before training the target model
        # logger.info('Before training evaluation')
        # f1_dev, ma_f1_dev, f1_dev_each_class = trainer.evaluate(dataloader_dev, 
        #                                             each_class=True,
        #                                             entity_order=new_entity_list)
        # logger.info("New data: Dev_f1=%.3f, Dev_ma_f1=%.3f, Dev_f1_each_class=%s" % (
        #      f1_dev, ma_f1_dev, str(f1_dev_each_class)
        # ))
        # f1_dev_cuml, ma_f1_dev_cuml, f1_dev_each_class_cuml = trainer.evaluate(dataloader_dev_cumul, 
        #                                             each_class=True,
        #                                             entity_order=all_seen_entity_list)
        # logger.info("Accumulation: Dev_f1=%.3f, Dev_ma_f1=%.3f, Dev_f1_each_class=%s" % (
        #     f1_dev_cuml, ma_f1_dev_cuml, str(f1_dev_each_class_cuml)
        # ))

        # Init training variables
        if iteration==0 and params.first_training_epochs>0:
            training_epochs = params.first_training_epochs # 20
        else:
            training_epochs = params.training_epochs # 20

        no_improvement_num = 0
        best_f1 = -1
        step = 0
        is_finish = False

        # Reset the training epoch if train by steps
        if params.is_train_by_steps: # False
            steps_per_epoch = int(len(dataloader_train.dataset)/params.batch_size)
            if iteration==0 and params.first_training_steps>0:
                training_epochs = int(params.first_training_steps/steps_per_epoch)+1
            else:
                training_epochs = int(params.training_steps/steps_per_epoch)+1

        # Check if checkpoint exists and continal training on that checkpoint
        if params.is_load_ckpt_if_exists: # True
            # 跳过第一个任务/base的训练
            if iteration==0 and params.is_load_common_first_model and os.path.isfile(common_first_model_ckpth_path):
                logger.info("Skip training %d-th iter checkpoint %s exists"%\
                                (iteration+1, common_first_model_ckpth_path))
                training_epochs = 0
            elif os.path.isfile(best_model_ckpt_path): # 之前跑过的其他任务也可以跳过，此时没有训练 只有测试 (之前跑过的setting 相同条件下重复运行 相当于只进行测试）
                logger.info("Skip training %d-th iter checkpoint %s exists"%\
                                (iteration+1, best_model_ckpt_path))
                training_epochs = 0

                
        # Start training the target model
        if trainer.scheduler!=None:
            logger.info("Initial lr is %s"%( str(trainer.scheduler.get_last_lr())))

    
        if iteration>0:
            trainer.before(train_loader=dataloader_train)
       
        for e in range(1, training_epochs+1):
            if is_finish:
                break
            logger.info("============== epoch %d ==============" % e)
            # loss list 总loss 蒸馏loss 交叉熵loss
            loss_list, distill_list, ce_list,ot_list = [], [], [],[]
            # average loss
            mean_loss = 0.0
            # training acc
            total_cnt, correct_cnt = 0, 0

            for X, y in dataloader_train:
                if is_finish:
                    break
                # Update the step count   累积batch 计数
                step += 1

                X, y = X.cuda(), y.cuda()
        
                # Forward
                trainer.batch_forward(X)

                # Record training accuracy
                mask_O = torch.not_equal(y, ner_dataloader.O_index) # mask 0
                mask_pad = torch.not_equal(y, pad_token_label_id) # mask -100
                eval_mask = torch.logical_and(mask_O, mask_pad)
                predictions = torch.max(trainer.logits,dim=2)[1]
                correct_cnt += int(torch.sum(torch.eq(predictions,y)[eval_mask].float()).item())
                total_cnt += int(torch.sum(eval_mask.float()).item())
                # Compute loss
                if iteration>0:
                    ce_loss, distill_loss,ot_loss = trainer.batch_loss_cpfd(y)
                    # ce_loss, distill_loss,wd_loss = trainer.batch_loss_cpfd(y)
                    ce_list.append(ce_loss)
                    distill_list.append(distill_loss)
                    ot_list.append(ot_loss)
                    # wd_list.append(wd_loss)
                else: #  第一个任务 只有ce loss
                    ce_loss = trainer.batch_loss(y)
                    ce_list.append(ce_loss) # 每个batch的loss

                total_loss = trainer.batch_backward() # 总loss
                loss_list.append(total_loss) # 追加每个batch的总loss
                mean_loss = np.mean(loss_list) # 平均每个batch的总loss
                mean_distill_loss = np.mean(distill_list) if len(distill_list)>0 else 0 # 平均每个batch的distill loss
                mean_ce_loss = np.mean(ce_list) if len(ce_list)>0 else 0 # 平均每个batch的ce loss
                mean_ot_loss = np.mean(ot_list) if len(ot_list)>0 else 0 # 平均每个batch的ot loss
                # mean_wd_loss = np.mean(wd_list) if len(wd_list)>0 else 0 # 平均每个batch的wd loss

                # Print training information
                if params.info_per_steps>0 and step%params.info_per_steps==0: # params.info_per_steps=0
                    logger.info("Epoch %d, Step %d: Total_loss=%.3f, CE_loss=%.3f, Distill_loss=%.3f,OT_loss=%.3f, Training_exact_match=%.2f%%"%(
                            e, step, mean_loss, \
                            mean_ce_loss, mean_distill_loss,mean_ot_loss, correct_cnt/total_cnt*100
                    ))
                    # logger.info("Epoch %d, Step %d: Total_loss=%.3f, CE_loss=%.3f, Distill_loss=%.3f,Wd_loss=%.3f Training_exact_match=%.2f%%"%(
                    #         e, step, mean_loss, \
                    #         mean_ce_loss, mean_distill_loss,mean_wd_loss, correct_cnt/total_cnt*100
                    # ))
                    # reset the loss lst
                    loss_list = []
                    distill_list = []
                    ce_list = []
                    ot_list = []
                # Update lr + save skpt + do evaluation
                if params.is_train_by_steps: # False
                    if step>=params.training_steps:
                        is_finish = True
                    # Update learning rate
                    if trainer.scheduler != None:
                        old_lr = trainer.scheduler.get_last_lr()
                        trainer.scheduler.step()
                        new_lr = trainer.scheduler.get_last_lr()
                        if old_lr != new_lr:
                            logger.info("Epoch %d, Step %d: lr is %s"%(
                                e, step, str(new_lr)
                            ))
                    # Save checkpoint 
                    if params.save_per_steps>0 and step%params.save_per_steps==0:
                        trainer.save_model("checkpoint_domain_%s_iteration_%d_steps_%d.pth"%(
                                                domain_name, 
                                                iteration,
                                                step), 
                                            path=params.dump_path)
                    # For evaluation
                    if not params.debug and step%params.evaluate_interval==0:
                        f1_dev, ma_f1_dev, f1_dev_each_class = trainer.evaluate(dataloader_dev, 
                                                                    each_class=True,
                                                                    entity_order=new_entity_list)
                        logger.info("New data: Epoch %d, Step %d: Dev_f1=%.3f, Dev_ma_f1=%.3f, Dev_f1_each_class=%s" % (
                            e, step, f1_dev, ma_f1_dev, str(f1_dev_each_class)
                        ))
                  
                        if f1_dev > best_f1:
                            logger.info("Find better model!!")
                            best_f1 = f1_dev
                            no_improvement_num = 0
                            if iteration==0 and params.is_load_common_first_model:
                                trainer.save_model(common_first_model_ckpt_name, 
                                                    path=os.path.dirname(os.path.dirname(params.dump_path)))
                            else:
                                trainer.save_model(best_model_ckpt_name, path=params.dump_path)
                        else:
                            no_improvement_num += 1
                            logger.info("No better model is found (%d/%d)" % (no_improvement_num, params.early_stop))
                        if no_improvement_num >= params.early_stop:
                            logger.info("Stop training because no better model is found!!!")
                            is_finish = True

            # Print training information
            if params.info_per_epochs>0 and e%params.info_per_epochs==0: # params.info_per_steps=0
                    logger.info("Epoch %d, Step %d: Total_loss=%.3f, CE_loss=%.3f, Distill_loss=%.3f,OT_loss=%.3f,Training_exact_match=%.2f%%"%(
                            e, step, mean_loss, \
                            mean_ce_loss, mean_distill_loss,mean_ot_loss, correct_cnt/total_cnt*100
                    ))
                # logger.info("Epoch %d, Step %d: Total_loss=%.3f, CE_loss=%.3f, Distill_loss=%.3f,Wd_loss=%.3f Training_exact_match=%.2f%%"%(
                #             e, step, mean_loss, \
                #             mean_ce_loss, mean_distill_loss,mean_wd_loss, correct_cnt/total_cnt*100
                #     ))
            # Update lr + save skpt + do evaluation
            # Update learning rate
            if trainer.scheduler != None:
                old_lr = trainer.scheduler.get_last_lr()
                trainer.scheduler.step() # 学习率衰减
                new_lr = trainer.scheduler.get_last_lr()
                if old_lr != new_lr:
                    logger.info("Epoch %d, Step %d: lr is %s"%(
                        e, step, str(new_lr)
                    ))
            # Save checkpoint 
            if params.save_per_epochs>0 and e%params.save_per_epochs==0: # params.save_per_epochs=0
                trainer.save_model("checkpoint_domain_%s_iteration_%d_epoch_%d.pth"%(
                                        domain_name, 
                                        iteration,
                                        e), 
                                    path=params.dump_path)
            # For evaluation
            if not params.debug and e%params.evaluate_interval==0: # params.debug=False  params.evaluate_interval=1 每隔一个epoch 评估一次
                # 当前任务的开发集 当前任务的实体集合.
                f1_dev, ma_f1_dev, f1_dev_each_class = trainer.evaluate(dataloader_dev, 
                                                            each_class=True,
                                                            entity_order=new_entity_list)
                logger.info("New data: Epoch %d, Step %d: Dev_f1=%.3f, Dev_ma_f1=%.3f, Dev_f1_each_class=%s" % (
                    e, step, f1_dev, ma_f1_dev, str(f1_dev_each_class)
                ))
                
                #  选择在当前任务开发集上表现最好的模型
                if f1_dev > best_f1: # 默认是micro平均，这个是首选指标
                    logger.info("Find better model!!")
                    best_f1 = f1_dev
                    no_improvement_num = 0
                    if iteration==0 and params.is_load_common_first_model:
                        # base model
                        trainer.save_model(common_first_model_ckpt_name, 
                                            path=os.path.dirname(os.path.dirname(params.dump_path)))
                    else: # 其他任务 最好的模型
                        trainer.save_model(best_model_ckpt_name, path=params.dump_path)
                else:
                    no_improvement_num += 1
                    logger.info("No better model is found (%d/%d)" % (no_improvement_num, params.early_stop))
                if no_improvement_num >= params.early_stop:
                    logger.info("Stop training because no better model is found!!!")
                    is_finish = True

        logger.info("Finish training ...")

        # ===========================================================================
        # testing
        if params.debug: # False
            logger.info("Skip testing for debug...")
            continue

        # 加载当前任务 最好的model
        if iteration==0 and params.is_load_common_first_model:
            trainer.load_model(common_first_model_ckpt_name, 
                                path=os.path.dirname(os.path.dirname(params.dump_path)))
        else:
            trainer.load_model(best_model_ckpt_name, path=params.dump_path)
        trainer.model.cuda()


        # testing  截至当前任务的测试集 截至当前任务的实体集合
        logger.info("Testing...")


        f1_test_cumul, ma_f1_test_cumul, f1_test_each_class_cumul = trainer.evaluate(dataloader_test_cumul, 
                                                    each_class=True,
                                                    entity_order=all_seen_entity_list,
                                                    is_plot_hist=False)   
        logger.info("Accumulation: Test_f1=%.3f, Test_ma_f1=%.3f, Test_f1_each_class=%s"%(
                    f1_test_cumul, ma_f1_test_cumul, str(f1_test_each_class_cumul)))
        result_file.write("Accumulation: Test_f1=%.3f, Test_ma_f1=%.3f, Test_f1_each_class=%s\n"%(
                    f1_test_cumul, ma_f1_test_cumul, str(f1_test_each_class_cumul)))
        logger.info("Finish testing the %d-th iter!"%(iteration+1))
        
        # 在每轮训练结束后更新样本重要性（基于当前模型表现）
        if iteration > 0 and hasattr(trainer, 'dynamic_embedding') and len(trainer.dynamic_embedding) > 0:
            logger.info("更新历史样本重要性...")
            trainer.current_epoch = iteration  # 为重要性更新提供轮次信息
            update_sample_importance(trainer)
            logger.info("样本重要性更新完成")

        ###################################挑选动态词典数据##########################################
        #最后一个任务是不需要更新动态词典
        if iteration == 0:
            # 先计算需要选择多少新样本
            history_samples=0
            target_new_samples=0
            total_memory = 200
            if iteration == 0:
                target_new_samples = total_memory  # 第一轮全部是新样本
                logger.info(f"第{iteration+1}轮(首轮): 计划选择 {target_new_samples} 个新样本")
            else:
                # 计算历史样本保留比例（与混合策略保持一致）
                # 后续轮次：基于类别数量的合理分配
                num_old_classes = iteration * params.nb_class_pg  # 历史类别数量
                num_new_classes = params.nb_class_pg
                total_classes = num_old_classes + num_new_classes
                # 计算合理的分配比例
                old_ratio = num_old_classes / total_classes
                new_ratio = num_new_classes / total_classes
                # 根据比例分配样本数量
                history_samples = int(total_memory * old_ratio)
                target_new_samples = int(total_memory * new_ratio)
                if history_samples + target_new_samples > total_memory:
                    target_new_samples = total_memory - history_samples
                elif history_samples + target_new_samples < total_memory:
                    # 将剩余样本分配给新样本
                    target_new_samples = total_memory - history_samples
                logger.info(f"第{iteration+1}轮: 历史样本数={history_samples}, 计划选择 {target_new_samples} 个新样本, 总容量={total_memory}")
            
            #当前任务的B标签
            current_entity_label = (iteration + 1) *2 -1
            #1.当前训练集过当前训练好的模型得到特征
            all_features = []
            all_y = []
            all_X = []
            scaler = StandardScaler()
            with torch.no_grad():
                trainer.model.eval()
                for X,y in dataloader_train:
                    mask_old = ~((y > 0) & (y < current_entity_label)).any(dim=1)
                    X, y = X.cuda(), y.cuda()
                    trainer.batch_forward(X)
                    X = X[mask_old]
                    y = y[mask_old]
                    X = X.view(X.size(0)*X.size(1)).detach().cpu()
                    y = y.view(y.size(0)*y.size(1)).detach().cpu()
                    features = trainer.all_features[1][-1] 
                    features = features[mask_old]
                    features = features.view(-1, features.size(-1)).cpu().numpy()   # 将形状转换为 (8*35, 768)
                    if features.shape[0] > 0: 
                        features = scaler.fit_transform(features)
                        features = torch.tensor(features).detach().cpu()
                        all_features.append(features.cpu().numpy())
                        all_y.append(y.cpu().numpy())
                        all_X.append(X.cpu().numpy())

            all_features = np.concatenate(all_features, axis=0)
            all_y = np.concatenate(all_y, axis=0)
            all_X = np.concatenate(all_X, axis=0)

            # 1. 获取非 0 和非 -100 标签的样本
            mask_non_0_non_neg100 = (all_y == current_entity_label) | (all_y == current_entity_label+1)
            features_non_0_non_neg100 = all_features[mask_non_0_non_neg100]
            y_non_0_non_neg100 = all_y[mask_non_0_non_neg100]

            # 2. 对非0标签的特征进行 t-SNE 降维
            tsne = TSNE(n_components=2, random_state=42)
            features_tsne = tsne.fit_transform(features_non_0_non_neg100)

            # 3. 使用精确数量的Kennard-Stone算法采样
            target_labels = np.unique(all_y[all_y != 0])  # 所有非0标签
            mask_density = get_kennard_stone_sampling(
                features_tsne, 
                y_non_0_non_neg100, 
                target_labels, 
                target_num=target_new_samples  # 直接使用精确需要的数量
            )

            # 将 mask_density 填充到 mask_non_0_non_neg100 为 True 的位置
            full_mask = np.zeros_like(mask_non_0_non_neg100, dtype=bool)
            full_mask[mask_non_0_non_neg100] = mask_density

            # 结果存储的列表
            sentences = []
            labels = []
            masks = []
            # 遍历所有的元素
            sentence_start = None  # 标记句子的起始位置
            for i in range(len(all_X)):
                # 发现新句子时 (101 是句子的开始标志)
                if all_X[i] == 101:
                    if sentence_start is not None:
                        # 如果已经存在句子，先切分当前句子并添加
                        sentence = all_X[sentence_start:i]  # 提取当前句子
                        label = all_y[sentence_start:i]  # 提取对应标签
                        mask = full_mask[sentence_start:i]  # 提取对应mask
                        sentences.append(sentence)
                        labels.append(label)
                        masks.append(mask)

                    # 更新句子的起始位置
                    sentence_start = i
                
                # 处理最后一个句子
                if i == len(all_X) - 1 and sentence_start is not None:
                    sentence = all_X[sentence_start:i+1]
                    label = all_y[sentence_start:i+1]
                    mask = full_mask[sentence_start:i+1]
                    sentences.append(sentence)
                    labels.append(label)
                    masks.append(mask)

            # 使用mask筛选出需要的句子和标签
            masked_sentences = [sentences[i].tolist() for i in range(len(sentences)) if any(masks[i])]
            masked_labels = [labels[i].tolist() for i in range(len(labels)) if any(masks[i])]
            dynamic_embeddings,dynamic_labels = trim_padded_sequences_advanced(masked_sentences, masked_labels)
            
            # ============ 应用优化后的混合策略 ============
            # 如果 trainer 没有 dynamic_embedding 和 dynamic_label 属性，初始化它们
            if not hasattr(trainer, 'dynamic_embedding'):
                trainer.dynamic_embedding = []
            if not hasattr(trainer, 'dynamic_label'):
                trainer.dynamic_label = []
            if not hasattr(trainer, 'sample_importance'):
                trainer.sample_importance = []
            
            # 应用混合记忆策略（现在new_embeddings已经是精确数量）
            total_stored = hybrid_memory_strategy(
                iteration=iteration,
                new_embeddings=dynamic_embeddings, 
                new_labels=dynamic_labels,
                trainer=trainer,
                history_samples=history_samples,
                new_samples=target_new_samples,
                total_memory=total_memory
            )
            
            
            # 获取详细统计信息
            stats = get_detailed_statistics(trainer.dynamic_label)
            
            # 记录详细日志
            logger.info(f"第{iteration+1}轮优化混合策略结果:")
            logger.info(f"  - Kennard-Stone精确选择了 {len(dynamic_embeddings)} 个样本")
            logger.info(f"  - 最终动态词典存储 {total_stored} 个样本")
            logger.info(f"  - 各实体类别数量: {stats['entity_counts']}")
            logger.info(f"  - 有效token数量: {stats['valid_tokens']}/{stats['total_tokens']}")
            
            # 训练结束后更新样本重要性
            update_sample_importance(trainer)

        if iteration == total_iter - 1:
            result_file.close()
        if iteration == 0:
            original_mask = mask_density
        def plot_feature(dataset_name,all_features, all_y,round_idx,original_mask):
            # 将所有轮次的特征和标签拼接起来
            all_features_combined = np.concatenate(all_features, axis=0)  # (num_valid_tokens, feature_dim)
            all_y_combined = np.concatenate(all_y, axis=0)  # (num_valid_tokens,)

            # 使用 t-SNE 将所有特征降维到 2D
            tsne = TSNE(n_components=2, random_state=42, perplexity=50)
            features_2d = tsne.fit_transform(all_features_combined)

            #就把第一轮数据采样标签1对应的数据挑出来在后续每一轮都进行绘制
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 8))  # 宽度加倍保持单图比例
            plt.subplots_adjust(bottom=0.16)  # 为底部图例预留空间
            # 绘制 t-SNE 散点图
            # plt.figure(figsize=(12, 8))

            # 为每个标签创建不同的颜色
            # color_cycle = itertools.cycle(plt.cm.tab20.colors)
            custom_colors_40 = [
                '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', 
                '#8c6bb1', '#e7ba52', '#6e016b', '#f1a340', '#a20056', '#ff5e00', '#1d91c0', '#6a3d9a', '#ffbb78', '#b15928',
                '#e6ab02', '#ff4040', '#36a9e1', '#30a7d7', '#9d2982', '#f1c6b3', '#2f5680', '#ed9b63', '#7a4192', '#8f5a1b', 
                '#8d9938', '#a31b0e', '#fbb13c', '#ff4500', '#ce5d50', '#0173c7', '#24b700', '#e28e4e', '#63b1e0', '#b6368b'
            ]
            color_cycle = itertools.cycle(custom_colors_40)
            def get_next_colors(n=3):
                return [next(color_cycle) for _ in range(n)]
            # 为每一轮数据绘制散点图
            start_idx = 0
            end_idx = 0
            for i, (features, labels) in enumerate(zip(all_features, all_y)):
                # 降维后的特征
                end_idx = start_idx + features.shape[0]
                features_2d_batch = features_2d[start_idx:end_idx]
                print(features_2d_batch.shape)
                start_idx = end_idx
                labels_batch = labels
                # 为每个批次生成新的标签颜色映射
                unique_labels_batch = np.unique(labels_batch)
                label_to_color_batch = {label: color for label, color in zip(unique_labels_batch, get_next_colors(len(unique_labels_batch)))}

                # 绘制每个标签的点
                label_to_name = {
                    0: 'O',
                    1: 'B-LOC',
                    2: 'I-LOC',
                    3: 'B-MISC',
                    4: 'I-MISC'
                }
                for label in np.unique(labels_batch):
                    # 获取标签对应的名称
                    label_name = label_to_name.get(label, f'Unknown-{label}')
                    
                    # 创建标签掩码
                    label_mask = (labels_batch == label)
                    
                    # 绘制散点图
                    ax1.scatter(features_2d_batch[label_mask, 0], features_2d_batch[label_mask, 1],
                                color=label_to_color_batch[label], label=f'Step {i}, {label_name}', alpha=0.6)

            all_features_combined = np.concatenate(all_features, axis=0)  # (num_valid_tokens, feature_dim)
            all_y_combined = np.concatenate(all_y, axis=0)  # (num_valid_tokens,)

            # 使用 t-SNE 将所有特征降维到 2D
            tsne = TSNE(n_components=2, random_state=42, perplexity=50)
            features_2d = tsne.fit_transform(all_features_combined)

            #就把第一轮数据采样标签1对应的数据挑出来在后续每一轮都进行绘制
            # 为每个标签创建不同的颜色
            # color_cycle = itertools.cycle(plt.cm.tab20.colors)
            custom_colors_40 = [
                '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', 
                '#8c6bb1', '#e7ba52', '#6e016b', '#f1a340', '#a20056', '#ff5e00', '#1d91c0', '#6a3d9a', '#ffbb78', '#b15928',
                '#e6ab02', '#ff4040', '#36a9e1', '#30a7d7', '#9d2982', '#f1c6b3', '#2f5680', '#ed9b63', '#7a4192', '#8f5a1b', 
                '#8d9938', '#a31b0e', '#fbb13c', '#ff4500', '#ce5d50', '#0173c7', '#24b700', '#e28e4e', '#63b1e0', '#b6368b'
            ]
            color_cycle = itertools.cycle(custom_colors_40)
            def get_next_colors(n=3):
                return [next(color_cycle) for _ in range(n)]
            # 为每一轮数据绘制散点图
            start_idx = 0
            end_idx = 0
            for i, (features, labels) in enumerate(zip(all_features, all_y)):
                # 降维后的特征
                if i==1:
                    continue
                end_idx = start_idx + features.shape[0]
                features_2d_batch = features_2d[start_idx:end_idx]
                print(features_2d_batch.shape)
                start_idx = end_idx
                labels_batch = labels
                # 为每个批次生成新的标签颜色映射
                unique_labels_batch = np.unique(labels_batch)
                label_to_color_batch = {label: color for label, color in zip(unique_labels_batch, get_next_colors(len(unique_labels_batch)))}

                # 绘制每个标签的点
                label_to_name = {
                    0: 'O',
                    1: 'B-LOC',
                    2: 'I-LOC',
                    3: 'B-MISC',
                    4: 'I-MISC'
                }
                for label in np.unique(labels_batch):
                    # 获取标签对应的名称
                    label_name = label_to_name.get(label, f'Unknown-{label}')
                    
                    # 创建标签掩码
                    label_mask = (labels_batch == label)
                    
                    # 绘制散点图
                    ax2.scatter(features_2d_batch[label_mask, 0], features_2d_batch[label_mask, 1],
                                color=label_to_color_batch[label], label=f'Step {i}, {label_name}', alpha=0.6)
                if i == 0 and round_idx>0:
                    #数据集绘制完成以后，将挑选出来的点进行轮廓绘制
                    for i,original_label in enumerate(original_mask):
                        if original_label:
                            ax2.scatter(features_2d[i, 0], features_2d[i, 1], edgecolors='black', facecolors='none', s=100)
            for ax in [ax1, ax2]:
                ax.tick_params(axis='both', labelsize=24)
                for label in ax.get_xticklabels() + ax.get_yticklabels():
                    label.set_fontname('Times New Roman')
            # 提取ax2的图例元素（需确保ax2的label参数保留）
            handles, labels = ax1.get_legend_handles_labels()

            # 在添加图例前进行去重处理
            unique_labels = []
            unique_handles = []
            for handle, label in zip(handles, labels):
                if label not in unique_labels:
                    unique_labels.append(label)
                    unique_handles.append(handle)

            fig.legend(unique_handles, unique_labels,
                    loc='lower center',
                    # ncol=min(5, len(unique_labels)),
                    ncol=6,
                    # bbox_to_anchor=(0.3, -0.1),  # 调整位置避免遮挡
                    prop={'family': 'Times New Roman', 'size': 24},
                    handletextpad=0.3,    
                    columnspacing=1.0,
                    markerscale=3)   
            plt.savefig(f'output.eps',format='eps',dpi=1000, bbox_inches='tight')
            plt.close()
        
        def save_features_and_labels(all_data, round_idx,data_name,original_mask,downsample_factor=0.1):
            # 用来存储所有轮次的特征和标签
            all_features = []
            all_y = []
            all_unique_labels_list = []

            for dataloader in  all_data:
                #获取当前数据集对应的特征分布和标签 
                round_features = []
                round_y = []
                unique_labels = set()  # 每一轮的唯一标签集合
                scaler = StandardScaler()
                # 不需要计算梯度，关闭梯度计算
                with torch.no_grad():
                    trainer.model.eval()  # 设置模型为评估模式
                    for X, y in dataloader:
                        X, y = X.cuda(), y.cuda()  # 将数据迁移到GPU
                        # 获取模型输出
                        trainer.batch_forward(X)
                        # 重塑标签，避免批量维度
                        y = y.view(y.size(0)*y.size(1)).detach().cpu()

                        # 提取特征
                        # features = trainer.all_features[1][-1]  # 假设最后一层的特征是我们想要的
                        # features = features.view(-1, features.size(-1)).detach().cpu()

                        features = trainer.all_features[1][-1] 
                        features = features.view(-1, features.size(-1)).cpu().numpy()   # 将形状转换为 (8*35, 768)
                        features = scaler.fit_transform(features)
                        features = torch.tensor(features).detach().cpu()

                        # 过滤掉填充标签 (-100)
                        valid_indices = y != -100
                        valid_indices = (y == 1) | (y == 2) |(y==3) |(y==4) |(y==0)
                        # valid_indices = (y == 1) | (y == 2) |(y==0)
                        valid_features = features[valid_indices]
                        valid_y = y[valid_indices]

                        zero_indices = valid_y == 0
                        if zero_indices.sum() > 0:  # 如果存在标签为 0 的样本
                            zero_features = valid_features[zero_indices]
                            zero_labels = valid_y[zero_indices]
                            
                            n_samples = max(1, int(zero_features.size(0) * downsample_factor))
                    
                            if n_samples > 0 and n_samples < zero_features.size(0):
                                # 随机采样
                                sampled_indices = torch.randperm(zero_features.size(0))[:n_samples]
                                sampled_features = zero_features[sampled_indices]
                                sampled_labels = zero_labels[sampled_indices]
                                
                                # 合并非零标签和采样后的零标签
                                valid_features = torch.cat([valid_features[~zero_indices], sampled_features], dim=0)
                                valid_y = torch.cat([valid_y[~zero_indices], sampled_labels], dim=0)
                
                        # 将当前 batch 的特征和标签添加到当前轮的数据中
                        round_features.append(valid_features)
                        round_y.append(valid_y)
                        # 更新该轮的标签集合
                        unique_labels.update(valid_y.tolist())

                # 将当前轮的特征和标签合并到全局列表中
                round_features = torch.cat(round_features, dim=0).numpy()
                round_y = torch.cat(round_y, dim=0).numpy()
                all_features.append(round_features)
                all_y.append(round_y)
                all_unique_labels_list.append(unique_labels)
                # 输出每一轮标签的数量
                print(f"Round {round_idx + 1} - Unique labels: {unique_labels}")
            plot_feature(data_name,all_features, all_y,round_idx,original_mask)
        if iteration==1:
            save_features_and_labels(all_data=all_train_data, round_idx=iteration,data_name="train",original_mask=original_mask,downsample_factor=0.08)
            break
    #计算f1和ma_f1的均值
    with open(file_path, "r", encoding='utf8') as f:
        text = f.read()
        print(text)


    # 使用正则表达式提取 Test_f1 和 Test_ma_f1 的值
    test_f1_values = [float(match.group(1)) for match in re.finditer(r"Test_f1=([0-9.]+)", text)]
    test_ma_f1_values = [float(match.group(1)) for match in re.finditer(r"Test_ma_f1=([0-9.]+)", text)]

    # 计算 Test_f1 和 Test_ma_f1 的均值
    mean_test_f1 = sum(test_f1_values) / len(test_f1_values) if test_f1_values else 0
    mean_test_ma_f1 = sum(test_ma_f1_values) / len(test_ma_f1_values) if test_ma_f1_values else 0

    # 将均值结果添加到文本的末尾
    mean_text = f"Mean Test_f1: {mean_test_f1:.3f}\nMean Test_ma_f1: {mean_test_ma_f1:.3f}"

    # 直接在原始文件中写入结果
    with open(file_path, "a+", encoding='utf8') as f:
        f.write(mean_text)

    # 输出最终文本（可选）
    print(text + mean_text)
        
    
if __name__ == "__main__":
    all_train_data = []
    
    import glob
    
    params = get_params() # 获取配置
    experiment_path = params.dump_path#防止后面变动
    exp_name = params.exp_name # 实验名称
    exp_id = params.exp_id # 实验id
    for i in range(1):
        params = get_params()
        log_name = "log_%s"%str(i)
        score_name = "score_%s.txt"%str(i)
        main_cl(params,log_name,score_name)
        # pth_files = glob.glob(os.path.join(experiment_path,exp_name,exp_id, "*.pth"))
        # for file in pth_files:
        #     try:
        #         os.remove(file)  # 删除文件
        #         print(f"Deleted: {file}")
        #     except Exception as e:
        #         print(f"Failed to delete {file}: {e}")
