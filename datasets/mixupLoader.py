from __future__ import (
    division,
    absolute_import,
    with_statement,
    print_function,
    unicode_literals,
)

import torch
import torch.utils.data as data
import numpy as np
import os
import sys
import h5py
#import deepcopy#
#from pcutils import make_holes_pcd_2
import json
import multiprocessing
#multiprocessing.set_start_method('spawn')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
index = str(BASE_DIR).index('data')
if not BASE_DIR[0:index] in sys.path:
    sys.path.append(BASE_DIR[0:index])
sys.path.append(os.path.join(BASE_DIR, "../utils"))

#import pointnet2_ops_lib.pointnet2_ops.pointnet2_utils as pointnet2_utils

def pc_normalize(pc):
    # pc.shape[0] is the number of points
    # pc.shape[1] is the number of feature dimensions
    # first of 3 dimensions should be (x,y,z)
    centroid = np.mean(pc[:,0:3], axis=0)
    pc[:,0:3] = pc[:,0:3] - centroid
    dist = np.max(np.sqrt(np.sum(pc[:,0:3]**2, axis=1)))
    pc[:,0:3] = pc[:,0:3] / dist
    return pc

def _get_data_files(list_filename):
    with open(list_filename) as f:
        content = f.readlines()
        filenames = [line.strip().split('\t')[0] for line in content]
        filenames=[line.strip().split('/')[2]+'/'+line.strip().split('/')[3] for line in filenames]
        labels = [int(line.strip().split('\t')[1]) for line in content]
        return  filenames, labels

def _get_data_files_test(list_filename):
    with open(list_filename) as f:
        content = f.readlines()
        #print(content[1].strip().split("\t")[0].split("_")[3])
        #content=[line for line in content if line.strip().split("\t")[0].split("_")[3]!="OC"]
        filenames = [line.strip().split('\t')[0] for line in content]
        filenames=[line.strip().split('/')[2]+'/'+line.strip().split('/')[3] for line in filenames]
        labels = [int(line.strip().split('\t')[1]) for line in content]
        return  filenames, labels


class mixupdataset(data.Dataset):
    def __init__(self, num_points, face_root,obj_root,seg_root, train=True, format=None):
        super().__init__()

        #self.transforms = transforms
        self.num_points = num_points
        self.npoints=num_points
        self.num_high_points=1024
        self.face_root = os.path.abspath(face_root)
        self.folder = 'KinectLowQuality'
        if format=="normal":
            self.sub_folder = "PC_with_normal"
        elif format=="removed":
            self.sub_folder = "PC_with_removed"
        elif format=="xyz":
            self.sub_folder="PC_downsample"
        elif format=="highlevel":
            self.sub_folder="PC_with_highlevel"
        self.data_dir = os.path.join(self.face_root, self.folder)
        #print(self.num_points)
        self.train = train
        self.transforms=None
        if self.train:
            self.files, self.labels = _get_data_files(
                                        os.path.join(self.data_dir, 'protocol','P2', 'train_noau_du.txt')
                                        )
        else:
            self.files, self.labels = _get_data_files(
                                        os.path.join(self.data_dir, 'protocol', 'P2', 'train_noau_du.txt')
                                        )
        #self.files=self.files.split('\t')[2]+self.files.split('\t')[3]
        #print(self.files)        
        # self.pair_files = self.form_pair()
        #self.fi
        self.pair_files = [list(pair) for pair in zip(self.files, self.labels,np.zeros(len(self.files)).tolist())]
        self.subset = train
        self.obj_root = obj_root
        
        if self.subset:
            h5 = h5py.File(os.path.join(self.obj_root, 'training_objectdataset.h5'), 'r')
            self.points = np.array(h5['data']).astype(np.float32)
            self.labels = np.array(h5['label']).astype(int)
            h5.close()
        else:
            h5 = h5py.File(os.path.join(self.obj_root, 'test_objectdataset.h5'), 'r')
            self.points = np.array(h5['data']).astype(np.float32)
            self.labels = np.array(h5['label']).astype(int)
            h5.close()

        self.scanobj_points_list=np.column_stack((np.arange(0,self.points.shape[0]),self.labels,np.ones(self.points.shape[0])))
        self.data_files=self.pair_files+self.scanobj_points_list.tolist()
        print(f'Successfully load ScanObjectNN shape of {self.points.shape}')

        self.seg_root=seg_root
        self.catfile = os.path.join(self.seg_root, 'synsetoffset2category.txt')
        self.cat = {}
        self.normal_channel = False


        with open(self.catfile, 'r') as f:
            for line in f:
                ls = line.strip().split()
                self.cat[ls[0]] = ls[1]
        self.cat = {k: v for k, v in self.cat.items()}
        self.classes_original = dict(zip(self.cat, range(len(self.cat))))

        # print(self.cat)
        split="trainval"
        self.meta = {}
        with open(os.path.join(self.seg_root, 'train_test_split', 'shuffled_train_file_list.json'), 'r') as f:
            train_ids = set([str(d.split('/')[2]) for d in json.load(f)])
        with open(os.path.join(self.seg_root, 'train_test_split', 'shuffled_val_file_list.json'), 'r') as f:
            val_ids = set([str(d.split('/')[2]) for d in json.load(f)])
        with open(os.path.join(self.seg_root, 'train_test_split', 'shuffled_test_file_list.json'), 'r') as f:
            test_ids = set([str(d.split('/')[2]) for d in json.load(f)])
        for item in self.cat:
            # print('category', item)
            self.meta[item] = []
            dir_point = os.path.join(self.seg_root, self.cat[item])
            fns = sorted(os.listdir(dir_point))
            # print(fns[0][0:-4])
            if split == 'trainval':
                fns = [fn for fn in fns if ((fn[0:-4] in train_ids) or (fn[0:-4] in val_ids))]
            elif split == 'train':
                fns = [fn for fn in fns if fn[0:-4] in train_ids]
            elif split == 'val':
                fns = [fn for fn in fns if fn[0:-4] in val_ids]
            elif split == 'test':
                fns = [fn for fn in fns if fn[0:-4] in test_ids]
            else:
                print('Unknown split: %s. Exiting..' % (split))
                exit(-1)

            # print(os.path.basename(fns))
            for fn in fns:
                token = (os.path.splitext(os.path.basename(fn))[0])
                self.meta[item].append(os.path.join(dir_point, token + '.txt'))

        self.datapath = []
        for item in self.cat:
            for fn in self.meta[item]:
                self.datapath.append((item, fn,2))

        self.classes = {}
        for i in self.cat.keys():
            self.classes[i] = self.classes_original[i]

        # Mapping from category ('Chair') to a list of int [10,11,12,13] as segmentation labels
        self.seg_classes = {'Earphone': [16, 17, 18], 'Motorbike': [30, 31, 32, 33, 34, 35], 'Rocket': [41, 42, 43],
                            'Car': [8, 9, 10, 11], 'Laptop': [28, 29], 'Cap': [6, 7], 'Skateboard': [44, 45, 46],
                            'Mug': [36, 37], 'Guitar': [19, 20, 21], 'Bag': [4, 5], 'Lamp': [24, 25, 26, 27],
                            'Table': [47, 48, 49], 'Airplane': [0, 1, 2, 3], 'Pistol': [38, 39, 40],
                            'Chair': [12, 13, 14, 15], 'Knife': [22, 23]}

        # for cat in sorted(self.seg_classes.keys()):
        #     print(cat, self.seg_classes[cat])
        self.data_files=self.data_files+self.datapath
        #print("done")
        #sys.exit(0)
    def __getitem__(self, idx):
        #multiprocessing.set_start_method('spawn')
        file1, label1,task_label = self.data_files[idx]
        #print(file1) 
        if task_label==0:      
            single_p1 = np.loadtxt(os.path.join(self.face_root,self.folder,self.sub_folder,file1))
            single_p1 = pc_normalize(single_p1)
            #single_p2 = np.loadtxt(os.path.join(self.root,self.folder,self.sub_folder, file2))
            #single_p2 = pc_normalize(single_p2)
            if self.num_points > single_p1.shape[0]:
                idx = np.ones(single_p1.shape[0], dtype=np.int32)
                idx[-1] = self.num_points - single_p1.shape[0] + 1
                single_p_part = np.repeat(single_p1, idx, axis=0)
            else:    
            
                single_p_idx = np.arange(0, single_p1.shape[0])
                single_p_idx = np.random.choice(single_p_idx, size=(self.num_points,), replace=False)
                single_p_part = single_p1[single_p_idx, :]

            points1 = single_p_part.copy()


            pt_idxs1 = np.arange(0, points1.shape[0])
            #pt_idxs2 =np.arange(0, points2.shape[0])

            if self.train:
                np.random.shuffle(pt_idxs1)
                #np.random.shuffle(pt_idxs2)

            current_points1= points1[pt_idxs1]#, points2[pt_idxs2] 
            if self.transforms is not None:
                current_points1 = self.transforms(current_points1)
                #current_points2 = self.transforms(current_points2)
            else:
                current_points1 = torch.from_numpy(current_points1).float()
                #current_points2 = torch.from_numpy(current_points2).float()
            label1 = torch.Tensor([label1]).type(torch.LongTensor)
            #label2 = torch.Tensor([label2]).type(torch.LongTensor)
            domain_label=torch.Tensor([1]).type(torch.LongTensor)  
            #print(label1)    
            return current_points1, label1,torch.randint(0,100,(2048,)),torch.Tensor([task_label]),domain_label#.dtype(torch.LongTensor)#, current_points2,label2,task_label
        elif task_label==1:
            pt_idxs = np.arange(0, self.points.shape[1])   # 2048
            if self.subset == 'train':
                np.random.shuffle(pt_idxs)
            #print(file1)
            current_points = self.points[int(file1), pt_idxs].copy()
        

            current_points = torch.from_numpy(current_points).float()
            #print(1)
            domain_label=torch.Tensor([0]).type(torch.LongTensor) 
            #label = self.label1
            #print(torch.Tensor([label1]).type(torch.LongTensor))
            #print(torch.randint(0,100,(2048,)))
            return  current_points, torch.Tensor([label1]).type(torch.LongTensor),torch.randint(0,100,(2048,)),torch.Tensor([task_label]),domain_label#.dtype(torch.LongTensor)
        else:
            #fn = file1
            cat = file1
            cls = self.classes[cat]
            cls = np.array([cls]).astype(np.int32)
            data = np.loadtxt(label1).astype(np.float32)
            if not self.normal_channel:
                point_set = data[:, 0:3]
            else:
                point_set = data[:, 0:6]
            seg = data[:, -1].astype(np.int32)
            point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])

            choice = np.random.choice(len(seg), self.npoints, replace=True)
        # resample
            point_set = point_set[choice, :]
            seg = seg[choice]
            domain_label=torch.Tensor([0]).type(torch.LongTensor)
            #print(torch.from_numpy(seg)) 
            return torch.from_numpy(point_set).float(), torch.from_numpy(cls).type(torch.LongTensor), torch.from_numpy(seg),torch.Tensor([task_label]),domain_label#.dtype(torch.LongTensor)

    def __len__(self):
        return len(self.data_files)

    def form_pair(self):
        filelist2 = {} # key: label ; value: file name
        for i in np.arange(len(self.files)):
            if not self.labels[i] in filelist2.keys():
                filelist2[self.labels[i]] = [self.files[i]]
            else:
                filelist2[self.labels[i]].append(self.files[i])
        pair_list = []
        for i in np.arange(len(self.files)):
            # positive sample
            pos = -1
            this_name, this_label = self.files[i], self.labels[i]
            # for j in np.arange(len(filelist2[this_label])):
            #     if filelist2[this_label][j] == this_name:
            #         pos = j
            #         break
            pos = filelist2[this_label].index(this_name)
            idx = np.random.randint(low=1, high=len(filelist2[this_label]))
            idx = (pos+idx)%len(filelist2[this_label]) # avoid picking the same sample
            pair_list.append((this_name, this_label, filelist2[this_label][idx], this_label))
            # negative sample
            p_idx = np.random.randint(low=1, high=len(filelist2.keys()))
            p_idx = (this_label+p_idx)%len(filelist2.keys())
            idx = np.random.randint(low=0, high=len(filelist2[p_idx]))
            pair_list.append((this_name, this_label, filelist2[p_idx][idx], p_idx))
        #for i in np.arange(15):
        #    print(pair_list[i])
        return pair_list

    @staticmethod
    def form_positive_pair(files, labels):
        filelist2 = {}
        task_label=0
        for i in np.arange(len(files)):
            if not labels[i] in filelist2.keys():
                filelist2[labels[i]] = [files[i]]
            else:
                filelist2[labels[i]].append(files[i])

        pair_list = []
        for i in np.arange(len(files)):
            # form different pair of positive samples
            # pos = -1
            this_name, this_label = files[i], labels[i]
            # for j in np.arange(len(filelist2[this_label])):
            #     if this_name == filelist2[this_label][j]:
            #         pos = j
            #         break
            pos = filelist2[this_label].index(this_name)
            idx = (pos+1) % len(filelist2[this_label])
    
            pair_list.append((this_name, this_label, filelist2[this_label][idx], this_label,task_label))
        return pair_list
    
if __name__ == '__main__':
    data = mixupdataset(num_points=2048,face_root='/data/gaoziqi/data-free-FR/data',obj_root='/data/gaoziqi/data-free-FR/data/h5_files/main_split',seg_root='../data/shapenetcore_partanno_segmentation_benchmark_v0_normal', train=True, format="xyz")
    DataLoader = torch.utils.data.DataLoader(data, batch_size=12, shuffle=True)
    for point,label,seg,task_label,domain_label in DataLoader:
        print(point.shape)
        print(label.shape)
    