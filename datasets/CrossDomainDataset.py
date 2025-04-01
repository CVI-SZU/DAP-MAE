# -*- coding: utf-8 -*-
from __future__ import (
    division,
    absolute_import,
    with_statement,
    print_function,
    unicode_literals,
)
#import open3d as o3d 
import torch
import torch.utils.data as data
import numpy as np
#import open3d as o3d
import pickle
import os
import sys
from .io import IO
import pandas as pd
from .build import DATASETS
from tqdm import tqdm
import scipy.io as scio
#from utils import misc
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
index = str(BASE_DIR).index('data')
if not BASE_DIR[0:index] in sys.path:
  sys.path.append(BASE_DIR[0:index])
from utils import misc,pc_utils
import pointnet2_ops_lib.pointnet2_ops.pointnet2_utils as pointnet2_utils
synsetid_to_cate = {
    '02691156': 'airplane', '02773838': 'bag', '02801938': 'basket',
    '02808440': 'bathtub', '02818832': 'bed', '02828884': 'bench',
    '02876657': 'bottle', '02880940': 'bowl', '02924116': 'bus',
    '02933112': 'cabinet', '02747177': 'can', '02942699': 'camera',
    '02954340': 'cap', '02958343': 'car', '03001627': 'chair',
    '03046257': 'clock', '03207941': 'dishwasher', '03211117': 'monitor',
    '04379243': 'table', '04401088': 'telephone', '02946921': 'tin_can',
    '04460130': 'tower', '04468005': 'train', '03085013': 'keyboard',
    '03261776': 'earphone', '03325088': 'faucet', '03337140': 'file',
    '03467517': 'guitar', '03513137': 'helmet', '03593526': 'jar',
    '03624134': 'knife', '03636649': 'lamp', '03642806': 'laptop',
    '03691459': 'speaker', '03710193': 'mailbox', '03759954': 'microphone',
    '03761084': 'microwave', '03790512': 'motorcycle', '03797390': 'mug',
    '03928116': 'piano', '03938244': 'pillow', '03948459': 'pistol',
    '03991062': 'pot', '04004475': 'printer', '04074963': 'remote_control',
    '04090263': 'rifle', '04099429': 'rocket', '04225987': 'skateboard',
    '04256520': 'sofa', '04330267': 'stove', '04530566': 'vessel',
    '04554684': 'washer', '02992529': 'cellphone',
    '02843684': 'birdhouse', '02871439': 'bookshelf',
    # '02858304': 'boat', no boat in our dataset, merged into vessels
    # '02834778': 'bicycle', not in our taxonomy
}
cate_to_synsetid = {v: k for k, v in synsetid_to_cate.items()}
list_value=list(cate_to_synsetid.values())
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
		labels = [int(line.strip().split('\t')[1]) for line in content]
		return  filenames, labels


@DATASETS.register_module()
class CrossDomainDataset(data.Dataset):
	def __init__(self,config):
		super().__init__()

		#Face data loading and initialize
		self.transforms = config.transforms
		self.num_points = config.num_points
		self.face_root = os.path.abspath(config.face_root)
		#self.folder = 'FRGC_virtual_id_aug2_normal' # need to be filled
		#self.data_dir = os.path.join(self.face_root, self.folder)
		self.ln=64
		self.train = config.train
		if self.train:
				self.files, self.labels = _get_data_files(
										os.path.join(self.face_root, 'FRGC_virtual_id_all.txt')
										)
		else:
				self.files, self.labels = _get_data_files(
										os.path.join(self.face_root, 'FRGC_virtual_id_all.txt')
										)
		self.data=self.files
		self.face_len=len(self.files)
  
		#Object data loading and initialize
		self.object_root=config.object_root
		self.data_root=os.path.join(self.object_root,"ShapeNet-55")
		self.pc_root = os.path.join(self.object_root,"shapenet_pc")
		self.subset = "train"
		self.data_list_file = os.path.join(self.data_root, f'train.txt')
		self.test_data_list_file = os.path.join(self.data_root, 'test.txt')
		self.sample_points_num = 4096
		self.whole = True
		with open(self.data_list_file, 'r') as f:
			lines = f.readlines()
		if self.whole:
			with open(self.test_data_list_file, 'r') as f:
				test_lines = f.readlines()

			lines = test_lines + lines
		self.file_list = []
		self.labels_list=[]
		self.labels_list+=self.labels
		for line in lines:
			line = line.strip()
			taxonomy_id = line.split('-')[0]
			model_id = line.split('-')[1].split('.')[0]
			self.data.append(line)
			self.labels_list.append(list_value.index(taxonomy_id))

		#Scene data loading and initialize
		self.scene_root=config.scene_root
		self.S3DISDataset(data_root=self.scene_root)
		self.data=self.data+self.room_idxs.tolist()
		self.labels_list=self.labels_list+self.room_idxs.tolist()
		self.permutation = np.arange(self.npoints)

	def get_cls_num(self):
		cls_num=[]
		for i in range(55):
			cls_num.append(len([item for item in self.labels_list if item==i]))
		#cls_num.append(len(self.file_list))
		cls_num.append(self.face_len)
		print(cls_num)
		return cls_num

	def _get_data_files(self,list_filename):
		with open(list_filename) as f:
			content = f.readlines()
			filenames = [line.strip() for line in content]
		#filenames=[line.strip().split('/')[2]+'/'+line.strip().split('/')[3] for line in filenames]
		#labels = [int(line.strip().split('\t')[1]) for line in content]
		return  filenames#, labels

	def random_sample(self, pc, num):
		np.random.shuffle(self.permutation)
		pc = pc[self.permutation[:num]]
		return pc

	def S3DISDataset(self,split='train', data_root='/raid/gaoziqi/datasets/stanford_indoor3d', num_point=4096, test_area=5, block_size=1.0, sample_rate=1.0, transform=None):
		self.num_point = num_point
		self.block_size = block_size
		self.transform = transform
		rooms = sorted(os.listdir(data_root))
		rooms = [room for room in rooms if 'Area_' in room]
		if split == 'train':
			rooms_split = [room for room in rooms if not 'Area_{}'.format(test_area) in room]
		else:
			rooms_split = [room for room in rooms if 'Area_{}'.format(test_area) in room]
		self.room_points, self.room_labels = [], []
		self.room_coord_min, self.room_coord_max = [], []
		num_point_all = []
		labelweights = np.zeros(13)
		for room_name in tqdm(rooms_split, total=len(rooms_split)):
			room_path = os.path.join(data_root, room_name)
			room_data = np.load(room_path)  # xyzrgbl, N*7
			points, labels = room_data[:, 0:6], room_data[:, 6]  # xyzrgb, N*6; l, N
			tmp, _ = np.histogram(labels, range(14))
			labelweights += tmp
			coord_min, coord_max = np.amin(points, axis=0)[:3], np.amax(points, axis=0)[:3]
			self.room_points.append(points), self.room_labels.append(labels)
			self.room_coord_min.append(coord_min), self.room_coord_max.append(coord_max)
			num_point_all.append(labels.size)
		labelweights = labelweights.astype(np.float32)
		labelweights = labelweights / np.sum(labelweights)
		self.labelweights = np.power(np.amax(labelweights) / labelweights, 1 / 3.0)
		print(self.labelweights)
		sample_prob = num_point_all / np.sum(num_point_all)
		num_iter = int(np.sum(num_point_all) * sample_rate / num_point)
		room_idxs = []
		for index in range(len(rooms_split)):
			room_idxs.extend([index] * int(round(sample_prob[index] * num_iter)))
		self.room_idxs = np.array(room_idxs)
		print("Totally {} samples in {} set.".format(len(self.room_idxs), split))
  
  
	def __getitem__(self, idx):
		file,label=self.data[idx],self.labels_list[idx]

		if np.array(file).dtype==int:
			#room_idx = self.room_idxs[idx]
			points = self.room_points[file]   # N * 6
			labels = self.room_labels[file]   # N
			N_points = points.shape[0]

			while (True):
				center = points[np.random.choice(N_points)][:3]
				block_min = center - [self.block_size / 2.0, self.block_size / 2.0, 0]
				block_max = center + [self.block_size / 2.0, self.block_size / 2.0, 0]
				point_idxs = np.where((points[:, 0] >= block_min[0]) & (points[:, 0] <= block_max[0]) & (points[:, 1] >= block_min[1]) & (points[:, 1] <= block_max[1]))[0]
				if point_idxs.size > 1024:
					break

			if point_idxs.size >= self.num_point:
				selected_point_idxs = np.random.choice(point_idxs, self.num_point, replace=False)
			else:
				selected_point_idxs = np.random.choice(point_idxs, self.num_point, replace=True)

        # normalize
			selected_points = points[selected_point_idxs, :]  # num_point * 6
			current_points = np.zeros((self.num_point, 9))  # num_point * 9
			current_points[:, 6] = selected_points[:, 0] / self.room_coord_max[file][0]
			current_points[:, 7] = selected_points[:, 1] / self.room_coord_max[file][1]
			current_points[:, 8] = selected_points[:, 2] / self.room_coord_max[file][2]
			selected_points[:, 0] = selected_points[:, 0] - center[0]
			selected_points[:, 1] = selected_points[:, 1] - center[1]
			selected_points[:, 3:6] /= 255.0
			current_points[:, 0:6] = selected_points
			single_p1=current_points[:,0:3]
			#np.savetxt("scene.txt",current_points[:,0:6])
   			#current_labels = labels[selected_point_idxs]
			domain_label=2
		elif len(file.split("/"))>2:
			single_p1 = np.loadtxt(os.path.join(self.root, file))
			domain_label=1
			#single_p1_key=np.load(os.path.join(self.root,file).replace("FRGC_virtual_id_aug2_normal","FRGC_virtual_id_aug2_normal_key")+".npy")
			label=55
		else:
			# if file.split(".")[1]=="bin":
			# 	single_p1=np.fromfile("/raid/gaoziqi/datasets/sunrgbd/"+file, dtype=np.float32).reshape(-1, 6)
			# 	single_p1=single_p1[:,:3]
			# 	domain_label=2
			# 	single_p1,_ = pc_utils.random_sampling(single_p1, self.num_points, return_choices=True)

			# else:
			single_p1= IO.get(os.path.join(self.pc_path, file)).astype(np.float32)

			domain_label=0

		single_p1 = pc_normalize(single_p1)

		if self.num_points > single_p1.shape[0]:
			idx = np.ones(single_p1.shape[0], dtype=np.int32)
			idx[-1] = self.num_points - single_p1.shape[0] + 1
			single_p_part = np.repeat(single_p1, idx, axis=0)
		else:

			
			single_p_idx = np.arange(0, single_p1.shape[0])
			single_p_idx = np.random.choice(single_p_idx, size=(self.num_points,), replace=False)
			single_p_part = single_p1[single_p_idx, :]
		points1 = single_p_part.copy()
		
		# points1 and points2 are the same shape now
		pt_idxs1 = np.arange(0, points1.shape[0])
		#pt_idxs2 =np.arange(0, points2.shape[0])
		if self.train:
			np.random.shuffle(pt_idxs1)
			#np.random.shuffle(pt_idxs2)

		current_points1= points1[pt_idxs1]
		if self.transforms is not None:
			current_points1 = self.transforms(current_points1)
			#center=self.transforms(single_p1_key)
			#current_points2 = self.transforms(current_points2)
		else:
			current_points1 = torch.from_numpy(current_points1).float()
			#center=torch.from_numpy(single_p1_key).float()
			#current_points2 = torch.from_numpy(current_points2).float()

		label = torch.Tensor([label]).type(torch.LongTensor)
		domain_label = torch.Tensor([domain_label]).type(torch.LongTensor)
		current_points1=current_points1[...,:3].contiguous()

		return current_points1,domain_label#,labels_face,data,labels_object

	def __len__(self):
		return len(self.data)


