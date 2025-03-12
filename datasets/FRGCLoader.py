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
def don_segment(points, threshold, radius_s, radius_l):
		
		cloud_o3d = o3d.pybind.geometry.PointCloud()
		cloud_o3d.points = o3d.utility.Vector3dVector(points.cpu().detach().numpy())
		cloud_o3d.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius_s, 64))
		print(points.size())
		#print("2")
		normals = np.array(cloud_o3d.normals)
		cloud_o3d.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius_l, 64))
		normall = np.asarray(cloud_o3d.normals)
		don = (normals - normall) / 2
		#print(don)
		removed = []
		for j in range(points.shape[0]):
			mod = np.linalg.norm(don[j])
			#print(mod)
			if mod >= threshold:
				removed.append(j)
		#print(len(removed))
			#print(points[i].size())
		small_points=points[removed,:]
		#print(small_points.size())
		small_points=misc.fps(small_points.unsqueeze(0).cuda(),128)
            #points_list=torch.cat([points_list,small_points],dim=0)    
            #print(small_points.size())
            #np.savetxt("test.txt",small_points.squeeze(0).cpu().detach().numpy())
            #sys.exit(0)
        #removed=torch.stack(removed)
		return small_points.squeeze(0)
def _get_data_files(list_filename):
	with open(list_filename) as f:
		content = f.readlines()
		filenames = [line.strip().split('\t')[0] for line in content]
		labels = [int(line.strip().split('\t')[1]) for line in content]
		return  filenames, labels

class BU3_Bos(data.Dataset):
	def __init__(self, num_points, root, transforms=None, train=True, task='id'):
		super().__init__()

		self.transforms = transforms
		self.num_points = num_points
		self.root = os.path.abspath(root)
		self.folder = 'BU3_Bos'
		self.data_dir = os.path.join(self.root, self.folder)

		self.train = train
		if task=='expression':
			if self.train:
				self.files, self.labels = _get_data_files(
											os.path.join(self.data_dir, 'train_expression_0.txt')
											)
			else:
				self.files, self.labels = _get_data_files(
											os.path.join(self.data_dir, 'test_expression_0.txt')
											)
		elif task=='id':
			if self.train:
				self.files, self.labels = _get_data_files(
											os.path.join(self.data_dir, 'BU3DFEandBos_id_all.txt')
											)

		# self.points = []
		np.random.seed(19970513)
		# self.points = np.stack(self.points, axis=0) # need to be tested
		# self.labels = np.array(self.labels)

	def __getitem__(self, idx):
		point_file, this_label = self.files[idx], self.labels[idx]
		single_p = np.loadtxt(os.path.join(self.root, point_file)) # or self.data_dir
		single_p = pc_normalize(single_p)
		if self.num_points > single_p.shape[0]:
			idx = np.ones(single_p.shape[0], dtype=np.int32)
			idx[-1] = self.num_points - single_p.shape[0] + 1
			single_p_part = np.repeat(single_p, idx, axis=0)
		else:
			# single_p_tensor = torch.from_numpy(single_p).type(torch.FloatTensor).cuda()
			# single_p_tensor = single_p_tensor.unsqueeze(0) # change to (1, N, 3)
			# fps_idx = pointnet2_utils.furthest_point_sample(single_p_tensor,self.num_points) # (1, npoint)
			# single_p_tensor = pointnet2_utils.gather_operation(single_p_tensor.transpose(1,2).contiguous(), 
			# 													fps_idx).transpose(1,2).contiguous() # (1, npoint, 3)
			# single_p_part = single_p_tensor.squeeze(0).cpu().numpy()
			single_p_idx = np.arange(0, single_p.shape[0])
			single_p_idx = np.random.choice(single_p_idx, size=(self.num_points,), replace=False)
			single_p_part = single_p[single_p_idx, :]

		points = single_p_part.copy()

		pt_idxs = np.arange(0, points.shape[0])
		if self.train:
			np.random.shuffle(pt_idxs)

		current_points = points[idx, pt_idxs]
		if self.transforms is not None:
			current_points = self.transforms(current_points)
		else:
			current_points = torch.from_numpy(current_points).float()

		label = torch.tensor([this_label], dtype=torch.long)

		return current_points, label

	def __len__(self):
		return len(self.files)

class FRGC_eval(data.Dataset):
	def __init__(self, num_points, root, transforms=None, task='id'):
		super().__init__()

		self.transforms = transforms
		self.num_points = num_points
		self.root = os.path.abspath(root)
		#self.folder = 'Only_pts_Bos'
		self.folder = 'FRGC_Downsample'
		self.data_dir = os.path.join(self.root, self.folder)

		if task=='id' :
			self.probe_files, self.probe_labels = _get_data_files(
										os.path.join(self.data_dir, 'probe.txt')
										)
			
			self.gallery_files, self.gallery_labels = _get_data_files(
										os.path.join(self.data_dir, 'gallery.txt')
										)

		self.probe_points = []
		self.gallery_points = []
		for file in self.probe_files:
			single_p = np.loadtxt(os.path.join(self.root, file))
			single_p = pc_normalize(single_p)
			if self.num_points > single_p.shape[0]:
				idx = np.ones(single_p.shape[0], dtype=np.int32)
				idx[-1] = self.num_points - single_p.shape[0] + 1
				single_p_part = np.repeat(single_p, idx, axis=0)
			else:
				#idxs = np.random.choice(single_p.shape[0], self.num_points, replace=False)
				#single_p_part = single_p[idxs].copy()
				single_p_tensor = torch.from_numpy(single_p).type(torch.FloatTensor).cuda()
				single_p_tensor = single_p_tensor.unsqueeze(0) # change to (1, N, 3)
				fps_idx = pointnet2_utils.furthest_point_sample(single_p_tensor,self.num_points) # (1, npoint)
				single_p_tensor = pointnet2_utils.gather_operation(single_p_tensor.transpose(1,2).contiguous(), 
																	fps_idx).transpose(1,2).contiguous() # (1, npoint, 3)
				single_p_part = single_p_tensor.squeeze(0).cpu().numpy()

			#print(single_p.shape)
			self.probe_points.append(single_p_part)
				
		self.probe_points = np.stack(self.probe_points, axis=0)
		self.probe_labels = np.array(self.probe_labels)
		

	def __getitem__(self, idx):
		#pt_idxs = np.arange(0, self.points.shape[1])
		#np.random.shuffle(pt_idxs)

		current_points = self.probe_points[idx, :].copy()
		if self.transforms is not None:
			current_points = self.transforms(current_points)
		else:
			current_points = torch.from_numpy(current_points).float()

		probe_label = torch.Tensor([self.probe_labels[idx]]).type(torch.LongTensor)

		return current_points, probe_label

	def __len__(self):
		return self.probe_points.shape[0]

	def get_gallery(self):
		for file in self.gallery_files:
			single_p = np.loadtxt(os.path.join(self.root, file))
			single_p = pc_normalize(single_p)
			if self.num_points > single_p.shape[0]:
				idx = np.ones(single_p.shape[0], dtype=np.int32)
				idx[-1] = self.num_points - single_p.shape[0] + 1
				single_p_part = np.repeat(single_p, idx, axis=0)
			else:
				#idxs = np.random.choice(single_p.shape[0], self.num_points, replace=False)
				#single_p_part = single_p[idxs].copy()
				single_p_tensor = torch.from_numpy(single_p).type(torch.FloatTensor).cuda()
				single_p_tensor = single_p_tensor.unsqueeze(0) # change to (1, N, 3)
				fps_idx = pointnet2_utils.furthest_point_sample(single_p_tensor,self.num_points) # (1, npoint)
				single_p_tensor = pointnet2_utils.gather_operation(single_p_tensor.transpose(1,2).contiguous(), 
																	fps_idx).transpose(1,2).contiguous() # (1, npoint, 3)
				single_p_part = single_p_tensor.squeeze(0).cpu().numpy()

			#print(single_p.shape)
			self.gallery_points.append(single_p_part)

		self.gallery_points = np.stack(self.gallery_points, axis=0)  # need to be tested
		self.gallery_labels = np.array(self.gallery_labels)

		if self.transforms is not None:
			g_points = self.transforms(self.gallery_points)
		else:
			g_points = torch.from_numpy(self.gallery_points).float()

		g_labels = torch.from_numpy(self.gallery_labels).type(torch.LongTensor)
		return g_points, g_labels


class FRGC_train_pair(data.Dataset):
	def __init__(self, num_points, root, transforms=None, train=True):
		super().__init__()

		self.transforms = transforms
		self.num_points = num_points
		self.root = os.path.abspath(root)
		self.folder = 'FRGC_virtual_id_aug2_normal' # need to be filled
		self.data_dir = os.path.join(self.root, self.folder)
		#self.syn_data=os.listdir("./data/syn_Data/")
		self.train = train
		if self.train:
			self.files, self.labels = _get_data_files(
										os.path.join(self.data_dir, 'FRGC_virtual_id_all.txt')
										)
		else:
			self.files, self.labels = _get_data_files(
										os.path.join(self.data_dir, 'FRGC_virtual_id_all.txt')
										)
		#self.files=self.files+self.syn_data
		# self.pair_files = self.form_pair()
		self.pair_files = self.form_positive_pair(self.files, self.labels)

		#self.points1 = np.stack(self.points1, axis=0) # need to be tested
		#self.points2 = np.stack(self.points2, axis=0)
		##self.points = np.array(self.points)
		#self.labels1 = np.array(self.labels1)
		#self.labels2 = np.array(self.labels2)

	def __getitem__(self, idx):
		file1, label1, file2, label2 = self.pair_files[idx]
		single_p1 = np.loadtxt(os.path.join(self.root, file1))
		single_p1 = pc_normalize(single_p1)

		single_p2 = np.loadtxt(os.path.join(self.root, file2))
		single_p2 = pc_normalize(single_p2)
		if self.num_points > single_p1.shape[0]:
			idx = np.ones(single_p1.shape[0], dtype=np.int32)
			idx[-1] = self.num_points - single_p1.shape[0] + 1
			single_p_part = np.repeat(single_p1, idx, axis=0)
		else:
			# single_p_tensor = torch.from_numpy(single_p1).type(torch.FloatTensor).cuda()
			# single_p_tensor = single_p_tensor.unsqueeze(0) # change to (1, N, 3)
			# fps_idx = pointnet2_utils.furthest_point_sample(single_p_tensor,self.num_points) # (1, npoint)
			# single_p_tensor = pointnet2_utils.gather_operation(single_p_tensor.transpose(1,2).contiguous(), 
			# 													fps_idx).transpose(1,2).contiguous() # (1, npoint, 3)
			# single_p_part = single_p_tensor.squeeze(0).cpu().numpy()
			
			single_p_idx = np.arange(0, single_p1.shape[0])
			single_p_idx = np.random.choice(single_p_idx, size=(self.num_points,), replace=False)
			single_p_part = single_p1[single_p_idx, :]

		points1 = single_p_part.copy()

		if self.num_points > single_p2.shape[0]:
			idx = np.ones(single_p2.shape[0], dtype=np.int32)
			idx[-1] = self.num_points - single_p2.shape[0] + 1
			single_p_part = np.repeat(single_p2, idx, axis=0)
		else:		
			# single_p_tensor = torch.from_numpy(single_p2).type(torch.FloatTensor).cuda()
			# single_p_tensor = single_p_tensor.unsqueeze(0) # change to (1, N, 3)
			# fps_idx = pointnet2_utils.furthest_point_sample(single_p_tensor,self.num_points) # (1, npoint)
			# single_p_tensor = pointnet2_utils.gather_operation(single_p_tensor.transpose(1,2).contiguous(), 
			# 													fps_idx).transpose(1,2).contiguous() # (1, npoint, 3)
			# single_p_part = single_p_tensor.squeeze(0).cpu().numpy()
			
			single_p_idx = np.arange(0, single_p2.shape[0])
			single_p_idx = np.random.choice(single_p_idx, size=(self.num_points,), replace=False)
			single_p_part = single_p2[single_p_idx, :]
		#print(single_p_part.shape)
		points2 = single_p_part.copy()
		
		# points1 and points2 are the same shape now
		pt_idxs1 = np.arange(0, points1.shape[0])
		pt_idxs2 =np.arange(0, points2.shape[0])
		if self.train:
			np.random.shuffle(pt_idxs1)
			np.random.shuffle(pt_idxs2)

		current_points1, current_points2 = points1[pt_idxs1], points2[pt_idxs2]
		if self.transforms is not None:
			current_points1 = self.transforms(current_points1)
			current_points2 = self.transforms(current_points2)
		else:
			current_points1 = torch.from_numpy(current_points1).float()
			current_points2 = torch.from_numpy(current_points2).float()

		label1 = torch.Tensor([label1]).type(torch.LongTensor)
		label2 = torch.Tensor([label2]).type(torch.LongTensor)

		current_points1=current_points1[...,:3].contiguous()
		current_points2=current_points2[...,:3].contiguous()
		return current_points1, label1, current_points2, label2

	def __len__(self):
		return len(self.files)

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
			# 	if filelist2[this_label][j] == this_name:
			# 		pos = j
			# 		break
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
		#	print(pair_list[i])
		return pair_list

	@staticmethod
	def form_positive_pair(files, labels):
		filelist2 = {}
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
			# 	if this_name == filelist2[this_label][j]:
			# 		pos = j
			# 		break
			pos = filelist2[this_label].index(this_name)
			idx = (pos+1) % len(filelist2[this_label])
			pair_list.append((this_name, this_label, filelist2[this_label][idx], this_label))
		return pair_list
class synthetic_train(data.Dataset):
	def __init__(self, num_points, root,dataset, transforms=None, train=True):
		super().__init__()

		self.transforms = transforms
		self.num_points = num_points
		self.root = os.path.abspath(root)
		if dataset=="frgc":
			self.folder = 'FRGC_virtual_id_aug2_normal' # need to be filled
			self.data_dir = os.path.join(self.root, self.folder)
		#self.data=os.listdir("./data/syn_Data/")
		# self.data=np.load("./data/generated_face_1.npy")
		# self.data=torch.FloatTensor(self.data)
		# self.data2=np.load("./data/generated_face_2.npy")
		# self.data2=torch.FloatTensor(self.data2)
		# self.data=torch.cat((self.data,self.data2),dim=0)
		self.ln=64
		self.train = train
		if dataset=='frgc':
			if self.train:
				self.files, self.labels = _get_data_files(
										os.path.join(self.data_dir, 'FRGC_virtual_id_all.txt')
										)
			else:
				self.files, self.labels = _get_data_files(
										os.path.join(self.data_dir, 'FRGC_virtual_id_all.txt')
										)
		elif dataset=='CASIA':
			self.files=self._get_data_files("/data1/gaoziqi/PSF-main/train.txt")
		self.data=self.files
		self.face_len=len(self.files)
  		#print(len(self.files))
		# self.pair_files = self.form_pair()
		#self.pair_files = self.form_positive_pair(self.files, self.labels)

		#self.points1 = np.stack(self.points1, axis=0) # need to be tested
		#self.points2 = np.stack(self.points2, axis=0)
		##self.points = np.array(self.points)
		#self.labels1 = np.array(self.labels1)
		#self.labels2 = np.array(self.labels2)
		self.data_root="/data/gaoziqi/data-free-FR/data/ShapeNet55-34/ShapeNet-55"
		self.pc_path = "/data/gaoziqi/data-free-FR/data/ShapeNet55-34/shapenet_pc"
		self.subset = "train"
		self.npoints = 8192

		self.data_list_file = os.path.join(self.data_root, f'train.txt')
		test_data_list_file = os.path.join(self.data_root, 'test.txt')
		self.sample_points_num = 4096
		self.whole = True
        #print_log(f'[DATASET] sample out {self.sample_points_num} points', logger = 'ShapeNet-55')
        #print_log(f'[DATASET] Open file {self.data_list_file}', logger = 'ShapeNet-55')
		with open(self.data_list_file, 'r') as f:
			lines = f.readlines()
		if self.whole:
			with open(test_data_list_file, 'r') as f:
				test_lines = f.readlines()
			#print_log(f'[DATASET] Open file {test_data_list_file}', logger = 'ShapeNet-55')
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
		f=open("/raid/gaoziqi/datasets/sunrgbd/sunrgbd_infos_train.pkl","rb")
		val_data=open("/raid/gaoziqi/datasets/sunrgbd/sunrgbd_infos_val.pkl","rb")
		scene_data=pickle.load(f)
		val_data=pickle.load(val_data)
		val_list=[item["pts_path"] for item in val_data]
		scene_list=[item["pts_path"] for item in scene_data]
		#print(len(val_list+scene_list))
		self.S3DISDataset()
		self.data=self.data+self.room_idxs.tolist()
		self.labels_list=self.labels_list+self.room_idxs.tolist()
		#self.labels_list
		#print_log(f'[DATASET] {len(self.file_list)} instances were loaded', logger = 'ShapeNet-55')
		self.permutation = np.arange(self.npoints)
		#for i,data in enumerate(cate_to_synsetid):
	def get_cls_num(self):
		cls_num=[]
		for i in range(55):
			cls_num.append(len([item for item in self.labels_list if item==i]))
		#cls_num.append(len(self.file_list))
		cls_num.append(self.face_len)
		print(cls_num)
		return cls_num
	def xyz2sphere(self,xyz, normalize=True):
		rho = torch.sqrt(torch.sum(torch.pow(xyz, 2), dim=-1, keepdim=True))
		rho = torch.clamp(rho, min=0)  # range: [0, inf]
		theta = torch.acos(xyz[..., 2, None] / rho)  # range: [0, pi]
		phi = torch.atan2(xyz[..., 1, None], xyz[..., 0, None])  # range: [-pi, pi]
    # check nan
		idx = rho == 0
		theta[idx] = 0
		if normalize:
			theta = theta / np.pi  # [0, 1]
			phi = phi / (2 * np.pi) + .5  # [0, 1]
		out = torch.cat([rho, theta, phi], dim=-1)
		return out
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
		#file1, label1, file2, label2 = self.pair_files[idx]
		file,label=self.data[idx],self.labels_list[idx]
		#sample = self.file_list[idx%len(self.file_list)]

		#data = IO.get(os.path.join(self.pc_path, file)).astype(np.float32)
		#labels_object=sample['taxonomy_id']
		#data = self.random_sample(data, self.sample_points_num)
		#data = pc_normalize(data)

		#sdata = torch.from_numpy(data).float()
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
			if file.split(".")[1]=="bin":
				single_p1=np.fromfile("/raid/gaoziqi/datasets/sunrgbd/"+file, dtype=np.float32).reshape(-1, 6)
				single_p1=single_p1[:,:3]
				domain_label=2
				#np.savetxt("scene_100000.txt",single_p1)
				single_p1,_ = pc_utils.random_sampling(single_p1, self.num_points, return_choices=True)
				#np.savetxt("scene_100000.txt",single_p1)
				#np.savetxt("scene.txt",single_p1)
				#sys.exit()
    			#print(single_p1.shape)
				#single_p1 = misc.fps(single_p1, self.num_points)
			else:
				single_p1= IO.get(os.path.join(self.pc_path, file)).astype(np.float32)
		# 	single_p1 = pd.read_csv(os.path.join(self.root,"syn_Data",file),sep=" ")
		# 	single_p1_key=np.load(os.path.join(self.root,"syn_Data_key",file+".npy"))
		# 	data_frames = pd.DataFrame(single_p1)
		# #np.genfromtxt(single_p1)
		# 	single_p1 = np.array(data_frames.values)
			#labels=0
				domain_label=0
		#single_p1.shape=(-1,3)
		#single_p1=np.array(single_p1)
		#print(single_p1)
		single_p1 = pc_normalize(single_p1)

		if self.num_points > single_p1.shape[0]:
			idx = np.ones(single_p1.shape[0], dtype=np.int32)
			idx[-1] = self.num_points - single_p1.shape[0] + 1
			single_p_part = np.repeat(single_p1, idx, axis=0)
		else:
			# single_p_tensor = torch.from_numpy(single_p1).type(torch.FloatTensor).cuda()
			# single_p_tensor = single_p_tensor.unsqueeze(0) # change to (1, N, 3)
			# fps_idx = pointnet2_utils.furthest_point_sample(single_p_tensor,self.num_points) # (1, npoint)
			# single_p_tensor = pointnet2_utils.gather_operation(single_p_tensor.transpose(1,2).contiguous(), 
			# 													fps_idx).transpose(1,2).contiguous() # (1, npoint, 3)
			# single_p_part = single_p_tensor.squeeze(0).cpu().numpy()
			
			single_p_idx = np.arange(0, single_p1.shape[0])
			single_p_idx = np.random.choice(single_p_idx, size=(self.num_points,), replace=False)
			single_p_part = single_p1[single_p_idx, :]
		points1 = single_p_part.copy()

		# if self.num_points > single_p2.shape[0]:
		# 	idx = np.ones(single_p2.shape[0], dtype=np.int32)
		# 	idx[-1] = self.num_points - single_p2.shape[0] + 1
		# 	single_p_part = np.repeat(single_p2, idx, axis=0)
		# else:		
		# 	# single_p_tensor = torch.from_numpy(single_p2).type(torch.FloatTensor).cuda()
		# 	# single_p_tensor = single_p_tensor.unsqueeze(0) # change to (1, N, 3)
		# 	# fps_idx = pointnet2_utils.furthest_point_sample(single_p_tensor,self.num_points) # (1, npoint)
		# 	# single_p_tensor = pointnet2_utils.gather_operation(single_p_tensor.transpose(1,2).contiguous(), 
		# 	# 													fps_idx).transpose(1,2).contiguous() # (1, npoint, 3)
		# 	# single_p_part = single_p_tensor.squeeze(0).cpu().numpy()
			
		# 	single_p_idx = np.arange(0, single_p2.shape[0])
		# 	single_p_idx = np.random.choice(single_p_idx, size=(self.num_points,), replace=False)
		# 	single_p_part = single_p2[single_p_idx, :]
		#print(single_p_part.shape)
		#points2 = single_p_part.copy()
		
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
		#labels_face = torch.Tensor([labels_face]).type(torch.LongTensor)
		#labels_object = torch.Tensor([labels_object]).type(torch.LongTensor)
		current_points1=current_points1[...,:3].contiguous()
		#print(center.size())
		#center=
		#sphere=self.xyz2sphere(current_points1)
		return current_points1,domain_label#,labels_face,data,labels_object

	def __len__(self):
		return len(self.data)


if __name__ == '__main__':
	"""dset = Bosphorus(4000, "/home/cv_jcy/Pytorch_Workspace/pointnet.pytorch/3d_dataset/", train=True)
	print(len(dset), dset.points.shape)
	print(dset[99][0])
	print(dset[99][1])
	print(len(dset))"""

	# eval_set = FRGC_eval(500, root="/home/cv_jcy/Pytorch_Workspace/pointnet.pytorch/3d_dataset/")
	# print(eval_set[0][0].shape)
	# print(eval_set[0][1].shape)
	# gpts, glabels = eval_set.get_gallery()
	# print('gallery points: {} \t gallery labels: {}'.format(gpts.shape, glabels.shape))
	# print(len(eval_set))

	pair_set = FRGC_train_pair(100, root="/home/cv_jcy/Pytorch_Workspace/pointnet.pytorch/3d_dataset/")
	print(pair_set.pair_files[0:10])

