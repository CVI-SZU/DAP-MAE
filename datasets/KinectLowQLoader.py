# -*- coding: utf-8 -*-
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
#import deepcopy
from pcutils import make_holes_pcd_2
import multiprocessing
#multiprocessing.set_start_method('spawn')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
index = str(BASE_DIR).index('data')
if not BASE_DIR[0:index] in sys.path:
	sys.path.append(BASE_DIR[0:index])
sys.path.append(os.path.join(BASE_DIR, "../utils"))

import pointnet2_ops_lib.pointnet2_ops.pointnet2_utils as pointnet2_utils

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

class KinectLQ_train(data.Dataset):
	def __init__(self, num_points, root, transforms=None, train=True):
		super().__init__()

		self.transforms = transforms
		self.num_points = num_points
		self.root = os.path.abspath(root)
		self.folder = 'KinectLowQuality'
		self.data_dir = os.path.join(self.root, self.folder)
		self.train = train
		self.sub_folder="PC_downsample"
		if self.train:
			self.files, self.labels = _get_data_files(
										os.path.join(self.data_dir, 'protocol','P2', 'train_noau_du.txt')
										)
		else:
			self.files, self.labels = _get_data_files(
										os.path.join(self.data_dir, 'protocol', 'P2', 'train_noau_du.txt')
										)
		# self.points = []
		np.random.seed(19971216)
		#print(single_p.shape)
		# self.points.append(single_p_part)

		# self.points = np.stack(self.points, axis=0) # need to be tested
		# self.labels = np.array(self.labels)
		#print(self.labels.shape)

	def __getitem__(self, idx):
		point_file, this_label = self.files[idx], self.labels[idx]
		single_p = np.loadtxt(os.path.join(self.root,self.folder,self.sub_folder,  point_file))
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

		this_points = single_p_part.copy()
		pt_idxs = np.arange(0, this_points.shape[0])
		if self.train:
			np.random.shuffle(pt_idxs)
		current_points = this_points[pt_idxs]

		if self.transforms is not None:
			current_points = self.transforms(current_points)
		else:
			current_points = torch.from_numpy(current_points).float()

		label = torch.Tensor([this_label]).type(torch.LongTensor)
		return current_points, label

	def __len__(self):
		return len(self.files)

class KinectLQ_train_pair(data.Dataset):
	def __init__(self, num_points, root, transforms=None, train=True, format=None,subset_id=None):
		super().__init__()

		self.transforms = transforms
		self.num_points = num_points
		self.num_high_points=1024
		self.root = os.path.abspath(root)
		self.folder = 'KinectLowQuality'
		if format=="normal":
			self.sub_folder = "PC_with_normal"
		elif format=="removed":
			self.sub_folder = "PC_with_removed"
		elif format=="xyz":
			self.sub_folder="PC_downsample"
		elif format=="highlevel":
			self.sub_folder="PC_with_highlevel"
		self.data_dir = os.path.join(self.root, self.folder)
		print(self.num_points)
		self.train = train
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
		self.pair_files = self.form_positive_pair(self.files, self.labels)

		#self.points1 = np.stack(self.points1, axis=0) # need to be tested
		#self.points2 = np.stack(self.points2, axis=0)
		##self.points = np.array(self.points)
		#self.labels1 = np.array(self.labels1)
		#self.labels2 = np.array(self.labels2)

	def __getitem__(self, idx):
		#multiprocessing.set_start_method('spawn')
		file1, label1,sub_label1, file2, label2,sub_label2 = self.pair_files[idx]
		#print(file1)       
		single_p1 = np.loadtxt(os.path.join(self.root,self.folder,self.sub_folder,file1))
		single_p1 = pc_normalize(single_p1)
		#single_p1_key = np.load(os.path.join(self.root,self.folder,"PC_downsample_key",file1+".npy"))
		#single_p1_key = pc_normalize(single_p1_key)
		#print(single_p1.shape)
		single_p2 = np.loadtxt(os.path.join(self.root,self.folder,self.sub_folder, file2))
		single_p2 = pc_normalize(single_p2)
		#single_p2_key = np.load(os.path.join(self.root,self.folder,"PC_downsample_key",file2+".npy"))
		#single_p2_key = pc_normalize(single_p2_key)
		#single_p1,hole=make_holes_pcd_2(single_p1,0.35)
		#single_p2,hole=make_holes_pcd_2(single_p2,0.35) 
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
		# if self.num_high_points<high_single_p1.shape[0]:
		# 	high_single_p_idx = np.arange(0, high_single_p1.shape[0])
		# 	high_single_p_idx = np.random.choice(high_single_p_idx, size=(self.num_high_points,), replace=False)
		# 	high_single_p_part = high_single_p1[high_single_p_idx, :]
		# else:
		# 	idx = np.ones(high_single_p1.shape[0], dtype=np.int32)
		# 	idx[-1] = self.num_high_points - high_single_p1.shape[0] + 1
		# 	high_single_p_part = np.repeat(high_single_p1, idx, axis=0)
		points1 = single_p_part.copy()
		#high_points1=high_single_p_part.copy()
		#print(points1.shape)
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
		# if self.num_high_points<high_single_p2.shape[0]:
		# 	high_single_p_idx = np.arange(0, high_single_p2.shape[0])
		# 	high_single_p_idx = np.random.choice(high_single_p_idx, size=(self.num_high_points,), replace=False)
		# 	high_single_p_part = high_single_p2[high_single_p_idx, :]
		# else:
		# 	idx = np.ones(high_single_p2.shape[0], dtype=np.int32)
		# 	idx[-1] = self.num_high_points - high_single_p2.shape[0] + 1
		# 	high_single_p_part = np.repeat(high_single_p2, idx, axis=0)
		points2 = single_p_part.copy()
		#high_points2=high_single_p_part.copy()
		# points1 and points2 are the same shape now
		pt_idxs1 = np.arange(0, points1.shape[0])
		pt_idxs2 =np.arange(0, points2.shape[0])
		#high_pt_idxs1 = np.arange(0, high_points1.shape[0])
		#high_pt_idxs2 =np.arange(0, high_points2.shape[0])
		if self.train:
			np.random.shuffle(pt_idxs1)
			np.random.shuffle(pt_idxs2)
		#	np.random.shuffle(high_pt_idxs1)
		#	np.random.shuffle(high_pt_idxs2)
		current_points1, current_points2 = points1[pt_idxs1], points2[pt_idxs2]
	#	high_current_points1, high_current_points2 = high_points1[high_pt_idxs1], high_points2[high_pt_idxs2]		
		if self.transforms is not None:
			current_points1 = self.transforms(current_points1)
			current_points2 = self.transforms(current_points2)
			#single_p1_key=self.transforms(single_p1_key)
			#single_p2_key=self.transforms(single_p2_key)
		else:
			current_points1 = torch.from_numpy(current_points1).float()
			current_points2 = torch.from_numpy(current_points2).float()
			#single_p1_key=torch.from_numpy(single_p1_key).float()
			#single_p2_key=torch.from_numpy(single_p2_key).float()

		label1 = torch.Tensor([label1]).type(torch.LongTensor)
		label2 = torch.Tensor([label2]).type(torch.LongTensor)
		sub_label1 = torch.Tensor([sub_label1]).type(torch.LongTensor)
		sub_label2 = torch.Tensor([sub_label2]).type(torch.LongTensor)
		#sphere1=self.xyz2sphere(current_points1)
		#sphere2=self.xyz2sphere(current_points2)
		#current_points1=torch.cat([current_points1,sphere1],dim=-1)
		#current_points2=torch.cat([current_points2,sphere2],dim=-1)
		#partial_1,hole=make_holes_pcd_2(current_points1,0.35)
		#partial_2,hole=make_holes_pcd_2(current_points2,0.35)        
		return current_points1, label1, current_points2,label2

	def __len__(self):
		return len(self.pair_files)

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
			if "OC" in this_name:
				sub_label=0
			elif "FE" in this_name:
				sub_label=1
			elif "PS" in this_name:
				sub_label=2
			elif "NU" in this_name:
				sub_label=3
    
			if "OC" in filelist2[this_label][idx]:
				sub_label_2=0
			elif "FE" in filelist2[this_label][idx]:
				sub_label_2=1
			elif "PS" in filelist2[this_label][idx]:
				sub_label_2=2
			elif "NU" in filelist2[this_label][idx]:
				sub_label_2=3
    
			pair_list.append((this_name, this_label,sub_label, filelist2[this_label][idx], this_label,sub_label_2))
		return pair_list


class KinectLQ_eval(data.Dataset):
	def __init__(self, num_points, root, transforms=None, valtxt='TM_val_du.txt', format=None):
		super().__init__()

		self.transforms = transforms
		self.num_points = num_points
		self.num_high_points=1024
		self.root = os.path.abspath(root)
		self.folder = 'KinectLowQuality'
		if format=="normal":
			self.sub_folder = "PC_with_normal"
		elif format=="removed":
			self.sub_folder = "PC_with_removed"
		elif format=="xyz":
			self.sub_folder="PC_downsample"
		elif format=="highlevel":
			self.sub_folder="PC_with_highlevel"
		self.data_dir = os.path.join(self.root, self.folder)
		self.valtxt = valtxt

		self.probe_files, self.probe_labels = _get_data_files_test(
									os.path.join(self.data_dir, 'protocol', 'P2', self.valtxt)
									)
		
		self.gallery_files, self.gallery_labels = _get_data_files_test(
									os.path.join(self.data_dir, 'protocol', 'P2','new_gallery_val_du.txt')
									)

		self.probe_points = []
		self.gallery_points = []
		self.probe_high_points = []
		self.gallery_high_points = []


	#	self.probe_high_points=np.stack(self.probe_high_points,axis=0)
		#self.probe_points = np.stack(self.probe_points, axis=0)	
		#self.probe_labels = np.array(self.probe_labels)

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
	def __getitem__(self, idx):
		#pt_idxs = np.arange(0, self.points.shape[1])
		#np.random.shuffle(pt_idxs)
		#multiprocessing.set_start_method('spawn')

		name_idx=idx
		file=self.probe_files[idx]
		single_p = np.loadtxt(os.path.join(self.root,self.data_dir,self.sub_folder, file))
		single_p = pc_normalize(single_p)
		#high_single_p = np.load(os.path.join(self.root,self.data_dir,"PC_downsample_key", file+".npy"))
		#high_single_p = pc_normalize(high_single_p)
			#single_p,hole=make_holes_pcd_2(single_p,0.35)
			#single_p2,hole=make_holes_pcd_2(single_p2,0.35) 
			#print(single_p.shape)
		if self.num_points > single_p.shape[0]:
				idx = np.ones(single_p.shape[0], dtype=np.int32)
				idx[-1] = self.num_points - single_p.shape[0] + 1
				single_p_part = np.repeat(single_p, idx, axis=0)
		else:
				single_p_idx = np.arange(0, single_p.shape[0])
				idxs = np.random.choice(single_p.shape[0], size=(self.num_points,), replace=False)
				single_p_part = single_p[idxs,:].copy()
				#single_p_tensor = torch.from_numpy(single_p).type(torch.FloatTensor).cuda()
				#single_p_tensor = single_p_tensor.unsqueeze(0) # change to (1, N, 3)
				#fps_idx = pointnet2_utils.furthest_point_sample(single_p_tensor,self.num_points) # (1, npoint)
			#	single_p_tensor = pointnet2_utils.gather_operation(single_p_tensor.transpose(1,2).contiguous(), 
			#														fps_idx).transpose(1,2).contiguous() # (1, npoint, 3)
				#single_p_part = single_p_tensor.squeeze(0).cpu().numpy()
		points=single_p_part.copy()
		#print(points.shape)
		#if self.num_high_points > high_single_p.shape[0]:
		#		idx = np.ones(high_single_p.shape[0], dtype=np.int32)
	#			idx[-1] = self.num_high_points - high_single_p.shape[0] + 1
	#			single_p_part = np.repeat(high_single_p, idx, axis=0)
	#	else:
						#single_p_idx = np.arange(0, single_p2.shape[0])
			#single_p_idx = np.random.choice(single_p_idx, size=(self.num_points,), replace=False)
	#			single_p_idx = np.arange(0, high_single_p.shape[0])
	#			idxs = np.random.choice(single_p_idx, size=(self.num_high_points,), replace=False)
	#			single_p_part = high_single_p[idxs,:].copy()
				#single_p_tensor = torch.from_numpy(high_single_p).type(torch.FloatTensor).cuda()
				#single_p_tensor = single_p_tensor.unsqueeze(0) # change to (1, N, 3)
			#	fps_idx = pointnet2_utils.furthest_point_sample(single_p_tensor,self.num_high_points) # (1, npoint)
				#single_p_tensor = pointnet2_utils.gather_operation(single_p_tensor.transpose(1,2).contiguous(), 
				#													fps_idx).transpose(1,2).contiguous() # (1, npoint, 3)
				#single_p_part = single_p_tensor.squeeze(0).cpu().numpy()
			#print(single_p.shape)
	#	high_points=single_p_part.copy()
		#print(high_points.shape)
		pt_idxs1 = np.arange(0, points.shape[0])
		#pt_idxs2 =np.arange(0, points2.shape[0])
	#	high_pt_idxs1 = np.arange(0, high_points.shape[0])
		#high_pt_idxs2 =np.arange(0, high_points2.shape[0])
	#	if self.train:
	#		np.random.shuffle(pt_idxs1)
	#		np.random.shuffle(pt_idxs2)
	#		np.random.shuffle(high_pt_idxs1)
	#		np.random.shuffle(high_pt_idxs2)
		current_points = points[pt_idxs1]
	#	high_current_points = high_points[high_pt_idxs1]		
		if self.transforms is not None:
			current_points = self.transforms(current_points)
			#current_points2 = self.transforms(current_points2)
			#high_single_p=self.transforms(high_single_p)
		#	high_current_points2=self.transforms(high_current_points2)
		else:
			current_points = torch.from_numpy(current_points).float()
			#current_points2 = torch.from_numpy(current_points2).float()
			#high_single_p=torch.from_numpy(high_single_p).float()
			#igh_current_points2=torch.from_numpy(high_current_points2).float()
		#current_points = self.probe_points[idx, :].copy()
		#high_points=self.probe_high_points[idx,:].copy()
	#	if self.transforms is not None:
	#		current_points = self.transforms(points)
##			high_points = self.transforms(high_points)
#		else:
#			current_points = torch.from_numpy(points).float()
#			high_points = torch.from_numpy(high_points).float()
		#print(self.probe_labels[idx])
		#print(idx)
		probe_label = torch.Tensor([self.probe_labels[name_idx]]).type(torch.LongTensor)
		#sphere=self.xyz2sphere(current_points)
		#current_points=torch.cat([current_points,sphere],dim=-1)
		#print(probe_label.size())
		return current_points, probe_label

	def __len__(self):
		return len(self.probe_files)

	def get_gallery(self):
		for file in self.gallery_files:
			# single_p = np.loadtxt(os.path.join(self.root, file))
			single_p = np.loadtxt(os.path.join(self.root,self.data_dir,self.sub_folder, file))
			single_p = pc_normalize(single_p)
			#high_single_p = np.load(os.path.join(self.root,self.data_dir,"PC_downsample_key", file+".npy"))
			#high_single_p = pc_normalize(high_single_p)
			#single_p,hole=make_holes_pcd_2(single_p,0.35)
			if self.num_points > single_p.shape[0]:
				idx = np.ones(single_p.shape[0], dtype=np.int32)
				idx[-1] = self.num_points - single_p.shape[0] + 1
				single_p_part = np.repeat(single_p, idx, axis=0)
			else:
				# idxs = np.random.choice(single_p.shape[0], self.num_points, replace=False)
				# single_p_part = single_p[idxs].copy()
				single_p_tensor = torch.from_numpy(single_p).type(torch.FloatTensor).cuda()
				single_p_tensor = single_p_tensor.unsqueeze(0) # change to (1, N, 3)
				fps_idx = pointnet2_utils.furthest_point_sample(single_p_tensor,self.num_points) # (1, npoint)
				single_p_tensor = pointnet2_utils.gather_operation(single_p_tensor.transpose(1,2).contiguous(), 
																	fps_idx).transpose(1,2).contiguous() # (1, npoint, 3)
				single_p_part = single_p_tensor.squeeze(0).cpu().numpy()
			
			#print(single_p.shape)
			self.gallery_points.append(single_p_part)
			# if self.num_high_points > high_single_p.shape[0]:
			# 	idx = np.ones(high_single_p.shape[0], dtype=np.int32)
			# 	idx[-1] = self.num_high_points - high_single_p.shape[0] + 1
			# 	single_p_part = np.repeat(high_single_p, idx, axis=0)
			# else:
			# 	# idxs = np.random.choice(single_p.shape[0], self.num_points, replace=False)
			# 	# single_p_part = single_p[idxs].copy()
			# 	single_p_tensor = torch.from_numpy(high_single_p).type(torch.FloatTensor).cuda()
			# 	single_p_tensor = single_p_tensor.unsqueeze(0) # change to (1, N, 3)
			# 	fps_idx = pointnet2_utils.furthest_point_sample(single_p_tensor,self.num_high_points) # (1, npoint)
			# 	single_p_tensor = pointnet2_utils.gather_operation(single_p_tensor.transpose(1,2).contiguous(), 
			# 														fps_idx).transpose(1,2).contiguous() # (1, npoint, 3)
			# 	single_p_part = single_p_tensor.squeeze(0).cpu().numpy()

			#print(single_p.shape)
			#self.gallery_high_points.append(high_single_p)
		self.gallery_points = np.stack(self.gallery_points, axis=0)
		#self.gallery_high_points=np.stack(self.gallery_high_points,axis=0)  # need to be tested
		self.gallery_labels = np.array(self.gallery_labels)

		if self.transforms is not None:
			g_points = self.transforms(self.gallery_points)
			#g_high_points = self.transforms(self.gallery_high_points)
		else:
			g_points = torch.from_numpy(self.gallery_points).float()
			#g_high_points = torch.from_numpy(self.gallery_high_points).float()

		g_labels = torch.from_numpy(self.gallery_labels).type(torch.LongTensor)
		#sphere=self.xyz2sphere(g_points)
		#g_points=torch.cat([g_points,sphere],dim=-1)
		return g_points, g_labels

if __name__ == '__main__':
	"""dset = Bosphorus(4000, "/home/cv_jcy/Pytorch_Workspace/pointnet.pytorch/3d_dataset/", train=True)
	print(len(dset), dset.points.shape)
	print(dset[99][0])
	print(dset[99][1])
	print(len(dset))"""
	
	"""
	eval_set = KinectLQ_eval(500, root="/home/cv_jcy/Pytorch_Workspace/pointnet.pytorch/3d_dataset/")
	print(eval_set[0][0].shape)
	print(eval_set[0][1].shape)
	gpts, glabels = eval_set.get_gallery()
	print('gallery points: {} \t gallery labels: {}'.format(gpts.shape, glabels.shape))
	print(len(eval_set))
	"""
	pair_set = KinectLQ_train_pair(500, root="/home/cv_jcy/Pytorch_Workspace/pointnet.pytorch/3d_dataset/")
	print("dataset size: {}".format(len(pair_set)))
	print(pair_set[0][0].shape, pair_set[0][1], pair_set[0][2].shape, pair_set[0][3])
	pair_list2 = pair_set.form_positive_pair()
	print(pair_list2[:8])


