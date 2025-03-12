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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
index = str(BASE_DIR).index('data')
if not BASE_DIR[0:index] in sys.path:
	sys.path.append(BASE_DIR[0:index])
	sys.path.append(os.path.join(BASE_DIR[0:index], 'utils'))

#import utils.pointnet2_utils as pointnet2_utils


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

class BU3DFE(data.Dataset):
	def __init__(self, num_points,train_files,train=True):
		super().__init__()

#		self.transforms = transforms
		self.num_points = num_points
		self.train_files=train_files
		self.files = [line.strip().split(' ')[0] for line in self.train_files]
		self.labels = [int(line.strip().split(' ')[1]) for line in self.train_files]
		self.train=train

		self.transforms=None
		#print(self.files[0:10], self.labels[0:10])
		#self.points = []
		#np.random.seed(19970513)
		#self.pair_files = self.form_positive_pair(self.files, self.labels)
		#self.points = np.stack(self.points, axis=0) # need to be tested
		#self.points = np.array(self.points)
		#self.labels = np.array(self.labels)

	def __getitem__(self, idx):
		file1, label1 = self.files[idx],self.labels[idx]
		#print(file1)       
		single_p1 = np.loadtxt(os.path.join("/data/gaoziqi/data-free-FR/data/Only_pts_BU3DFE",file1))
		single_p1 = pc_normalize(single_p1)
		#single_p1_key = np.load(os.path.join(self.root,self.folder,"PC_downsample_key",file1+".npy"))
		#single_p1_key = pc_normalize(single_p1_key)
		#print(single_p1.shape)
		#single_p2 = np.loadtxt(os.path.join("/data1/gaoziqi/3DFaceMAE-copy/data", file2))
		#single_p2 = pc_normalize(single_p2)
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
		# if self.num_high_points<high_single_p2.shape[0]:
		# 	high_single_p_idx = np.arange(0, high_single_p2.shape[0])
		# 	high_single_p_idx = np.random.choice(high_single_p_idx, size=(self.num_high_points,), replace=False)
		# 	high_single_p_part = high_single_p2[high_single_p_idx, :]
		# else:
		# 	idx = np.ones(high_single_p2.shape[0], dtype=np.int32)
		# 	idx[-1] = self.num_high_points - high_single_p2.shape[0] + 1
		# 	high_single_p_part = np.repeat(high_single_p2, idx, axis=0)
		#points2 = single_p_part.copy()
		#high_points2=high_single_p_part.copy()
		# points1 and points2 are the same shape now
		pt_idxs1 = np.arange(0, points1.shape[0])
		#pt_idxs2 =np.arange(0, points2.shape[0])
		#high_pt_idxs1 = np.arange(0, high_points1.shape[0])
		#high_pt_idxs2 =np.arange(0, high_points2.shape[0])
		if self.train:
			np.random.shuffle(pt_idxs1)
			#np.random.shuffle(pt_idxs2)
		#	np.random.shuffle(high_pt_idxs1)
		#	np.random.shuffle(high_pt_idxs2)
		current_points1 = points1[pt_idxs1]#, points2[pt_idxs2]
	#	high_current_points1, high_current_points2 = high_points1[high_pt_idxs1], high_points2[high_pt_idxs2]		
		if self.transforms is not None:
			current_points1 = self.transforms(current_points1)
			#current_points2 = self.transforms(current_points2)
			#single_p1_key=self.transforms(single_p1_key)
			#single_p2_key=self.transforms(single_p2_key)
		else:
			current_points1 = torch.from_numpy(current_points1).float()
			#current_points2 = torch.from_numpy(current_points2).float()
			#single_p1_key=torch.from_numpy(single_p1_key).float()
			#single_p2_key=torch.from_numpy(single_p2_key).float()

		label1 = torch.Tensor([label1]).type(torch.LongTensor)
		#label2 = torch.Tensor([label2]).type(torch.LongTensor)
		if label1==6:
			label1=label1-1
		# if label2==6:
		# 	label2=label2-1
		#sphere1=self.xyz2sphere(current_points1)
		#sphere2=self.xyz2sphere(current_points2)
		#current_points1=torch.cat([current_points1,sphere1],dim=-1)
		#current_points2=torch.cat([current_points2,sphere2],dim=-1)
		#partial_1,hole=make_holes_pcd_2(current_points1,0.35)
		#partial_2,hole=make_holes_pcd_2(current_points2,0.35)        
		return current_points1, label1#, current_points2,label2

	def __len__(self):
		return len(self.files)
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
class BU3DFE_eval(data.Dataset):
	def __init__(self, num_points, root, transforms=None, task='id'):
		super().__init__()

		self.transforms = transforms
		self.num_points = num_points
		self.root = os.path.abspath(root)
		self.folder = 'Only_pts_BU3DFE'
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
				idxs = np.random.choice(single_p.shape[0], self.num_points, replace=False)
				single_p_part = single_p[idxs].copy()
				# single_p_tensor = torch.from_numpy(single_p).type(torch.FloatTensor).cuda()
				# single_p_tensor = single_p_tensor.unsqueeze(0) # change to (1, N, 3)
				# fps_idx = pointnet2_utils.furthest_point_sample(single_p_tensor,self.num_points) # (1, npoint)
				# single_p_tensor = pointnet2_utils.gather_operation(single_p_tensor.transpose(1,2).contiguous(), 
				# 													fps_idx).transpose(1,2).contiguous() # (1, npoint, 3)
				# single_p_part = single_p_tensor.squeeze(0).cpu().numpy()
				"""if file.split(os.path.sep)[-1] in ['F0001_AN01WH_F3D', 'M0001_SU04AM_F3D']:
					fn_tmp = file.split(os.path.sep)[-1] + '_sampled'
					project_dir = '/home/cv_jcy/Pytorch_Workspace/Relation-Shape-CNN'
					np.savetxt(os.path.join(project_dir,'log/inter_data', fn_tmp), single_p_part, delimiter=' ')
				"""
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


if __name__ == '__main__':
	"""dset = BU3DFE(4000, "/home/cv_jcy/Pytorch_Workspace/pointnet.pytorch/3d_dataset/", train=True)
	print(len(dset), dset.points.shape)
	print(dset[99][0])
	print(dset[99][1])
	print(len(dset))"""
	"""
	dset2 = BU3DFE_eval(5000, "/home/cv_jcy/Pytorch_Workspace/pointnet.pytorch/3d_dataset/")
	print(dset2[99][0].shape)
	print(dset2[99][1].shape)
	print('dataset have '+ str(len(dset2)) +' samples')
	"""

	train_set = BU3DFE_train_pair(500, root = "/home/cv_jcy/Pytorch_Workspace/pointnet.pytorch/3d_dataset/")
	print("dataset size: {}".format(len(train_set)))
	print(train_set[20][0].shape, train_set[20][1], train_set[20][2].shape, train_set[20][3])