
import torch
import cv2
import os
import random
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import logging
# import albumentations as A
from torchvision import transforms
from torch.autograd import Variable
from skimage.transform import resize
# from glob import glob
# from util import gen_trimap, gen_trimap_bedlam
# from fast_fg import FB_blur_fusion_foreground_estimator_2,Gen_trimap
import torchvision.transforms.v2 as T
import torchvision.transforms.functional as F
import random
from PIL import Image
from torchvision.transforms.functional import adjust_gamma
from torchvision.transforms.functional import to_pil_image

#########################
## Data transformer
#########################
class RandomCropTransform(object):
        return sample

class ResizeTransform(object):
		return argv_transform
	


#########################
## Data Loader
#########################
class MattingDataset(torch.utils.data.Dataset):
	def __init__(self, img_folder, lab_folder, lab_values, transforms):
		
		self.samples=[]
		self.resize_transform = resize_transform
		self.crop_resize_transform = crop_resize_transform
		self.args = args
		self.logging = args.logging
		self.logging.info('===> Loading training set')
		self.samples += generate_paths_for_dataset(args)
		self.logging.info(f"\t--crop_size: {CROP_SIZE} | resize: {RESIZE_SIZE}")
		self.logging.info("\t--Valid Samples: {}".format(len(self.samples)))
		self.trimap_kernel_sizes = np.arange(10, 41)
		self.augmentation = JointTransform()

	
	def random_crop(self, img, h, w):
		if img.shape[0] < h or img.shape[1] < w:
			img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
			return img
		x = random.randint(0, img.shape[1]-w)
		y = random.randint(0, img.shape[0]-h)
		return img[y:y+h, x:x+w]

	def read_video(self, video_path, max_frames=None):
		cap = cv2.VideoCapture(video_path)
		fps = cap.get(cv2.CAP_PROP_FPS)
		frames = []
		count = 0
		while True:
			ret, frame = cap.read()
			if not ret:
				break
			frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
			frames.append(frame)
			count += 1
			if max_frames is not None and count >= max_frames:
				break
		cap.release()
		# (N, H, W, 3)
		return frames, fps

	def get_rgb_mask(self, rgb_video_names, sample_frames=1, sample_stride=1):
		video_name = rgb_video_names[0]
		rgbs, fps = self.read_video(video_name)
		# import ipdb;ipdb.set_trace()
		try:
			start_idx = np.random.randint(len(rgbs) - sample_frames + 1)
		except:
			start_idx = 0

		mask_frame_path = video_name.replace('training_videos_tar', 'training_masks_tar').replace('mp4/','masks/').replace('.mp4', '')
		mask_frame_paths = sorted(glob(mask_frame_path+'/*env.png'))

		rgb_frames = rgbs[start_idx:start_idx + sample_frames * sample_stride:sample_stride]
		mask_frame_paths = mask_frame_paths[start_idx:start_idx + sample_frames * sample_stride:sample_stride]

		mask_frames = []

		for mask_path in mask_frame_paths:
			mask = (255 - np.asarray(Image.open(mask_path))).astype(np.float32)
			mask_frames.append(mask)

		if 'closeup' in video_name:
			for idx in range(len(rgb_frames)):
				# rgb_frames[idx] = cv2.rotate(rgb_frames[idx], cv2.ROTATE_90_COUNTERCLOCKWISE)
				mask_frames[idx] = cv2.rotate(mask_frames[idx], cv2.ROTATE_90_CLOCKWISE)

				
		# rgb_frames = np.stack(rgb_frames, axis=0)
		# mask_frames = np.stack(mask_frames, axis=0)

		# pixel_values = torch.from_numpy(rgb_frames.transpose(0, 3, 1, 2))
		# mask_values = torch.from_numpy(mask_frames.transpose(0, 1, 2))

		# # if 'closeup' in video_name:
		# #     pixel_values = pixel_values.permute(0, 1, 3, 2)

		# pixel_values = pixel_values.float() / 255.0
		# # import pdb;pdb.set_trace()
		# # bgr -> rgb
		# # pixel_values = pixel_values[:,[2,1,0],:,:]

		# mask_values = mask_values.unsqueeze(1).repeat(1, 3, 1, 1)
		return rgb_frames[0], mask_frames[0]		

	def rgb_augmentation(self, rgb_img_full, fg_input, bg_input, mask, trimap, probability=1):
		aug_comp = [
					# A.Downscale(0.5, 0.9, interpolation=cv2.INTER_LINEAR, p=0.4),
					# A.ImageCompression(quality_lower=35, quality_upper=55, p=0.2), # 导致image.max()=1
					# A.GaussianBlur(p=0.2),#没问题
					# A.MotionBlur(blur_limit=(3, 15),  p=0.1),
					# # A.Blur(blur_limit=(3, 10), p=0.2),
					# # A.RandomSnow(brightness_coeff=1.5,
					# # snow_point_lower=0.2, snow_point_upper=0.3)
					# A.ColorJitter(p=0.3), # 导致image.max()=0.999
					# A.RandomGamma(gamma_limit=(180, 250), p=0.2), # 导致image.max()=249812
					]
		aug_mod = [
					# A.CLAHE((1, 11), (10, 10), p=0.2), A.ToGray(p=0.2),
					A.RandomBrightnessContrast(p=0.2),
					A.MultiplicativeNoise(multiplier=[0.5, 1.5],
					elementwise=True, per_channel=True, p=0.3),
					A.HueSaturationValue(hue_shift_limit=20,
					sat_shift_limit=30, val_shift_limit=20,
					always_apply=False, p=0.3),
					# A.Posterize(p=0.1),
					# A.RandomGamma(gamma_limit=(80, 200), p=0.3),
					A.Equalize(mode='cv', p=0.3)
					]
		albumentation_aug = A.Compose([A.OneOf(aug_comp,
										p=probability),],
										# A.OneOf(aug_mod,
										# p=probability)],
										additional_targets={'fg': 'image', 'bg': 'image'
										})      
		rotation_aug = A.Compose([A.RandomRotate90(p=1)], additional_targets={'fg': 'image', 'bg': 'image', 'mask':'image','trimap':'image'})    
		transformed = albumentation_aug(image=rgb_img_full, fg=fg_input, bg=bg_input)
		image = transformed['image']
		fg = transformed['fg']
		bg = transformed['bg']
		# if random.random() < 0.2:
		# 	rotate_transformed = rotation_aug(image=image, fg=fg, bg=bg, mask=mask, trimap=trimap)
		# 	image = rotate_transformed['image']
		# 	fg = rotate_transformed['fg']
		# 	bg = rotate_transformed['bg']
		# 	mask = rotate_transformed['mask']
		# 	trimap = rotate_transformed['trimap']
		# import ipdb;ipdb.set_trace()
		return image, fg, bg, mask, trimap

	def concat_and_save_tensors(self, tensors, save_path="/home/xky/code/P3M_Depth_pro/zz.jpg"):
		"""
		tensors: list of torch.Tensor, each in (C, H, W) format
		save_path: where to save the final image
		"""
		# 转成 PIL 图像
		pil_images = [to_pil_image(t) for t in tensors]

		# 确定尺寸
		widths, heights = zip(*(img.size for img in pil_images))  # .size = (W, H)
		total_width = sum(widths)
		max_height = max(heights)

		# 创建新画布
		new_img = Image.new("RGB", (total_width, max_height))

		# 依次粘贴
		x_offset = 0
		for img in pil_images:
			new_img.paste(img, (x_offset, 0))
			x_offset += img.width

		# 保存
		new_img.save(save_path)
		print(f"Saved to {save_path}")
		

	def __getitem__(self,index):

		datasetname = self.samples[index][-1]
		if "render" in datasetname:
			self.args.training_datasetname = datasetname
			# import ipdb;ipdb.set_trace()
			png_path, bg_path, datasetname = self.samples[index]
			png = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
			fg = cv2.cvtColor(png[:,:,:3], cv2.COLOR_BGR2RGB)
			mask = png[:,:,3]
			bg = cv2.imread(bg_path)
			bg = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
			trimap = gen_trimap(mask, random.choice(self.trimap_kernel_sizes))
			# compose img
			mask_temp = convert_to_three_channel(mask) / 255.
			bg = cv2.resize(bg,(fg.shape[1], fg.shape[0]) ,cv2.INTER_LINEAR)
			img = (fg*mask_temp + (1-mask_temp)*bg)
		else:
			if self.args.cond_enc and False:
				ori_path, mask_path, coarth_matte_path, fg_path, bg_path, trimap_path, datasetname  = self.samples[index]
				coarse_matte = np.array(Image.open(coarth_matte_path))
				coarse_matte = convert_to_single_channel(coarse_matte)
				self.args.training_datasetname = datasetname
			elif self.samples[index][-1] == "bedlam":
				rgb_video_name = self.samples[index]
				img, mask = self.get_rgb_mask(rgb_video_name)
				trimap = gen_trimap_bedlam(mask, 10)
				datasetname = self.samples[index][-1]
				self.args.training_datasetname = datasetname
			else:
				ori_path, mask_path, fg_path, bg_path, trimap_path, datasetname  = self.samples[index]
				self.args.training_datasetname = datasetname
				
			if not (datasetname == "bedlam"):
				mask = np.array(Image.open(mask_path))
				if datasetname == "AM2K":
					fg = np.array(Image.open(fg_path.replace('jpg','png')).convert('RGB'))
				else:
					fg = np.array(Image.open(fg_path).convert('RGB'))
				# if datasetname == "Composition1K":
				# 	bg_dir_temp = os.path.dirname(bg_path)
				# 	bg_list_temp = os.listdir(bg_dir_temp)
				# 	bg_list_temp.sort()
				# 	bg_name_temp = random.choice(bg_list_temp)
				# 	bg =  np.array(Image.open(os.path.join(bg_dir_temp, bg_name_temp)).convert('RGB'))
				try:
					bg = np.array(Image.open(bg_path).convert('RGB'))
				except:
					bg = np.array(Image.open(bg_path.replace("jpg","png")).convert('RGB'))
				try:
					trimap = np.array(Image.open(trimap_path))
				except:
					trimap = np.array(Image.open(trimap_path.replace("jpg","png")))
		

			if  "render" in datasetname or "distinct646_human" in datasetname or "comp1k_human" in datasetname or "HHM2K_bg_matting" in datasetname:
				bg = cv2.resize(bg,(fg.shape[1], fg.shape[0]) ,cv2.INTER_LINEAR)
			
			if "VIVO_5K" in datasetname and self.args.vivo5k_compose_bg:
				mask_temp = convert_to_three_channel(mask) / 255.
				bg = cv2.resize(bg,(fg.shape[1], fg.shape[0]) ,cv2.INTER_LINEAR)
				img = (fg*mask_temp + (1-mask_temp)*bg).astype(np.float32)
			if "HHM2K" in datasetname and self.args.HHM2K_compose_bg:
				mask_temp = convert_to_three_channel(mask) / 255.
				bg = cv2.resize(bg,(fg.shape[1], fg.shape[0]) ,cv2.INTER_LINEAR)
				img = (fg*mask_temp + (1-mask_temp)*bg).astype(np.float32)
			if "ppr10k_train" in datasetname and self.args.ppr10k_train_compose_bg:
				mask_temp = convert_to_three_channel(mask) / 255.
				bg = cv2.resize(bg,(fg.shape[1], fg.shape[0]) ,cv2.INTER_LINEAR)
				img = (fg*mask_temp + (1-mask_temp)*bg).astype(np.float32)
			if "rwp636_25_train" in datasetname and self.args.rwp636_25_train_compose_bg:
				mask_temp = convert_to_three_channel(mask) / 255.
				bg = cv2.resize(bg,(fg.shape[1], fg.shape[0]) ,cv2.INTER_LINEAR)
				img = (fg*mask_temp + (1-mask_temp)*bg).astype(np.float32)
			elif not (datasetname == "bedlam"):
				img = np.array(Image.open(ori_path).convert('RGB'))
				# if self.args.ablate_dav2 or self.args.ablate_dav2_dav2vit or self.args.ablate_dav2_samvit or self.args.ablate_dav2_dinovit:
					# img = np.ascontiguousarray(img).astype(np.float32)

		
		# import ipdb; ipdb.set_trace()
		train_res_path = "res/" + self.args.logname + '/train/data/'
		os.makedirs(train_res_path, exist_ok=True)
		# if False:
		# 	cv2.imwrite(os.path.join(train_res_path, f"{index}.jpg"), img[:,:,::-1])
		# ori = Image.fromarray(ori)
		# ori.save(os.path.join(train_res_path, f"{index}.jpg"))
		# import ipdb; ipdb.set_trace()
		
		# Generate trimap/dilation/erosion online
		# kernel_size = random.randint(15, 30)
		if self.args.trimap_cat:
			mask_temp = convert_to_three_channel(mask) / 255.
			bg = cv2.resize(bg,(fg.shape[1], fg.shape[0]) ,cv2.INTER_LINEAR)
			img = (fg*mask_temp + (1-mask_temp)*bg)

		
		mask = convert_to_single_channel(mask) # 3 channel -> 1 channel
		
		# ori, fg, bg, mask, trimap = self.rgb_augmentation(img, fg, bg, mask, trimap)
		# ori, fg, bg, mask, trimap = img, fg, bg, mask, trimap
		# import ipdb;ipdb.set_trace()
		# random rotate 90 degrees
		# trimap = gen_trimap_with_dilate(mask, kernel_size)
		# Data transformation to generate samples (crop/flip/resize)
		# argv = self.transform(ori, mask, fg, bg, trimap)
		if self.args.cond_enc and False:
			sample = {'img':img, 'mask':mask, 'coarse_matte':coarse_matte, 'fg':fg, 'bg':bg, 'trimap':trimap}
		elif datasetname == "bedlam":
			sample = {'img':img, 'mask':mask, 'trimap': trimap}
		else:
			sample = {'img':img, 'mask':mask, 'fg':fg, 'bg':bg, 'trimap':trimap}
	
		if self.args.P3M_half_full_res_half_crop and not (datasetname == "bedlam"):
			if random.random() < 0.5:
				sample = self.crop_resize_transform(sample)
		elif datasetname in self.args.random_crop_list:
			sample = self.crop_resize_transform(sample)

		argv = self.resize_transform(sample)

		argv_transform = []
		for item in argv: # argv:
			if item.ndim<3:
				item = torch.from_numpy(item.astype(np.uint8)[np.newaxis, :, :])
			else:
				item = torch.from_numpy(item.astype(np.uint8)).permute(2, 0, 1)
			argv_transform.append(item)

		# [ori, mask, fg, bg, trimap] = argv_transform
		if self.args.cond_enc and False:
			[ori, mask, coarse_mask, fg, bg, trimap] = argv_transform
		elif datasetname == "bedlam":
			[ori, mask, trimap] = argv_transform
		else:
			[ori, mask, fg, bg, trimap] = argv_transform
		if self.args.ablate_dav2 or self.args.ablate_dav2_dav2vit or self.args.ablate_dav2_samvit or self.args.ablate_dav2_dinovit: # or self.args.train_from_dinov2_pretrain:
			normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
		else:
			normalize = transforms.Normalize(mean=[0.5],std=[0.5]) # with respect to depth pro

		# augmentation
		
		if random.random() < self.args.aug_ratio and datasetname != "bedlam":  # 60%概率做augmentatio
			ori, fg, bg = self.augmentation(ori, fg, bg, mask)

		# fg = fg.to(dtype = torch.float32)
		# bg = bg.to(dtype = torch.float32)
		# mask = mask.to(dtype = torch.float32)/255.
		# ori = ((fg*mask)+bg*(1-mask)).to(dtype=torch.uint8)
		# # convert to float32
		if False:
			if datasetname == "bedlam":
				self.concat_and_save_tensors([ori,mask,trimap], os.path.join(train_res_path, f"{index}.png"))
			else:
				self.concat_and_save_tensors([ori,mask,fg,bg,trimap], os.path.join(train_res_path, f"{index}.png"))
		# import ipdb;ipdb.set_trace()



		# vis
		# if True:
		# 	# if datasetname in self.args.random_crop_list:
		# 	argv_cp = []
		# 	for idx, img in enumerate(argv):
		# 		argv_cp.insert(idx, convert_to_three_channel(argv[idx]))
		# 		# argv_cp.insert(idx, argv[idx])
		# 	if datasetname == "bedlam":
		# 		concat = cv2.hconcat([argv_cp[0][:,:,::-1].astype(np.uint8), argv_cp[1][:,:,::-1].astype(np.uint8)])
		# 	else:
		# 		concat = cv2.hconcat([argv_cp[0][:,:,::-1].astype(np.uint8), argv_cp[1][:,:,::-1].astype(np.uint8), argv_cp[2][:,:,::-1].astype(np.uint8), argv_cp[3][:,:,::-1].astype(np.uint8), argv_cp[4][:,:,::-1].astype(np.uint8)])
		# 	cv2.imwrite(os.path.join(train_res_path, f"{index}.png"), concat)

		ori = ori/255.
		img = normalize(ori)


		if not (datasetname == "bedlam"):
			# ori = ori.to(dtype=torch.float32)
			# fg = fg.to(dtype=torch.float32)
			# bg = bg.to(dtype=torch.float32)
			fg = fg/255.0
			# fg = normalize(fg)
			bg = bg/255.0
			# bg = normalize(bg)
		if self.args.cond_enc and False:
			coarse_mask = coarse_mask/255.
			# coarse_mask = normalize(coarse_mask)
		# import ipdb;ipdb.set_trace()
		if self.args.cond_enc and False:
			return img, ori, mask, coarse_mask, fg, bg, trimap
		elif datasetname == "bedlam":
			return img, ori, mask,trimap
		else:
			return img, ori, mask, fg, bg, trimap # ori:[0-1] for computing loss, img:[-1,1] for model input
		# return ori, mask

	def __len__(self):
		return len(self.samples)






def build(image_set, args):
    root = Path('/mnt/data/datasets_matte/' + args.dataset) # P3M-10k
    assert root.exists(), f'provided p3m10k path {root} does not exist'
    PATHS = {
        "train": (root / "train" / "blurred_image", root / "train" / "mask"),
        "val": (root / "validation" / "P3M-500-NP" / "original_image", root / "validation" / "P3M-500-NP" / "mask"),
    }

    img_folder, lab_folder = PATHS[image_set]
    dataset_dict = {}
    for task, value in args.tasks.items():
        img_task, lab_task = img_folder, lab_folder
        lab_values = value['lab_values']
        dataset = mscmrSeg(img_task, lab_task, lab_values, transforms=make_transforms(image_set))
        dataset_dict.update({task : dataset})
    return dataset_dict
